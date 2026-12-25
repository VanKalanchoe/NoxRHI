#include "PipelineVK.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <atomic>
#include <filesystem>

#include "DeviceVK.h"
#include "../Log.h"
#include "../Hash.h"
#include "../ShaderCacheFiles.h"
#include "../../Extensions/ShaderCompiler/ShaderCompiler.h"
#include <future>

namespace NRI
{
    static std::filesystem::path shaderFolder(const std::string& cacheDir)
    {
        std::filesystem::path path = cacheDir.empty() ? std::filesystem::path("shader_cache") : std::filesystem::path(cacheDir);

        std::error_code error; // (pipelines are built on several threads at once: another may have just made it)
        std::filesystem::create_directories(path, error);

        return path;
    }

    static std::filesystem::path shaderBinaryPath(const ShaderStageDesc& shaderDesc, ShaderCompiler& compiler, const std::string& cacheDir)
    {
        std::filesystem::path source(shaderDesc.sourcePath);
     
        if (!std::filesystem::exists(source)) NRI_LOG_ERROR("PipelineVK::shaderBinaryPath file not found: {}", source.string());
        
        auto folder = shaderFolder(cacheDir) / source.stem();
        std::error_code folderError;
        std::filesystem::create_directories(folder, folderError);

        std::string stage;
        switch (shaderDesc.stage)
        {
        case ShaderStage::Vertex:
            stage = "vert";
            break;

        case ShaderStage::Fragment:
            stage = "frag";
            break;
            
        case ShaderStage::Compute:
            stage = "comp";
            break;
            
        case ShaderStage::Task:
            stage = "task";
            break;
            
        case ShaderStage::Mesh:
            stage = "mesh";
            break;

        case ShaderStage::RayGen:
            stage = "rgen";
            break;

        case ShaderStage::Miss:
            stage = "rmiss";
            break;

        case ShaderStage::ClosestHit:
            stage = "rchit";
            break;

        case ShaderStage::AnyHit:
            stage = "rahit";
            break;

        case ShaderStage::Intersection:
            stage = "rint";
            break;

        case ShaderStage::Callable:
            stage = "rcall";
            break;

        default:
            stage = "unknown";
            break;
        }
        
        // The hash covers the included headers as well: shaderIO.h holds every GPU layout, so a change there must
        // invalidate the cached binaries of all shaders that include it, not only the ones whose own file changed.
        uint64_t sourceHash = compiler.sourceHash(shaderDesc.sourcePath);

        // The entry point is part of the key: one .slang file can hold several entry points for the same stage
        // (e.g. two mesh entry points), and a shader-object binary contains exactly one of them.
        return folder / (source.stem().string() + "." + stage + "." + shaderDesc.entryPoint + "." + std::to_string(sourceHash) + ".bin");
    }

    // A cached stage's bytes; empty when the file cannot be read (the caller compiles the stage instead). Retried for a moment: on
    // Windows a file being renamed over is briefly unopenable (the user's start-up log: "a pipeline failed to build: Failed to open
    // shader binary" while 94 pipelines compiled in parallel and shared stages).
    static std::vector<uint8_t> loadShaderBinary(const std::filesystem::path& path)
    {
        std::ifstream file;
        for (int attempt = 0; attempt < 20; ++attempt)
        {
            file.open(path, std::ios::binary | std::ios::ate);
            if (file)
                break;
            file.clear();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!file)
        {
            NRI_LOG_WARN("PipelineVK: cannot read the shader binary {} (compiled again)", path.string());
            return {};
        }
        ShaderCacheFiles::MarkUsed(path);

        size_t size = file.tellg();
        file.seekg(0);

        std::vector<uint8_t> data(size);

        file.read(
            reinterpret_cast<char*>(data.data()),
            size
        );

        return data;
    }
    
    // A cache file written whole or not at all: pipelines build on several threads, and two of them may write the same stage's file
    // (Material_PBR_MeshTask's taskMain is in dozens of pipelines) while a third reads it. Written next to it, then renamed over it.
    // An existing file is kept unless `replace` (a forced compile): its name holds the source's hash, so its bytes are the same, and
    // renaming over a file another thread is opening made that open fail on Windows.
    static void writeFileAtomic(const std::filesystem::path& path, const void* data, size_t size, bool replace)
    {
        std::error_code existsError;
        if (!replace && std::filesystem::exists(path, existsError))
            return;
        static std::atomic<uint64_t> s_tempCounter{ 0 };
        std::filesystem::path temporary = path;
        temporary += ".tmp" + std::to_string(s_tempCounter.fetch_add(1, std::memory_order_relaxed));
        {
            std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
            if (!file)
                return;
            file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!file)
            {
                file.close();
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error); // replaces the file (MoveFileEx REPLACE_EXISTING on Windows)
        if (error)
            std::filesystem::remove(temporary, error);
    }

    namespace
    {
        // compile() builds the whole module, every entry point in it: the other entry points of the same source (SkyAtmosphere.slang
        // has ten, a mesh pipeline's task, mesh and fragment stages share files, Material_PBR_Mesh is in dozens of pipelines) take
        // that SPIR-V instead of compiling the module again -- each source compiles once, whichever thread asks first, the others
        // wait for it. Kept until the start-up's pipelines are done (FinishPendingBuilds), then only the last few.
        struct ModuleCompile
        {
            std::mutex Mutex;
            std::condition_variable Done;
            bool Finished = false;
            // Each entry point's SPIR-V on its own (ShaderCompiler::compileEntryPoints); empty when the compiler cannot -- the stage is
            // then compiled by itself (compile(path, entryPoint)).
            std::vector<std::pair<std::string, std::vector<char>>> EntryPoints;
            std::exception_ptr Error;
            uint64_t Sequence = 0;
            // Compiled ahead for pipelines created later (CompileModulesNow): kept by trimModuleCache until a pipeline takes it -- the
            // trim kept only the newest eight, so of twelve ray tracing variants compiled in the background some were compiled again
            // when the main thread created their pipelines (the user's log).
            bool Pinned = false;
        };
        std::mutex s_modulesMutex;
        std::unordered_map<std::string, std::shared_ptr<ModuleCompile>> s_modules;
        uint64_t s_moduleSequence = 0;

        // The sources being compiled right now: the pool does not hand a worker a pipeline that would only wait for one of them.
        std::mutex s_compilingMutex;
        std::unordered_set<std::string> s_compiling;

        // A source's entry points, compiled once however many pipelines and stages use them (the first caller compiles, the others wait).
        std::shared_ptr<ModuleCompile> compileModuleOnce(const std::string& sourcePath, ShaderCompiler& compiler)
        {
            const std::string key = sourcePath + "|" + std::to_string(compiler.sourceHash(sourcePath));
            std::shared_ptr<ModuleCompile> entry;
            bool compileHere = false;
            {
                std::lock_guard lock(s_modulesMutex);
                std::shared_ptr<ModuleCompile>& slot = s_modules[key];
                if (!slot || (slot->Finished && slot->Error))
                {
                    slot = std::make_shared<ModuleCompile>(); // (a failed compile is tried again: the file may have been fixed)
                    compileHere = true;
                }
                else
                    slot->Pinned = false; // (taken by a pipeline: trimmed as any other from now on)
                slot->Sequence = ++s_moduleSequence;
                entry = slot;
            }
            if (compileHere)
            {
                std::vector<std::pair<std::string, std::vector<char>>> entryPoints;
                std::exception_ptr error;
                {
                    std::lock_guard compilingLock(s_compilingMutex);
                    s_compiling.insert(sourcePath);
                }
                const auto started = std::chrono::steady_clock::now();
                try
                {
                    entryPoints = compiler.compileEntryPoints(sourcePath);
                }
                catch (...)
                {
                    error = std::current_exception();
                }
                {
                    std::lock_guard compilingLock(s_compilingMutex);
                    s_compiling.erase(sourcePath);
                }
                if (!error)
                    NRI_LOG_INFO("Shader compiled: {} ({:.0f} ms)", sourcePath,
                                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
                {
                    std::lock_guard lock(entry->Mutex);
                    entry->EntryPoints = std::move(entryPoints);
                    entry->Error = error;
                    entry->Finished = true;
                }
                entry->Done.notify_all();
            }
            std::unique_lock lock(entry->Mutex);
            entry->Done.wait(lock, [&] { return entry->Finished; });
            if (entry->Error)
                std::rethrow_exception(entry->Error);
            return entry;
        }

        // One stage's SPIR-V: its entry point alone, never the whole file. A module with a file's other entry points hands the driver
        // their variables as well -- on an NVIDIA GPU MeshletCulling's mesh shaders then read garbage from the task payload while two
        // task shaders shared the module (device lost; D3D12, which compiles each entry point, was fine) -- and Slang writes invalid
        // SPIR-V for task shaders with different payload types in one module.
        std::vector<char> compileEntryPointOnce(const std::string& sourcePath, const std::string& entryPoint, ShaderCompiler& compiler)
        {
            const std::shared_ptr<ModuleCompile> module = compileModuleOnce(sourcePath, compiler);
            {
                std::unique_lock lock(module->Mutex);
                if (module->EntryPoints.empty())
                {
                    lock.unlock();
                    return compiler.compile(sourcePath, entryPoint); // (a compiler without compileEntryPoints: this entry point by itself)
                }
            }
            std::lock_guard lock(module->Mutex);
            for (const auto& [name, spirv] : module->EntryPoints)
                if (name == entryPoint)
                    return spirv;
            std::string names;
            for (const auto& [name, spirv] : module->EntryPoints)
                names += (names.empty() ? "" : ", ") + name;
            throw std::runtime_error("Shader entry point '" + entryPoint + "' not found in " + sourcePath + " (it has: " + names + ")");
        }

        // After the start-up: the most recent few modules stay (a hot reload of one entry point finds its siblings' module).
        void trimModuleCache(size_t keep)
        {
            std::lock_guard lock(s_modulesMutex);
            std::vector<std::pair<uint64_t, std::string>> finished, pinned;
            for (const auto& [key, entry] : s_modules)
            {
                std::lock_guard entryLock(entry->Mutex);
                if (entry->Finished)
                    (entry->Pinned ? pinned : finished).emplace_back(entry->Sequence, key);
            }
            // Pinned modules whose pipeline never came (a build cancelled by the next save) do not pile up: beyond two builds' worth
            // (four graph + twelve ray tracing variants each) the oldest go as well.
            constexpr size_t MaxPinned = 32;
            if (pinned.size() > MaxPinned)
            {
                std::sort(pinned.begin(), pinned.end());
                for (size_t i = 0; i + MaxPinned < pinned.size(); ++i)
                    s_modules.erase(pinned[i].second);
            }
            if (finished.size() <= keep)
                return;
            std::sort(finished.begin(), finished.end());
            for (size_t i = 0; i + keep < finished.size(); ++i)
                s_modules.erase(finished[i].second);
        }

        // Whether the build running on this thread compiled anything (BuildStats).
        thread_local bool t_compiledInBuild = false;
    }

    // SPIR-V of a stage for a pipeline that is not a shader object (ray tracing, the non-shader-object paths): cached next to the
    // shader-object binaries under the same key (".spv"), so a packaged game without the compiler still has it.
    static std::vector<char> compileSpirvCached(const ShaderStageDesc& shaderDesc, ShaderCompiler& compiler, const std::string& cacheDir, bool forceCompile)
    {
        std::filesystem::path path = shaderBinaryPath(shaderDesc, compiler, cacheDir);
        path.replace_extension(".spv");
        if (std::filesystem::exists(path) && (!forceCompile || !compiler.canCompile()))
        {
            const std::vector<uint8_t> cached = loadShaderBinary(path);
            if (!cached.empty())
                return std::vector<char>(cached.begin(), cached.end());
        }
        t_compiledInBuild = true;
        std::vector<char> spirv = compileEntryPointOnce(shaderDesc.sourcePath, shaderDesc.entryPoint, compiler);
        writeFileAtomic(path, spirv.data(), spirv.size(), forceCompile);
        return spirv;
    }

    // List of all supported graphics stages for explicit binding/unbinding
    static const std::vector<vk::ShaderStageFlagBits> g_allGraphicsStages = {
        vk::ShaderStageFlagBits::eVertex,
        vk::ShaderStageFlagBits::eTessellationControl,
        vk::ShaderStageFlagBits::eTessellationEvaluation,
        vk::ShaderStageFlagBits::eGeometry,
        vk::ShaderStageFlagBits::eFragment,
        vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT
    };
    
    // Cache of the last working binary data for each shader stage (populated on startup & compile)
    static std::unordered_map<std::string, std::vector<uint8_t>> s_lastWorkingBinaries;
    static std::mutex s_lastWorkingBinariesMutex;

    namespace
    {
        // The workers that build the start-up's pipelines (Unreal's parallel PSO creation): creating a shader object is driver work that
        // takes milliseconds each, ~200 of them, independent of each other; a source without a cached binary compiles there too (the
        // shader compiler gives each thread a session of its own), each source once (compileModuleOnce).
        class PipelineBuildPool
        {
        public:
            static PipelineBuildPool& Get()
            {
                static PipelineBuildPool pool;
                return pool;
            }

            // `sources`: the job's shader sources; `priority`: higher first (PrecompileModules' jobs before the pipelines).
            void Submit(std::function<void()> job, std::vector<std::string> sources, int priority)
            {
                {
                    std::lock_guard lock(m_mutex);
                    m_jobs.push_back({ std::move(job), std::move(sources), priority, m_order++ });
                }
                m_wake.notify_one();
            }

            ~PipelineBuildPool()
            {
                {
                    std::lock_guard lock(m_mutex);
                    m_stop = true;
                }
                m_wake.notify_all();
                for (std::thread& worker : m_workers)
                    worker.join();
            }

        private:
            PipelineBuildPool()
            {
                const unsigned hardware = std::thread::hardware_concurrency();
                const unsigned count = std::clamp(hardware > 1 ? hardware - 1 : 1u, 1u, 8u);
                for (unsigned i = 0; i < count; ++i)
                    m_workers.emplace_back([this]
                    {
                        while (true)
                        {
                            std::function<void()> job;
                            {
                                std::unique_lock lock(m_mutex);
                                m_wake.wait(lock, [this] { return m_stop || !m_jobs.empty(); });
                                if (m_jobs.empty())
                                    return; // stopping, nothing left
                                const auto next = PickLocked();
                                job = std::move(next->Run);
                                m_jobs.erase(next);
                            }
                            job();
                        }
                    });
            }

            struct Job
            {
                std::function<void()> Run;
                std::vector<std::string> Sources;
                int Priority = 0;
                uint64_t Order = 0;
            };

            // The next job: the highest priority first (ties: in the order made); one whose source another worker is compiling waits
            // behind the others (it would only block a worker), unless nothing else is left.
            std::vector<Job>::iterator PickLocked()
            {
                std::lock_guard compilingLock(s_compilingMutex);
                auto best = m_jobs.end();
                bool bestBlocked = true;
                for (auto job = m_jobs.begin(); job != m_jobs.end(); ++job)
                {
                    const bool blocked = std::any_of(job->Sources.begin(), job->Sources.end(),
                                                     [](const std::string& source) { return s_compiling.contains(source); });
                    const bool better = best == m_jobs.end() || (bestBlocked && !blocked) ||
                                        (blocked == bestBlocked && (job->Priority > best->Priority ||
                                                                    (job->Priority == best->Priority && job->Order < best->Order)));
                    if (better)
                    {
                        best = job;
                        bestBlocked = blocked;
                    }
                }
                return best;
            }

            std::mutex m_mutex;
            std::condition_variable m_wake;
            std::vector<Job> m_jobs;
            uint64_t m_order = 0;
            std::vector<std::thread> m_workers;
            bool m_stop = false;
        };

        // Pipelines whose build was handed to the pool, in the order they were made (FinishPendingBuilds waits in that order: the
        // progress bar fills as they finish).
        std::mutex s_pendingMutex;
        std::vector<PipelineVK*> s_pending;
    }

    std::vector<char> PipelineVK::compileShader(const ShaderStageDesc& shaderDesc, ShaderCompiler& compiler, bool forceCompile)
    {
        return compileSpirvCached(shaderDesc, compiler, m_deviceVK.getShaderCacheDir(), forceCompile);
    }

    namespace
    {
        vk::PipelineCreateFlags2 pipelineFlags(const DeviceVK& device)
        {
            vk::PipelineCreateFlags2 flags = vk::PipelineCreateFlagBits2::eDescriptorHeapEXT;
            if (device.areShaderStatsEnabled())
                flags |= vk::PipelineCreateFlagBits2::eCaptureStatisticsKHR;
            return flags;
        }

        // NOXRHI_VK_SHADER_STATS=1: the driver's statistics of each of the pipeline's shaders, one line each.
        void logShaderStats(DeviceVK& device, const vk::raii::Pipeline& pipeline, const PipelineDesc& desc)
        {
            if (!device.areShaderStatsEnabled())
                return;
            std::string sources;
            for (const ShaderStageDesc& shader : desc.shaders)
                sources += (sources.empty() ? "" : ", ") + std::filesystem::path(shader.sourcePath).filename().string() + ":" + shader.entryPoint;
            const auto executables = device.getDevice().getPipelineExecutablePropertiesKHR(vk::PipelineInfoKHR{ .pipeline = *pipeline });
            for (uint32_t index = 0; index < executables.size(); ++index)
            {
                std::string line;
                for (const auto& statistic : device.getDevice().getPipelineExecutableStatisticsKHR(vk::PipelineExecutableInfoKHR{ .pipeline = *pipeline, .executableIndex = index }))
                {
                    line += std::string(line.empty() ? "" : ", ") + statistic.name.data() + " ";
                    switch (statistic.format)
                    {
                    case vk::PipelineExecutableStatisticFormatKHR::eBool32: line += statistic.value.b32 ? "yes" : "no"; break;
                    case vk::PipelineExecutableStatisticFormatKHR::eInt64: line += std::to_string(statistic.value.i64); break;
                    case vk::PipelineExecutableStatisticFormatKHR::eUint64: line += std::to_string(statistic.value.u64); break;
                    default: line += std::to_string(statistic.value.f64); break;
                    }
                }
                NRI_LOG_INFO("Shader stats {} [{}]: {}", sources, executables[index].name.data(), line);
            }
        }
    }

    PipelineVK::PipelineVK(DeviceVK& device, const PipelineDesc& desc, ShaderCompiler& compiler) : m_deviceVK(device)
    {
        if (desc.shaders.empty())
            throw std::runtime_error("PipelineVK requires at least one shader stage");
        if (desc.type == PipelineType::Compute &&
            (desc.shaders.size() != 1 || desc.shaders.front().stage != ShaderStage::Compute))
            throw std::runtime_error("PipelineVK compute pipeline requires exactly one compute shader");
        for (const ShaderStageDesc& shader : desc.shaders)
        {
            if (desc.type == PipelineType::Graphics && shader.stage == ShaderStage::Compute)
                throw std::runtime_error("PipelineVK graphics pipeline contains a compute shader: " + shader.sourcePath);
            m_debugName += (m_debugName.empty() ? "" : ", ") + std::filesystem::path(shader.sourcePath).filename().string() + ":" + shader.entryPoint;
        }

        // Shader objects are built on the pool (the start-up, compiling what has no cached binary); a hot reload (forceCompile), a
        // ray tracing pipeline or the pipeline path build here, as before.
        const bool async = m_deviceVK.isShaderObjectExtensionEnabled() && !desc.forceCompile && !desc.buildNow &&
                           (desc.type == PipelineType::Graphics || desc.type == PipelineType::Compute);
        if (!async)
        {
            build(desc, compiler);
            m_ready.store(true, std::memory_order_release);
            if (desc.forceCompile)
                trimModuleCache(8); // a hot reload: the cache stays small between them
            return;
        }
        m_async = std::make_shared<AsyncBuild>();
        m_async->Desc = desc;
        m_async->Compiler = &compiler;
        {
            std::lock_guard lock(s_pendingMutex);
            s_pending.push_back(this);
        }
        std::vector<std::string> sources;
        for (const ShaderStageDesc& shader : desc.shaders)
        {
            if (std::find(sources.begin(), sources.end(), shader.sourcePath) == sources.end())
                sources.push_back(shader.sourcePath);
        }
        PipelineBuildPool::Get().Submit([this, state = m_async]
        {
            t_compiledInBuild = false;
            try
            {
                build(state->Desc, *state->Compiler);
            }
            catch (...)
            {
                state->Error = std::current_exception();
            }
            state->Compiled = t_compiledInBuild;
            {
                std::lock_guard lock(state->Mutex);
                state->Done = true;
            }
            state->Finished.notify_all();
        }, std::move(sources), 0);
    }

    // Some binary of the source's current text is in the cache (<cacheDir>/<stem>/<stem>.<stage>.<entry>.<hash>.bin).
    static bool HasCachedBinary(const std::string& source, ShaderCompiler& compiler, const std::string& cacheDir)
    {
        const std::string hashPart = "." + std::to_string(compiler.sourceHash(source)) + ".";
        std::error_code error;
        for (const auto& file : std::filesystem::directory_iterator(shaderFolder(cacheDir) / std::filesystem::path(source).stem(), error))
            if (file.path().filename().string().find(hashPart) != std::string::npos)
                return true;
        return false;
    }

    bool PipelineVK::CompileModulesNow(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir)
    {
        if (!compiler.canCompile())
            return true; // (a packaged game: its binaries came with it)
        std::vector<std::future<bool>> compiles;
        for (const std::string& source : sources)
        {
            if (HasCachedBinary(source, compiler, shaderCacheDir))
                continue;
            compiles.push_back(std::async(std::launch::async, [&compiler, source]
            {
                try
                {
                    compileModuleOnce(source, compiler);
                    // Kept until the pipeline that needs it takes it (trimModuleCache skips it meanwhile).
                    const std::string key = source + "|" + std::to_string(compiler.sourceHash(source));
                    std::lock_guard lock(s_modulesMutex);
                    if (const auto found = s_modules.find(key); found != s_modules.end())
                        found->second->Pinned = true;
                    return true;
                }
                catch (const std::exception& error)
                {
                    NRI_LOG_ERROR("Shader {} does not compile: {}", source, error.what());
                    return false;
                }
            }));
        }
        bool compiled = true;
        for (std::future<bool>& compile : compiles)
            compiled &= compile.get();
        return compiled;
    }

    void PipelineVK::PrecompileModules(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir)
    {
        if (!compiler.canCompile())
            return;
        for (const std::string& source : sources)
        {
            if (HasCachedBinary(source, compiler, shaderCacheDir))
                continue;
            NRI_LOG_INFO("Shader compile started first (most pipelines use it): {}", source);
            PipelineBuildPool::Get().Submit([source, &compiler]
            {
                try
                {
                    compileModuleOnce(source, compiler);
                }
                catch (...)
                {
                    // (a pipeline that uses it compiles it again and reports the error)
                }
            }, { source }, 1);
        }
    }

    PipelineVK::~PipelineVK()
    {
        if (!m_async)
            return;
        {
            // The job uses this object: it finishes first.
            std::unique_lock lock(m_async->Mutex);
            m_async->Finished.wait(lock, [this] { return m_async->Done; });
        }
        std::lock_guard lock(s_pendingMutex);
        std::erase(s_pending, this);
    }

    bool PipelineVK::buildFailed() const
    {
        if (m_ready.load(std::memory_order_acquire) || !m_async)
            return false;
        std::lock_guard lock(m_async->Mutex);
        return m_async->Done && m_async->Error != nullptr;
    }

    std::string PipelineVK::buildError() const
    {
        if (m_ready.load(std::memory_order_acquire) || !m_async)
            return {};
        std::unique_lock lock(m_async->Mutex);
        m_async->Finished.wait(lock, [this] { return m_async->Done; });
        if (!m_async->Error)
        {
            m_ready.store(true, std::memory_order_release);
            return {};
        }
        try
        {
            std::rethrow_exception(m_async->Error);
        }
        catch (const std::exception& error)
        {
            return error.what()[0] != '\0' ? std::string(error.what()) : std::string("the build failed");
        }
        catch (...)
        {
        }
        return "the build failed";
    }

    void PipelineVK::ensureBuilt() const
    {
        if (m_ready.load(std::memory_order_acquire) || !m_async)
            return;
        std::unique_lock lock(m_async->Mutex);
        m_async->Finished.wait(lock, [this] { return m_async->Done; });
        if (m_async->Error)
            std::rethrow_exception(m_async->Error);
        m_ready.store(true, std::memory_order_release);
    }

    PipelineVK::BuildStats PipelineVK::FinishPendingBuilds()
    {
        BuildStats stats;
        ShaderProgress* progress = GetShaderProgress();
        for (;;)
        {
            PipelineVK* pipeline = nullptr;
            std::shared_ptr<AsyncBuild> async;
            {
                std::lock_guard lock(s_pendingMutex);
                if (s_pending.empty())
                    break;
                pipeline = s_pending.front();
                async = pipeline->m_async;
            }
            if (async)
            {
                // Waiting with the progress window drawn and the OS answered (it is this thread's).
                std::unique_lock lock(async->Mutex);
                while (!async->Finished.wait_for(lock, std::chrono::milliseconds(30), [&] { return async->Done; }))
                {
                    lock.unlock();
                    if (progress && progress->OnIdle)
                        progress->OnIdle();
                    lock.lock();
                }
            }
            bool stillAlive = false;
            {
                std::lock_guard lock(s_pendingMutex);
                auto it = std::find(s_pending.begin(), s_pending.end(), pipeline);
                if (it != s_pending.end())
                {
                    s_pending.erase(it);
                    stillAlive = true;
                }
            }
            if (!stillAlive)
                continue;
            try
            {
                pipeline->ensureBuilt();
                ++(async && async->Compiled ? stats.Compiled : stats.Parallel);
            }
            catch (const std::exception& e)
            {
                ++stats.Failed;
                NRI_LOG_ERROR("PipelineVK: a pipeline failed to build: {}", e.what());
            }
            if (progress && progress->OnPipelineCreated)
                progress->OnPipelineCreated();
        }
        trimModuleCache(8);
        return stats;
    }

    bool PipelineVK::isBuiltOnPool() const
    {
        return static_cast<bool>(m_async);
    }

    void PipelineVK::build(const PipelineDesc& desc, ShaderCompiler& compiler)
    {
        std::vector<std::vector<char>> tempBytecodeStorage(desc.shaders.size());
        bool useShaderObjects = m_deviceVK.isShaderObjectExtensionEnabled();

        if (desc.type == PipelineType::Graphics)
        {
            // Verify we have shader
            NRI_ASSERT(!desc.shaders.empty(), "PipelineVK requires a shader stage");

            if (useShaderObjects)
            {
                // need to set all stages to VK_NULL_HANDLE 
                // because shaderbojects requires all stages even if not used by this pipeline
                
                const vk::ShaderCreateFlagsEXT commonFlags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap;

                std::vector<std::string> entryPointNames;
                std::vector<std::vector<uint8_t>> binaryStorage;
                std::vector<bool> loadedFromBinary;
                std::vector<vk::ShaderStageFlagBits> compiledStages;

                entryPointNames.reserve(desc.shaders.size());
                binaryStorage.reserve(desc.shaders.size());
                loadedFromBinary.reserve(desc.shaders.size());

                // Load cache or compile
                for (size_t i = 0; i < desc.shaders.size(); i++)
                {
                    auto& shaderDesc = desc.shaders[i];
                    
                    entryPointNames.push_back(shaderDesc.entryPoint);
                    compiledStages.push_back( translateShaderStage(shaderDesc.stage));

                    auto binaryPath = shaderBinaryPath(shaderDesc, compiler, m_deviceVK.getShaderCacheDir());
                    std::string stageKey = shaderDesc.sourcePath + "." + shaderDesc.entryPoint;

                    std::vector<uint8_t> binary;
                    if (std::filesystem::exists(binaryPath) && (!desc.forceCompile || !compiler.canCompile()))
                    {
                        NRI_LOG_INFO("PipelineVK loading shader binary: {}", binaryPath.string());
                        binary = loadShaderBinary(binaryPath);
                    }
                    if (!binary.empty())
                    {
                        {
                            std::lock_guard lock(s_lastWorkingBinariesMutex);
                            s_lastWorkingBinaries[stageKey] = binary;
                        }
                        
                        binaryStorage.push_back(std::move(binary));
                        loadedFromBinary.push_back(true);
                    }
                    else
                    {
                        NRI_LOG_INFO("PipelineVK compiling shader: {}", shaderDesc.sourcePath);

                        try
                        {
                            tempBytecodeStorage[i] = compileShader(shaderDesc, compiler, desc.forceCompile);
                            loadedFromBinary.push_back(false);
                        }
                        catch (const std::exception& e)
                        {
                            // If Slang fails, fall back to the last working binary from memory!
                            std::unique_lock binariesLock(s_lastWorkingBinariesMutex);
                            auto it = s_lastWorkingBinaries.find(stageKey);
                            if (it != s_lastWorkingBinaries.end())
                            {
                                NRI_LOG_WARN("Slang compilation failed for '{}'. Retaining previous working binary.", shaderDesc.sourcePath);
                                binaryStorage.push_back(it->second);
                                loadedFromBinary.push_back(true); // Don't write broken shader to disk
                            }
                            else
                            {
                                throw; // Only throws if no working version exists at all
                            }
                        }
                    }
                }
                
                bool hasTaskShader = false;
                for (const auto& s : desc.shaders)
                {
                    if (s.stage == ShaderStage::Task)
                    {
                        hasTaskShader = true;
                        break;
                    }
                }

                std::vector<vk::ShaderCreateInfoEXT> shaderCreateInfos;
                shaderCreateInfos.reserve(desc.shaders.size());

                size_t binaryIndex = 0;

                for (size_t i = 0; i < desc.shaders.size(); i++)
                {
                    auto& shaderDesc = desc.shaders[i];

                    vk::ShaderCreateFlagsEXT stageFlags = commonFlags;
                    if (shaderDesc.stage == ShaderStage::Mesh && !hasTaskShader)
                    {
                        stageFlags |= vk::ShaderCreateFlagBitsEXT::eNoTaskShader;
                    }

                    vk::ShaderCreateInfoEXT info
                    {
                        .flags = stageFlags,
                        .stage = compiledStages[i],
                        .nextStage = determineNextStage(shaderDesc.stage),
                        .pName = entryPointNames[i].c_str(),
                        .setLayoutCount = 0,
                        .pSetLayouts = nullptr,
                        .pushConstantRangeCount = 0,
                        .pPushConstantRanges = nullptr,
                        .pSpecializationInfo = nullptr,
                    };

                    if (loadedFromBinary[i])
                    {
                        auto& binary = binaryStorage[binaryIndex++];

                        info.codeType = vk::ShaderCodeTypeEXT::eBinary;
                        info.codeSize = binary.size();
                        info.pCode = binary.data();
                    }
                    else
                    {
                        auto& spirv = tempBytecodeStorage[i];

                        info.codeType = vk::ShaderCodeTypeEXT::eSpirv;
                        info.codeSize = spirv.size();
                        info.pCode = reinterpret_cast<const uint32_t*>(spirv.data());
                    }

                    shaderCreateInfos.push_back(info);
                }

                // How long the GPU driver takes to turn SPIR-V into GPU code (vkCreateShadersEXT): logged when slow, as the shader
                // compiler's time is ("Shader compiled"), so a long build shows which part it was.
                const auto driverStart = std::chrono::steady_clock::now();
                try
                {
                    m_shaders = m_deviceVK.getDevice().createShadersEXT(shaderCreateInfos);
                }
                catch (const std::exception& e)
                {
                    NRI_LOG_WARN("PipelineVK::PipelineVK Failed to create shaders from binary: {}. Falling back to SPIR-V", e.what());
                    m_shaders.clear();
                }
                {
                    const double driverMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - driverStart).count();
                    const bool fromSpirv = std::any_of(loadedFromBinary.begin(), loadedFromBinary.end(), [](bool binary) { return !binary; });
                    if (fromSpirv && driverMs >= 500.0)
                    {
                        std::string sources;
                        for (const ShaderStageDesc& shader : desc.shaders)
                            sources += (sources.empty() ? "" : ", ") + std::filesystem::path(shader.sourcePath).filename().string() + ":" + shader.entryPoint;
                        NRI_LOG_INFO("GPU driver compiled {} in {:.0f} ms", sources, driverMs);
                    }
                }
                
                if (m_shaders.empty())
                {
                    NRI_LOG_WARN("PipelineVK::PipelineVK Shader binaries incompatible (likely driver update). Falling back to SPIR-V");
                    
                    for (size_t i = 0; i < desc.shaders.size(); i++)
                    {
                        if (loadedFromBinary[i])
                        {
                            NRI_LOG_INFO("PipelineVK:PipelineVk Recompiling invalidated shader: {}", desc.shaders[i].sourcePath);
                            
                            tempBytecodeStorage[i] = compileShader(desc.shaders[i], compiler, desc.forceCompile);
                            
                            shaderCreateInfos[i].codeType = vk::ShaderCodeTypeEXT::eSpirv;
                            shaderCreateInfos[i].codeSize = tempBytecodeStorage[i].size();
                            shaderCreateInfos[i].pCode = reinterpret_cast<const uint32_t*>(tempBytecodeStorage[i].data());
                            
                            loadedFromBinary[i] = false;
                        }
                        else
                        {
                            shaderCreateInfos[i].pCode = reinterpret_cast<const uint32_t*>(tempBytecodeStorage[i].data());
                        }
                    }

                    m_shaders = m_deviceVK.getDevice().createShadersEXT(shaderCreateInfos);
                }
                
                NRI_ASSERT(!m_shaders.empty(), "PipelineVK::PipelineVK Failed to create Binary and SPIR-V shaders");
                
                m_stages = g_allGraphicsStages;
                m_rawShaders.assign(g_allGraphicsStages.size(), vk::ShaderEXT{});
                for (size_t i = 0; i < compiledStages.size(); i++)
                {
                    auto it = std::find(g_allGraphicsStages.begin(), g_allGraphicsStages.end(), compiledStages[i]);
                    size_t slot = std::distance(g_allGraphicsStages.begin(), it);
                    m_rawShaders[slot] = *m_shaders[i];
                }

                for (size_t i = 0; i < desc.shaders.size(); i++)
                {
                    if (!loadedFromBinary[i])
                    {
                        auto path = shaderBinaryPath(desc.shaders[i], compiler, m_deviceVK.getShaderCacheDir());

                        NRI_LOG_INFO("PipelineVK Saving shader binary: {}", path.string());

                        auto data = m_shaders[i].getBinaryData();

                        // Update in-memory fallback cache with the newly compiled working binary
                        std::string stageKey = desc.shaders[i].sourcePath + "." + desc.shaders[i].entryPoint;
                        {
                            std::lock_guard lock(s_lastWorkingBinariesMutex);
                            s_lastWorkingBinaries[stageKey] = data;
                        }
                        writeFileAtomic(path, data.data(), data.size(), desc.forceCompile);
                    }
                }
            }
            else
            {
                // 1. Convert abstract shaders descriptors into Vulkan handles
                std::vector<vk::PipelineShaderStageCreateInfo> shaderStages;
                std::vector<vk::raii::ShaderModule> temporaryModules; // Keeps modules alive during creation

                // Reserve space so the vector doesn't reallocate and move your RAII objects around
                temporaryModules.reserve(desc.shaders.size());
                shaderStages.reserve(desc.shaders.size());

                for (const auto& shaderDesc : desc.shaders)
                {
                    tempBytecodeStorage.emplace_back(compileShader(shaderDesc, compiler, desc.forceCompile));
                    temporaryModules.push_back(createShaderModule(tempBytecodeStorage.back()));

                    auto& allocatedModule = temporaryModules.back();
                    vk::ShaderStageFlagBits stageBit = translateShaderStage(shaderDesc.stage);

                    shaderStages.push_back({
                        .stage = stageBit,
                        .module = *allocatedModule,
                        .pName = shaderDesc.entryPoint.c_str()
                    });
                }

                //vk::raii::ShaderModule shaderModule = createShaderModule(readFile("../../shaders/slang.spv"));

                /*vk::PipelineShaderStageCreateInfo vertShaderStageInfo{.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "vertMain"};
                vk::PipelineShaderStageCreateInfo fragShaderStageInfo{.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"};
                vk::PipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};*/

                vk::PipelineVertexInputStateCreateInfo vertexInputInfo
                {
                    .vertexBindingDescriptionCount = 0,
                    .pVertexBindingDescriptions = nullptr,
                    .vertexAttributeDescriptionCount = 0,
                    .pVertexAttributeDescriptions = nullptr
                };
                vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
                vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 0, .scissorCount = 0};

                vk::PipelineRasterizationStateCreateInfo rasterizer
                {
                    .depthClampEnable = vk::False,
                    .rasterizerDiscardEnable = vk::False,
                    .polygonMode = vk::PolygonMode::eFill,
                    .cullMode = vk::CullModeFlagBits::eBack,
                    .frontFace = vk::FrontFace::eCounterClockwise,
                    .depthBiasEnable = vk::False,
                    .lineWidth = 1.0f
                };

                vk::PipelineMultisampleStateCreateInfo multisampling{.rasterizationSamples = m_deviceVK.getMSAASamples(), .sampleShadingEnable = vk::False, .minSampleShading = .2f};

                vk::PipelineDepthStencilStateCreateInfo depthStencil{
                    .depthTestEnable = vk::True,
                    .depthWriteEnable = vk::True,
                    .depthCompareOp = vk::CompareOp::eGreater,
                    .depthBoundsTestEnable = vk::False,
                    .stencilTestEnable = vk::False
                };
                
                std::vector<vk::Format> vkColorFormats;
                vkColorFormats.reserve(desc.colorFormats.size());
                
                for (auto fmt : desc.colorFormats) vkColorFormats.push_back(translateImageFormat(fmt));
                
                vk::PipelineColorBlendAttachmentState colorBlendAttachment
                {
                    .blendEnable = vk::False,
                    .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
                };
                
                std::vector<vk::PipelineColorBlendAttachmentState> colorBlendAttachmentStates(vkColorFormats.size(), colorBlendAttachment);

                vk::PipelineColorBlendStateCreateInfo colorBlending
                {
                    .logicOpEnable = vk::False, .logicOp = vk::LogicOp::eCopy, .attachmentCount = static_cast<uint32_t>(colorBlendAttachmentStates.size()), .pAttachments = colorBlendAttachmentStates.data()
                };

                /*std::vector<vk::DynamicState> dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
                vk::PipelineDynamicStateCreateInfo dynamicState{.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()), .pDynamicStates = dynamicStates.data()};*/

                bool hasMeshShader = false;
                for (const auto& shaderDesc : desc.shaders)
                {
                    if (shaderDesc.stage == ShaderStage::Mesh || shaderDesc.stage == ShaderStage::Task)
                    {
                        hasMeshShader = true;
                        break;
                    }
                }

                std::vector<vk::DynamicState> dynamicStates = {
                    // Replaces the old standard Viewport/Scissor
                    vk::DynamicState::eViewportWithCount,
                    vk::DynamicState::eScissorWithCount,
                };

                if (!hasMeshShader)
                {
                    dynamicStates.push_back(vk::DynamicState::eVertexInputEXT);
                    dynamicStates.push_back(vk::DynamicState::ePrimitiveTopology);
                    dynamicStates.push_back(vk::DynamicState::ePrimitiveRestartEnable);
                }

                dynamicStates.insert(dynamicStates.end(), {
                    // Rasterization
                    vk::DynamicState::eRasterizerDiscardEnable,
                    vk::DynamicState::ePolygonModeEXT,
                    vk::DynamicState::eCullMode,
                    vk::DynamicState::eFrontFace,
                    vk::DynamicState::eDepthBiasEnable,
                    vk::DynamicState::eDepthBias,
                    vk::DynamicState::eDepthClampEnableEXT,

                    // Multisampling
                    vk::DynamicState::eRasterizationSamplesEXT,
                    vk::DynamicState::eSampleMaskEXT,
                    vk::DynamicState::eAlphaToCoverageEnableEXT,
                    vk::DynamicState::eAlphaToOneEnableEXT,

                    // Depth / Stencil
                    vk::DynamicState::eDepthTestEnable,
                    vk::DynamicState::eDepthWriteEnable,
                    vk::DynamicState::eDepthCompareOp,
                    vk::DynamicState::eDepthBoundsTestEnable,
                    vk::DynamicState::eStencilTestEnable,

                    // Color Blending
                    vk::DynamicState::eColorBlendEnableEXT,
                    vk::DynamicState::eColorBlendEquationEXT,
                    vk::DynamicState::eColorWriteMaskEXT,
                    vk::DynamicState::eLogicOpEnableEXT
                });

                vk::PipelineDynamicStateCreateInfo dynamicState{
                    .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
                    .pDynamicStates = dynamicStates.data()
                };

                /*vk::PipelineLayoutCreateInfo pipelineLayoutInfo{.setLayoutCount = 0, .pushConstantRangeCount = 0};
                pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);*/

                vk::Format depthFormat = m_deviceVK.getDepthFormat();

                vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineCreateFlags2CreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
                    {
                        .stageCount = static_cast<uint32_t>(shaderStages.size()),
                        .pStages = shaderStages.data(),
                        .pVertexInputState = hasMeshShader ? nullptr : &vertexInputInfo,
                        .pInputAssemblyState = hasMeshShader ? nullptr : &inputAssembly,
                        .pViewportState = &viewportState,
                        .pRasterizationState = &rasterizer,
                        .pMultisampleState = &multisampling,
                        .pDepthStencilState = &depthStencil,
                        .pColorBlendState = &colorBlending,
                        .pDynamicState = &dynamicState,
                        /*.layout = pipelineLayout,*/
                        .layout = nullptr,
                        .renderPass = nullptr
                    },
                    // With descriptor heaps we no longer need a pipeline layout
                    // This struct must be chained into pipeline creation to enable the use of heaps (allowing us to leave pipelineLayout empty)
                    {.flags = pipelineFlags(m_deviceVK)},
                    {.colorAttachmentCount = static_cast<uint32_t>(vkColorFormats.size()), .pColorAttachmentFormats = vkColorFormats.data(), .depthAttachmentFormat = depthFormat}
                };

                m_pipeline = vk::raii::Pipeline(m_deviceVK.getDevice(), nullptr, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
                logShaderStats(m_deviceVK, m_pipeline, desc);
            }
        }
        else if (desc.type == PipelineType::Compute)
        {
            NRI_ASSERT(!desc.shaders.empty(), "PipelineVK: Compute pipeline requires a shader stage!");

            const auto& shaderDesc = desc.shaders[0];

            if (useShaderObjects)
            {
                auto binaryPath = shaderBinaryPath(shaderDesc, compiler, m_deviceVK.getShaderCacheDir());
                std::vector<uint8_t> binaryStorage;
                std::vector<char> spirvStorage;
                bool loadedFromBinary = false;

                if (std::filesystem::exists(binaryPath) && (!desc.forceCompile || !compiler.canCompile()))
                {
                    NRI_LOG_INFO("PipelineVK loading compute shader binary: {}", binaryPath.string());
                    binaryStorage = loadShaderBinary(binaryPath);
                    loadedFromBinary = !binaryStorage.empty();
                }
                if (!loadedFromBinary)
                {
                    NRI_LOG_INFO("PipelineVK compiling compute shader: {}", shaderDesc.sourcePath);
                    spirvStorage = compileShader(shaderDesc, compiler, desc.forceCompile);
                }

                vk::ShaderCreateInfoEXT info
                {
                    .flags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap,
                    .stage = vk::ShaderStageFlagBits::eCompute,
                    .nextStage = {},
                    .codeType = loadedFromBinary ? vk::ShaderCodeTypeEXT::eBinary : vk::ShaderCodeTypeEXT::eSpirv,
                    .codeSize = loadedFromBinary ? binaryStorage.size() : spirvStorage.size(),
                    .pCode = loadedFromBinary ? reinterpret_cast<const uint32_t*>(binaryStorage.data()) 
                                 : reinterpret_cast<const uint32_t*>(spirvStorage.data()),
                    .pName = shaderDesc.entryPoint.c_str()
                };

                m_shaders = m_deviceVK.getDevice().createShadersEXT({ info });
                
                // Fallback if binary is invalid
                if (m_shaders.empty() && loadedFromBinary)
                {
                    NRI_LOG_WARN("PipelineVK compute binary incompatible. Recompiling SPIR-V...");
                    spirvStorage = compileShader(shaderDesc, compiler, desc.forceCompile);

                    info.codeType = vk::ShaderCodeTypeEXT::eSpirv;
                    info.codeSize = spirvStorage.size();
                    info.pCode = reinterpret_cast<const uint32_t*>(spirvStorage.data());
                    loadedFromBinary = false;

                    m_shaders = m_deviceVK.getDevice().createShadersEXT({ info });
                }

                NRI_ASSERT(!m_shaders.empty(), "PipelineVK Failed to create compute shader object");

                // Compute: Strictly 1 stage, 1 shader handle
                m_stages = { vk::ShaderStageFlagBits::eCompute };
                m_rawShaders = { *m_shaders[0] };

                if (!loadedFromBinary)
                {
                    auto data = m_shaders[0].getBinaryData();
                    writeFileAtomic(binaryPath, data.data(), data.size(), desc.forceCompile);
                }
            }
    else
    {
        tempBytecodeStorage.push_back(compileShader(shaderDesc, compiler, desc.forceCompile));
        auto shaderModule = createShaderModule(tempBytecodeStorage.back());

        vk::PipelineShaderStageCreateInfo computeShaderStageInfo
        {
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = shaderDesc.entryPoint.c_str()
        };

        vk::StructureChain<vk::ComputePipelineCreateInfo, vk::PipelineCreateFlags2CreateInfo> pipelineCreateInfoChain = {
            {
                .stage = computeShaderStageInfo,
                .layout = nullptr
            },
            {.flags = pipelineFlags(m_deviceVK)}
        };

        m_pipeline = vk::raii::Pipeline(m_deviceVK.getDevice(), nullptr, pipelineCreateInfoChain.get<vk::ComputePipelineCreateInfo>());
        logShaderStats(m_deviceVK, m_pipeline, desc);
    }
}
        else if (desc.type == PipelineType::RayTracing)
        {
            NRI_ASSERT(!desc.shaders.empty(), "PipelineVK: RayTracing pipeline requires shader stages!");

            std::vector<vk::raii::ShaderModule> shaderModules;
            std::vector<vk::PipelineShaderStageCreateInfo> shaderStageCreateInfos;
            shaderModules.reserve(desc.shaders.size());
            shaderStageCreateInfos.reserve(desc.shaders.size());

            int32_t rayGenShaderIdx = -1;
            std::vector<uint32_t> missShaderIndices;
            std::vector<uint32_t> closestHitShaderIndices;
            std::vector<uint32_t> anyHitShaderIndices;
            std::vector<uint32_t> callableShaderIndices;

            for (size_t i = 0; i < desc.shaders.size(); ++i)
            {
                const auto& shaderDesc = desc.shaders[i];
                std::vector<char> spirvStorage = compileShader(shaderDesc, compiler, desc.forceCompile);
                shaderModules.push_back(createShaderModule(spirvStorage));

                vk::ShaderStageFlagBits vkStage = translateShaderStage(shaderDesc.stage);
                shaderStageCreateInfos.push_back(vk::PipelineShaderStageCreateInfo{
                    .stage = vkStage,
                    .module = *shaderModules.back(),
                    .pName = shaderDesc.entryPoint.c_str()
                });

                if (shaderDesc.stage == ShaderStage::RayGen)
                    rayGenShaderIdx = static_cast<int32_t>(i);
                else if (shaderDesc.stage == ShaderStage::Miss)
                    missShaderIndices.push_back(static_cast<uint32_t>(i));
                else if (shaderDesc.stage == ShaderStage::ClosestHit)
                    closestHitShaderIndices.push_back(static_cast<uint32_t>(i));
                else if (shaderDesc.stage == ShaderStage::AnyHit)
                    anyHitShaderIndices.push_back(static_cast<uint32_t>(i));
                else if (shaderDesc.stage == ShaderStage::Callable)
                    callableShaderIndices.push_back(static_cast<uint32_t>(i));
            }

            if (rayGenShaderIdx < 0)
                throw std::runtime_error("PipelineVK: RayTracing pipeline missing RayGen shader!");

            std::vector<vk::RayTracingShaderGroupCreateInfoKHR> groups;

            // 1. RayGen group
            m_rayGenShaderGroupIndex = static_cast<uint32_t>(groups.size());
            groups.push_back(vk::RayTracingShaderGroupCreateInfoKHR{
                .type = vk::RayTracingShaderGroupTypeKHR::eGeneral,
                .generalShader = static_cast<uint32_t>(rayGenShaderIdx),
                .closestHitShader = VK_SHADER_UNUSED_KHR,
                .anyHitShader = VK_SHADER_UNUSED_KHR,
                .intersectionShader = VK_SHADER_UNUSED_KHR
            });

            // 2. Miss groups
            for (uint32_t missIdx : missShaderIndices)
            {
                m_missShaderGroupIndices.push_back(static_cast<uint32_t>(groups.size()));
                groups.push_back(vk::RayTracingShaderGroupCreateInfoKHR{
                    .type = vk::RayTracingShaderGroupTypeKHR::eGeneral,
                    .generalShader = missIdx,
                    .closestHitShader = VK_SHADER_UNUSED_KHR,
                    .anyHitShader = VK_SHADER_UNUSED_KHR,
                    .intersectionShader = VK_SHADER_UNUSED_KHR
                });
            }

            // 3. Hit groups
            if (!desc.hitGroups.empty())
            {
                for (const auto& hg : desc.hitGroups)
                {
                    m_hitShaderGroupIndices.push_back(static_cast<uint32_t>(groups.size()));
                    const bool isProcedural = (hg.intersectionShaderIndex != ~0u);
                    groups.push_back(vk::RayTracingShaderGroupCreateInfoKHR{
                        .type = isProcedural ? vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup : vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                        .generalShader = VK_SHADER_UNUSED_KHR,
                        .closestHitShader = (hg.closestHitShaderIndex != ~0u) ? hg.closestHitShaderIndex : VK_SHADER_UNUSED_KHR,
                        .anyHitShader = (hg.anyHitShaderIndex != ~0u) ? hg.anyHitShaderIndex : VK_SHADER_UNUSED_KHR,
                        .intersectionShader = isProcedural ? hg.intersectionShaderIndex : VK_SHADER_UNUSED_KHR
                    });
                }
            }
            else
            {
                // Default: one hit group per closest hit shader
                for (size_t i = 0; i < closestHitShaderIndices.size(); ++i)
                {
                    uint32_t chit = closestHitShaderIndices[i];
                    uint32_t ahit = (i < anyHitShaderIndices.size()) ? anyHitShaderIndices[i] : VK_SHADER_UNUSED_KHR;
                    m_hitShaderGroupIndices.push_back(static_cast<uint32_t>(groups.size()));
                    groups.push_back(vk::RayTracingShaderGroupCreateInfoKHR{
                        .type = vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                        .generalShader = VK_SHADER_UNUSED_KHR,
                        .closestHitShader = chit,
                        .anyHitShader = ahit,
                        .intersectionShader = VK_SHADER_UNUSED_KHR
                    });
                }
            }

            // 4. Callable groups
            for (uint32_t callableIdx : callableShaderIndices)
            {
                m_callableShaderGroupIndices.push_back(static_cast<uint32_t>(groups.size()));
                groups.push_back(vk::RayTracingShaderGroupCreateInfoKHR{
                    .type = vk::RayTracingShaderGroupTypeKHR::eGeneral,
                    .generalShader = callableIdx,
                    .closestHitShader = VK_SHADER_UNUSED_KHR,
                    .anyHitShader = VK_SHADER_UNUSED_KHR,
                    .intersectionShader = VK_SHADER_UNUSED_KHR
                });
            }

            vk::RayTracingPipelineCreateInfoKHR rayTracingPipelineCreateInfo{
                .stageCount = static_cast<uint32_t>(shaderStageCreateInfos.size()),
                .pStages = shaderStageCreateInfos.data(),
                .groupCount = static_cast<uint32_t>(groups.size()),
                .pGroups = groups.data(),
                .maxPipelineRayRecursionDepth = std::max(1u, desc.maxRecursionDepth),
                .layout = nullptr
            };

            vk::StructureChain<vk::RayTracingPipelineCreateInfoKHR, vk::PipelineCreateFlags2CreateInfo> chain{
                rayTracingPipelineCreateInfo,
                { .flags = vk::PipelineCreateFlagBits2::eDescriptorHeapEXT }
            };

            m_pipeline = vk::raii::Pipeline(m_deviceVK.getDevice(), nullptr, nullptr, chain.get<vk::RayTracingPipelineCreateInfoKHR>());

            const auto& rtProps = m_deviceVK.getRayTracingPipelineProperties();
            m_shaderGroupHandleSize = rtProps.shaderGroupHandleSize;
            m_shaderGroupBaseAlignment = rtProps.shaderGroupBaseAlignment;
            uint32_t totalGroups = static_cast<uint32_t>(groups.size());
            uint32_t dataSize = totalGroups * m_shaderGroupHandleSize;
            m_shaderGroupHandles = m_pipeline.getRayTracingShaderGroupHandlesKHR<uint8_t>(0, totalGroups, dataSize);
        }
    }

    [[nodiscard]] vk::raii::ShaderModule PipelineVK::createShaderModule(const std::vector<char>& code) const
    {
        vk::ShaderModuleCreateInfo createInfo{.codeSize = code.size() * sizeof(char), .pCode = reinterpret_cast<const uint32_t*>(code.data())};
        vk::raii::ShaderModule shaderModule{m_deviceVK.getDevice(), createInfo};

        return shaderModule;
    }

    vk::ShaderStageFlagBits PipelineVK::translateShaderStage(ShaderStage stage)
    {
        switch (stage)
        {
        case ShaderStage::Vertex: return vk::ShaderStageFlagBits::eVertex;
        case ShaderStage::Fragment: return vk::ShaderStageFlagBits::eFragment;
        case ShaderStage::Compute: return vk::ShaderStageFlagBits::eCompute;
        case ShaderStage::Task:     return vk::ShaderStageFlagBits::eTaskEXT;
        case ShaderStage::Mesh:     return vk::ShaderStageFlagBits::eMeshEXT;
        case ShaderStage::RayGen:   return vk::ShaderStageFlagBits::eRaygenKHR;
        case ShaderStage::Miss:     return vk::ShaderStageFlagBits::eMissKHR;
        case ShaderStage::ClosestHit: return vk::ShaderStageFlagBits::eClosestHitKHR;
        case ShaderStage::AnyHit:   return vk::ShaderStageFlagBits::eAnyHitKHR;
        case ShaderStage::Intersection: return vk::ShaderStageFlagBits::eIntersectionKHR;
        case ShaderStage::Callable: return vk::ShaderStageFlagBits::eCallableKHR;

        default:
            NRI_ASSERT(false, "PipelineVK::translateShaderStage unsupported shader stage passed to Vulkan backend!");
        }
        return {};
    }

    vk::ShaderStageFlagBits PipelineVK::determineNextStage(ShaderStage stage)
    {
        switch (stage)
        {
        case ShaderStage::Vertex: return vk::ShaderStageFlagBits::eFragment;
        case ShaderStage::Fragment: return {};
        case ShaderStage::Task: return vk::ShaderStageFlagBits::eMeshEXT;
        case ShaderStage::Mesh: return vk::ShaderStageFlagBits::eFragment;
        }
        return {};
    }
    
    vk::Format PipelineVK::translateImageFormat(ImageFormat format)
    {
        switch (format)
        {
        case ImageFormat::Surface: return m_deviceVK.getSurfaceFormat().format;
        case ImageFormat::RGB8: return vk::Format::eR8G8B8A8Unorm;
        case ImageFormat::SRGB8: return vk::Format::eR8G8B8A8Srgb;
        case ImageFormat::RGBA8: return vk::Format::eR8G8B8A8Unorm;
        case ImageFormat::SRGBA8: return vk::Format::eR8G8B8A8Srgb;
        case ImageFormat::R16G16: return vk::Format::eR16G16Unorm;
        case ImageFormat::R32SINT: return vk::Format::eR32Sint;
        case ImageFormat::R32G32_UINT: return vk::Format::eR32G32Uint;
        case ImageFormat::R32G32B32A32_UINT: return vk::Format::eR32G32B32A32Uint;
        case ImageFormat::R16_SFLOAT: return vk::Format::eR16Sfloat;
        case ImageFormat::R32_SFLOAT: return vk::Format::eR32Sfloat;
        case ImageFormat::R10G10B10A2_UNORM: return vk::Format::eA2B10G10R10UnormPack32;
        case ImageFormat::R16G16_SFLOAT: return vk::Format::eR16G16Sfloat;
        case ImageFormat::R32G32_SFLOAT: return vk::Format::eR32G32Sfloat;
        case ImageFormat::R16G16B16A16_SFLOAT: return vk::Format::eR16G16B16A16Sfloat;
        case ImageFormat::R32G32B32A32_SFLOAT: return vk::Format::eR32G32B32A32Sfloat;
        case ImageFormat::R8_UNORM: return vk::Format::eR8Unorm;
        case ImageFormat::B10G11R11_UFLOAT: return vk::Format::eB10G11R11UfloatPack32;
        case ImageFormat::BC1_UNorm: return vk::Format::eBc1RgbaUnormBlock;
        case ImageFormat::BC1_UNorm_SRGB: return vk::Format::eBc1RgbaSrgbBlock;
        case ImageFormat::BC2_UNorm: return vk::Format::eBc2UnormBlock;
        case ImageFormat::BC2_UNorm_SRGB: return vk::Format::eBc2SrgbBlock;
        case ImageFormat::BC3_UNorm: return vk::Format::eBc3UnormBlock;
        case ImageFormat::BC3_UNorm_SRGB: return vk::Format::eBc3SrgbBlock;
        case ImageFormat::BC4_UNorm: return vk::Format::eBc4UnormBlock;
        case ImageFormat::BC4_SNorm: return vk::Format::eBc4SnormBlock;
        case ImageFormat::BC5_UNorm: return vk::Format::eBc5UnormBlock;
        case ImageFormat::BC5_SNorm: return vk::Format::eBc5SnormBlock;
        case ImageFormat::BC6H_UF16: return vk::Format::eBc6HUfloatBlock;
        case ImageFormat::BC6H_SF16: return vk::Format::eBc6HSfloatBlock;
        case ImageFormat::BC7_UNorm: return vk::Format::eBc7UnormBlock;
        case ImageFormat::BC7_UNorm_SRGB: return vk::Format::eBc7SrgbBlock;
        default: return vk::Format::eUndefined;
        }
    }
}
