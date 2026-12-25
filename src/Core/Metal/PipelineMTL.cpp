#include "PipelineMTL.h"
#include "DeviceMTL.h"
#include "../Hash.h"
#include "../Log.h"
#include "../ShaderCacheFiles.h"
#include "../../Extensions/ShaderCompiler/ShaderCompiler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace NRI
{
    namespace
    {
        constexpr uint32_t kCacheMagic = 0x52494D4Eu; // 'NMIR'
        constexpr uint32_t kCacheVersion = 2u;

        struct CachedMetalStageHeader
        {
            uint32_t magic = kCacheMagic;
            uint32_t version = kCacheVersion;
            uint32_t tgSize[3] = { 1, 1, 1 };
            uint32_t needsDrawParams = 0;
            uint32_t entryNameLen = 0;
            uint32_t metallibSize = 0;
        };

        struct ConvertedStageBlob
        {
            std::string entryPoint;
            MTL::Size threadgroupSize{ 1, 1, 1 };
            bool needsDrawParams = false;
            std::vector<uint8_t> metallib;
        };

        std::filesystem::path shaderFolder(const std::string& cacheDir)
        {
            std::filesystem::path path = cacheDir.empty() ? std::filesystem::path("shader_cache") : std::filesystem::path(cacheDir);
            std::error_code error;
            std::filesystem::create_directories(path, error);
            return path;
        }

        const char* stageShortName(ShaderStage stage)
        {
            switch (stage)
            {
            case ShaderStage::Vertex:       return "vert";
            case ShaderStage::Fragment:     return "frag";
            case ShaderStage::Compute:      return "comp";
            case ShaderStage::Task:         return "task";
            case ShaderStage::Mesh:         return "mesh";
            case ShaderStage::RayGen:       return "rgen";
            case ShaderStage::Miss:         return "rmiss";
            case ShaderStage::ClosestHit:   return "rchit";
            case ShaderStage::AnyHit:       return "rahit";
            case ShaderStage::Intersection: return "rint";
            case ShaderStage::Callable:     return "rcall";
            default:                        return "unknown";
            }
        }

        std::filesystem::path shaderMetalCachePath(const ShaderStageDesc& stageDesc, uint64_t sourceHash, const std::string& cacheDir)
        {
            const std::filesystem::path source(stageDesc.sourcePath);
            const std::filesystem::path folder = shaderFolder(cacheDir) / source.stem();
            std::error_code folderError;
            std::filesystem::create_directories(folder, folderError);
            return folder / (source.stem().string() + "." + stageShortName(stageDesc.stage) + "." +
                             stageDesc.entryPoint + "." + std::to_string(sourceHash) + ".nrmtl");
        }

        bool loadCachedMetalStage(const std::filesystem::path& path, ConvertedStageBlob& out)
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
                return false;
            ShaderCacheFiles::MarkUsed(path);

            const std::streamoff fileSize = file.tellg();
            if (fileSize < static_cast<std::streamoff>(sizeof(CachedMetalStageHeader)))
                return false;

            file.seekg(0);
            CachedMetalStageHeader hdr{};
            file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!file || hdr.magic != kCacheMagic || hdr.version != kCacheVersion || hdr.metallibSize == 0)
                return false;

            const uint64_t expectedSize = sizeof(CachedMetalStageHeader) + static_cast<uint64_t>(hdr.entryNameLen) + static_cast<uint64_t>(hdr.metallibSize);
            if (static_cast<uint64_t>(fileSize) != expectedSize)
                return false;

            out.entryPoint.resize(hdr.entryNameLen);
            if (hdr.entryNameLen > 0)
                file.read(out.entryPoint.data(), hdr.entryNameLen);

            out.metallib.resize(hdr.metallibSize);
            file.read(reinterpret_cast<char*>(out.metallib.data()), hdr.metallibSize);
            if (!file)
                return false;

            out.threadgroupSize = MTL::Size::Make(
                std::max<NS::UInteger>(hdr.tgSize[0], 1),
                std::max<NS::UInteger>(hdr.tgSize[1], 1),
                std::max<NS::UInteger>(hdr.tgSize[2], 1));
            out.needsDrawParams = (hdr.needsDrawParams != 0);
            return true;
        }

        void writeFileAtomic(const std::filesystem::path& path, const void* data, size_t size, bool replace)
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
            std::filesystem::rename(temporary, path, error);
            if (error)
                std::filesystem::remove(temporary, error);
        }

        void saveCachedMetalStage(const std::filesystem::path& path, const ConvertedStageBlob& blob, bool replace)
        {
            CachedMetalStageHeader hdr{};
            hdr.magic = kCacheMagic;
            hdr.version = kCacheVersion;
            hdr.tgSize[0] = static_cast<uint32_t>(std::max<NS::UInteger>(blob.threadgroupSize.width, 1));
            hdr.tgSize[1] = static_cast<uint32_t>(std::max<NS::UInteger>(blob.threadgroupSize.height, 1));
            hdr.tgSize[2] = static_cast<uint32_t>(std::max<NS::UInteger>(blob.threadgroupSize.depth, 1));
            hdr.needsDrawParams = blob.needsDrawParams ? 1u : 0u;
            hdr.entryNameLen = static_cast<uint32_t>(blob.entryPoint.size());
            hdr.metallibSize = static_cast<uint32_t>(blob.metallib.size());

            std::vector<uint8_t> packed;
            packed.reserve(sizeof(hdr) + blob.entryPoint.size() + blob.metallib.size());
            const auto* hdrBytes = reinterpret_cast<const uint8_t*>(&hdr);
            packed.insert(packed.end(), hdrBytes, hdrBytes + sizeof(hdr));
            packed.insert(packed.end(), blob.entryPoint.begin(), blob.entryPoint.end());
            packed.insert(packed.end(), blob.metallib.begin(), blob.metallib.end());
            writeFileAtomic(path, packed.data(), packed.size(), replace);
        }

        bool HasCachedMetalStage(const std::string& source, ShaderCompiler& compiler, const std::string& cacheDir)
        {
            const std::string hashPart = "." + std::to_string(compiler.sourceHash(source)) + ".nrmtl";
            std::error_code error;
            for (const auto& file : std::filesystem::directory_iterator(shaderFolder(cacheDir) / std::filesystem::path(source).stem(), error))
                if (file.path().filename().string().find(hashPart) != std::string::npos)
                    return true;
            return false;
        }

        ConvertedStageBlob convertDxilToMetalLib(const std::vector<char>& dxil, IRRootSignature* rootSig,
                                                 const ShaderStageDesc& stageDesc)
        {
            IRCompiler* irc = IRCompilerCreate();
            if (!irc)
                throw std::runtime_error("Metal 4: IRCompilerCreate failed.");

            struct ScopedIRCompiler { IRCompiler* p; ~ScopedIRCompiler() { if (p) IRCompilerDestroy(p); } } ircGuard{ irc };

            IRCompilerSetGlobalRootSignature(irc, rootSig);
            IRCompilerSetMinimumDeploymentTarget(irc, IROperatingSystem_macOS, "15.0.0");
            IRCompilerSetMinimumGPUFamily(irc, IRGPUFamilyApple7);
            IRCompilerSetValidationFlags(irc, IRCompilerValidationFlagNone);
            IRCompilerSetCompatibilityFlags(irc, IRCompatibilityFlagNone);
            IRCompilerSetStageInGenerationMode(irc, IRStageInCodeGenerationModeUseMetalVertexFetch);
            IRCompilerSetDualSourceBlendingConfiguration(irc, IRDualSourceBlendingConfigurationForceDisabled);
            IRCompilerSetDepthFeedbackConfiguration(irc, IRDepthFeedbackConfigurationForceDisabled);

            IRObject* dxilObj = IRObjectCreateFromDXIL(
                reinterpret_cast<const uint8_t*>(dxil.data()), dxil.size(), IRBytecodeOwnershipNone);
            if (!dxilObj)
                throw std::runtime_error("Metal 4: IRObjectCreateFromDXIL failed for '" + stageDesc.entryPoint + "' (" + stageDesc.sourcePath + ").");
            struct ScopedIRObject { IRObject* p; ~ScopedIRObject() { if (p) IRObjectDestroy(p); } } dxilGuard{ dxilObj };

            IRError* irErr = nullptr;
            IRObject* mtlObj = IRCompilerAllocCompileAndLink(irc, nullptr, dxilObj, &irErr);
            if (!mtlObj)
            {
                const uint32_t code = irErr ? IRErrorGetCode(irErr) : 0u;
                if (irErr)
                    IRErrorDestroy(irErr);
                throw std::runtime_error("Metal 4: IRConverter failed for '" + stageDesc.entryPoint + "' (" + stageDesc.sourcePath +
                                         "), IRErrorCode=" + std::to_string(code));
            }
            ScopedIRObject mtlGuard{ mtlObj };

            const IRShaderStage irStage = IRObjectGetMetalIRShaderStage(mtlObj);

            IRMetalLibBinary* bin = IRMetalLibBinaryCreate();
            struct ScopedMetalLib { IRMetalLibBinary* p; ~ScopedMetalLib() { if (p) IRMetalLibBinaryDestroy(p); } } binGuard{ bin };
            if (!IRObjectGetMetalLibBinary(mtlObj, irStage, bin))
                throw std::runtime_error("Metal 4: IRObjectGetMetalLibBinary failed for '" + stageDesc.entryPoint + "'.");

            const size_t binSize = IRMetalLibGetBytecodeSize(bin);
            if (binSize == 0)
                throw std::runtime_error("Metal 4: empty metallib generated for '" + stageDesc.entryPoint + "'.");

            ConvertedStageBlob out;
            out.metallib.resize(binSize);
            IRMetalLibGetBytecode(bin, out.metallib.data());
            out.entryPoint = stageDesc.entryPoint;

            IRShaderReflection* refl = IRShaderReflectionCreate();
            struct ScopedRefl { IRShaderReflection* p; ~ScopedRefl() { if (p) IRShaderReflectionDestroy(p); } } reflGuard{ refl };
            if (IRObjectGetReflection(mtlObj, irStage, refl))
            {
                if (const char* epName = IRShaderReflectionGetEntryPointFunctionName(refl); epName && epName[0] != '\0')
                    out.entryPoint = epName;

                if (irStage == IRShaderStageCompute)
                {
                    IRVersionedCSInfo info{};
                    if (IRShaderReflectionCopyComputeInfo(refl, IRReflectionVersion_1_0, &info))
                    {
                        out.threadgroupSize = MTL::Size::Make(
                            std::max<NS::UInteger>(info.info_1_0.tg_size[0], 1),
                            std::max<NS::UInteger>(info.info_1_0.tg_size[1], 1),
                            std::max<NS::UInteger>(info.info_1_0.tg_size[2], 1));
                        IRShaderReflectionReleaseComputeInfo(&info);
                    }
                }
                else if (irStage == IRShaderStageAmplification)
                {
                    IRVersionedASInfo info{};
                    if (IRShaderReflectionCopyAmplificationInfo(refl, IRReflectionVersion_1_0, &info))
                    {
                        out.threadgroupSize = MTL::Size::Make(
                            std::max<NS::UInteger>(info.info_1_0.num_threads[0], 1),
                            std::max<NS::UInteger>(info.info_1_0.num_threads[1], 1),
                            std::max<NS::UInteger>(info.info_1_0.num_threads[2], 1));
                        IRShaderReflectionReleaseAmplificationInfo(&info);
                    }
                }
                else if (irStage == IRShaderStageMesh)
                {
                    IRVersionedMSInfo info{};
                    if (IRShaderReflectionCopyMeshInfo(refl, IRReflectionVersion_1_0, &info))
                    {
                        out.threadgroupSize = MTL::Size::Make(
                            std::max<NS::UInteger>(info.info_1_0.num_threads[0], 1),
                            std::max<NS::UInteger>(info.info_1_0.num_threads[1], 1),
                            std::max<NS::UInteger>(info.info_1_0.num_threads[2], 1));
                        IRShaderReflectionReleaseMeshInfo(&info);
                    }
                }
                else if (irStage == IRShaderStageVertex)
                {
                    IRVersionedVSInfo info{};
                    if (IRShaderReflectionCopyVertexInfo(refl, IRReflectionVersion_1_0, &info))
                    {
                        out.needsDrawParams = info.info_1_0.needs_draw_params;
                        IRShaderReflectionReleaseVertexInfo(&info);
                    }
                }

                if (IRShaderReflectionNeedsFunctionConstants(refl))
                {
                    NRI_LOG_WARN("Metal 4: shader '{}' ({}) reports required function constants.", out.entryPoint, stageDesc.sourcePath);
                }
            }

            return out;
        }

        // Deduplicated Slang module compilation: compiles all entry points of a .slang file once across threads.
        struct ModuleCompile
        {
            std::mutex Mutex;
            std::condition_variable Done;
            bool Finished = false;
            std::vector<std::pair<std::string, std::vector<char>>> EntryPoints;
            std::exception_ptr Error;
            uint64_t Sequence = 0;
            bool Pinned = false;
        };
        std::mutex s_modulesMutex;
        std::unordered_map<std::string, std::shared_ptr<ModuleCompile>> s_modules;
        uint64_t s_moduleSequence = 0;

        std::mutex s_compilingMutex;
        std::unordered_set<std::string> s_compiling;

        std::shared_ptr<ModuleCompile> compileModuleOnce(const std::string& sourcePath, ShaderCompiler& compiler, bool forceRecompile = false)
        {
            const std::string key = sourcePath + "|" + std::to_string(compiler.sourceHash(sourcePath));
            std::shared_ptr<ModuleCompile> entry;
            bool compileHere = false;
            {
                std::lock_guard lock(s_modulesMutex);
                std::shared_ptr<ModuleCompile>& slot = s_modules[key];
                if (forceRecompile || !slot || (slot->Finished && slot->Error))
                {
                    slot = std::make_shared<ModuleCompile>();
                    compileHere = true;
                }
                else
                {
                    slot->Pinned = false;
                }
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
                    NRI_LOG_INFO("Shader compiled (Metal DXIL): {} ({:.0f} ms)", sourcePath,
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

        std::vector<char> compileEntryPointOnce(const std::string& sourcePath, const std::string& entryPoint,
                                                ShaderCompiler& compiler, bool forceRecompile)
        {
            const std::shared_ptr<ModuleCompile> module = compileModuleOnce(sourcePath, compiler, forceRecompile);
            {
                std::unique_lock lock(module->Mutex);
                if (module->EntryPoints.empty())
                {
                    lock.unlock();
                    return compiler.compile(sourcePath, entryPoint);
                }
            }
            std::lock_guard lock(module->Mutex);
            for (const auto& [name, dxil] : module->EntryPoints)
                if (name == entryPoint)
                    return dxil;
            std::string names;
            for (const auto& [name, dxil] : module->EntryPoints)
                names += (names.empty() ? "" : ", ") + name;
            throw std::runtime_error("Shader entry point '" + entryPoint + "' not found in " + sourcePath + " (it has: " + names + ")");
        }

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

        struct CachedLibraryEntry
        {
            std::mutex Mutex;
            std::condition_variable Done;
            bool Finished = false;
            MTL::Device* Device = nullptr;
            NS::SharedPtr<MTL::Library> Library;
            std::string EntryPoint;
            MTL::Size ThreadgroupSize{ 1, 1, 1 };
            bool NeedsDrawParams = false;
            std::exception_ptr Error;
        };
        std::mutex s_librariesMutex;
        std::unordered_map<std::string, std::shared_ptr<CachedLibraryEntry>> s_libraries;

        thread_local bool t_compiledInBuild = false;

        class PipelineBuildPoolMTL
        {
        public:
            static PipelineBuildPoolMTL& Get()
            {
                static PipelineBuildPoolMTL pool;
                return pool;
            }

            void Submit(std::function<void()> job, std::vector<std::string> sources, int priority)
            {
                {
                    std::lock_guard lock(m_mutex);
                    m_jobs.push_back({ std::move(job), std::move(sources), priority, m_order++ });
                }
                m_wake.notify_one();
            }

            ~PipelineBuildPoolMTL()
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
            PipelineBuildPoolMTL()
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
                                    return;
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

        std::mutex s_pendingMutex;
        std::vector<PipelineMTL*> s_pending;
    }

    PipelineMTL::PipelineMTL(DeviceMTL& device, const PipelineDesc& desc, ShaderCompiler& compiler)
        : m_device(device), m_type(desc.type)
    {
        if (desc.type == PipelineType::RayTracing)
            throw std::runtime_error("Metal 4: RayTracing pipelines (TraceRays/SBT) are not supported on Metal; use inline RayQuery.");
        if (desc.shaders.empty())
            throw std::runtime_error("Metal 4: Pipeline requires at least one shader stage.");
        if (desc.type == PipelineType::Compute &&
            (desc.shaders.size() != 1 || desc.shaders.front().stage != ShaderStage::Compute))
            throw std::runtime_error("Metal 4: Compute pipeline requires exactly one compute shader stage.");

        for (const ShaderStageDesc& shader : desc.shaders)
            m_debugName += (m_debugName.empty() ? "" : ", ") + std::filesystem::path(shader.sourcePath).filename().string() + ":" + shader.entryPoint;

        if (compiler.getTargetAPI() != GraphicsAPI::Metal)
            compiler.setTargetAPI(GraphicsAPI::Metal);

        const bool async = !desc.forceCompile && !desc.buildNow &&
                           (desc.type == PipelineType::Graphics || desc.type == PipelineType::Compute);
        if (!async)
        {
            build(desc, compiler);
            m_ready.store(true, std::memory_order_release);
            if (desc.forceCompile)
                trimModuleCache(8);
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
        PipelineBuildPoolMTL::Get().Submit([this, state = m_async]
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

    PipelineMTL::~PipelineMTL()
    {
        if (!m_async)
            return;
        {
            std::unique_lock lock(m_async->Mutex);
            m_async->Finished.wait(lock, [this] { return m_async->Done; });
        }
        std::lock_guard lock(s_pendingMutex);
        std::erase(s_pending, this);
    }

    bool PipelineMTL::buildFailed() const
    {
        if (m_ready.load(std::memory_order_acquire) || !m_async)
            return false;
        std::lock_guard lock(m_async->Mutex);
        return m_async->Done && m_async->Error != nullptr;
    }

    std::string PipelineMTL::buildError() const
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

    void PipelineMTL::ensureBuilt() const
    {
        if (m_ready.load(std::memory_order_acquire) || !m_async)
            return;
        std::unique_lock lock(m_async->Mutex);
        m_async->Finished.wait(lock, [this] { return m_async->Done; });
        if (m_async->Error)
            std::rethrow_exception(m_async->Error);
        m_ready.store(true, std::memory_order_release);
    }

    void PipelineMTL::PrecompileModules(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir)
    {
        if (!compiler.canCompile())
            return;
        if (compiler.getTargetAPI() != GraphicsAPI::Metal)
            compiler.setTargetAPI(GraphicsAPI::Metal);
        for (const std::string& source : sources)
        {
            if (HasCachedMetalStage(source, compiler, shaderCacheDir))
                continue;
            NRI_LOG_INFO("Shader compile started first (Metal DXIL): {}", source);
            PipelineBuildPoolMTL::Get().Submit([source, &compiler]
            {
                try
                {
                    compileModuleOnce(source, compiler);
                }
                catch (...)
                {
                }
            }, { source }, 1);
        }
    }

    bool PipelineMTL::CompileModulesNow(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir)
    {
        if (!compiler.canCompile())
            return true;
        if (compiler.getTargetAPI() != GraphicsAPI::Metal)
            compiler.setTargetAPI(GraphicsAPI::Metal);
        std::vector<std::future<bool>> compiles;
        for (const std::string& source : sources)
        {
            if (HasCachedMetalStage(source, compiler, shaderCacheDir))
                continue;
            compiles.push_back(std::async(std::launch::async, [&compiler, source]
            {
                try
                {
                    compileModuleOnce(source, compiler);
                    const std::string key = source + "|" + std::to_string(compiler.sourceHash(source));
                    std::lock_guard lock(s_modulesMutex);
                    if (const auto found = s_modules.find(key); found != s_modules.end())
                        found->second->Pinned = true;
                    return true;
                }
                catch (const std::exception& error)
                {
                    NRI_LOG_ERROR("Shader {} does not compile (Metal DXIL): {}", source, error.what());
                    return false;
                }
            }));
        }
        bool compiled = true;
        for (std::future<bool>& compile : compiles)
            compiled &= compile.get();
        return compiled;
    }

    PipelineMTL::BuildStats PipelineMTL::FinishPendingBuilds()
    {
        BuildStats stats;
        ShaderProgress* progress = GetShaderProgress();
        for (;;)
        {
            PipelineMTL* pipeline = nullptr;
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
                NRI_LOG_ERROR("PipelineMTL: '{}' failed to build: {}", pipeline->m_debugName, e.what());
            }
            catch (...)
            {
                ++stats.Failed;
                NRI_LOG_ERROR("PipelineMTL: '{}' failed to build (unknown non-std exception)", pipeline->m_debugName);
            }
            if (progress && progress->OnPipelineCreated)
                progress->OnPipelineCreated();
        }
        trimModuleCache(8);
        return stats;
    }

    void PipelineMTL::ClearDeviceLibraryCache(MTL::Device* device)
    {
        if (!device)
            return;
        std::lock_guard lock(s_librariesMutex);
        for (auto it = s_libraries.begin(); it != s_libraries.end(); )
        {
            if (it->second && it->second->Device == device)
                it = s_libraries.erase(it);
            else
                ++it;
        }
    }

    void PipelineMTL::build(const PipelineDesc& desc, ShaderCompiler& compiler)
    {
        ScopedAutoreleasePool pool;

        if (desc.type == PipelineType::Compute)
        {
            CompiledStage stage = compileStage(desc.shaders[0], compiler, desc.forceCompile);
            m_computeThreadgroupSize = stage.threadgroupSize;

            auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            fnDesc->setLibrary(stage.library.get());
            fnDesc->setName(NS::String::string(stage.entryPoint.c_str(), NS::UTF8StringEncoding));

            auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
            pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

            NS::Error* error = nullptr;
            m_computePipeline = NS::TransferPtr(m_device.getNativeCompiler()->newComputePipelineState(pipeDesc.get(), nullptr, &error));
            if (!m_computePipeline)
            {
                const std::string err = MetalErrorString(error);
                NRI_LOG_ERROR("Metal 4: failed to create compute pipeline '{}' ({}): {}", stage.entryPoint, m_debugName, err);
                throw std::runtime_error("Metal 4: failed to create compute pipeline '" + stage.entryPoint + "': " + err);
            }
            return;
        }

        for (const ShaderStageDesc& s : desc.shaders)
        {
            CompiledStage compiled = compileStage(s, compiler, desc.forceCompile);
            switch (s.stage)
            {
            case ShaderStage::Vertex:
                m_vertexStage = std::move(compiled);
                break;
            case ShaderStage::Fragment:
                m_fragmentStage = std::move(compiled);
                break;
            case ShaderStage::Task:
                m_objectStage = std::move(compiled);
                m_objectThreadgroupSize = m_objectStage.threadgroupSize;
                m_hasMeshShaders = true;
                break;
            case ShaderStage::Mesh:
                m_meshStage = std::move(compiled);
                m_meshThreadgroupSize = m_meshStage.threadgroupSize;
                m_hasMeshShaders = true;
                break;
            default:
                break;
            }
        }

        if (desc.buildNow && !desc.colorFormats.empty())
        {
            std::vector<MTL::PixelFormat> fmts;
            fmts.reserve(desc.colorFormats.size());
            for (ImageFormat f : desc.colorFormats)
                fmts.push_back(ToMetalPixelFormat(f));
            const std::array<bool, 8> noBlend{};
            const std::array<ColorBlendEquation, 8> defaultEq{};
            const std::array<uint32_t, 8> allMask{
                ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All,
                ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All
            };
            auto pso = buildGraphicsVariant(fmts, 1, noBlend, defaultEq, allMask, false, false, true);
            std::lock_guard lock(m_variantMutex);
            const uint32_t sampleCount = 1;
            const bool alphaToCoverage = false;
            const bool alphaToOne = false;
            const bool rasterizationEnabled = true;
            uint64_t vkey = Hash::compute(&sampleCount, sizeof(sampleCount));
            vkey = Hash::compute(&alphaToCoverage, sizeof(alphaToCoverage), vkey);
            vkey = Hash::compute(&alphaToOne, sizeof(alphaToOne), vkey);
            vkey = Hash::compute(&rasterizationEnabled, sizeof(rasterizationEnabled), vkey);
            const size_t count = fmts.size();
            vkey = Hash::compute(&count, sizeof(count), vkey);
            if (!fmts.empty())
                vkey = Hash::compute(fmts.data(), fmts.size() * sizeof(MTL::PixelFormat), vkey);
            for (size_t i = 0; i < std::min<size_t>(count, 8); ++i)
            {
                vkey = Hash::compute(&noBlend[i], sizeof(bool), vkey);
                vkey = Hash::compute(&allMask[i], sizeof(uint32_t), vkey);
            }
            m_graphicsVariants.emplace(vkey, std::move(pso));
        }
    }

    PipelineMTL::CompiledStage PipelineMTL::compileStage(const ShaderStageDesc& stageDesc, ShaderCompiler& compiler, bool forceCompile)
    {
        const uint64_t sourceHash = compiler.sourceHash(stageDesc.sourcePath);
        const std::filesystem::path cachePath = shaderMetalCachePath(stageDesc, sourceHash, m_device.getShaderCacheDir());

        char devPtrBuf[32];
        std::snprintf(devPtrBuf, sizeof(devPtrBuf), "%p", static_cast<void*>(m_device.getNativeDevice()));
        const std::string libKey = std::string(devPtrBuf) + "|" + cachePath.string();

        std::shared_ptr<CachedLibraryEntry> libEntry;
        bool buildLibraryHere = false;
        {
            std::lock_guard lock(s_librariesMutex);
            std::shared_ptr<CachedLibraryEntry>& slot = s_libraries[libKey];
            if (forceCompile || !slot || (slot->Finished && slot->Error))
            {
                slot = std::make_shared<CachedLibraryEntry>();
                slot->Device = m_device.getNativeDevice();
                buildLibraryHere = true;
            }
            libEntry = slot;
        }

        if (buildLibraryHere)
        {
            std::exception_ptr error;
            NS::SharedPtr<MTL::Library> library;
            std::string entryPoint = stageDesc.entryPoint;
            MTL::Size tgSize = MTL::Size::Make(1, 1, 1);
            bool needsDrawParams = false;

            try
            {
                ConvertedStageBlob blob;
                std::error_code existsErr;
                bool loaded = false;
                if ((!forceCompile || !compiler.canCompile()) && std::filesystem::exists(cachePath, existsErr))
                    loaded = loadCachedMetalStage(cachePath, blob);

                if (!loaded)
                {
                    t_compiledInBuild = true;
                    std::vector<char> dxil = compileEntryPointOnce(stageDesc.sourcePath, stageDesc.entryPoint, compiler, forceCompile);
                    blob = convertDxilToMetalLib(dxil, m_device.getGlobalRootSignature(), stageDesc);
                    saveCachedMetalStage(cachePath, blob, true);
                }

                entryPoint = std::move(blob.entryPoint);
                tgSize = blob.threadgroupSize;
                needsDrawParams = blob.needsDrawParams;

                dispatch_data_t dispatchData = dispatch_data_create(
                    blob.metallib.data(), blob.metallib.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NS::Error* mtlError = nullptr;
                library = NS::TransferPtr(m_device.getNativeDevice()->newLibrary(dispatchData, &mtlError));
                dispatch_release(dispatchData);

                if (!library)
                {
                    const std::string err = MetalErrorString(mtlError);
                    NRI_LOG_ERROR("Metal 4: binary metallib load failed for '{}' ({}): {}", entryPoint, stageDesc.sourcePath, err);
                    throw std::runtime_error("Metal 4: failed to load metallib for '" + entryPoint + "': " + err);
                }
            }
            catch (...)
            {
                error = std::current_exception();
            }

            {
                std::lock_guard lock(libEntry->Mutex);
                libEntry->Library = std::move(library);
                libEntry->EntryPoint = std::move(entryPoint);
                libEntry->ThreadgroupSize = tgSize;
                libEntry->NeedsDrawParams = needsDrawParams;
                libEntry->Error = error;
                libEntry->Finished = true;
            }
            libEntry->Done.notify_all();
        }

        std::unique_lock lock(libEntry->Mutex);
        libEntry->Done.wait(lock, [&] { return libEntry->Finished; });
        if (libEntry->Error)
            std::rethrow_exception(libEntry->Error);

        CompiledStage out;
        out.library = libEntry->Library;
        out.entryPoint = libEntry->EntryPoint;
        out.threadgroupSize = libEntry->ThreadgroupSize;
        out.needsDrawParams = libEntry->NeedsDrawParams;
        return out;
    }

    MTL::RenderPipelineState* PipelineMTL::resolveGraphicsPipeline(const std::vector<MTL::PixelFormat>& colorFormats,
                                                                   uint32_t sampleCount,
                                                                   const std::array<bool, 8>& colorBlendEnable,
                                                                   const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                                   const std::array<uint32_t, 8>& colorWriteMask,
                                                                   bool alphaToCoverage,
                                                                   bool alphaToOne,
                                                                   bool rasterizationEnabled)
    {
        ensureBuilt();

        uint64_t key = Hash::compute(&sampleCount, sizeof(sampleCount));
        key = Hash::compute(&alphaToCoverage, sizeof(alphaToCoverage), key);
        key = Hash::compute(&alphaToOne, sizeof(alphaToOne), key);
        key = Hash::compute(&rasterizationEnabled, sizeof(rasterizationEnabled), key);
        const size_t count = colorFormats.size();
        key = Hash::compute(&count, sizeof(count), key);
        if (!colorFormats.empty())
            key = Hash::compute(colorFormats.data(), colorFormats.size() * sizeof(MTL::PixelFormat), key);
        for (size_t i = 0; i < std::min<size_t>(count, 8); ++i)
        {
            key = Hash::compute(&colorBlendEnable[i], sizeof(bool), key);
            if (colorBlendEnable[i])
                key = Hash::compute(&colorBlendEquation[i], sizeof(ColorBlendEquation), key);
            key = Hash::compute(&colorWriteMask[i], sizeof(uint32_t), key);
        }

        std::lock_guard lock(m_variantMutex);
        if (auto it = m_graphicsVariants.find(key); it != m_graphicsVariants.end())
            return it->second.get();

        auto pso = buildGraphicsVariant(colorFormats, sampleCount, colorBlendEnable, colorBlendEquation, colorWriteMask,
                                        alphaToCoverage, alphaToOne, rasterizationEnabled);
        MTL::RenderPipelineState* raw = pso.get();
        m_graphicsVariants.emplace(key, std::move(pso));
        return raw;
    }

    NS::SharedPtr<MTL::RenderPipelineState> PipelineMTL::buildGraphicsVariant(const std::vector<MTL::PixelFormat>& colorFormats,
                                                                              uint32_t sampleCount,
                                                                              const std::array<bool, 8>& colorBlendEnable,
                                                                              const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                                              const std::array<uint32_t, 8>& colorWriteMask,
                                                                              bool alphaToCoverage,
                                                                              bool alphaToOne,
                                                                              bool rasterizationEnabled)
    {
        ScopedAutoreleasePool pool;
        NS::Error* error = nullptr;

        auto configureAttachments = [&](MTL4::RenderPipelineColorAttachmentDescriptorArray* attachments)
        {
            for (size_t i = 0; i < std::min<size_t>(colorFormats.size(), 8); ++i)
            {
                MTL4::RenderPipelineColorAttachmentDescriptor* att = attachments->object(i);
                att->setPixelFormat(colorFormats[i]);
                att->setWriteMask(ToMetalColorWriteMask(colorWriteMask[i]));
                if (colorBlendEnable[i])
                {
                    att->setBlendingState(MTL4::BlendStateEnabled);
                    att->setSourceRGBBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].srcColorBlendFactor));
                    att->setDestinationRGBBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].dstColorBlendFactor));
                    att->setRgbBlendOperation(MTL::BlendOperationAdd);
                    att->setSourceAlphaBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].srcAlphaBlendFactor));
                    att->setDestinationAlphaBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].dstAlphaBlendFactor));
                    att->setAlphaBlendOperation(MTL::BlendOperationAdd);
                }
                else
                {
                    att->setBlendingState(MTL4::BlendStateDisabled);
                }
            }
        };

        if (m_hasMeshShaders)
        {
            auto pipeDesc = NS::TransferPtr(MTL4::MeshRenderPipelineDescriptor::alloc()->init());
            if (m_objectStage.library)
            {
                auto objFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                objFn->setLibrary(m_objectStage.library.get());
                objFn->setName(NS::String::string(m_objectStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setObjectFunctionDescriptor(objFn.get());
            }
            if (m_meshStage.library)
            {
                auto meshFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                meshFn->setLibrary(m_meshStage.library.get());
                meshFn->setName(NS::String::string(m_meshStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setMeshFunctionDescriptor(meshFn.get());
            }
            if (m_fragmentStage.library)
            {
                auto fragFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                fragFn->setLibrary(m_fragmentStage.library.get());
                fragFn->setName(NS::String::string(m_fragmentStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setFragmentFunctionDescriptor(fragFn.get());
            }
            pipeDesc->setRasterSampleCount(std::max(sampleCount, 1u));
            pipeDesc->setAlphaToCoverageState(alphaToCoverage ? MTL4::AlphaToCoverageStateEnabled : MTL4::AlphaToCoverageStateDisabled);
            pipeDesc->setAlphaToOneState(alphaToOne ? MTL4::AlphaToOneStateEnabled : MTL4::AlphaToOneStateDisabled);
            pipeDesc->setRasterizationEnabled(rasterizationEnabled);
            if (m_device.supportsMeshIndirectCommandBuffers())
                pipeDesc->setSupportIndirectCommandBuffers(MTL4::IndirectCommandBufferSupportStateEnabled);
            configureAttachments(pipeDesc->colorAttachments());

            auto pso = NS::TransferPtr(m_device.getNativeCompiler()->newRenderPipelineState(pipeDesc.get(), nullptr, &error));
            if (!pso)
            {
                NRI_LOG_ERROR("Metal 4: failed to build mesh render pipeline '{}': {}", m_debugName, MetalErrorString(error));
                throw std::runtime_error("Metal 4: failed to build mesh render pipeline: " + MetalErrorString(error));
            }
            return pso;
        }

        auto pipeDesc = NS::TransferPtr(MTL4::RenderPipelineDescriptor::alloc()->init());
        if (m_vertexStage.library)
        {
            auto vertFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            vertFn->setLibrary(m_vertexStage.library.get());
            vertFn->setName(NS::String::string(m_vertexStage.entryPoint.c_str(), NS::UTF8StringEncoding));
            pipeDesc->setVertexFunctionDescriptor(vertFn.get());
        }
        if (m_fragmentStage.library)
        {
            auto fragFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            fragFn->setLibrary(m_fragmentStage.library.get());
            fragFn->setName(NS::String::string(m_fragmentStage.entryPoint.c_str(), NS::UTF8StringEncoding));
            pipeDesc->setFragmentFunctionDescriptor(fragFn.get());
        }
        pipeDesc->setRasterSampleCount(std::max(sampleCount, 1u));
        pipeDesc->setAlphaToCoverageState(alphaToCoverage ? MTL4::AlphaToCoverageStateEnabled : MTL4::AlphaToCoverageStateDisabled);
        pipeDesc->setAlphaToOneState(alphaToOne ? MTL4::AlphaToOneStateEnabled : MTL4::AlphaToOneStateDisabled);
        pipeDesc->setRasterizationEnabled(rasterizationEnabled);
        configureAttachments(pipeDesc->colorAttachments());

        auto pso = NS::TransferPtr(m_device.getNativeCompiler()->newRenderPipelineState(pipeDesc.get(), nullptr, &error));
        if (!pso)
        {
            NRI_LOG_ERROR("Metal 4: failed to build render pipeline '{}': {}", m_debugName, MetalErrorString(error));
            throw std::runtime_error("Metal 4: failed to build render pipeline: " + MetalErrorString(error));
        }
        return pso;
    }
}
