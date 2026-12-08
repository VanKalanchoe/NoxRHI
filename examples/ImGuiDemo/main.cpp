#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <imgui.h>
#include <imgui_impl_sdl3.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>
#include <NRIHPP/imgui_impl_noxrhi.h>
#include <NRIRenderGraph/RenderGraph.h>

#include "../Common/ExampleWindow.h"

static std::atomic<int> g_validationErrors{ 0 };

static float srgbToLinear(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
{
    (void)userData;
    const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
    std::fprintf(stderr, "[ImGuiDemo][%s] %s\n", tag, message);
    if (level == NRI_LOG_ERROR)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void onRgLog(nri::RGLogLevel level, std::string_view message, void* userData)
{
    (void)userData;
    const char* tag = level == nri::RGLogLevel::Error ? "ERROR" : level == nri::RGLogLevel::Warn ? "WARN" : "INFO";
    std::fprintf(stderr, "[ImGuiDemo][RG][%s] %.*s\n", tag, static_cast<int>(message.size()), message.data());
    if (level == nri::RGLogLevel::Error)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

namespace
{
    constexpr uint32_t kFramesInFlight = 2;
    constexpr size_t kMetricWindow = 60;

    struct PassTimingRecord
    {
        std::string name;
        uint32_t queryId = NRI_GPU_PROFILER_INVALID_QUERY_ID;
    };

    struct FrameTimingSlot
    {
        uint32_t frameBeginQuery = NRI_GPU_PROFILER_INVALID_QUERY_ID;
        uint32_t frameEndQuery = NRI_GPU_PROFILER_INVALID_QUERY_ID;
        std::vector<PassTimingRecord> passes;
        std::vector<size_t> openPassIndices;
    };

    struct ProfilerState
    {
        std::mutex mutex;
        nri::GpuProfiler* profiler = nullptr;
        uint32_t activeSlot = 0;
        std::array<FrameTimingSlot, kFramesInFlight> slots{};

        bool hasValidGpuSample = false;
        double lastGpuFrameMs = 0.0;
        std::vector<std::pair<std::string, double>> lastPassTimesMs;
    };

    void profilerBeginFrame(uint32_t frameSlot, void* userData)
    {
        auto* ps = static_cast<ProfilerState*>(userData);
        if (!ps || !ps->profiler || !ps->profiler->isSupported())
            return;
        std::lock_guard<std::mutex> lock(ps->mutex);

        ps->activeSlot = frameSlot % kFramesInFlight;
        ps->profiler->beginFrame(ps->activeSlot);

        const auto timestamps = ps->profiler->getReadbackTimestamps();
        const float periodNs = ps->profiler->getTimestampPeriod();
        const uint32_t validBits = ps->profiler->getTimestampValidBits();
        const uint64_t validMask = (validBits >= 64 || validBits == 0) ? ~0ull : ((1ull << validBits) - 1ull);

        auto lookupTicks = [&](uint32_t queryId, uint64_t& outTicks) -> bool
        {
            if (queryId == NRI_GPU_PROFILER_INVALID_QUERY_ID)
                return false;
            for (const auto& ts : timestamps)
            {
                if (ts.queryId == queryId)
                {
                    outTicks = ts.ticks;
                    return true;
                }
            }
            return false;
        };

        auto ticksToMs = [periodNs, validMask](uint64_t beginTicks, uint64_t endTicks) -> double
        {
            const uint64_t delta = (endTicks - beginTicks) & validMask;
            return (static_cast<double>(delta) * static_cast<double>(periodNs)) / 1'000'000.0;
        };

        FrameTimingSlot& completed = ps->slots[ps->activeSlot];
        uint64_t frameStart = 0;
        uint64_t frameEnd = 0;
        if (lookupTicks(completed.frameBeginQuery, frameStart) && lookupTicks(completed.frameEndQuery, frameEnd))
        {
            ps->lastGpuFrameMs = ticksToMs(frameStart, frameEnd);
            ps->hasValidGpuSample = true;
        }

        ps->lastPassTimesMs.clear();
        for (const auto& p : completed.passes)
        {
            uint64_t s = 0;
            uint64_t e = 0;
            if (p.queryId != NRI_GPU_PROFILER_INVALID_QUERY_ID && lookupTicks(p.queryId, s) && lookupTicks(p.queryId + 1, e))
                ps->lastPassTimesMs.emplace_back(p.name, ticksToMs(s, e));
        }

        completed.frameBeginQuery = NRI_GPU_PROFILER_INVALID_QUERY_ID;
        completed.frameEndQuery = NRI_GPU_PROFILER_INVALID_QUERY_ID;
        completed.passes.clear();
        completed.openPassIndices.clear();
    }

    void profilerRecordFrameBegin(nri::CommandBuffer& cmd, void* userData)
    {
        auto* ps = static_cast<ProfilerState*>(userData);
        if (!ps || !ps->profiler || !ps->profiler->isSupported())
            return;
        std::lock_guard<std::mutex> lock(ps->mutex);
        ps->profiler->resetQueries(cmd);
        const uint32_t pairId = ps->profiler->allocateQueryPair();
        if (pairId != NRI_GPU_PROFILER_INVALID_QUERY_ID)
        {
            ps->slots[ps->activeSlot].frameBeginQuery = pairId;
            ps->slots[ps->activeSlot].frameEndQuery = pairId + 1;
            ps->profiler->writeTimestamp(cmd, pairId);
        }
    }

    void profilerRecordFrameEnd(nri::CommandBuffer& cmd, void* userData)
    {
        auto* ps = static_cast<ProfilerState*>(userData);
        if (!ps || !ps->profiler || !ps->profiler->isSupported())
            return;
        std::lock_guard<std::mutex> lock(ps->mutex);
        const uint32_t endId = ps->slots[ps->activeSlot].frameEndQuery;
        if (endId != NRI_GPU_PROFILER_INVALID_QUERY_ID)
            ps->profiler->writeTimestamp(cmd, endId);
    }

    void profilerBeginGpuZone(void*, nri::CommandBuffer& cmd, uint32_t, const char* name, void* userData)
    {
        auto* ps = static_cast<ProfilerState*>(userData);
        if (!ps || !ps->profiler || !ps->profiler->isSupported())
            return;
        std::lock_guard<std::mutex> lock(ps->mutex);
        auto& slot = ps->slots[ps->activeSlot];
        const uint32_t pairId = ps->profiler->allocateQueryPair();
        slot.openPassIndices.push_back(slot.passes.size());
        slot.passes.push_back({ name ? name : "Pass", pairId });
        if (pairId != NRI_GPU_PROFILER_INVALID_QUERY_ID)
            ps->profiler->writeTimestamp(cmd, pairId);
    }

    void profilerEndGpuZone(void*, nri::CommandBuffer& cmd, void* userData)
    {
        auto* ps = static_cast<ProfilerState*>(userData);
        if (!ps || !ps->profiler || !ps->profiler->isSupported())
            return;
        std::lock_guard<std::mutex> lock(ps->mutex);
        auto& slot = ps->slots[ps->activeSlot];
        if (slot.openPassIndices.empty())
            return;
        const size_t idx = slot.openPassIndices.back();
        slot.openPassIndices.pop_back();
        if (slot.passes[idx].queryId != NRI_GPU_PROFILER_INVALID_QUERY_ID)
            ps->profiler->writeTimestamp(cmd, slot.passes[idx].queryId + 1);
    }

    struct AppState
    {
        nox::Window window;
        NriGraphicsAPI api = nox::DefaultGraphicsAPI();
        int width = 1280;
        int height = 720;
        int maxFrames = -1;
        bool vsync = false;
        bool resizeTest = false;
        bool viewportTest = false;
        bool needsResize = false;
        uint32_t frameNumber = 0;
        bool failed = false;
        bool imguiInitialized = false;

        bool showDemoWindow = true;
        bool enableDockSpace = true;
        bool enableViewports = true;
        std::array<float, 3> clearColor{ 0.14f, 0.17f, 0.23f }; // sRGB picker values (converted to linear for sRGB swapchain clear)

        std::array<double, kMetricWindow> cpuHistoryMs{};
        std::array<double, kMetricWindow> gpuHistoryMs{};
        size_t cpuMetricIndex = 0;
        size_t cpuMetricCount = 0;
        size_t gpuMetricIndex = 0;
        size_t gpuMetricCount = 0;
        std::chrono::steady_clock::time_point lastFrameTime = std::chrono::steady_clock::now();

        nri::Device device;
        nri::Swapchain swapchain;
        nri::DescriptorHeap resourceHeap;
        nri::DescriptorHeap samplerHeap;
        nri::GpuProfiler gpuProfiler;
        nri::RenderGraph renderGraph;
        ProfilerState profilerState{};
    };
}

static void initImGui(AppState& state)
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    if (state.enableViewports)
        io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    ImGui::StyleColorsDark();
    const float scale = SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
    ImGuiStyle& style = ImGui::GetStyle();
    if (scale > 0.0f)
        style.ScaleAllSizes(scale);
    io.ConfigDpiScaleFonts = true;
    io.ConfigDpiScaleViewports = true;

    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
    {
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    if (state.api == NRI_GRAPHICS_API_METAL)
        ImGui_ImplSDL3_InitForMetal(state.window.Handle());
    else
        ImGui_ImplSDL3_InitForOther(state.window.Handle());
    ImGui_ImplNoxRHI_Init({
        .device = &state.device,
        .resourceHeap = &state.resourceHeap,
        .samplerHeap = &state.samplerHeap,
        .samplerSlot = 0,
        .colorFormat = NRI_FORMAT_SURFACE,
        .framesInFlight = kFramesInFlight,
        .linearColorOutput = true,
        .enableViewports = state.enableViewports
    });
    state.imguiInitialized = true;
}

static void shutdownImGui(AppState& state)
{
    if (!state.imguiInitialized)
        return;

    ImGui_ImplNoxRHI_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    state.imguiInitialized = false;
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv)
{
    auto state = std::make_unique<AppState>();
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            state->maxFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--resize-test") == 0)
            state->resizeTest = true;
        else if (std::strcmp(argv[i], "--vsync") == 0)
            state->vsync = true;
        else if (std::strcmp(argv[i], "--viewport-test") == 0)
            state->viewportTest = true;
        else if (std::strcmp(argv[i], "--none") == 0)
            state->api = NRI_GRAPHICS_API_NONE;
        else if (std::strcmp(argv[i], "--vk") == 0 || std::strcmp(argv[i], "--vulkan") == 0)
            state->api = NRI_GRAPHICS_API_VULKAN;
        else if (std::strcmp(argv[i], "--dx12") == 0 || std::strcmp(argv[i], "--d3d12") == 0)
            state->api = NRI_GRAPHICS_API_D3D12;
        else if (std::strcmp(argv[i], "--metal") == 0 || std::strcmp(argv[i], "--mtl") == 0)
            state->api = NRI_GRAPHICS_API_METAL;
        else if (std::strcmp(argv[i], "--no-viewports") == 0)
            state->enableViewports = false;
    }

    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    if (!state->window.Create("NoxRHI ImGuiDemo (NRIImgui Extension)", state->width, state->height, state->api))
        return SDL_APP_FAILURE;
    state->width = state->window.PixelWidth();
    state->height = state->window.PixelHeight();

    try
    {
#ifndef NDEBUG
        constexpr bool kEnableValidation = true;
#else
        constexpr bool kEnableValidation = false;
#endif
        nri::DeviceDesc devDesc{};
        devDesc.api = state->api;
        devDesc.window = state->window.NativeHandle();
        devDesc.enableValidation = kEnableValidation;
        devDesc.shaderCacheDir = "shader_cache_imgui";
        devDesc.logCallback = onNriLog;

        state->device = nri::createDevice(devDesc);
        state->swapchain = nri::createSwapchain(state->device, {
            static_cast<uint32_t>(state->width),
            static_cast<uint32_t>(state->height),
            state->vsync
        });

        state->resourceHeap = state->device.createDescriptorHeap({
            .type = NRI_DESCRIPTOR_HEAP_RESOURCE,
            .maxBufferDescriptors = 128,
            .maxImageDescriptors = 128
        });

        nri::SamplerDesc defaultSampler{};
        defaultSampler.magFilter = NRI_FILTER_LINEAR;
        defaultSampler.minFilter = NRI_FILTER_LINEAR;
        defaultSampler.addressModeU = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.addressModeV = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.addressModeW = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.maxLod = 1000.0f;
        state->samplerHeap = state->device.createDescriptorHeap({
            .type = NRI_DESCRIPTOR_HEAP_SAMPLER,
            .maxSamplerDescriptors = 8,
            .samplers = { defaultSampler }
        });

        state->gpuProfiler = nri::createGpuProfiler(state->device, kFramesInFlight);
        state->profilerState.profiler = &state->gpuProfiler;

        nri::RGProfilerHooks hooks{};
        hooks.UserData = &state->profilerState;
        hooks.BeginGpuFrame = &profilerBeginFrame;
        hooks.RecordGpuFrameBegin = &profilerRecordFrameBegin;
        hooks.RecordGpuFrameEnd = &profilerRecordFrameEnd;
        hooks.BeginGpuZone = &profilerBeginGpuZone;
        hooks.EndGpuZone = &profilerEndGpuZone;

        state->renderGraph.SetLogCallback(onRgLog);
        state->renderGraph.SetValidationEnabled(kEnableValidation);
        state->renderGraph.SetProfilerHooks(hooks);
        state->renderGraph.Initialize(state->device, state->resourceHeap, kFramesInFlight);

        initImGui(*state);
        state->lastFrameTime = std::chrono::steady_clock::now();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[ImGuiDemo] Init Exception: %s\n", e.what());
        state->failed = true;
        *appstate = state.release();
        return SDL_APP_FAILURE;
    }

    *appstate = state.release();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event)
{
    auto* state = static_cast<AppState*>(appstate);
    if (state->imguiInitialized)
        ImGui_ImplSDL3_ProcessEvent(event);

    if (event->type == SDL_EVENT_QUIT)
        return SDL_APP_SUCCESS;
    if (event->type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
        event->window.windowID == state->window.Id())
        return SDL_APP_SUCCESS;
    if ((event->type == SDL_EVENT_WINDOW_RESIZED || event->type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || event->type == SDL_EVENT_WINDOW_RESTORED) &&
        event->window.windowID == state->window.Id())
    {
        state->window.GetPixelSize(state->width, state->height);
        state->needsResize = true;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate)
{
    auto* state = static_cast<AppState*>(appstate);
    if (state->maxFrames >= 0 && static_cast<int>(state->frameNumber) >= state->maxFrames)
        return g_validationErrors.load(std::memory_order_relaxed) > 0 ? SDL_APP_FAILURE : SDL_APP_SUCCESS;

    try
    {
        if (state->resizeTest && state->frameNumber == 4)
        {
            state->window.SetLogicalSize(1024, 680);
            state->width = state->window.PixelWidth();
            state->height = state->window.PixelHeight();
            state->needsResize = true;
        }

        if (state->window.IsMinimized() || state->width <= 0 || state->height <= 0)
        {
            SDL_Delay(16);
            state->lastFrameTime = std::chrono::steady_clock::now();
            return SDL_APP_CONTINUE;
        }

        if (state->needsResize)
        {
            state->window.GetPixelSize(state->width, state->height);
            if (state->width <= 0 || state->height <= 0)
            {
                SDL_Delay(16);
                state->lastFrameTime = std::chrono::steady_clock::now();
                return SDL_APP_CONTINUE;
            }
            state->device.waitIdle();
            state->renderGraph.ReleaseResources();
            state->swapchain.reset();
            state->swapchain = nri::createSwapchain(state->device, {
                static_cast<uint32_t>(state->width),
                static_cast<uint32_t>(state->height),
                state->vsync
            });
            state->needsResize = false;
        }

        const nri::Extent2D extent = state->swapchain.getExtent();
        if (extent.width == 0 || extent.height == 0)
        {
            state->needsResize = true;
            SDL_Delay(16);
            state->lastFrameTime = std::chrono::steady_clock::now();
            return SDL_APP_CONTINUE;
        }

        const uint32_t frameSlot = state->frameNumber % kFramesInFlight;
        uint32_t imageIndex = 0;
        if (state->swapchain.acquireNextImage(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
        {
            state->needsResize = true;
            return SDL_APP_CONTINUE;
        }

        state->device.beginFrame(state->frameNumber);

        const auto now = std::chrono::steady_clock::now();
        const double dtMs = std::chrono::duration<double, std::milli>(now - state->lastFrameTime).count();
        state->lastFrameTime = now;
        if (state->frameNumber > 0)
        {
            state->cpuHistoryMs[state->cpuMetricIndex] = dtMs;
            state->cpuMetricIndex = (state->cpuMetricIndex + 1) % kMetricWindow;
            state->cpuMetricCount = std::min(state->cpuMetricCount + 1, kMetricWindow);
            if (state->profilerState.hasValidGpuSample)
            {
                state->gpuHistoryMs[state->gpuMetricIndex] = state->profilerState.lastGpuFrameMs;
                state->gpuMetricIndex = (state->gpuMetricIndex + 1) % kMetricWindow;
                state->gpuMetricCount = std::min(state->gpuMetricCount + 1, kMetricWindow);
            }
        }

        double cpuAvgMs = 0.0;
        for (size_t i = 0; i < state->cpuMetricCount; ++i)
            cpuAvgMs += state->cpuHistoryMs[i];
        if (state->cpuMetricCount > 0)
            cpuAvgMs /= static_cast<double>(state->cpuMetricCount);

        double gpuAvgMs = 0.0;
        for (size_t i = 0; i < state->gpuMetricCount; ++i)
            gpuAvgMs += state->gpuHistoryMs[i];
        if (state->gpuMetricCount > 0)
            gpuAvgMs /= static_cast<double>(state->gpuMetricCount);

        const double fps = cpuAvgMs > 0.001 ? 1000.0 / cpuAvgMs : 0.0;

        ImGui_ImplNoxRHI_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        if (state->enableDockSpace)
        {
            const ImGuiID dockId = ImGui::GetID("NoxRHIMainDockSpace");
            ImGui::DockSpaceOverViewport(dockId, ImGui::GetMainViewport(), ImGuiDockNodeFlags_PassthruCentralNode);
        }

        if (state->showDemoWindow)
            ImGui::ShowDemoWindow(&state->showDemoWindow);

        if (state->viewportTest)
        {
            const ImGuiViewport* mainVp = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos(ImVec2(mainVp->Pos.x + mainVp->Size.x + 24.0f, mainVp->Pos.y + 40.0f), ImGuiCond_Once);
            ImGui::SetNextWindowSize(ImVec2(320.0f, 180.0f), ImGuiCond_Once);
            if (ImGui::Begin("Detached Multi-Viewport Test"))
                ImGui::Text("Secondary OS window backed by NRIImgui.");
            ImGui::End();
        }

        ImGui::SetNextWindowSize(ImVec2(440.0f, 265.0f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("NoxRHI Telemetry"))
        {
            const NriGraphicsAPI activeApi = state->device.getAPI();
            const char* apiLabel = (activeApi == NRI_GRAPHICS_API_D3D12) ? "Direct3D 12"
                                 : (activeApi == NRI_GRAPHICS_API_VULKAN) ? "Vulkan"
                                 : (activeApi == NRI_GRAPHICS_API_METAL) ? "Metal 4"
                                 : "None (No-GPU)";
            ImGui::Text("Backend API: %s", apiLabel);
            ImGui::Text("Renderer: NRIImgui Extension (Zero native API code in app)");
            ImGui::Separator();
            ImGui::Text("FPS (avg %zu): %.1f", state->cpuMetricCount, fps);
            ImGui::Text("CPU Frame Avg: %.3f ms", cpuAvgMs);
            ImGui::Text("GPU Avg (%zu): %.3f ms (instant: %.3f ms)", state->gpuMetricCount, gpuAvgMs, state->profilerState.lastGpuFrameMs);

            if (!state->profilerState.lastPassTimesMs.empty())
            {
                ImGui::Separator();
                ImGui::Text("RenderGraph Passes:");
                for (const auto& [passName, passMs] : state->profilerState.lastPassTimesMs)
                    ImGui::BulletText("%s: %.3f ms", passName.c_str(), passMs);
            }

            ImGui::Separator();
            ImGui::Checkbox("Show ImGui Demo Window", &state->showDemoWindow);
            ImGui::Checkbox("Main DockSpace", &state->enableDockSpace);
            if (ImGui::Checkbox("VSync", &state->vsync))
                state->needsResize = true;
            ImGui::ColorEdit3("Backdrop Clear", state->clearColor.data());
            ImGui::Text("Multi-Viewport: %s", (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) ? "Enabled (drag windows outside)" : "Disabled");
        }
        ImGui::End();

        ImGui::Render();
        const NriImguiDrawDataDesc mainDrawData = ImGui_ImplNoxRHI_PrepareDrawData(ImGui::GetDrawData(), frameSlot);

        state->renderGraph.Reset({ state->frameNumber, extent, extent });

        // Two-phase ImGui rendering (matching NVIDIA NRI): upload dynamic geometry outside any render pass, then draw inside the swapchain pass.
        // DependsOn keeps ImGuiUpload alive and strictly ordered before ImGuiOverlay without allocating synthetic dummy buffers;
        // RecordExclusive("ImGui") guarantees the two passes never race on ImguiExtension's state under parallel recording.
        const nri::RGPass uploadPass = state->renderGraph.AddPass("ImGuiUpload", nri::RGPassFlags::None,
            [](nri::RGBuilder& b)
            {
                b.RecordExclusive("ImGui");
            },
            [mainDrawData](nri::RGPassContext& ctx)
            {
                ImGui_ImplNoxRHI_CopyData(ctx.Cmd(), mainDrawData);
            });

        state->renderGraph.AddPass("ImGuiOverlay", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b)
            {
                b.DependsOn(uploadPass);
                b.RecordExclusive("ImGui");
                b.SwapchainTarget(state->swapchain, imageIndex, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_STORE,
                                  { srgbToLinear(state->clearColor[0]), srgbToLinear(state->clearColor[1]), srgbToLinear(state->clearColor[2]), 1.0f });
                b.SetRenderArea(extent, nri::RGViewport::None);
            },
            [mainDrawData](nri::RGPassContext& ctx)
            {
                ImGui_ImplNoxRHI_RenderDrawData(ctx.Cmd(), mainDrawData);
            });

        state->renderGraph.Compile();
        const auto submissions = state->renderGraph.Execute(frameSlot);
        for (size_t s = 0; s < submissions.size(); ++s)
        {
            const auto& sub = submissions[s];
            if (s + 1 == submissions.size())
                state->device.submitCommandBuffers(sub.CommandBuffers, state->swapchain.handle(), frameSlot, imageIndex, sub.Waits);
            else
                state->device.submit(sub.Queue, sub.CommandBuffers, sub.Waits, sub.Signals);
        }

        if (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
        {
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
        }

        if (state->swapchain.present(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
            state->needsResize = true;

        ++state->frameNumber;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[ImGuiDemo] Exception: %s\n", e.what());
        state->failed = true;
        return SDL_APP_FAILURE;
    }

    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result)
{
    auto* state = static_cast<AppState*>(appstate);
    if (state)
    {
        if (state->device.handle())
        {
            state->device.waitIdle();
            state->renderGraph.ReleaseResources();
        }
        shutdownImGui(*state);
        state->gpuProfiler.reset();
        state->samplerHeap.reset();
        state->resourceHeap.reset();
        state->swapchain.reset();
        state->device.reset();
        state->window.Destroy();

        const int errors = g_validationErrors.load(std::memory_order_relaxed);
        const bool hadFailure = state->failed || result == SDL_APP_FAILURE || errors > 0;
        delete state;
        if (hadFailure)
        {
            std::fprintf(stderr, "[ImGuiDemo] Failed with %d validation/NRI errors\n", errors);
            return;
        }
    }
    else if (result == SDL_APP_FAILURE)
    {
        std::fprintf(stderr, "[ImGuiDemo] Failed during initialization.\n");
        return;
    }
    std::printf("[ImGuiDemo] Clean exit.\n");
}
