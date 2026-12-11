#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>
#include <NRIRenderGraph/RenderGraph.h>

#include "../Common/ExampleWindow.h"

static std::atomic<int> g_validationErrors{ 0 };

static void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
{
    (void)userData;
    const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
    std::fprintf(stderr, "[RenderGraphTriangle][%s] %s\n", tag, message);
    if (level == NRI_LOG_ERROR)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void onRgLog(nri::RGLogLevel level, std::string_view message, void* userData)
{
    (void)userData;
    const char* tag = level == nri::RGLogLevel::Error ? "ERROR" : level == nri::RGLogLevel::Warn ? "WARN" : "INFO";
    std::fprintf(stderr, "[RenderGraphTriangle][RG][%s] %.*s\n", tag, static_cast<int>(message.size()), message.data());
    if (level == nri::RGLogLevel::Error)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void applyBaselineDynamicState(nri::CommandBuffer& cmd)
{
    cmd.setVertexInput();
    cmd.setPrimitiveTopology(NRI_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    cmd.setPrimitiveRestartEnable(false);
    cmd.setRasterizerDiscardEnable(false);
    cmd.setPolygonMode(NRI_POLYGON_MODE_FILL);
    cmd.setCullMode(NRI_CULL_MODE_NONE);
    cmd.setFrontFace(NRI_FRONT_FACE_COUNTER_CLOCKWISE);
    cmd.setDepthBiasEnable(false);
    cmd.setDepthClampEnable(false);
    cmd.setLineWidth(1.0f);

    cmd.setRasterizationSamples(1);
    cmd.setSampleMask(1, 0xFFFFFFFFu);
    cmd.setAlphaToCoverageEnable(false);
    cmd.setAlphaToOneEnable(false);

    cmd.setDepthTestEnable(false);
    cmd.setDepthWriteEnable(false);
    cmd.setDepthCompareOp(NRI_COMPARE_ALWAYS);
    cmd.setDepthBoundsTestEnable(false);
    cmd.setStencilTestEnable(false);

    const nri::ColorBlendEquation blendEq{
        .srcColorBlendFactor = NRI_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = NRI_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = NRI_BLEND_OP_ADD,
        .srcAlphaBlendFactor = NRI_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = NRI_BLEND_FACTOR_ZERO,
        .alphaBlendOp = NRI_BLEND_OP_ADD
    };
    cmd.setColorBlendEnable(0, false);
    cmd.setColorBlendEquation(0, blendEq);
    cmd.setColorWriteMask(0, nri::ColorComponent::All);
    cmd.setLogicOpEnable(false);
}

namespace
{
    constexpr uint32_t kFramesInFlight = 2;

    struct AppState
    {
        nox::Window window;
        int width = 800;
        int height = 600;
        int maxFrames = -1;
        bool vsync = false;
        bool resizeTest = false;
        bool needsResize = false;
        uint32_t frameNumber = 0;
        bool failed = false;
        float elapsedTime = 0.0f;
        std::chrono::steady_clock::time_point lastFrameTime = std::chrono::steady_clock::now();

        nri::Device device;
        nri::Swapchain swapchain;
        nri::DescriptorHeap resourceHeap;
        nri::DescriptorHeap samplerHeap;
        nri::ShaderCompiler compiler;
        nri::Pipeline trianglePipeline;
        nri::Pipeline presentPipeline;
        nri::RenderGraph renderGraph;
    };
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv)
{
    auto state = std::make_unique<AppState>();
    NriGraphicsAPI api = nox::DefaultGraphicsAPI();
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            state->maxFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--resize-test") == 0)
            state->resizeTest = true;
        else if (std::strcmp(argv[i], "--vsync") == 0)
            state->vsync = true;
        else if (std::strcmp(argv[i], "--none") == 0)
            api = NRI_GRAPHICS_API_NONE;
        else if (std::strcmp(argv[i], "--vk") == 0 || std::strcmp(argv[i], "--vulkan") == 0)
            api = NRI_GRAPHICS_API_VULKAN;
        else if (std::strcmp(argv[i], "--dx12") == 0 || std::strcmp(argv[i], "--d3d12") == 0)
            api = NRI_GRAPHICS_API_D3D12;
        else if (std::strcmp(argv[i], "--metal") == 0 || std::strcmp(argv[i], "--mtl") == 0)
            api = NRI_GRAPHICS_API_METAL;
    }

    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    if (!state->window.Create("NoxRHI RenderGraphTriangle (NRIRenderGraph + NRIHPP)", state->width, state->height, api))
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
        devDesc.api = api;
        devDesc.window = state->window.NativeHandle();
        devDesc.enableValidation = kEnableValidation;
        devDesc.shaderCacheDir = "shader_cache_triangle";
        devDesc.logCallback = onNriLog;

        state->device = nri::createDevice(devDesc);
        state->swapchain = nri::createSwapchain(state->device, {
            static_cast<uint32_t>(state->width),
            static_cast<uint32_t>(state->height),
            state->vsync
        });

        state->resourceHeap = state->device.createDescriptorHeap({
            .type = NRI_DESCRIPTOR_HEAP_RESOURCE,
            .maxBufferDescriptors = 64,
            .maxImageDescriptors = 64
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

        if (api != NRI_GRAPHICS_API_NONE)
        {
            state->compiler = nri::createSlangCompiler();
            state->compiler.setTargetAPI(api);
        }

        std::string shaderPath = "triangle.slang";
        if (!std::filesystem::exists(shaderPath))
        {
            const char* basePath = SDL_GetBasePath();
            if (basePath && std::filesystem::exists(std::filesystem::path(basePath) / "triangle.slang"))
                shaderPath = (std::filesystem::path(basePath) / "triangle.slang").string();
        }

        state->trianglePipeline = state->device.createPipeline({
            .type = NRI_PIPELINE_GRAPHICS,
            .shaders = {
                { NRI_SHADER_STAGE_VERTEX, "vertMain", shaderPath },
                { NRI_SHADER_STAGE_FRAGMENT, "fragMain", shaderPath }
            },
            .colorFormats = { NRI_FORMAT_R16G16B16A16_SFLOAT },
            .buildNow = true
        }, state->compiler.handle());

        state->presentPipeline = state->device.createPipeline({
            .type = NRI_PIPELINE_GRAPHICS,
            .shaders = {
                { NRI_SHADER_STAGE_VERTEX, "vsFullscreen", shaderPath },
                { NRI_SHADER_STAGE_FRAGMENT, "psPresent", shaderPath }
            },
            .colorFormats = { NRI_FORMAT_SURFACE },
            .buildNow = true
        }, state->compiler.handle());
        state->device.finishPipelineBuilds();
        state->trianglePipeline.requireBuilt();
        state->presentPipeline.requireBuilt();

        state->renderGraph.SetLogCallback(onRgLog);
        state->renderGraph.SetValidationEnabled(kEnableValidation);
        state->renderGraph.Initialize(state->device, state->resourceHeap, kFramesInFlight);

        AppState* rawState = state.get();
        state->renderGraph.SetCommandBufferSetup([rawState](nri::CommandBuffer& cmd, nri::QueueType queue)
        {
            cmd.bindDescriptorHeaps(&rawState->resourceHeap, &rawState->samplerHeap);
            if (queue == NRI_QUEUE_GRAPHICS)
                applyBaselineDynamicState(cmd);
        });
        state->lastFrameTime = std::chrono::steady_clock::now();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[RenderGraphTriangle] Init Exception: %s\n", e.what());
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
    if (event->type == SDL_EVENT_QUIT)
        return SDL_APP_SUCCESS;
    if (event->type == SDL_EVENT_WINDOW_RESIZED || event->type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || event->type == SDL_EVENT_WINDOW_RESTORED)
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
            state->window.SetLogicalSize(1024, 720);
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

        const auto now = std::chrono::steady_clock::now();
        const float dt = state->frameNumber == 0 ? 0.0f : std::min(std::chrono::duration<float>(now - state->lastFrameTime).count(), 0.1f);
        state->lastFrameTime = now;
        state->elapsedTime += dt;

        state->device.beginFrame(state->frameNumber);
        state->renderGraph.Reset({ state->frameNumber, extent, extent });

        nri::RGTexture offscreenColor = state->renderGraph.CreateTexture("TriangleColor", {
            .Size = nri::RGSize::RenderResolution,
            .Format = NRI_FORMAT_R16G16B16A16_SFLOAT,
            .Usage = NRI_TEXTURE_USAGE_COLOR_ATTACHMENT
        });

        const float timeSec = state->elapsedTime;
        const float aspectRatio = extent.height > 0 ? static_cast<float>(extent.width) / static_cast<float>(extent.height) : 1.0f;
        state->renderGraph.AddPass("DrawTriangle", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b)
            {
                b.ColorTarget(offscreenColor, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_STORE, { 0.015f, 0.020f, 0.032f, 1.0f });
                b.SetRenderArea(extent, nri::RGViewport::FlippedY);
            },
            [state, timeSec, aspectRatio](nri::RGPassContext& ctx)
            {
                nri::CommandBuffer& cmd = ctx.Cmd();
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, state->trianglePipeline);
                struct { float t; float aspect; } pc{ timeSec, aspectRatio };
                cmd.pushData(&pc, sizeof(pc));
                cmd.draw(3, 1, 0, 0);
            });

        // Pass 2 genuinely samples Pass 1's transient offscreen texture and blits it onto the sRGB swapchain.
        state->renderGraph.AddPass("PresentTriangle", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b)
            {
                b.Read(offscreenColor, nri::RGTextureAccess::Sampled);
                b.SwapchainTarget(state->swapchain, imageIndex, NRI_LOAD_OP_DONT_CARE, NRI_STORE_OP_STORE);
                b.SetRenderArea(extent, nri::RGViewport::FlippedY);
            },
            [state, offscreenColor](nri::RGPassContext& ctx)
            {
                nri::CommandBuffer& cmd = ctx.Cmd();
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, state->presentPipeline);
                struct { uint32_t imageSlot; } pc{ ctx.Slot(offscreenColor) + state->resourceHeap.getImageHeapIndexOffset() };
                cmd.pushData(&pc, sizeof(pc));
                cmd.draw(3, 1, 0, 0);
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

        if (state->swapchain.present(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
            state->needsResize = true;

        ++state->frameNumber;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[RenderGraphTriangle] Exception: %s\n", e.what());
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
        state->presentPipeline.reset();
        state->trianglePipeline.reset();
        state->compiler.reset();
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
            std::fprintf(stderr, "[RenderGraphTriangle] Failed with %d validation/NRI errors\n", errors);
            return;
        }
    }
    else if (result == SDL_APP_FAILURE)
    {
        std::fprintf(stderr, "[RenderGraphTriangle] Failed during initialization.\n");
        return;
    }
    std::printf("[RenderGraphTriangle] Clean exit.\n");
}
