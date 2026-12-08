#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>

#include "../Common/ExampleWindow.h"

static std::atomic<int> g_validationErrors{ 0 };

static void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
{
    (void)userData;
    const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
    std::fprintf(stderr, "[ClearScreen][%s] %s\n", tag, message);
    if (level == NRI_LOG_ERROR)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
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
        std::vector<nri::CommandAllocator> allocators;
        std::vector<nri::CommandBuffer> cmdBuffers;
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

    if (!state->window.Create("NoxRHI ClearScreen (NRIHPP)", state->width, state->height, api))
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
        devDesc.logCallback = onNriLog;

        state->device = nri::createDevice(devDesc);
        state->swapchain = nri::createSwapchain(state->device, {
            static_cast<uint32_t>(state->width),
            static_cast<uint32_t>(state->height),
            state->vsync
        });

        for (uint32_t i = 0; i < kFramesInFlight; ++i)
        {
            state->allocators.push_back(
                state->device.createCommandAllocator(NRI_COMMAND_BUFFER_RESET_WITH_ALLOCATOR, NRI_QUEUE_GRAPHICS));
            state->cmdBuffers.push_back(state->allocators.back().allocateCommandBuffer(1));
        }
        state->lastFrameTime = std::chrono::steady_clock::now();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[ClearScreen] Init Exception: %s\n", e.what());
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

        state->allocators[frameSlot].resetPool();
        nri::CommandBuffer& cmd = state->cmdBuffers[frameSlot];
        cmd.begin(0, true);
        cmd.transitionSwapchainLayout(state->swapchain.handle(), imageIndex, NRI_TEXTURE_LAYOUT_UNDEFINED, NRI_TEXTURE_LAYOUT_COLOR_ATTACHMENT);

        const float t = state->elapsedTime * 1.5f;
        nri::RenderDesc renderDesc{};
        renderDesc.renderArea = extent;
        renderDesc.colorAttachments.push_back(nri::RenderAttachDesc{
            .attachmentSwapchain = state->swapchain.handle(),
            .resolveImageIndex = imageIndex,
            .loadOp = NRI_LOAD_OP_CLEAR,
            .storeOp = NRI_STORE_OP_STORE,
            .clearColor = { 0.04f + 0.03f * std::sin(t), 0.06f + 0.03f * std::cos(t), 0.16f, 1.0f } // linear for sRGB swapchain
        });
        cmd.beginRendering(renderDesc);
        cmd.endRendering();

        cmd.transitionSwapchainLayout(state->swapchain.handle(), imageIndex, NRI_TEXTURE_LAYOUT_COLOR_ATTACHMENT, NRI_TEXTURE_LAYOUT_PRESENT);
        cmd.end(0);

        const NriCommandBuffer submitCmds[] = { cmd.handle() };
        state->device.submitCommandBuffers(submitCmds, state->swapchain.handle(), frameSlot, imageIndex);

        if (state->swapchain.present(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
            state->needsResize = true;

        ++state->frameNumber;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[ClearScreen] Exception: %s\n", e.what());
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
            state->device.waitIdle();
        state->cmdBuffers.clear();
        state->allocators.clear();
        state->swapchain.reset();
        state->device.reset();
        state->window.Destroy();

        const int errors = g_validationErrors.load(std::memory_order_relaxed);
        const bool hadFailure = state->failed || result == SDL_APP_FAILURE || errors > 0;
        delete state;
        if (hadFailure)
        {
            std::fprintf(stderr, "[ClearScreen] Failed with %d validation/NRI errors\n", errors);
            return;
        }
    }
    else if (result == SDL_APP_FAILURE)
    {
        std::fprintf(stderr, "[ClearScreen] Failed during initialization.\n");
        return;
    }
    std::printf("[ClearScreen] Clean exit.\n");
}
