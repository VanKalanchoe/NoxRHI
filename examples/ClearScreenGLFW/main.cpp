// ClearScreenGLFW -- standalone GLFW3 example proving NoxRHI has zero dependency on SDL3.
//
//   ClearScreenGLFW.exe --vk | --dx12 | --metal | --none [--frames N] [--vsync] [--resize-test]
//
// Windows: passes Win32 HWND from glfwGetWin32Window() (Vulkan + Direct3D 12).
// macOS:   passes Cocoa NSWindow* from glfwGetCocoaWindow() (Metal 4, resolved to a layer-hosting CAMetalLayer by SwapchainMTL).

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#elif defined(__APPLE__)
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>

namespace
{
    constexpr uint32_t kFramesInFlight = 2;
    std::atomic<int> g_validationErrors{ 0 };

    void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
    {
        (void)userData;
        const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
        std::fprintf(stderr, "[ClearScreenGLFW][%s] %s\n", tag, message);
        if (level == NRI_LOG_ERROR)
            g_validationErrors.fetch_add(1, std::memory_order_relaxed);
    }

    nri::NativeWindowHandle getNativeWindowHandle(GLFWwindow* window, NriGraphicsAPI api)
    {
        nri::NativeWindowHandle handle{};
        if (!window || api == NRI_GRAPHICS_API_NONE)
            return handle;
#if defined(_WIN32)
        handle.type = NRI_WINDOW_SYSTEM_WIN32;
        handle.hwnd = glfwGetWin32Window(window);
#elif defined(__APPLE__)
        if (api == NRI_GRAPHICS_API_METAL)
        {
            handle.type = NRI_WINDOW_SYSTEM_METAL;
            handle.hwnd = glfwGetCocoaWindow(window); // NSWindow*: SwapchainMTL attaches a layer-hosting CAMetalLayer
        }
#endif
        return handle;
    }

    struct ResizeState
    {
        int width = 800;
        int height = 600;
        bool needsResize = false;
    };

    void onFramebufferResize(GLFWwindow* window, int width, int height)
    {
        auto* rs = static_cast<ResizeState*>(glfwGetWindowUserPointer(window));
        if (rs)
        {
            rs->width = width;
            rs->height = height;
            rs->needsResize = true;
        }
    }
}

int main(int argc, char** argv)
{
#ifdef __APPLE__
    NriGraphicsAPI api = NRI_GRAPHICS_API_METAL;
#else
    NriGraphicsAPI api = NRI_GRAPHICS_API_VULKAN;
#endif
    int maxFrames = -1;
    bool vsync = false;
    bool resizeTest = false;

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            maxFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--resize-test") == 0)
            resizeTest = true;
        else if (std::strcmp(argv[i], "--vsync") == 0)
            vsync = true;
        else if (std::strcmp(argv[i], "--none") == 0)
            api = NRI_GRAPHICS_API_NONE;
        else if (std::strcmp(argv[i], "--vk") == 0 || std::strcmp(argv[i], "--vulkan") == 0)
            api = NRI_GRAPHICS_API_VULKAN;
        else if (std::strcmp(argv[i], "--dx12") == 0 || std::strcmp(argv[i], "--d3d12") == 0)
            api = NRI_GRAPHICS_API_D3D12;
        else if (std::strcmp(argv[i], "--metal") == 0 || std::strcmp(argv[i], "--mtl") == 0)
            api = NRI_GRAPHICS_API_METAL;
    }

    if (!glfwInit())
    {
        std::fprintf(stderr, "[ClearScreenGLFW] glfwInit failed\n");
        return 1;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(800, 600, "NoxRHI ClearScreen (GLFW3 - Zero SDL)", nullptr, nullptr);
    if (!window)
    {
        std::fprintf(stderr, "[ClearScreenGLFW] glfwCreateWindow failed\n");
        glfwTerminate();
        return 1;
    }

    ResizeState resize{};
    glfwGetFramebufferSize(window, &resize.width, &resize.height);
    glfwSetWindowUserPointer(window, &resize);
    glfwSetFramebufferSizeCallback(window, onFramebufferResize);

    int exitCode = 0;
    try
    {
#ifndef NDEBUG
        constexpr bool kEnableValidation = true;
#else
        constexpr bool kEnableValidation = false;
#endif
        nri::DeviceDesc devDesc{};
        devDesc.api = api;
        devDesc.window = getNativeWindowHandle(window, api);
        devDesc.enableValidation = kEnableValidation;
        devDesc.logCallback = onNriLog;

        nri::Device device = nri::createDevice(devDesc);
        nri::Swapchain swapchain = nri::createSwapchain(device, {
            static_cast<uint32_t>(std::max(resize.width, 1)),
            static_cast<uint32_t>(std::max(resize.height, 1)),
            vsync
        });

        std::vector<nri::CommandAllocator> allocators;
        std::vector<nri::CommandBuffer> cmdBuffers;
        allocators.reserve(kFramesInFlight);
        cmdBuffers.reserve(kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i)
        {
            allocators.push_back(device.createCommandAllocator(NRI_COMMAND_BUFFER_RESET_WITH_ALLOCATOR, NRI_QUEUE_GRAPHICS));
            cmdBuffers.push_back(allocators.back().allocateCommandBuffer(1));
        }

        uint32_t frameNumber = 0;
        float elapsedTime = 0.0f;
        auto lastFrameTime = std::chrono::steady_clock::now();

        while (!glfwWindowShouldClose(window))
        {
            if (maxFrames >= 0 && static_cast<int>(frameNumber) >= maxFrames)
                break;

            glfwPollEvents();
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            }

            if (resizeTest && frameNumber == 4)
            {
                glfwSetWindowSize(window, 1024, 720);
                glfwGetFramebufferSize(window, &resize.width, &resize.height);
                resize.needsResize = true;
            }

            if (glfwGetWindowAttrib(window, GLFW_ICONIFIED) || resize.width <= 0 || resize.height <= 0)
            {
                glfwWaitEventsTimeout(0.016);
                glfwGetFramebufferSize(window, &resize.width, &resize.height);
                lastFrameTime = std::chrono::steady_clock::now();
                continue;
            }

            if (resize.needsResize)
            {
                glfwGetFramebufferSize(window, &resize.width, &resize.height);
                if (resize.width <= 0 || resize.height <= 0)
                {
                    glfwWaitEventsTimeout(0.016);
                    lastFrameTime = std::chrono::steady_clock::now();
                    continue;
                }
                device.waitIdle();
                swapchain.reset();
                swapchain = nri::createSwapchain(device, {
                    static_cast<uint32_t>(resize.width),
                    static_cast<uint32_t>(resize.height),
                    vsync
                });
                resize.needsResize = false;
            }

            const nri::Extent2D extent = swapchain.getExtent();
            if (extent.width == 0 || extent.height == 0)
            {
                resize.needsResize = true;
                glfwWaitEventsTimeout(0.016);
                lastFrameTime = std::chrono::steady_clock::now();
                continue;
            }

            const uint32_t frameSlot = frameNumber % kFramesInFlight;
            uint32_t imageIndex = 0;
            if (swapchain.acquireNextImage(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
            {
                resize.needsResize = true;
                continue;
            }

            const auto now = std::chrono::steady_clock::now();
            const float dt = frameNumber == 0 ? 0.0f : std::min(std::chrono::duration<float>(now - lastFrameTime).count(), 0.1f);
            lastFrameTime = now;
            elapsedTime += dt;

            device.beginFrame(frameNumber);

            allocators[frameSlot].resetPool();
            nri::CommandBuffer& cmd = cmdBuffers[frameSlot];
            cmd.begin(0, true);
            cmd.transitionSwapchainLayout(swapchain.handle(), imageIndex, NRI_TEXTURE_LAYOUT_UNDEFINED, NRI_TEXTURE_LAYOUT_COLOR_ATTACHMENT);

            const float t = elapsedTime * 1.5f;
            nri::RenderDesc renderDesc{};
            renderDesc.renderArea = extent;
            renderDesc.colorAttachments.push_back(nri::RenderAttachDesc{
                .attachmentSwapchain = swapchain.handle(),
                .resolveImageIndex = imageIndex,
                .loadOp = NRI_LOAD_OP_CLEAR,
                .storeOp = NRI_STORE_OP_STORE,
                .clearColor = { 0.04f + 0.03f * std::sin(t), 0.12f, 0.06f + 0.03f * std::cos(t), 1.0f } // linear for sRGB swapchain
            });
            cmd.beginRendering(renderDesc);
            cmd.endRendering();

            cmd.transitionSwapchainLayout(swapchain.handle(), imageIndex, NRI_TEXTURE_LAYOUT_COLOR_ATTACHMENT, NRI_TEXTURE_LAYOUT_PRESENT);
            cmd.end(0);

            const NriCommandBuffer submitCmds[] = { cmd.handle() };
            device.submitCommandBuffers(submitCmds, swapchain.handle(), frameSlot, imageIndex);

            if (swapchain.present(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
                resize.needsResize = true;

            ++frameNumber;
        }

        device.waitIdle();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[ClearScreenGLFW] Exception: %s\n", e.what());
        exitCode = 1;
    }

    glfwDestroyWindow(window);
    glfwTerminate();

    const int errors = g_validationErrors.load(std::memory_order_relaxed);
    if (exitCode != 0 || errors > 0)
    {
        std::fprintf(stderr, "[ClearScreenGLFW] Failed with %d validation/NRI errors\n", errors);
        return 1;
    }

    std::printf("[ClearScreenGLFW] Clean exit.\n");
    return 0;
}
