// ExampleWindow.h -- shared SDL3 window & native handle abstraction for all NoxRHI examples.
//
// Keeps SDL window creation, backend-specific window flags (SDL_WINDOW_VULKAN / SDL_WINDOW_METAL),
// HiDPI pixel-size queries, native window handle extraction, and macOS SDL_MetalView teardown in one place.

#pragma once

#include <SDL3/SDL.h>
#ifdef __APPLE__
#include <SDL3/SDL_metal.h>
#endif

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>

#include <cstdio>

namespace nox
{
    inline NriGraphicsAPI DefaultGraphicsAPI()
    {
#ifdef __APPLE__
        return NRI_GRAPHICS_API_METAL;
#else
        return NRI_GRAPHICS_API_VULKAN;
#endif
    }

    inline SDL_WindowFlags WindowFlagsForAPI(NriGraphicsAPI api)
    {
        SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
#if defined(__APPLE__)
        if (api == NRI_GRAPHICS_API_METAL)
            flags |= SDL_WINDOW_METAL;
#elif !defined(_WIN32)
        // On Windows, NoxRHI creates the Vulkan surface directly from the Win32 HWND (vkCreateWin32SurfaceKHR),
        // so SDL's own Vulkan loader/flag is unnecessary (and fails when SDL3 is built with SDL_VULKAN=OFF).
        // On Linux/X11/Wayland, SDL_Vulkan_CreateSurface requires SDL_WINDOW_VULKAN.
        if (api == NRI_GRAPHICS_API_VULKAN)
            flags |= SDL_WINDOW_VULKAN;
#else
        (void)api;
#endif
        return flags;
    }

    class Window
    {
    public:
        Window() = default;
        ~Window() { Destroy(); }

        Window(const Window&) = delete;
        Window& operator=(const Window&) = delete;

        bool Create(const char* title, int logicalWidth, int logicalHeight, NriGraphicsAPI api)
        {
            Destroy();
            m_Api = api;
            m_Window = SDL_CreateWindow(title, logicalWidth, logicalHeight, WindowFlagsForAPI(api));
            if (!m_Window)
            {
                std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
                return false;
            }
            GetPixelSize(m_PixelWidth, m_PixelHeight);
            m_NativeHandle = BuildNativeHandle();
            return true;
        }

        // Call AFTER nri::Device has been destroyed so CAMetalLayer / HWND outlive the swapchain and device.
        void Destroy()
        {
#ifdef __APPLE__
            if (m_MetalView)
            {
                SDL_Metal_DestroyView(m_MetalView);
                m_MetalView = nullptr;
            }
#endif
            if (m_Window)
            {
                SDL_DestroyWindow(m_Window);
                m_Window = nullptr;
            }
            m_NativeHandle = {};
            m_PixelWidth = 0;
            m_PixelHeight = 0;
        }

        void GetPixelSize(int& outWidth, int& outHeight) const
        {
            if (m_Window)
                SDL_GetWindowSizeInPixels(m_Window, &outWidth, &outHeight);
            else
                outWidth = outHeight = 0;
        }

        void RefreshPixelSize()
        {
            GetPixelSize(m_PixelWidth, m_PixelHeight);
        }

        void SetLogicalSize(int logicalWidth, int logicalHeight)
        {
            if (m_Window)
            {
                SDL_SetWindowSize(m_Window, logicalWidth, logicalHeight);
                RefreshPixelSize();
            }
        }

        void SetTitle(const char* title)
        {
            if (m_Window)
                SDL_SetWindowTitle(m_Window, title);
        }

        bool IsMinimized() const
        {
            return m_Window && (SDL_GetWindowFlags(m_Window) & SDL_WINDOW_MINIMIZED) != 0;
        }

        SDL_WindowID Id() const { return m_Window ? SDL_GetWindowID(m_Window) : 0; }
        SDL_Window* Handle() const { return m_Window; }
        const nri::NativeWindowHandle& NativeHandle() const { return m_NativeHandle; }
        int PixelWidth() const { return m_PixelWidth; }
        int PixelHeight() const { return m_PixelHeight; }
        explicit operator bool() const { return m_Window != nullptr; }

    private:
        nri::NativeWindowHandle BuildNativeHandle()
        {
            nri::NativeWindowHandle handle{};
            if (!m_Window)
                return handle;
#ifdef _WIN32
            handle.type = NRI_WINDOW_SYSTEM_WIN32;
            handle.hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(m_Window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#elif defined(__APPLE__)
            if (m_Api == NRI_GRAPHICS_API_METAL)
            {
                m_MetalView = SDL_Metal_CreateView(m_Window);
                handle.type = NRI_WINDOW_SYSTEM_METAL;
                handle.hwnd = m_MetalView ? SDL_Metal_GetLayer(m_MetalView) : nullptr;
            }
#endif
            return handle;
        }

        SDL_Window* m_Window = nullptr;
#ifdef __APPLE__
        SDL_MetalView m_MetalView = nullptr;
#endif
        NriGraphicsAPI m_Api = NRI_GRAPHICS_API_NONE;
        nri::NativeWindowHandle m_NativeHandle{};
        int m_PixelWidth = 0;
        int m_PixelHeight = 0;
    };
}
