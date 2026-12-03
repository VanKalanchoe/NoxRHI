#pragma once
// GPU crash diagnostics shared by the backends (docs: README "Debugging a GPU crash").
#include <atomic>
#include <exception>

namespace NRI
{
    // Called with every exception the C interface turns into an error result, after it is logged. DeviceVK registers one while its
    // diagnostics are on: a vk::DeviceLostError makes it print the GPU crash report once (checkpoints per queue, the device fault).
    using ExceptionObserver = void (*)(const std::exception&);
    inline std::atomic<ExceptionObserver> g_exceptionObserver{ nullptr };
}
