#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include "Device.h"
#include "../Extensions/ShaderCompiler/ShaderCompiler.h"
#include "../Extensions/Imgui/ImguiExtension.h"
#include "../Extensions/Upscaler/UpscalerExtension.h"
#include "../Extensions/Denoiser/DenoiserExtension.h"

struct NriTimelineSemaphore_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::TimelineSemaphore> impl;
    bool borrowed = false;
};

struct NriDevice_T
{
    std::shared_ptr<NRI::Device> impl;
    std::mutex sparseMutex;
    NriTimelineSemaphore_T borrowedSparseSemaphore{};
};

struct NriSwapchain_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::Swapchain> impl;
};

struct NriPipeline_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::Pipeline> impl;
    std::atomic<bool> failureLogged{ false }; // (a pipeline that did not build is reported once, not at every bind)
    std::once_flag errorOnce;                 // nriGetPipelineError: the error text, read once
    std::string errorText;
};

struct NriCommandAllocator_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::CommandAllocator> impl;
};

struct NriCommandBuffer_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::CommandAllocator> allocator;
    std::shared_ptr<NRI::CommandBuffer> impl;
    // The pipeline bound last did not build (nriCmdBindPipeline): the draws, dispatches and ray traces until the next bind are
    // skipped, like Unreal skips a draw whose pipeline state could not be created.
    bool skipWork = false;
};

struct NriTexture_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::Texture2D> impl;
};

struct NriBuffer_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::Buffer> impl;
};

struct NriDescriptorHeap_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::DescriptorHeap> impl;
};

struct NriAccelerationStructure_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::AccelerationStructure> impl;
};

struct NriQueryPool_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::QueryPool> impl;
};

struct NriGpuProfiler_T
{
    std::shared_ptr<NRI::Device> device;
    std::shared_ptr<NRI::GpuProfiler> impl;
};

struct NriShaderCompiler_T
{
    std::unique_ptr<NRI::ShaderCompiler> impl;
};

struct NriImgui_T
{
    std::shared_ptr<NRI::Device> device;
    std::unique_ptr<NRI::ImguiExtension> impl;
};

struct NriUpscaler_T
{
    std::shared_ptr<NRI::Device> device;
    std::unique_ptr<NRI::UpscalerExtension> impl;
};

struct NriDenoiser_T
{
    std::shared_ptr<NRI::Device> device;
    std::unique_ptr<NRI::DenoiserExtension> impl;
};
