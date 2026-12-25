#include "DeviceVK.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "../Log.h"
#include "../Diagnostics.h"
#include "../../Extensions/ShaderCompiler/ShaderCompiler.h"
#include "../../Extensions/Upscaler/StreamlineContext.h"
#include "SwapchainVK.h"
#include "PipelineVK.h"
#include "CommandAllocatorVK.h"
#include "CommandBufferVK.h"
#include "TextureVK.h"
#include "BufferVK.h"
#include "DescriptorHeapVK.h"
#include "AccelerationStructureVK.h"
#include "GpuProfilerVK.h"
#include "MemoryAllocatorVK.h"
#include "TimelineSemaphoreVK.h"
#include "QueryPoolVK.h"

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace NRI
{
    static const std::vector<const char*> kRequiredDeviceExtensions =
    {
        vk::KHRSwapchainExtensionName,
        vk::KHRUnifiedImageLayoutsExtensionName,
        vk::KHRBufferDeviceAddressExtensionName,

        // Descriptorheap + untyped Pointer
        vk::EXTDescriptorHeapExtensionName,
        vk::KHRMaintenance5ExtensionName,
        vk::KHRShaderUntypedPointersExtensionName,
        vk::KHRShaderNonSemanticInfoExtensionName,

        // Shader Objects
        vk::EXTShaderObjectExtensionName,
        vk::EXTExtendedDynamicState3ExtensionName,
        vk::EXTVertexInputDynamicStateExtensionName,

        // Task + Mesh Shader
        vk::EXTMeshShaderExtensionName,

        // Hardware Ray Tracing
        vk::KHRAccelerationStructureExtensionName,
        vk::KHRRayQueryExtensionName,
        vk::KHRDeferredHostOperationsExtensionName,
        vk::KHRRayTracingPipelineExtensionName,
    };

    static const std::vector<const char*> kOptionalDeviceExtensions =
    {
        vk::KHRPushDescriptorExtensionName,
        vk::KHRComputeShaderDerivativesExtensionName,
        "VK_NVX_binary_import",
        "VK_NVX_image_view_handle",
    };

    // Factory
    std::unique_ptr<Swapchain> DeviceVK::createSwapchain(const SwapchainDesc& desc)
    {
        return std::make_unique<SwapchainVK>(*this, desc);
    }

    void DeviceVK::finishPipelineBuilds()
    {
        const auto started = std::chrono::steady_clock::now();
        const PipelineVK::BuildStats stats = PipelineVK::FinishPendingBuilds();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (stats.Parallel + stats.Compiled + stats.Failed > 0)
            NRI_LOG_INFO("Pipelines: {} built in parallel from the cache, {} compiled in parallel, {} failed (waited {:.0f} ms for them)",
                         stats.Parallel, stats.Compiled, stats.Failed, ms);
    }

    std::unique_ptr<Pipeline> DeviceVK::createPipeline(const PipelineDesc& desc, ShaderCompiler& compiler)
    {
        auto pipeline = std::make_unique<PipelineVK>(*this, desc, compiler);
        if (ShaderProgress* progress = GetShaderProgress(); progress && progress->OnPipelineCreated && !pipeline->isBuiltOnPool())
            progress->OnPipelineCreated();
        return pipeline;
    }

    void DeviceVK::precompileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler)
    {
        if (isShaderObjectExtensionEnabled())
            PipelineVK::PrecompileModules(sources, compiler, m_shaderCacheDir);
    }

    bool DeviceVK::compileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler)
    {
        return PipelineVK::CompileModulesNow(sources, compiler, m_shaderCacheDir);
    }

    std::unique_ptr<CommandAllocator> DeviceVK::createCommandAllocator(CommandBufferReset resetMode, QueueType queue)
    {
        return std::make_unique<CommandAllocatorVK>(*this, resetMode, getQueueFamily(queue));
    }

    std::unique_ptr<TimelineSemaphore> DeviceVK::createTimelineSemaphore(uint64_t initialValue)
    {
        return std::make_unique<TimelineSemaphoreVK>(*this, initialValue);
    }

    std::unique_ptr<Texture2D> DeviceVK::createTexture(const TextureDesc& desc)
    {
        return std::make_unique<TextureVK>(*this, desc);
    }

    std::unique_ptr<Buffer> DeviceVK::createBuffer(const BufferDesc& desc)
    {
        return std::make_unique<BufferVK>(*this, desc);
    }

    std::unique_ptr<DescriptorHeap> DeviceVK::createDescriptorHeap(const DescriptorHeapDesc& desc)
    {
        return std::make_unique<DescriptorHeapVK>(*this, desc);
    }

    AccelerationStructureBuildSizes DeviceVK::getAccelerationStructureBuildSizes(const AccelerationStructureBuildDesc& desc)
    {
        const vk::BuildAccelerationStructureFlagsKHR vkFlags = toVkBuildFlags(desc.flags);

        if (desc.type == AccelerationStructureType::BottomLevel)
        {
            std::vector<vk::AccelerationStructureGeometryKHR> geometries;
            geometries.reserve(desc.triangles.size());
            std::vector<uint32_t> maxPrimitiveCounts;
            maxPrimitiveCounts.reserve(desc.triangles.size());

            for (const auto& tri : desc.triangles)
            {
                vk::AccelerationStructureGeometryTrianglesDataKHR trianglesData{
                    .vertexFormat = vk::Format::eR32G32B32Sfloat,
                    .vertexData = tri.vertexBufferAddress,
                    .vertexStride = tri.vertexStride,
                    .maxVertex = tri.maxVertex,
                    .indexType = vk::IndexType::eUint32,
                    .indexData = tri.indexBufferAddress
                };

                vk::AccelerationStructureGeometryKHR geometry{
                    .geometryType = vk::GeometryTypeKHR::eTriangles,
                    .geometry = trianglesData,
                    .flags = tri.isOpaque ? vk::GeometryFlagBitsKHR::eOpaque : vk::GeometryFlagsKHR{}
                };

                geometries.push_back(geometry);
                maxPrimitiveCounts.push_back(tri.primitiveCount);
            }
            for (const AccelerationStructureAabbsDesc& boxes : desc.aabbs)
            {
                geometries.push_back(vk::AccelerationStructureGeometryKHR{
                    .geometryType = vk::GeometryTypeKHR::eAabbs,
                    .geometry = vk::AccelerationStructureGeometryAabbsDataKHR{ .data = boxes.aabbBufferAddress, .stride = boxes.stride },
                    .flags = boxes.isOpaque ? vk::GeometryFlagBitsKHR::eOpaque : vk::GeometryFlagsKHR{}
                });
                maxPrimitiveCounts.push_back(boxes.primitiveCount);
            }

            vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
                .type = vk::AccelerationStructureTypeKHR::eBottomLevel,
                .flags = vkFlags,
                .mode = vk::BuildAccelerationStructureModeKHR::eBuild,
                .geometryCount = static_cast<uint32_t>(geometries.size()),
                .pGeometries = geometries.data()
            };

            vk::AccelerationStructureBuildSizesInfoKHR vkSizes = m_device.getAccelerationStructureBuildSizesKHR(
                vk::AccelerationStructureBuildTypeKHR::eDevice,
                buildInfo,
                maxPrimitiveCounts
            );

            return AccelerationStructureBuildSizes{
                .accelerationStructureSize = vkSizes.accelerationStructureSize,
                .buildScratchSize = vkSizes.buildScratchSize,
                .updateScratchSize = vkSizes.updateScratchSize
            };
        }
        else
        {
            vk::AccelerationStructureGeometryInstancesDataKHR instancesData{
                .arrayOfPointers = vk::False,
                .data = desc.instances.instanceBufferAddress
            };

            vk::AccelerationStructureGeometryKHR geometry{
                .geometryType = vk::GeometryTypeKHR::eInstances,
                .geometry = instancesData
            };

            vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
                .type = vk::AccelerationStructureTypeKHR::eTopLevel,
                .flags = vkFlags,
                .mode = vk::BuildAccelerationStructureModeKHR::eBuild,
                .geometryCount = 1,
                .pGeometries = &geometry
            };

            vk::AccelerationStructureBuildSizesInfoKHR vkSizes = m_device.getAccelerationStructureBuildSizesKHR(
                vk::AccelerationStructureBuildTypeKHR::eDevice,
                buildInfo,
                { desc.instances.instanceCount }
            );

            return AccelerationStructureBuildSizes{
                .accelerationStructureSize = vkSizes.accelerationStructureSize,
                .buildScratchSize = vkSizes.buildScratchSize,
                .updateScratchSize = vkSizes.updateScratchSize
            };
        }
    }

    std::unique_ptr<AccelerationStructure> DeviceVK::createAccelerationStructure(const AccelerationStructureDesc& desc)
    {
        return std::make_unique<AccelerationStructureVK>(*this, desc);
    }

    std::unique_ptr<QueryPool> DeviceVK::createQueryPool(const QueryPoolDesc& desc)
    {
        return std::make_unique<QueryPoolVK>(*this, desc);
    }

    std::unique_ptr<GpuProfiler> DeviceVK::createGpuProfiler(uint32_t framesInFlight)
    {
        return std::make_unique<GpuProfilerVK>(*this, framesInFlight);
    }

    bool DeviceVK::updateSparseBuffer(Buffer& buffer, std::span<const SparsePageRange> commits, std::span<const SparsePageRange> releases)
    {
        if (!m_sparseQueue)
            return false;
        freeRetiredSparseMemory();
        m_sparseBindScratch.clear();
        std::vector<vma::raii::Allocation> retired;
        auto& vkBuffer = static_cast<BufferVK&>(buffer);
        if (!vkBuffer.prepareSparseBinds(commits, releases, m_sparseBindScratch, retired))
            return false;
        if (m_sparseBindScratch.empty())
            return true;

        const vk::Semaphore semaphore = *static_cast<TimelineSemaphoreVK*>(m_sparseTimeline.get())->getNativeSemaphore();
        const uint64_t waitValue = m_sparseValue;
        const uint64_t signalValue = m_sparseValue + 1;
        const vk::TimelineSemaphoreSubmitInfo timeline{
            .waitSemaphoreValueCount = 1,
            .pWaitSemaphoreValues = &waitValue,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = &signalValue
        };
        const vk::SparseBufferMemoryBindInfo bufferBinds{
            .buffer = *vkBuffer.getNativeBuffer(),
            .bindCount = static_cast<uint32_t>(m_sparseBindScratch.size()),
            .pBinds = m_sparseBindScratch.data()
        };
        const vk::BindSparseInfo bindInfo{
            .pNext = &timeline,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &semaphore,
            .bufferBindCount = 1,
            .pBufferBinds = &bufferBinds,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &semaphore
        };
        {
            const QueueType sparseQueueType = (m_sparseQueue == &m_transferQueue) ? QueueType::Transfer : QueueType::Graphics;
            std::lock_guard sparseLock(m_sparseMutex);
            std::lock_guard queueLock(m_queueMutexes[static_cast<size_t>(sparseQueueType)]);
            m_sparseQueue->bindSparse(bindInfo, nullptr);
            m_sparseValue = signalValue;
            if (!retired.empty())
                m_sparseRetired.emplace_back(std::move(retired), signalValue);
        }
        return true;
    }

    void DeviceVK::freeRetiredSparseMemory()
    {
        if (m_sparseRetired.empty())
            return;
        const uint64_t completed = m_sparseTimeline->getValue();
        std::erase_if(m_sparseRetired, [completed](const std::pair<std::vector<vma::raii::Allocation>, uint64_t>& retired)
        {
            return retired.second <= completed;
        });
    }

    void DeviceVK::beginFrame(uint32_t frameNumber)
    {
        m_allocator->setCurrentFrameIndex(frameNumber);
        freeRetiredSparseMemory();
        collectDeferredDeletions();
        if (m_streamline)
            m_streamline->beginFrame(frameNumber);
    }

    void DeviceVK::getMemoryStats(std::vector<MemoryHeapStats>& outHeaps) const
    {
        m_allocator->getHeapStats(outHeaps);
    }

    QueueTimelineValues DeviceVK::getSubmittedTimelineValues() const
    {
        return {
            m_submittedValues[static_cast<size_t>(QueueType::Graphics)].load(std::memory_order_relaxed),
            m_submittedValues[static_cast<size_t>(QueueType::Transfer)].load(std::memory_order_relaxed),
            m_submittedValues[static_cast<size_t>(QueueType::Compute)].load(std::memory_order_relaxed)
        };
    }

    QueueTimelineValues DeviceVK::getCompletedTimelineValues() const
    {
        QueueTimelineValues completed{};
        if (*m_retirementSemaphores[0])
            completed.graphics = m_retirementSemaphores[0].getCounterValue();
        if (*m_retirementSemaphores[1])
            completed.transfer = m_retirementSemaphores[1].getCounterValue();
        if (*m_retirementSemaphores[2])
            completed.compute = m_retirementSemaphores[2].getCounterValue();
        return completed;
    }

    DeviceVK::DeviceVK(const DeviceInitDesc& desc)
        : m_validationEnabled(desc.enableValidation),
          m_shaderCacheDir(desc.shaderCacheDir.empty() ? "shader_cache" : desc.shaderCacheDir)
    {
        initVulkan(desc);
        m_allocator = std::make_unique<MemoryAllocatorVK>(*this);
        m_deviceInitialized = true;
    }

    DeviceVK::~DeviceVK()
    {
        shutdown();
        m_sparseRetired.clear();
        m_allocator.reset();
    }

    void DeviceVK::shutdown()
    {
        if (m_shuttingDown)
            return;
        if (s_diagnosticsDevice.load() == this)
        {
            g_exceptionObserver.store(nullptr);
            s_diagnosticsDevice.store(nullptr);
        }
        if (*m_device)
        {
            try { m_device.waitIdle(); } catch (...) {}
        }
        m_shuttingDown = true;
        drainDeferredDeletions();
        m_sparseRetired.clear();
        if (m_streamline)
        {
            m_streamline->shutdown();
            m_streamline.reset();
        }
        m_deviceInitialized = false;
    }

    const StreamlineVulkanHooks* DeviceVK::getStreamlineVulkanHooks() const
    {
        return m_streamline ? m_streamline->getVulkanHooks() : nullptr;
    }

    void DeviceVK::initVulkan(const DeviceInitDesc& desc)
    {
        m_headless = (desc.window.type == WindowSystemType::Headless);

        DeviceInitDesc effectiveDesc = desc;
        if (desc.enableStreamline)
        {
            m_streamline = std::make_unique<StreamlineContext>();
            if (m_streamline->initBeforeDevice(GraphicsAPI::Vulkan, desc))
            {
                m_streamline->getRequiredVulkanExtensions(effectiveDesc.extraInstanceExtensions,
                                                          effectiveDesc.extraDeviceExtensions);
            }
        }

        createInstance(effectiveDesc);
        setupDebugMessenger();
        createSurface(effectiveDesc.window);
        pickPhysicalDevice();
        m_msaaSamples = getMaxUsableSampleCount();
        createLogicalDevice(effectiveDesc);
        initDeviceCapabilities();

        if (m_streamline && m_streamline->isInitialized())
        {
            m_streamline->registerVulkanDevice(static_cast<VkInstance>(*m_instance),
                                               static_cast<VkPhysicalDevice>(*m_physicalDevice),
                                               static_cast<VkDevice>(*m_device),
                                               m_queueIndex, 0,
                                               hasAsyncComputeQueue() ? m_computeQueueIndex : m_queueIndex, 0);
        }
    }

    void DeviceVK::createInstance(const DeviceInitDesc& desc)
    {
        constexpr vk::ApplicationInfo appInfo{
            .pApplicationName = "NoxRHI Application",
            .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
            .pEngineName = "NoxRHI",
            .engineVersion = VK_MAKE_VERSION(1, 0, 0),
            .apiVersion = vk::ApiVersion14
        };

        std::vector<char const*> requiredLayers;
        if (m_validationEnabled)
        {
            requiredLayers.assign(validationLayers.begin(), validationLayers.end());
        }

        auto layerProperties = m_context.enumerateInstanceLayerProperties();
        auto unsupportedLayerIt = std::ranges::find_if(requiredLayers,
                                                       [&layerProperties](auto const& requiredLayer)
                                                       {
                                                           return std::ranges::none_of(layerProperties,
                                                                                       [requiredLayer](auto const& layerProperty) { return strcmp(layerProperty.layerName, requiredLayer) == 0; });
                                                       });
        if (unsupportedLayerIt != requiredLayers.end())
        {
            NRI_LOG_WARN("Requested Vulkan validation layer '{}' is not available; continuing without it.", *unsupportedLayerIt);
            requiredLayers.clear();
            m_validationEnabled = false;
        }

        auto requiredExtensions = getRequiredInstanceExtensions(desc);
        auto extensionProperties = m_context.enumerateInstanceExtensionProperties();
        auto unsupportedPropertyIt =
            std::ranges::find_if(requiredExtensions,
                                 [&extensionProperties](auto const& requiredExtension)
                                 {
                                     return std::ranges::none_of(extensionProperties,
                                                                 [requiredExtension](auto const& extensionProperty) { return strcmp(extensionProperty.extensionName, requiredExtension) == 0; });
                                 });
        if (unsupportedPropertyIt != requiredExtensions.end())
        {
            throw std::runtime_error("Required Vulkan instance extension not supported: " + std::string(*unsupportedPropertyIt));
        }

        m_debugUtilsEnabled = m_validationEnabled;
        if (!m_debugUtilsEnabled &&
            std::ranges::any_of(extensionProperties, [](const auto& property) { return strcmp(property.extensionName, vk::EXTDebugUtilsExtensionName) == 0; }))
        {
            requiredExtensions.push_back(vk::EXTDebugUtilsExtensionName);
            m_debugUtilsEnabled = true;
        }

        // With validation on, more of the validation layer's checks (VK_EXT_validation_features), each by an environment variable:
        // NOXRHI_VK_SYNC_VALIDATION=1 -- synchronization validation: missing or wrong barriers between passes, and between NoxRHI's
        //   work and an extension's (NRD, Streamline). Slow; for hunting a hazard.
        // NOXRHI_VK_GPU_VALIDATION=1 -- GPU-assisted validation: out-of-bounds buffer device address reads and writes, bad descriptor
        //   indexes, reported as validation errors with the shader and the instruction (instead of a lost device). Slow.
        // NOXRHI_VK_DEBUG_PRINTF=1 -- printf() in shaders (Slang's printf) is printed in the log. (Not together with GPU validation.)
        std::vector<vk::ValidationFeatureEnableEXT> validationEnables;
        auto envOn = [](const char* name) { const char* env = std::getenv(name); return env && env[0] == '1'; };
        const bool wantSync = envOn("NOXRHI_VK_SYNC_VALIDATION");
        const bool wantGpu = envOn("NOXRHI_VK_GPU_VALIDATION");
        const bool wantPrintf = envOn("NOXRHI_VK_DEBUG_PRINTF");
        if (wantSync || wantGpu || wantPrintf)
        {
            const auto layerExtensions = m_validationEnabled ? m_context.enumerateInstanceExtensionProperties(std::string(validationLayers.front()))
                                                             : std::vector<vk::ExtensionProperties>{};
            if (std::ranges::any_of(layerExtensions, [](const auto& e) { return strcmp(e.extensionName, vk::EXTValidationFeaturesExtensionName) == 0; }))
            {
                requiredExtensions.push_back(vk::EXTValidationFeaturesExtensionName);
                if (wantSync)
                    validationEnables.push_back(vk::ValidationFeatureEnableEXT::eSynchronizationValidation);
                if (wantGpu)
                {
                    validationEnables.push_back(vk::ValidationFeatureEnableEXT::eGpuAssisted);
                    validationEnables.push_back(vk::ValidationFeatureEnableEXT::eGpuAssistedReserveBindingSlot);
                }
                else if (wantPrintf)
                {
                    validationEnables.push_back(vk::ValidationFeatureEnableEXT::eDebugPrintf);
                    m_debugPrintfEnabled = true;
                }
                if (wantGpu && wantPrintf)
                    NRI_LOG_WARN("NOXRHI_VK_DEBUG_PRINTF is ignored while NOXRHI_VK_GPU_VALIDATION is on (the layer runs one of them).");
            }
            else
                NRI_LOG_WARN("NOXRHI_VK_SYNC_VALIDATION / GPU_VALIDATION / DEBUG_PRINTF: need the validation layer (a Debug build, the Vulkan SDK "
                             "installed); not enabled.");
        }
        const bool syncValidationOn = std::ranges::find(validationEnables, vk::ValidationFeatureEnableEXT::eSynchronizationValidation) != validationEnables.end();
        vk::ValidationFeaturesEXT validationFeatures{ .enabledValidationFeatureCount = static_cast<uint32_t>(validationEnables.size()),
                                                      .pEnabledValidationFeatures = validationEnables.data() };

        vk::InstanceCreateInfo createInfo
        {
            .pNext = validationEnables.empty() ? nullptr : &validationFeatures,
            .pApplicationInfo = &appInfo,
            .enabledLayerCount = static_cast<uint32_t>(requiredLayers.size()),
            .ppEnabledLayerNames = requiredLayers.data(),
            .enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size()),
            .ppEnabledExtensionNames = requiredExtensions.data()
        };
        m_instance = vk::raii::Instance(m_context, createInfo);
        if (syncValidationOn)
            NRI_LOG_WARN("Vulkan synchronization validation on (NOXRHI_VK_SYNC_VALIDATION=1): hazards are reported as validation errors.");
        for (const vk::ValidationFeatureEnableEXT enable : validationEnables)
        {
            if (enable == vk::ValidationFeatureEnableEXT::eGpuAssisted)
                NRI_LOG_WARN("Vulkan GPU-assisted validation on (NOXRHI_VK_GPU_VALIDATION=1): out-of-bounds buffer accesses are reported as validation errors.");
            if (enable == vk::ValidationFeatureEnableEXT::eDebugPrintf)
                NRI_LOG_WARN("Vulkan shader printf on (NOXRHI_VK_DEBUG_PRINTF=1): printf() in shaders goes to the log.");
        }
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*m_instance, vkGetInstanceProcAddr);
    }

    void DeviceVK::setupDebugMessenger()
    {
        if (!m_validationEnabled)
            return;

        vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
        if (m_debugPrintfEnabled) // (shader printf arrives as info messages)
            severityFlags |= vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo;
        vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(
            vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);
        vk::DebugUtilsMessengerCreateInfoEXT debugUtilsMessengerCreateInfoEXT{
            .messageSeverity = severityFlags,
            .messageType = messageTypeFlags,
            .pfnUserCallback = &debugCallback
        };
        m_debugMessenger = m_instance.createDebugUtilsMessengerEXT(debugUtilsMessengerCreateInfoEXT);
    }

    void DeviceVK::createSurface(const NativeWindowHandle& window)
    {
        if (window.vkSurface != 0)
        {
            m_externalSurface = reinterpret_cast<VkSurfaceKHR>(window.vkSurface);
            return;
        }
        if (window.type == WindowSystemType::Headless || window.hwnd == nullptr)
        {
            return;
        }
#ifdef _WIN32
        HINSTANCE hinst = window.hinstance
            ? static_cast<HINSTANCE>(window.hinstance)
            : GetModuleHandleW(nullptr);
        vk::Win32SurfaceCreateInfoKHR createInfo{
            .hinstance = hinst,
            .hwnd = static_cast<HWND>(window.hwnd)
        };
        m_surface = m_instance.createWin32SurfaceKHR(createInfo);
#else
        throw std::runtime_error("Native window surface creation requires vkSurface on non-Windows platforms.");
#endif
    }

    bool DeviceVK::isDeviceSuitable(vk::raii::PhysicalDevice const& physicalDevice)
    {
        bool supportsVulkan1_3 = physicalDevice.getProperties().apiVersion >= vk::ApiVersion13;

        auto queueFamilies = physicalDevice.getQueueFamilyProperties();
        bool supportsGraphics = std::ranges::any_of(queueFamilies, [](auto const& qfp) { return !!(qfp.queueFlags & vk::QueueFlagBits::eGraphics); });

        auto availableDeviceExtensions = physicalDevice.enumerateDeviceExtensionProperties();
        bool supportsAllRequiredExtensions =
            std::ranges::all_of(kRequiredDeviceExtensions,
                                [&](auto const& requiredDeviceExtension)
                                {
                                    if (m_headless && strcmp(requiredDeviceExtension, vk::KHRSwapchainExtensionName) == 0)
                                        return true;
                                    return std::ranges::any_of(availableDeviceExtensions,
                                                               [requiredDeviceExtension](auto const& availableDeviceExtension)
                                                               {
                                                                   return strcmp(availableDeviceExtension.extensionName, requiredDeviceExtension) == 0;
                                                               });
                                });

        auto features = physicalDevice.template getFeatures2<vk::PhysicalDeviceFeatures2,
                                                             vk::PhysicalDeviceVulkan11Features,
                                                             vk::PhysicalDeviceVulkan13Features,
                                                             vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
                                                             vk::PhysicalDeviceMeshShaderFeaturesEXT,
                                                             vk::PhysicalDeviceAccelerationStructureFeaturesKHR,
                                                             vk::PhysicalDeviceRayQueryFeaturesKHR,
                                                             vk::PhysicalDeviceRayTracingPipelineFeaturesKHR>();
        bool supportsRequiredFeatures = features.template get<vk::PhysicalDeviceFeatures2>().features.samplerAnisotropy &&
            features.template get<vk::PhysicalDeviceFeatures2>().features.geometryShader &&
            features.template get<vk::PhysicalDeviceVulkan11Features>().shaderDrawParameters &&
            features.template get<vk::PhysicalDeviceVulkan13Features>().dynamicRendering &&
            features.template get<vk::PhysicalDeviceVulkan13Features>().synchronization2 &&
            features.template get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>().extendedDynamicState &&
            features.template get<vk::PhysicalDeviceMeshShaderFeaturesEXT>().meshShader &&
            features.template get<vk::PhysicalDeviceAccelerationStructureFeaturesKHR>().accelerationStructure &&
            features.template get<vk::PhysicalDeviceRayQueryFeaturesKHR>().rayQuery &&
            features.template get<vk::PhysicalDeviceRayTracingPipelineFeaturesKHR>().rayTracingPipeline;

        return supportsVulkan1_3 && supportsGraphics && supportsAllRequiredExtensions && supportsRequiredFeatures;
    }

    void DeviceVK::pickPhysicalDevice()
    {
        std::vector<vk::raii::PhysicalDevice> physicalDevices = m_instance.enumeratePhysicalDevices();
        const vk::raii::PhysicalDevice* best = nullptr;
        uint64_t bestScore = 0;
        for (const auto& pd : physicalDevices)
        {
            if (!isDeviceSuitable(pd))
                continue;
            const auto props = pd.getProperties();
            const auto memProps = pd.getMemoryProperties();
            uint64_t deviceLocalMb = 0;
            for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i)
            {
                if (memProps.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
                    deviceLocalMb += memProps.memoryHeaps[i].size >> 20;
            }
            const uint64_t typeBonus = (props.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) ? (1ull << 40)
                                     : (props.deviceType == vk::PhysicalDeviceType::eIntegratedGpu) ? (1ull << 30) : 0ull;
            const uint64_t score = typeBonus + deviceLocalMb;
            if (!best || score > bestScore)
            {
                best = &pd;
                bestScore = score;
            }
        }
        if (!best)
        {
            throw std::runtime_error("failed to find a suitable GPU!");
        }
        m_physicalDevice = *best;
    }

    void DeviceVK::createLogicalDevice(const DeviceInitDesc& desc)
    {
        std::vector<vk::QueueFamilyProperties> queueFamilyProperties = m_physicalDevice.getQueueFamilyProperties();
        const vk::SurfaceKHR activeSurface = getActiveSurface();

        for (uint32_t qfpIndex = 0; qfpIndex < queueFamilyProperties.size(); qfpIndex++)
        {
            const bool graphicsCompute = (queueFamilyProperties[qfpIndex].queueFlags & vk::QueueFlagBits::eGraphics) &&
                                         (queueFamilyProperties[qfpIndex].queueFlags & vk::QueueFlagBits::eCompute);
            const bool presentOk = !activeSurface || m_physicalDevice.getSurfaceSupportKHR(qfpIndex, activeSurface);
            if (graphicsCompute && presentOk)
            {
                m_queueIndex = qfpIndex;
                break;
            }
        }
        if (m_queueIndex == ~0u)
        {
            throw std::runtime_error("Could not find a queue for graphics and present -> terminating");
        }

        m_transferQueueIndex = m_queueIndex;
        for (uint32_t qfpIndex = 0; qfpIndex < queueFamilyProperties.size(); qfpIndex++)
        {
            const vk::QueueFlags flags = queueFamilyProperties[qfpIndex].queueFlags;
            if ((flags & vk::QueueFlagBits::eTransfer) && !(flags & vk::QueueFlagBits::eGraphics) && !(flags & vk::QueueFlagBits::eCompute))
            {
                m_transferQueueIndex = qfpIndex;
                break;
            }
        }

        for (uint32_t qfpIndex = 0; qfpIndex < queueFamilyProperties.size(); qfpIndex++)
        {
            const vk::QueueFlags flags = queueFamilyProperties[qfpIndex].queueFlags;
            if ((flags & vk::QueueFlagBits::eCompute) && !(flags & vk::QueueFlagBits::eGraphics) && qfpIndex != m_transferQueueIndex)
            {
                m_computeQueueIndex = qfpIndex;
                break;
            }
        }

        m_sharedQueueFamilyCount = 0;
        for (uint32_t family : { m_queueIndex, m_transferQueueIndex, m_computeQueueIndex })
        {
            if (family != ~0u && std::find(m_sharedQueueFamilies.begin(), m_sharedQueueFamilies.begin() + m_sharedQueueFamilyCount, family) ==
                                     m_sharedQueueFamilies.begin() + m_sharedQueueFamilyCount)
                m_sharedQueueFamilies[m_sharedQueueFamilyCount++] = family;
        }

        {
            const vk::PhysicalDeviceFeatures supported = m_physicalDevice.getFeatures();
            const bool transferSparse = !!(queueFamilyProperties[m_transferQueueIndex].queueFlags & vk::QueueFlagBits::eSparseBinding);
            const bool graphicsSparse = !!(queueFamilyProperties[m_queueIndex].queueFlags & vk::QueueFlagBits::eSparseBinding);
            m_sparseFeatures = supported.sparseBinding && supported.sparseResidencyBuffer && (transferSparse || graphicsSparse);
        }

        auto features = m_physicalDevice.template getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceShaderObjectFeaturesEXT, vk::PhysicalDeviceMeshShaderFeaturesEXT>();
        m_shaderObjectsEnabled = features.template get<vk::PhysicalDeviceShaderObjectFeaturesEXT>().shaderObject;
        // NOXRHI_VK_SHADER_STATS=1: what the driver made of every shader (registers, instructions, spills), in the log. Only pipelines
        // report it, so they are built instead of shader objects.
        const char* shaderStatsEnv = std::getenv("NOXRHI_VK_SHADER_STATS");
        m_shaderStatsEnabled = shaderStatsEnv && shaderStatsEnv[0] == '1';
        if (m_shaderStatsEnabled)
            m_shaderObjectsEnabled = false;
        m_pipelineStatisticsEnabled = features.template get<vk::PhysicalDeviceFeatures2>().features.pipelineStatisticsQuery &&
                                      features.template get<vk::PhysicalDeviceMeshShaderFeaturesEXT>().meshShaderQueries;

        std::vector<const char*> enabledDeviceExtensions;
        const std::vector<vk::ExtensionProperties> availableDeviceExtensions = m_physicalDevice.enumerateDeviceExtensionProperties();
        auto isExtensionAvailable = [&availableDeviceExtensions](const char* name)
        {
            return std::ranges::any_of(availableDeviceExtensions, [name](const vk::ExtensionProperties& extension)
            {
                return strcmp(extension.extensionName, name) == 0;
            });
        };

        for (const char* reqExt : kRequiredDeviceExtensions)
        {
            if (m_headless && strcmp(reqExt, vk::KHRSwapchainExtensionName) == 0)
                continue;
            enabledDeviceExtensions.push_back(reqExt);
        }

        auto addIfNotPresent = [&enabledDeviceExtensions](const char* name)
        {
            if (std::ranges::none_of(enabledDeviceExtensions, [name](const char* existing) { return strcmp(existing, name) == 0; }))
                enabledDeviceExtensions.push_back(name);
        };

        for (const char* optExt : kOptionalDeviceExtensions)
        {
            if (isExtensionAvailable(optExt))
                addIfNotPresent(optExt);
        }
        for (const std::string& extraExt : desc.extraDeviceExtensions)
        {
            if (strcmp(extraExt.c_str(), VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == 0 ||
                strcmp(extraExt.c_str(), vk::KHRBufferDeviceAddressExtensionName) == 0)
            {
                continue;
            }
            if (m_headless && strcmp(extraExt.c_str(), vk::KHRSwapchainExtensionName) == 0)
                continue;
            if (isExtensionAvailable(extraExt.c_str()))
                addIfNotPresent(extraExt.c_str());
            else
                NRI_LOG_WARN("Requested extra Vulkan device extension '{}' is not supported by physical device.", extraExt);
        }

        const bool computeDerivativesEnabled = isExtensionAvailable(vk::KHRComputeShaderDerivativesExtensionName);

        m_memoryBudgetEnabled = isExtensionAvailable(vk::EXTMemoryBudgetExtensionName);
        if (m_memoryBudgetEnabled)
            addIfNotPresent(vk::EXTMemoryBudgetExtensionName);

#ifdef _WIN32
        constexpr vk::TimeDomainKHR hostTimeDomain = vk::TimeDomainKHR::eQueryPerformanceCounter;
#else
        constexpr vk::TimeDomainKHR hostTimeDomain = vk::TimeDomainKHR::eClockMonotonic;
#endif
        const bool calibratedKHR = isExtensionAvailable(vk::KHRCalibratedTimestampsExtensionName);
        if (calibratedKHR || isExtensionAvailable(vk::EXTCalibratedTimestampsExtensionName))
        {
            const std::vector<vk::TimeDomainKHR> domains = calibratedKHR ? m_physicalDevice.getCalibrateableTimeDomainsKHR()
                                                                          : m_physicalDevice.getCalibrateableTimeDomainsEXT();
            if (std::ranges::find(domains, vk::TimeDomainKHR::eDevice) != domains.end() &&
                std::ranges::find(domains, hostTimeDomain) != domains.end())
            {
                m_calibratedTimestamps = calibratedKHR ? CalibratedTimestamps::KHR : CalibratedTimestamps::EXT;
                m_hostTimeDomain = hostTimeDomain;
                addIfNotPresent(calibratedKHR ? vk::KHRCalibratedTimestampsExtensionName : vk::EXTCalibratedTimestampsExtensionName);
            }
        }

        vk::StructureChain<vk::PhysicalDeviceFeatures2,
                           vk::PhysicalDeviceVulkan11Features,
                           vk::PhysicalDeviceVulkan12Features,
                           vk::PhysicalDeviceVulkan13Features,
                           vk::PhysicalDeviceShaderObjectFeaturesEXT,
                           vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
                           vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
                           vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT,
                           vk::PhysicalDeviceDescriptorHeapFeaturesEXT,
                           vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR,
                           vk::PhysicalDeviceMaintenance5FeaturesKHR,
                           vk::PhysicalDeviceMeshShaderFeaturesEXT,
                           vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR,
                           vk::PhysicalDeviceAccelerationStructureFeaturesKHR,
                           vk::PhysicalDeviceRayQueryFeaturesKHR,
                           vk::PhysicalDeviceRayTracingPipelineFeaturesKHR,
                           vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR
            >
            featureChain = {
                {
                    .features = {
                        .geometryShader = true,
                        .tessellationShader = true,
                        .sampleRateShading = true,
                        .multiDrawIndirect = true,
                        .depthClamp = true,
                        .depthBiasClamp = true,
                        .fillModeNonSolid = true,
                        .wideLines = true,
                        .samplerAnisotropy = true,
                        .pipelineStatisticsQuery = m_pipelineStatisticsEnabled,
                        .shaderInt64 = true,
                        .shaderInt16 = true,
                        .sparseBinding = m_sparseFeatures,
                        .sparseResidencyBuffer = m_sparseFeatures,
                    }
                },
                { .shaderDrawParameters = true },
                {
                    .drawIndirectCount = true,
                    .storageBuffer8BitAccess = true,
                    .shaderFloat16 = true,
                    .shaderInt8 = true,
                    .shaderSampledImageArrayNonUniformIndexing = true,
                    .shaderStorageBufferArrayNonUniformIndexing = true,
                    .descriptorBindingUniformBufferUpdateAfterBind = true,
                    .descriptorBindingSampledImageUpdateAfterBind = true,
                    .descriptorBindingStorageImageUpdateAfterBind = true,
                    .descriptorBindingStorageBufferUpdateAfterBind = true,
                    .descriptorBindingUpdateUnusedWhilePending = true,
                    .descriptorBindingPartiallyBound = true,
                    .descriptorBindingVariableDescriptorCount = true,
                    .runtimeDescriptorArray = true,
                    .scalarBlockLayout = true,
                    .hostQueryReset = true,
                    .timelineSemaphore = true,
                    .bufferDeviceAddress = true
                },
                {
                    .privateData = true,
                    .shaderDemoteToHelperInvocation = true,
                    .synchronization2 = true,
                    .dynamicRendering = true
                },
                { .shaderObject = m_shaderObjectsEnabled },
                { .extendedDynamicState = true },
                {
                    .extendedDynamicState3DepthClampEnable = vk::True,
                    .extendedDynamicState3PolygonMode = vk::True,
                    .extendedDynamicState3RasterizationSamples = vk::True,
                    .extendedDynamicState3SampleMask = vk::True,
                    .extendedDynamicState3AlphaToCoverageEnable = vk::True,
                    .extendedDynamicState3AlphaToOneEnable = vk::True,
                    .extendedDynamicState3LogicOpEnable = vk::True,
                    .extendedDynamicState3ColorBlendEnable = vk::True,
                    .extendedDynamicState3ColorBlendEquation = vk::True,
                    .extendedDynamicState3ColorWriteMask = vk::True
                },
                { .vertexInputDynamicState = true },
                { .descriptorHeap = true },
                { .shaderUntypedPointers = true },
                { .maintenance5 = true },
                { .taskShader = true, .meshShader = true, .meshShaderQueries = m_pipelineStatisticsEnabled },
                { .unifiedImageLayouts = true },
                { .accelerationStructure = true },
                { .rayQuery = true },
                { .rayTracingPipeline = true },
                { .computeDerivativeGroupQuads = computeDerivativesEnabled, .computeDerivativeGroupLinear = computeDerivativesEnabled }
            };

        if (!computeDerivativesEnabled)
            featureChain.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();

        // GPU crash diagnostics: with validation, or NOXRHI_VK_DIAGNOSTICS=1 in a build without it. A checkpoint at every debug label
        // (NVIDIA), the driver's own automatic checkpoints and resource tracking (NVIDIA's diagnostics config), the device fault (the
        // faulting addresses: VK_EXT_device_fault). On a lost device reportDeviceLost prints them.
        const char* diagnosticsEnv = std::getenv("NOXRHI_VK_DIAGNOSTICS");
        m_diagnosticsEnabled = m_validationEnabled || (diagnosticsEnv && diagnosticsEnv[0] == '1');
        vk::PhysicalDeviceFaultFeaturesEXT faultFeatures{};
        vk::DeviceDiagnosticsConfigCreateInfoNV diagnosticsConfig{
            // (Not the automatic checkpoints: they replace NoxRHI's own markers -- the pass and shader names -- with the driver's.)
            .flags = vk::DeviceDiagnosticsConfigFlagBitsNV::eEnableResourceTracking };
        bool diagnosticsConfigOn = false;
        if (m_diagnosticsEnabled)
        {
            if (isExtensionAvailable(vk::NVDeviceDiagnosticCheckpointsExtensionName))
            {
                addIfNotPresent(vk::NVDeviceDiagnosticCheckpointsExtensionName);
                m_checkpointsEnabled = true;
            }
            if (isExtensionAvailable(vk::NVDeviceDiagnosticsConfigExtensionName))
            {
                addIfNotPresent(vk::NVDeviceDiagnosticsConfigExtensionName);
                diagnosticsConfigOn = true;
            }
            if (isExtensionAvailable(vk::EXTDeviceFaultExtensionName))
            {
                const auto faultSupport = m_physicalDevice.template getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceFaultFeaturesEXT>();
                if (faultSupport.template get<vk::PhysicalDeviceFaultFeaturesEXT>().deviceFault)
                {
                    addIfNotPresent(vk::EXTDeviceFaultExtensionName);
                    faultFeatures.deviceFault = vk::True;
                    vk::PhysicalDeviceFeatures2& features2 = featureChain.get<vk::PhysicalDeviceFeatures2>();
                    faultFeatures.pNext = features2.pNext;
                    features2.pNext = &faultFeatures;
                    m_deviceFaultEnabled = true;
                }
            }
        }

        vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR executableFeatures{ .pipelineExecutableInfo = vk::True };
        if (m_shaderStatsEnabled && !isExtensionAvailable(vk::KHRPipelineExecutablePropertiesExtensionName))
        {
            m_shaderStatsEnabled = false;
            NRI_LOG_WARN("NOXRHI_VK_SHADER_STATS: the driver has no VK_KHR_pipeline_executable_properties.");
        }
        if (m_shaderStatsEnabled)
        {
            addIfNotPresent(vk::KHRPipelineExecutablePropertiesExtensionName);
            vk::PhysicalDeviceFeatures2& features2 = featureChain.get<vk::PhysicalDeviceFeatures2>();
            executableFeatures.pNext = features2.pNext;
            features2.pNext = &executableFeatures;
        }

        float queuePriority = 0.5f;
        std::array<vk::DeviceQueueCreateInfo, 3> deviceQueueCreateInfos{};
        for (uint32_t index = 0; index < m_sharedQueueFamilyCount; ++index)
            deviceQueueCreateInfos[index] = vk::DeviceQueueCreateInfo{
                .queueFamilyIndex = m_sharedQueueFamilies[index],
                .queueCount = 1,
                .pQueuePriorities = &queuePriority
            };

        diagnosticsConfig.pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>();
        vk::DeviceCreateInfo deviceCreateInfo{
            .pNext = diagnosticsConfigOn ? static_cast<const void*>(&diagnosticsConfig) : static_cast<const void*>(&featureChain.get<vk::PhysicalDeviceFeatures2>()),
            .queueCreateInfoCount = m_sharedQueueFamilyCount,
            .pQueueCreateInfos = deviceQueueCreateInfos.data(),
            .enabledExtensionCount = static_cast<uint32_t>(enabledDeviceExtensions.size()),
            .ppEnabledExtensionNames = enabledDeviceExtensions.data()
        };

        m_device = vk::raii::Device(m_physicalDevice, deviceCreateInfo);
        m_queue = vk::raii::Queue(m_device, m_queueIndex, 0);
        m_transferQueue = vk::raii::Queue(m_device, m_transferQueueIndex, 0);
        if (hasAsyncComputeQueue())
            m_computeQueue = vk::raii::Queue(m_device, m_computeQueueIndex, 0);
        m_submitFence = vk::raii::Fence(m_device, vk::FenceCreateInfo{});

        // Create internal retirement timeline semaphores for deferred deletion
        for (auto& sem : m_retirementSemaphores)
        {
            vk::SemaphoreTypeCreateInfo typeInfo{
                .semaphoreType = vk::SemaphoreType::eTimeline,
                .initialValue = 0
            };
            vk::SemaphoreCreateInfo semInfo{ .pNext = &typeInfo };
            sem = vk::raii::Semaphore(m_device, semInfo);
        }

        if (m_sparseFeatures)
            m_sparseQueue = (queueFamilyProperties[m_transferQueueIndex].queueFlags & vk::QueueFlagBits::eSparseBinding) ? &m_transferQueue : &m_queue;

        NRI_LOG_INFO("Transfer queue: {}", hasDedicatedTransferQueue() ? "dedicated family" : "graphics queue");
        NRI_LOG_INFO("Async compute queue: {}", hasAsyncComputeQueue() ? "compute-only family " + std::to_string(m_computeQueueIndex)
                                                                       : std::string("none (compute runs on the graphics queue)"));

        VULKAN_HPP_DEFAULT_DISPATCHER.init(*m_instance, vkGetInstanceProcAddr, *m_device, vkGetDeviceProcAddr);

        // Populate actual hardware capability flags from the chosen physical device.
        {
            auto propChain = m_physicalDevice.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceSubgroupProperties>();
            const auto& baseProps = propChain.get<vk::PhysicalDeviceProperties2>().properties;
            const auto& subgroupProps = propChain.get<vk::PhysicalDeviceSubgroupProperties>();
            auto featChain = m_physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features>();
            const auto& baseFeats = featChain.get<vk::PhysicalDeviceFeatures2>().features;
            const auto& vk12Feats = featChain.get<vk::PhysicalDeviceVulkan12Features>();

            m_features = {};
            m_features.rayQuery = true;
            m_features.rayTracingPipelines = true;
            m_features.hardwareRayTracing = true;
            m_features.meshShaders = supportsMeshShaders();
            m_features.sparseBuffers = supportsSparseBuffers();
            m_features.multiDrawIndirectCount = true;
            m_features.timestampQueries = (baseProps.limits.timestampComputeAndGraphics != VK_FALSE);
            m_features.passBoundaryTimestampsOnly = false;
            m_features.unifiedMemory = (baseProps.deviceType == vk::PhysicalDeviceType::eIntegratedGpu);
            m_features.shaderFloat16 = (vk12Feats.shaderFloat16 != VK_FALSE);
            m_features.shaderInt64 = (baseFeats.shaderInt64 != VK_FALSE);
            m_features.waveSize = subgroupProps.subgroupSize;
            m_features.maxPushDataSize = std::min<uint32_t>(256u, baseProps.limits.maxPushConstantsSize);
        }

        if (m_diagnosticsEnabled)
        {
            s_diagnosticsDevice.store(this);
            g_exceptionObserver.store(&DeviceVK::observeException);
            NRI_LOG_WARN("Vulkan GPU crash diagnostics on ({}): checkpoints at every pass {}, driver checkpoints / resource tracking {}, "
                         "device fault addresses {}, buffer names in the report. A lost device prints a GPU crash report. "
                         "(NOXRHI_VK_GPU_VALIDATION=1: out-of-bounds buffer reads as validation errors; NOXRHI_VK_DEBUG_PRINTF=1: shader printf.)",
                         m_validationEnabled ? "validation" : "NOXRHI_VK_DIAGNOSTICS=1", m_checkpointsEnabled ? "on" : "off (not an NVIDIA driver)",
                         diagnosticsConfigOn ? "on" : "off", m_deviceFaultEnabled ? "on" : "off (VK_EXT_device_fault not supported)");
        }
    }

    // ---- GPU crash diagnostics ------------------------------------------------------------------------------------------------

    const char* DeviceVK::internMarker(std::string_view marker)
    {
        std::lock_guard lock(m_markerMutex);
        const char* interned = m_markers.emplace(marker).first->c_str(); // (node-based: the string never moves)
        m_markerPointers.insert(interned);
        return interned;
    }

    void DeviceVK::registerBufferRange(const void* buffer, uint64_t address, uint64_t size)
    {
        if (!m_diagnosticsEnabled || address == 0)
            return;
        std::lock_guard lock(m_bufferRangeMutex);
        m_bufferRanges[address] = BufferRange{ buffer, size, {} };
    }

    void DeviceVK::unregisterBufferRange(const void* buffer, uint64_t address)
    {
        if (!m_diagnosticsEnabled || address == 0)
            return;
        std::lock_guard lock(m_bufferRangeMutex);
        if (const auto found = m_bufferRanges.find(address); found != m_bufferRanges.end() && found->second.Buffer == buffer)
            m_bufferRanges.erase(found);
    }

    void DeviceVK::nameBufferRange(const void* buffer, uint64_t address, const std::string& name)
    {
        if (!m_diagnosticsEnabled || address == 0)
            return;
        std::lock_guard lock(m_bufferRangeMutex);
        if (const auto found = m_bufferRanges.find(address); found != m_bufferRanges.end() && found->second.Buffer == buffer)
            found->second.Name = name;
    }

    void DeviceVK::observeException(const std::exception& error)
    {
        if (dynamic_cast<const vk::DeviceLostError*>(&error) == nullptr)
            return;
        if (DeviceVK* device = s_diagnosticsDevice.load())
            device->reportDeviceLost();
    }

    void DeviceVK::reportDeviceLost()
    {
        if (m_deviceLostReported.exchange(true))
            return;
        NRI_LOG_ERROR("==== GPU crash report (Vulkan, device lost) ====");

        // Where each queue stopped: per pipeline stage the last checkpoint it reached. The work between the bottom-of-pipe marker
        // (finished) and the top-of-pipe marker (started) is what was running -- with automatic checkpoints the driver's own markers
        // for draws and dispatches appear too.
        auto queueReport = [this](const char* name, vk::raii::Queue& queue)
        {
            if (!*queue)
                return;
            if (!m_checkpointsEnabled)
                return;
            try
            {
                const std::vector<vk::CheckpointDataNV> checkpoints = queue.getCheckpointDataNV();
                std::string top, bottom;
                NRI_LOG_ERROR("{} queue: {} checkpoint(s)", name, checkpoints.size());
                for (const vk::CheckpointDataNV& checkpoint : checkpoints)
                {
                    // Only NoxRHI's own markers are strings (a driver marker would be read as garbage).
                    bool ours = false;
                    {
                        std::lock_guard lock(m_markerMutex);
                        ours = checkpoint.pCheckpointMarker && m_markerPointers.contains(checkpoint.pCheckpointMarker);
                    }
                    const std::string driverMarker = std::format("(driver marker {})", checkpoint.pCheckpointMarker);
                    const char* marker = ours ? static_cast<const char*>(checkpoint.pCheckpointMarker) : driverMarker.c_str();
                    NRI_LOG_ERROR("  {}: {}", vk::to_string(checkpoint.stage), marker);
                    if (checkpoint.stage == vk::PipelineStageFlagBits::eTopOfPipe)
                        top = marker;
                    if (checkpoint.stage == vk::PipelineStageFlagBits::eBottomOfPipe)
                        bottom = marker;
                }
                if (!top.empty() || !bottom.empty())
                    NRI_LOG_ERROR("  => {} queue: the work after {} (finished) up to {} (started) was running -- the fault is there.",
                                  name, bottom.empty() ? "(nothing)" : bottom, top.empty() ? "(nothing)" : top);
            }
            catch (const std::exception& error)
            {
                NRI_LOG_ERROR("{} queue: no checkpoints ({})", name, error.what());
            }
        };
        queueReport("Graphics", m_queue);
        if (hasDedicatedTransferQueue())
            queueReport("Transfer", m_transferQueue);
        if (hasAsyncComputeQueue())
            queueReport("Async compute", m_computeQueue);
        if (!m_checkpointsEnabled)
            NRI_LOG_ERROR("No checkpoints: VK_NV_device_diagnostic_checkpoints is not available (NVIDIA drivers only).");

        // The device fault: what failed, at which addresses -- and the registered buffers they fall in (or lie next to).
        if (m_deviceFaultEnabled && m_device.getDispatcher()->vkGetDeviceFaultInfoEXT)
        {
            const auto getFault = m_device.getDispatcher()->vkGetDeviceFaultInfoEXT;
            VkDeviceFaultCountsEXT counts{ VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
            if (getFault(static_cast<VkDevice>(*m_device), &counts, nullptr) == VK_SUCCESS)
            {
                std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
                std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
                counts.vendorBinarySize = 0;
                VkDeviceFaultInfoEXT info{ VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
                info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
                info.pVendorInfos = vendor.empty() ? nullptr : vendor.data();
                const VkResult result = getFault(static_cast<VkDevice>(*m_device), &counts, &info);
                NRI_LOG_ERROR("Device fault: '{}' ({} address(es), {} vendor record(s){})", info.description, counts.addressInfoCount,
                              counts.vendorInfoCount, result == VK_INCOMPLETE ? ", incomplete" : "");
                auto typeName = [](VkDeviceFaultAddressTypeEXT type)
                {
                    switch (type)
                    {
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "none";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "invalid read";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "invalid write";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "invalid execute";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "instruction pointer (unknown)";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "instruction pointer (invalid)";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "instruction pointer (fault)";
                    default: return "unknown";
                    }
                };
                std::lock_guard lock(m_bufferRangeMutex);
                for (const VkDeviceFaultAddressInfoEXT& address : addresses)
                {
                    const uint64_t at = address.reportedAddress;
                    NRI_LOG_ERROR("  {} at 0x{:x} (precision {} bytes)", typeName(address.addressType), at, address.addressPrecision);
                    auto describe = [](const BufferRange& range, uint64_t base)
                    {
                        return std::format("'{}' (0x{:x}, {} bytes)", range.Name.empty() ? std::string("unnamed buffer") : range.Name, base, range.Size);
                    };
                    auto above = m_bufferRanges.upper_bound(at);
                    if (above != m_bufferRanges.begin())
                    {
                        const auto below = std::prev(above);
                        if (at < below->first + below->second.Size)
                            NRI_LOG_ERROR("    inside buffer {} at offset {}", describe(below->second, below->first), at - below->first);
                        else
                            NRI_LOG_ERROR("    {} bytes past the end of buffer {}", at - (below->first + below->second.Size), describe(below->second, below->first));
                    }
                    if (above != m_bufferRanges.end())
                        NRI_LOG_ERROR("    {} bytes before buffer {}", above->first - at, describe(above->second, above->first));
                    if (at < 0x10000)
                        NRI_LOG_ERROR("    (a null or tiny address: a buffer reference that was 0 -- an unset address in a struct or push constant)");
                }
                for (const VkDeviceFaultVendorInfoEXT& record : vendor)
                    NRI_LOG_ERROR("  vendor: '{}' code 0x{:x} data 0x{:x}", record.description, record.vendorFaultCode, record.vendorFaultData);
            }
            else
                NRI_LOG_ERROR("Device fault: vkGetDeviceFaultInfoEXT returned nothing");
        }
        else
            NRI_LOG_ERROR("No device fault info: VK_EXT_device_fault is not available{}.", m_diagnosticsEnabled ? "" : " (diagnostics off)");
        NRI_LOG_ERROR("==== end of the GPU crash report ====");
    }

    void DeviceVK::initDeviceCapabilities()
    {
        m_depthFormat = findDepthFormat();
        m_surfaceFormat = chooseSurfaceFormat();

        auto rtProps = m_physicalDevice.template getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceRayTracingPipelinePropertiesKHR,
                                                                vk::PhysicalDeviceMaintenance4Properties>();
        m_rtPipelineProperties = rtProps.template get<vk::PhysicalDeviceRayTracingPipelinePropertiesKHR>();
        if (m_sparseQueue)
        {
            const uint64_t addressSpace = rtProps.template get<vk::PhysicalDeviceProperties2>().properties.limits.sparseAddressSpaceSize;
            const uint64_t maxBuffer = rtProps.template get<vk::PhysicalDeviceMaintenance4Properties>().maxBufferSize;
            m_sparseReserveLimit = std::min(maxBuffer, addressSpace / 16);
            m_sparseTimeline = createTimelineSemaphore(0);
            NRI_LOG_INFO("Sparse buffers: on ({} queue), {} GB reservable per buffer (sparse address space {} GB, largest buffer {} GB)",
                         m_sparseQueue == &m_transferQueue && hasDedicatedTransferQueue() ? "transfer" : "graphics", m_sparseReserveLimit >> 30,
                         addressSpace >> 30, maxBuffer >> 30);
        }
        else
        {
            NRI_LOG_INFO("Sparse buffers: off (no sparseBinding + sparseResidencyBuffer): geometry streams grow by copying");
        }
        NRI_LOG_INFO("RT Pipeline Properties: handleSize={}, baseAlignment={}, handleAlignment={}, maxStride={}",
                     m_rtPipelineProperties.shaderGroupHandleSize,
                     m_rtPipelineProperties.shaderGroupBaseAlignment,
                     m_rtPipelineProperties.shaderGroupHandleAlignment,
                     m_rtPipelineProperties.maxShaderGroupStride);
    }

    vk::SampleCountFlagBits DeviceVK::getMaxUsableSampleCount()
    {
        vk::PhysicalDeviceProperties physicalDeviceProperties = m_physicalDevice.getProperties();
        vk::SampleCountFlags counts = physicalDeviceProperties.limits.framebufferColorSampleCounts & physicalDeviceProperties.limits.framebufferDepthSampleCounts;
        if (counts & vk::SampleCountFlagBits::e64) return vk::SampleCountFlagBits::e64;
        if (counts & vk::SampleCountFlagBits::e32) return vk::SampleCountFlagBits::e32;
        if (counts & vk::SampleCountFlagBits::e16) return vk::SampleCountFlagBits::e16;
        if (counts & vk::SampleCountFlagBits::e8)  return vk::SampleCountFlagBits::e8;
        if (counts & vk::SampleCountFlagBits::e4)  return vk::SampleCountFlagBits::e4;
        if (counts & vk::SampleCountFlagBits::e2)  return vk::SampleCountFlagBits::e2;
        return vk::SampleCountFlagBits::e1;
    }

    std::vector<const char*> DeviceVK::getRequiredInstanceExtensions(const DeviceInitDesc& desc)
    {
        std::vector<const char*> extensions;
        if (desc.window.type != WindowSystemType::Headless)
        {
            extensions.push_back(vk::KHRSurfaceExtensionName);
#ifdef _WIN32
            if (desc.window.type == WindowSystemType::Win32)
                extensions.push_back(vk::KHRWin32SurfaceExtensionName);
#endif
        }
        if (m_validationEnabled)
        {
            extensions.push_back(vk::EXTDebugUtilsExtensionName);
        }
        extensions.push_back(vk::KHRGetPhysicalDeviceProperties2ExtensionName);
        extensions.push_back(vk::KHRExternalMemoryCapabilitiesExtensionName);
        extensions.push_back(vk::KHRExternalSemaphoreCapabilitiesExtensionName);

        for (const std::string& ext : desc.extraInstanceExtensions)
        {
            if (std::ranges::none_of(extensions, [&ext](const char* existing) { return ext == existing; }))
                extensions.push_back(ext.c_str());
        }
        return extensions;
    }

    VKAPI_ATTR vk::Bool32 VKAPI_CALL DeviceVK::debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                                             vk::DebugUtilsMessageTypeFlagsEXT type,
                                                             const vk::DebugUtilsMessengerCallbackDataEXT* pCallbackData,
                                                             void* pUserData)
    {
        // The render graph pass the message came from (its debug label, innermost last), when the layer knows it.
        std::string pass;
        if (pCallbackData->cmdBufLabelCount > 0 && pCallbackData->pCmdBufLabels)
        {
            for (uint32_t i = 0; i < pCallbackData->cmdBufLabelCount; ++i)
                if (pCallbackData->pCmdBufLabels[i].pLabelName)
                    pass += (pass.empty() ? " [in: " : " > ") + std::string(pCallbackData->pCmdBufLabels[i].pLabelName);
            if (!pass.empty())
                pass += "]";
        }
        if (severity >= vk::DebugUtilsMessageSeverityFlagBitsEXT::eError)
            NRI_LOG_ERROR("Vulkan validation ({}): {}{}", to_string(type), pCallbackData->pMessage, pass);
        else if (severity >= vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning)
            NRI_LOG_WARN("Vulkan validation ({}): {}{}", to_string(type), pCallbackData->pMessage, pass);
        else if (pCallbackData->pMessage && std::strstr(pCallbackData->pMessage, "DebugPrintf"))
            NRI_LOG_INFO("Shader printf: {}{}", pCallbackData->pMessage, pass);
        else if (severity >= vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo && !(type & vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral))
            NRI_LOG_INFO("Vulkan validation ({}): {}{}", to_string(type), pCallbackData->pMessage, pass);

        return vk::False;
    }

    vk::raii::ImageView DeviceVK::createImageView(vk::Image const& image, vk::Format format, vk::ImageAspectFlags aspectFlags, uint32_t mipLevels)
    {
        vk::ImageViewCreateInfo viewInfo{
            .image = image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange = { .aspectMask = aspectFlags, .baseMipLevel = 0, .levelCount = mipLevels, .baseArrayLayer = 0, .layerCount = 1 }
        };
        return vk::raii::ImageView(m_device, viewInfo);
    }

    vk::Format DeviceVK::findSupportedFormat(const std::vector<vk::Format>& candidates, vk::ImageTiling tiling, vk::FormatFeatureFlags features)
    {
        for (const auto format : candidates)
        {
            vk::FormatProperties props = m_physicalDevice.getFormatProperties(format);
            if (((tiling == vk::ImageTiling::eLinear) && ((props.linearTilingFeatures & features) == features)) ||
                ((tiling == vk::ImageTiling::eOptimal) && ((props.optimalTilingFeatures & features) == features)))
            {
                return format;
            }
        }
        throw std::runtime_error("failed to find supported format!");
    }

    vk::Format DeviceVK::findDepthFormat()
    {
        return findSupportedFormat({ vk::Format::eD32Sfloat, vk::Format::eD32SfloatS8Uint, vk::Format::eD24UnormS8Uint },
                                   vk::ImageTiling::eOptimal,
                                   vk::FormatFeatureFlagBits::eDepthStencilAttachment);
    }

    vk::SurfaceFormatKHR DeviceVK::chooseSurfaceFormat()
    {
        const vk::SurfaceKHR activeSurface = getActiveSurface();
        if (!activeSurface)
            return { vk::Format::eB8G8R8A8Srgb, vk::ColorSpaceKHR::eSrgbNonlinear };
        std::vector<vk::SurfaceFormatKHR> availableFormats = m_physicalDevice.getSurfaceFormatsKHR(activeSurface);
        return chooseSwapSurfaceFormat(availableFormats);
    }

    vk::SurfaceFormatKHR DeviceVK::chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR>& availableFormats)
    {
        const auto formatIt = std::ranges::find_if(
            availableFormats,
            [](const auto& format) { return format.format == vk::Format::eB8G8R8A8Srgb && format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear; });
        return formatIt != availableFormats.end() ? *formatIt : availableFormats[0];
    }

    uint32_t DeviceVK::findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties)
    {
        vk::PhysicalDeviceMemoryProperties memProperties = m_physicalDevice.getMemoryProperties();
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++)
        {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
                return i;
        }
        throw std::runtime_error("failed to find suitable memory type!");
    }

    void DeviceVK::submitAndWait(CommandBuffer& cmdBuffer, uint32_t slotIndex)
    {
        auto* cmdBufferVK = static_cast<CommandBufferVK*>(&cmdBuffer);
        vk::raii::CommandBuffer& nativeCB = cmdBufferVK->getNativeBuffer(slotIndex);

        {
            std::lock_guard queueLock(m_queueMutexes[0]);
            const uint64_t nextVal = m_submittedValues[0].fetch_add(1, std::memory_order_relaxed) + 1;
            const vk::CommandBufferSubmitInfo cmdInfo{ .commandBuffer = *nativeCB };
            const vk::SemaphoreSubmitInfo retireSignal{
                .semaphore = *m_retirementSemaphores[0],
                .value = nextVal,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands
            };
            const vk::SubmitInfo2 submitInfo{
                .commandBufferInfoCount = 1,
                .pCommandBufferInfos = &cmdInfo,
                .signalSemaphoreInfoCount = 1,
                .pSignalSemaphoreInfos = &retireSignal
            };

            m_device.resetFences(*m_submitFence);
            m_queue.submit2(submitInfo, *m_submitFence);
            (void)m_device.waitForFences(*m_submitFence, vk::True, UINT64_MAX);
        }
        collectDeferredDeletions();
    }

    void DeviceVK::submitCommandBuffers(std::span<CommandBuffer* const> cmdBuffers, Swapchain& swapchain, uint32_t frameIndex,
                                        uint32_t imageIndex, std::span<const TimelinePoint> timelineWaits)
    {
        auto* vkSwap = static_cast<SwapchainVK*>(&swapchain);

        std::vector<vk::CommandBufferSubmitInfo> submitScratch;
        submitScratch.reserve(cmdBuffers.size());
        for (CommandBuffer* cmdBuffer : cmdBuffers)
            submitScratch.push_back(vk::CommandBufferSubmitInfo{ .commandBuffer = *static_cast<CommandBufferVK*>(cmdBuffer)->getActiveNativeBuffer() });

        std::vector<vk::SemaphoreSubmitInfo> waitScratch;
        waitScratch.reserve(1 + timelineWaits.size());
        waitScratch.push_back(vk::SemaphoreSubmitInfo{
            .semaphore = *vkSwap->getPresentCompleteSemaphore(frameIndex),
            .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput
        });
        for (const TimelinePoint& point : timelineWaits)
        {
            waitScratch.push_back(vk::SemaphoreSubmitInfo{
                .semaphore = *static_cast<TimelineSemaphoreVK*>(point.semaphore)->getNativeSemaphore(),
                .value = point.value,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands
            });
        }

        {
            std::lock_guard queueLock(m_queueMutexes[0]);
            const uint64_t nextVal = m_submittedValues[0].fetch_add(1, std::memory_order_relaxed) + 1;
            const std::array<vk::SemaphoreSubmitInfo, 2> signals = {
                vk::SemaphoreSubmitInfo{
                    .semaphore = *vkSwap->getRenderFinishedSemaphore(imageIndex),
                    .stageMask = vk::PipelineStageFlagBits2::eAllCommands
                },
                vk::SemaphoreSubmitInfo{
                    .semaphore = *m_retirementSemaphores[0],
                    .value = nextVal,
                    .stageMask = vk::PipelineStageFlagBits2::eAllCommands
                }
            };

            const vk::SubmitInfo2 submitInfo{
                .waitSemaphoreInfoCount = static_cast<uint32_t>(waitScratch.size()),
                .pWaitSemaphoreInfos = waitScratch.data(),
                .commandBufferInfoCount = static_cast<uint32_t>(submitScratch.size()),
                .pCommandBufferInfos = submitScratch.data(),
                .signalSemaphoreInfoCount = static_cast<uint32_t>(signals.size()),
                .pSignalSemaphoreInfos = signals.data()
            };
            m_queue.submit2(submitInfo, *vkSwap->getInFlightFence(frameIndex));
        }
        stampPendingDeletions();
    }

    void DeviceVK::submit(QueueType queue, std::span<CommandBuffer* const> cmdBuffers, std::span<const TimelinePoint> waits,
                          std::span<const TimelinePoint> signals)
    {
        std::vector<vk::CommandBufferSubmitInfo> submitScratch;
        submitScratch.reserve(cmdBuffers.size());
        for (CommandBuffer* cmdBuffer : cmdBuffers)
            submitScratch.push_back(vk::CommandBufferSubmitInfo{ .commandBuffer = *static_cast<CommandBufferVK*>(cmdBuffer)->getActiveNativeBuffer() });

        auto toSubmitInfo = [](const TimelinePoint& point)
        {
            return vk::SemaphoreSubmitInfo{
                .semaphore = *static_cast<TimelineSemaphoreVK*>(point.semaphore)->getNativeSemaphore(),
                .value = point.value,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands
            };
        };
        std::vector<vk::SemaphoreSubmitInfo> waitScratch;
        waitScratch.reserve(waits.size());
        for (const TimelinePoint& point : waits)
            waitScratch.push_back(toSubmitInfo(point));

        QueueType effectiveQueue = QueueType::Graphics;
        vk::raii::Queue* target = &m_queue;
        if (queue == QueueType::Transfer && hasDedicatedTransferQueue())
        {
            effectiveQueue = QueueType::Transfer;
            target = &m_transferQueue;
        }
        else if (queue == QueueType::Compute && hasAsyncComputeQueue())
        {
            effectiveQueue = QueueType::Compute;
            target = &m_computeQueue;
        }

        const size_t queueIdx = static_cast<size_t>(effectiveQueue);
        {
            std::lock_guard queueLock(m_queueMutexes[queueIdx]);
            const uint64_t nextVal = m_submittedValues[queueIdx].fetch_add(1, std::memory_order_relaxed) + 1;

            std::vector<vk::SemaphoreSubmitInfo> signalScratch;
            signalScratch.reserve(signals.size() + 1);
            for (const TimelinePoint& point : signals)
                signalScratch.push_back(toSubmitInfo(point));
            signalScratch.push_back(vk::SemaphoreSubmitInfo{
                .semaphore = *m_retirementSemaphores[queueIdx],
                .value = nextVal,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands
            });

            const vk::SubmitInfo2 submitInfo{
                .waitSemaphoreInfoCount = static_cast<uint32_t>(waitScratch.size()),
                .pWaitSemaphoreInfos = waitScratch.data(),
                .commandBufferInfoCount = static_cast<uint32_t>(submitScratch.size()),
                .pCommandBufferInfos = submitScratch.data(),
                .signalSemaphoreInfoCount = static_cast<uint32_t>(signalScratch.size()),
                .pSignalSemaphoreInfos = signalScratch.data()
            };
            target->submit2(submitInfo);
        }
        stampPendingDeletions();
    }

    void DeviceVK::waitIdle()
    {
        if (!*m_device)
            return;
        std::scoped_lock allQueues(m_queueMutexes[0], m_queueMutexes[1], m_queueMutexes[2]);
        // (vkDeviceWaitIdle is one of Streamline's mandatory hooks under manual hooking)
        if (const StreamlineVulkanHooks* hooks = getStreamlineVulkanHooks())
            reinterpret_cast<PFN_vkDeviceWaitIdle>(hooks->vkDeviceWaitIdle)(static_cast<VkDevice>(*m_device));
        else
            m_device.waitIdle();
    }
}
