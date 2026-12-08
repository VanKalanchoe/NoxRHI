#pragma once

#include "../Device.h"
#include "MetalCommon.h"

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

namespace NRI
{
    class DeviceMTL final : public Device
    {
    public:
        explicit DeviceMTL(const DeviceInitDesc& desc);
        ~DeviceMTL() override;

        MTL::Device* getNativeDevice() const { return m_device.get(); }
        MTL4::CommandQueue* getNativeQueue() const { return m_commandQueue.get(); }
        MTL::CommandQueue* getLegacyRtQueue() const { return m_legacyRtQueue.get(); }
        MTL4::Compiler* getNativeCompiler() const { return m_compiler.get(); }
        IRRootSignature* getGlobalRootSignature() const { return m_globalRootSignature; }
        MTL::ResidencySet* getGlobalResidencySet() const { return m_residencySet.get(); }
        MTL::LogState* getLogState() const { return m_logState.get(); }
        MTL4::CommandBufferOptions* getCommandBufferOptions() const { return m_cmdBufferOptions.get(); }
        MTL4::CommitOptions* getCommitOptions() const { return m_commitOptions.get(); }
        void* getPrimaryMetalLayer() const { return m_primaryMetalLayer; }
        bool supportsMetal4RayTracing() const { return m_supportsMetal4RayTracing; }
        bool supportsMeshIndirectCommandBuffers() const { return m_supportsMeshIcb; }

        void addResidentAllocation(const MTL::Allocation* allocation);
        void removeResidentAllocation(const MTL::Allocation* allocation);
        void commitResidencySetIfNeeded();

        void registerBufferRange(MTL::Buffer* buffer, uint64_t baseAddress, uint64_t size);
        void unregisterBufferRange(uint64_t baseAddress);
        uint64_t lookupRemainingBufferSize(uint64_t address) const;
        MTL::Buffer* lookupBuffer(uint64_t address, uint64_t& outOffset, uint64_t& outRemaining) const;

        MTL::SharedEvent* getBridgeEvent() const { return m_bridgeEvent.get(); }
        uint64_t nextBridgeEventValue() { return m_bridgeValue.fetch_add(1, std::memory_order_relaxed) + 1; }

        MTL::DepthStencilState* getDepthStencilState(bool depthTest, bool depthWrite, CompareOp compareOp);
        MTL::ComputePipelineState* getFillBufferU32Pipeline();
        MTL::ComputePipelineState* getConvertInstancesPipeline();
        MTL::ComputePipelineState* getEncodeIndirectMeshDrawsPipeline();
        MTL::ComputePipelineState* getSanitizeIndirectMeshDrawsPipeline();
        MTL::RenderPipelineState* getClearRectPipeline(MTL::PixelFormat colorFormat, uint32_t sampleCount);

        std::unique_ptr<Swapchain> createSwapchain(const SwapchainDesc& desc) override;
        std::unique_ptr<Pipeline> createPipeline(const PipelineDesc& desc, ShaderCompiler& compiler) override;
        void precompileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler) override;
        bool compileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler) override;
        void finishPipelineBuilds() override;
        std::unique_ptr<CommandAllocator> createCommandAllocator(CommandBufferReset resetMode, QueueType queue = QueueType::Graphics) override;
        std::unique_ptr<TimelineSemaphore> createTimelineSemaphore(uint64_t initialValue = 0) override;
        bool hasDedicatedTransferQueue() const override { return false; }
        bool hasAsyncComputeQueue() const override { return false; }
        std::unique_ptr<Texture2D> createTexture(const TextureDesc& desc) override;
        std::unique_ptr<Buffer> createBuffer(const BufferDesc& desc) override;
        std::unique_ptr<DescriptorHeap> createDescriptorHeap(const DescriptorHeapDesc& desc) override;
        AccelerationStructureBuildSizes getAccelerationStructureBuildSizes(const AccelerationStructureBuildDesc& desc) override;
        std::unique_ptr<AccelerationStructure> createAccelerationStructure(const AccelerationStructureDesc& desc) override;
        std::unique_ptr<QueryPool> createQueryPool(const QueryPoolDesc& desc) override;
        std::unique_ptr<GpuProfiler> createGpuProfiler(uint32_t framesInFlight) override;

        void beginFrame(uint32_t frameNumber) override;
        bool supportsSparseBuffers() const override { return false; }
        bool supportsMeshShaders() const override { return m_features.meshShaders; }
        DeviceFeatures getFeatures() const override { return m_features; }
        bool isSurfaceFormatBGRA() const override { return true; }
        const std::string& getShaderCacheDir() const override { return m_shaderCacheDir; }
        bool isMemoryBudgetSupported() const override { return true; }
        void getMemoryStats(std::vector<MemoryHeapStats>& outHeaps) const override;
        uint64_t getTextureBytes() const override { return m_textureBytes.load(std::memory_order_relaxed); }
        void addTextureBytes(int64_t delta) { m_textureBytes.fetch_add(static_cast<uint64_t>(delta), std::memory_order_relaxed); }

        QueueTimelineValues getSubmittedTimelineValues() const override;
        QueueTimelineValues getCompletedTimelineValues() const override;

        void shutdown() override;
        uint32_t getMSAASampleCount() const override { return 4; }
        void submitAndWait(CommandBuffer& cmdBuffer, uint32_t slotIndex = 0) override;
        void submitCommandBuffers(std::span<CommandBuffer* const> cmdBuffers, Swapchain& swapchain, uint32_t frameIndex,
                                  uint32_t imageIndex, std::span<const TimelinePoint> timelineWaits = {}) override;
        void submit(QueueType queue, std::span<CommandBuffer* const> cmdBuffers, std::span<const TimelinePoint> waits,
                    std::span<const TimelinePoint> signals) override;
        void waitIdle() override;

        GraphicsAPI getAPI() const override { return GraphicsAPI::Metal; }

    private:
        NS::SharedPtr<MTL::Device> m_device;
        NS::SharedPtr<MTL4::CommandQueue> m_commandQueue;
        NS::SharedPtr<MTL::CommandQueue> m_legacyRtQueue;
        NS::SharedPtr<MTL4::Compiler> m_compiler;
        IRRootSignature* m_globalRootSignature = nullptr;
        NS::SharedPtr<MTL::ResidencySet> m_residencySet;
        NS::SharedPtr<MTL::LogState> m_logState;
        NS::SharedPtr<MTL4::CommandBufferOptions> m_cmdBufferOptions;
        NS::SharedPtr<MTL4::CommitOptions> m_commitOptions;
        void* m_primaryMetalLayer = nullptr;
        bool m_supportsMetal4RayTracing = false;
        bool m_supportsMeshIcb = false;
        std::mutex m_residencyMutex;
        bool m_residencyDirty = false;

        std::mutex m_queueMutex;
        NS::SharedPtr<MTL::SharedEvent> m_retirementEvent;
        std::atomic<uint64_t> m_submittedValue{ 0 };
        NS::SharedPtr<MTL::SharedEvent> m_bridgeEvent;
        std::atomic<uint64_t> m_bridgeValue{ 0 };
        std::atomic<uint64_t> m_textureBytes{ 0 };

        std::mutex m_dssMutex;
        std::unordered_map<uint32_t, NS::SharedPtr<MTL::DepthStencilState>> m_depthStencilStates;
        std::mutex m_fillPsoMutex;
        NS::SharedPtr<MTL::ComputePipelineState> m_fillBufferU32Pso;
        NS::SharedPtr<MTL::ComputePipelineState> m_convertInstancesPso;
        NS::SharedPtr<MTL::ComputePipelineState> m_encodeIndirectMeshPso;
        NS::SharedPtr<MTL::ComputePipelineState> m_sanitizeIndirectMeshPso;
        NS::SharedPtr<MTL::Library> m_clearRectLibrary;
        std::unordered_map<uint64_t, NS::SharedPtr<MTL::RenderPipelineState>> m_clearRectPsos;

        struct BufferRangeEntry
        {
            MTL::Buffer* buffer = nullptr;
            uint64_t size = 0;
        };
        mutable std::mutex m_bufferRangeMutex;
        std::unordered_map<uint64_t, BufferRangeEntry> m_bufferRanges;

        std::string m_shaderCacheDir = "shader_cache";
        DeviceFeatures m_features{};
    };
}
