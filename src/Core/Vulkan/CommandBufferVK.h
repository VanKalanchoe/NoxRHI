#pragma once
#include "VulkanCommon.h"
#include "../CommandBuffer.h"
#include "../AccelerationStructure.h"

namespace NRI
{
    class DeviceVK;
    class CommandAllocatorVK;
    class DescriptorHeap;
    
    class CommandBufferVK final : public CommandBuffer
    {
    public:
        CommandBufferVK(DeviceVK& device, CommandAllocatorVK& allocator, uint32_t cbCount);
        ~CommandBufferVK() override = default;
        
        void begin(uint32_t index = 0, bool oneTimeSubmit = false) override; // We can update this later to accept an index: begin(uint32_t frameIndex)
        void end(uint32_t index = 0) override;
        void beginRendering(RenderDesc& desc) override;
        void endRendering() override;
        void bindPipeline(PipelineBindPoint bindPoint, Pipeline& pipeline) override;
        void setViewport(Extent2D swapChainExtent) override;
        void setScissor(Extent2D swapChainExtent) override;
        void setViewportWithCount(const ViewportBounds& bounds, float minDepth, float maxDepth) override;
        void setScissorWithCount(const Extent2D& swapChainExtent) override;
        void setVertexInput() override;
        void setPrimitiveTopology(const PrimitiveTopology& topology) override;
        void setPrimitiveRestartEnable(bool enable) override;
        void setRasterizerDiscardEnable(bool enable) override;
        void setPolygonMode(const PolygonMode& polygon)override;
        void setCullMode(const CullMode& cullMode) override;
        void setFrontFace(const FrontFace& frontFace) override;
        void setDepthBiasEnable(bool enable) override;
        void setDepthBias(float constantFactor, float clamp, float slopeFactor) override;
        void setScissorRect(int32_t x, int32_t y, uint32_t width, uint32_t height) override;
        void clearColorRects(uint32_t colorAttachmentIndex, const ClearColor& color, const Rect2D* rects, uint32_t rectCount) override;
        void setDepthClampEnable(bool enable) override;
        void setLineWidth(float lineWidth) override;
        void setRasterizationSamples(uint32_t sampleCount) override;
        void setSampleMask(uint32_t sampleCount, uint32_t sampleMask) override;
        void setAlphaToCoverageEnable(bool enable) override;
        void setAlphaToOneEnableEXT(bool enable) override;
        void setDepthTestEnable(bool enable) override;
        void setDepthWriteEnable(bool enable) override;
        void setDepthCompareOp(const CompareOp& compareOp) override;
        void setDepthBoundsTestEnable(bool enable) override;
        void setStencilTestEnable(bool enable) override;
        void setColorBlendEnable(uint32_t firstAttachment, bool enable) override;
        void setColorBlendEquation(uint32_t firstAttachment, const ColorBlendEquation& blendEquation) override;
        void setColorWriteMask(uint32_t firstAttachment, uint32_t colorWriteMask) override;
        void setLogicOpEnable(bool enable) override;
        void bindDescriptorHeaps(DescriptorHeap* resourceHeap, DescriptorHeap* samplerHeap) override;
        void restoreBindingsAfterExternalWork() override;
        void pushData(const void* data, uint32_t size) override;
        void bindVertexBuffers(uint32_t firstBinding, Buffer& buffer, uint64_t offset) override;
        void bindIndexBuffer(Buffer& buffer, uint64_t offet) override;
        void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override;
        void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) override;
        void drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
        void drawMeshTasksIndirect(Buffer& indirectBuffer, uint64_t offset, uint32_t drawCount, uint32_t stride) override;
        void dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
        void dispatchIndirect(Buffer& indirectBuffer, uint64_t offset) override;
        void traceRays(const StridedDeviceAddressRegion& rayGen, const StridedDeviceAddressRegion& miss, const StridedDeviceAddressRegion& hitGroup, const StridedDeviceAddressRegion& callable, uint32_t width, uint32_t height, uint32_t depth = 1) override;
        void drawMeshTasksIndirect(uint64_t indirectBufferDeviceAddress, uint64_t offset, uint32_t drawCount, uint32_t stride) override;
        void drawMeshTasksIndirectCount(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) override;
        void drawMeshTasksIndirectCountWithDrawId(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) override;

        void copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, const BufferCopyRegion& region = {}) override;
        void copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, std::span<const BufferCopyRegion> regions) override;
        
        void transitionTextureLayout(Texture& texture, TextureLayout oldLayout, TextureLayout newLayout) override;
        void transitionSwapchainLayout(Swapchain& swapchain, uint32_t imageIndex, TextureLayout oldLayout, TextureLayout newLayout) override;
        void resolveImage(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) override;
        void copyTexture(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) override;
        void fillBuffer(Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value) override;
        void copyTextureMips(Texture& srcTexture, uint32_t srcFirstMip, Texture& dstTexture, uint32_t dstFirstMip, uint32_t mipCount) override;
        void submitImageBarrier(vk::Image image, TextureLayout oldLayout, TextureLayout newLayout, vk::ImageAspectFlags aspectFlags, uint32_t arrayLayers, uint32_t mipLevels);
        void getSyncFlags(TextureLayout layout, bool isSource, vk::PipelineStageFlags2& stageMask, vk::AccessFlags2& accessMask) const;
        vk::ImageLayout translateLayoutToVk(TextureLayout layout) const;
        
        void buildAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& dstAS) override;
        void resetQueries(QueryPool& pool, uint32_t first, uint32_t count) override;
        void writeCompactedSizes(std::span<AccelerationStructure* const> structures, QueryPool& pool, uint32_t firstQuery) override;
        void copyAccelerationStructure(AccelerationStructure& src, AccelerationStructure& dst, bool compact) override;
        void updateAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& srcAS, AccelerationStructure& dstAS) override;
        void accelerationStructureBarrier(AccelerationStructureBarrierType barrierType = AccelerationStructureBarrierType::BuildToShaderRead) override;
        void executionBarrier() override;
        void transferBarrier() override;
        void resourceBarriers(std::span<const TextureBarrierDesc> textures, std::span<const BufferBarrierDesc> buffers) override;
        void beginDebugLabel(const char* label) override;
        void endDebugLabel() override;

        vk::raii::CommandBuffer& getNativeBuffer(uint32_t index) { return m_commandBuffers[index]; }
        vk::raii::CommandBuffer& getActiveNativeBuffer() { return m_commandBuffers[m_currentFrameIndex]; }
        
    private:
        void buildOrUpdateAccelerationStructure(vk::BuildAccelerationStructureModeKHR mode, const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure* srcAS,
  AccelerationStructure& dstAS);
        
    public:
        // The queue family its pool belongs to (the compute-only family for async compute).
        uint32_t getQueueFamily() const { return m_queueFamily; }

    private:
        DeviceVK& m_deviceVK;
        std::vector<vk::raii::CommandBuffer> m_commandBuffers;
        bool m_resetOnBegin;
        uint32_t m_queueFamily = 0;
        // resourceBarriers scratch (a command buffer is recorded by one thread at a time)
        std::vector<vk::ImageMemoryBarrier2> m_imageBarrierScratch;
        std::vector<vk::BufferMemoryBarrier2> m_bufferBarrierScratch;
        std::vector<vk::BufferCopy> m_copyRegionScratch; // copyBuffer(regions)
        // Caches the index passed into the begin method
        uint32_t m_currentFrameIndex = 0;
        // The heaps bound last in this recording (restoreBindingsAfterExternalWork binds them again)
        DescriptorHeap* m_boundResourceHeap = nullptr;
        DescriptorHeap* m_boundSamplerHeap = nullptr;
        // The open debug labels (GPU crash diagnostics: each label's end checkpoint names it).
        std::vector<const char*> m_labelStack;
    };
}
