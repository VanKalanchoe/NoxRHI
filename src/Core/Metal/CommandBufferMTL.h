#pragma once

#include "../CommandAllocator.h"
#include "../CommandBuffer.h"
#include "MetalCommon.h"

#include <array>
#include <functional>
#include <vector>

namespace NRI
{
    class DeviceMTL;
    class CommandAllocatorMTL;
    class PipelineMTL;
    class BufferMTL;
    class DescriptorHeapMTL;

    class CommandBufferMTL final : public CommandBuffer
    {
    public:
        static constexpr uint64_t kPushRingSize = 1024 * 1024;

        CommandBufferMTL(DeviceMTL& device, CommandAllocatorMTL& allocator, uint32_t framesInFlight, CommandBufferReset resetMode);
        ~CommandBufferMTL() override;

        MTL4::CommandBuffer* getNativeCommandBuffer(uint32_t slotIndex) const;
        MTL4::RenderCommandEncoder* getActiveRenderEncoder();
        uint32_t getActiveSlot() const { return m_activeSlot; }
        void submitToQueue(uint32_t slotIndex);
        void writeTimestamp(MTL4::CounterHeap* counterHeap, uint32_t index);
        MTL4::ComputeCommandEncoder* ensureComputeEncoder();
        void endComputeEncoder();
        MTL4::RenderCommandEncoder* ensureRenderEncoder();
        MTL4::CommandBuffer* getCurrentRecordingCommandBuffer() { return currentActiveMtl4CommandBuffer(); }
        void retainExternalObject(NS::Object* obj);
        void markExternalWorkEncoded();
        void markComputeWorkEncoded() { m_hasEncodedWorkSinceLastBarrier = true; }

        void begin(uint32_t index = 0, bool oneTimeSubmit = false) override;
        void end(uint32_t index = 0) override;
        void beginRendering(RenderDesc& desc) override;
        void endRendering() override;
        void bindPipeline(PipelineBindPoint bindPoint, Pipeline& pipeline) override;

        void setViewport(Extent2D swapChainExtent) override;
        void setScissor(Extent2D swapChainExtent) override;
        void setViewportWithCount(const ViewportBounds& bounds, float minDepth, float maxDepth) override;
        void setScissorWithCount(const Extent2D& swapChainExtent) override;
        void setScissorRect(int32_t x, int32_t y, uint32_t width, uint32_t height) override;
        void clearColorRects(uint32_t colorAttachmentIndex, const ClearColor& color, const Rect2D* rects, uint32_t rectCount) override;
        void setVertexInput() override;
        void setPrimitiveTopology(const PrimitiveTopology& topology) override;
        void setPrimitiveRestartEnable(bool enable) override;
        void setRasterizerDiscardEnable(bool enable) override;
        void setPolygonMode(const PolygonMode& polygon) override;
        void setCullMode(const CullMode& cullMode) override;
        void setFrontFace(const FrontFace& frontFace) override;
        void setDepthBiasEnable(bool enable) override;
        void setDepthBias(float constantFactor, float clamp, float slopeFactor) override;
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
        void bindIndexBuffer(Buffer& buffer, uint64_t offset) override;
        void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override;
        void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) override;
        void drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
        void drawMeshTasksIndirect(Buffer& indirectBuffer, uint64_t offset, uint32_t drawCount, uint32_t stride) override;
        void drawMeshTasksIndirect(uint64_t indirectBufferDeviceAddress, uint64_t offset, uint32_t drawCount, uint32_t stride) override;
        void drawMeshTasksIndirectCount(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) override;
        void drawMeshTasksIndirectCountWithDrawId(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) override;
        void dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
        void dispatchIndirect(Buffer& indirectBuffer, uint64_t offset) override;
        void traceRays(const StridedDeviceAddressRegion& rayGen, const StridedDeviceAddressRegion& miss, const StridedDeviceAddressRegion& hitGroup, const StridedDeviceAddressRegion& callable, uint32_t width, uint32_t height, uint32_t depth = 1) override;

        void copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, const BufferCopyRegion& region = {}) override;
        void fillBuffer(Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value) override;
        void copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, std::span<const BufferCopyRegion> regions) override;

        void transitionTextureLayout(Texture& texture, TextureLayout oldLayout, TextureLayout newLayout) override;
        void transitionSwapchainLayout(Swapchain& swapchain, uint32_t imageIndex, TextureLayout oldLayout, TextureLayout newLayout) override;
        void resolveImage(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) override;
        void copyTexture(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) override;
        void copyTextureMips(Texture& srcTexture, uint32_t srcFirstMip, Texture& dstTexture, uint32_t dstFirstMip, uint32_t mipCount) override;

        void buildAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& dstAS) override;
        void updateAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& srcAS, AccelerationStructure& dstAS) override;
        void accelerationStructureBarrier(AccelerationStructureBarrierType barrierType = AccelerationStructureBarrierType::BuildToShaderRead) override;
        void resetQueries(QueryPool& pool, uint32_t first, uint32_t count) override;
        void writeCompactedSizes(std::span<AccelerationStructure* const> structures, QueryPool& pool, uint32_t firstQuery) override;
        void copyAccelerationStructure(AccelerationStructure& src, AccelerationStructure& dst, bool compact) override;
        void executionBarrier() override;
        void transferBarrier() override;
        void resourceBarriers(std::span<const TextureBarrierDesc> textures, std::span<const BufferBarrierDesc> buffers) override;

        void beginDebugLabel(const char* label) override;
        void endDebugLabel() override;

    private:
        void applyGraphicsStateBeforeDraw();
        uint64_t allocPushRing(const void* data, uint32_t size);
        void populateArgumentTable(MTL4::ArgumentTable* table, uint64_t tlabAddr);
        void bindArgumentsForCompute(MTL4::ComputeCommandEncoder* enc);
        void drawMeshTasksIndirectCountImpl(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset,
                                            uint32_t maxDrawCount, uint32_t stride, uint32_t argByteOffset);
        void flushOpenCommandBufferDebugGroups();
        uint64_t convertInstancesOnGpu(MTL4::ComputeCommandEncoder* enc, uint64_t srcAddress, uint32_t instanceCount, uint64_t& outByteSize);
        void enqueueLegacyRtOp(std::function<void(MTL::AccelerationStructureCommandEncoder*)> op);
        MTL4::CommandBuffer* currentActiveMtl4CommandBuffer();

        enum class DebugLabelTarget
        {
            None,
            CmdBuf,
            ComputeEncoder,
            RenderEncoder
        };

        struct Segment
        {
            bool isLegacyRt = false;
            NS::SharedPtr<MTL4::CommandBuffer> mtl4CmdBuf;
            std::vector<std::function<void(MTL::AccelerationStructureCommandEncoder*)>> legacyRtOps;
        };

        struct Slot
        {
            NS::SharedPtr<MTL4::CommandBuffer> commandBuffer;
            NS::SharedPtr<MTL4::CommandAllocator> ownAllocator;
            NS::SharedPtr<MTL::Buffer> pushRingBuffer;
            uint64_t pushOffset = 0;
            NS::SharedPtr<MTL::Buffer> convertedInstancesBuffer;
            uint64_t convertedInstancesCapacity = 0;
            uint64_t convertedInstancesOffset = 0;
            std::vector<NS::SharedPtr<MTL::IndirectCommandBuffer>> indirectMeshIcbs;
            size_t indirectMeshIcbCursor = 0;
            NS::SharedPtr<MTL::Buffer> indirectRangeBuffer;
            uint64_t indirectRangeOffset = 0;
            NS::SharedPtr<MTL::Buffer> sanitizedIndirectArgsBuffer;
            uint64_t sanitizedIndirectArgsCapacity = 0;
            uint64_t sanitizedIndirectArgsOffset = 0;
            NS::SharedPtr<MTL::Buffer> perDrawTlabBuffer;
            uint64_t perDrawTlabCapacity = 0;
            uint64_t perDrawTlabOffset = 0;
            std::vector<Segment> segments;
            std::vector<NS::SharedPtr<NS::Object>> retainedExternalObjects;
            bool mtl4Recording = false;
        };

        DeviceMTL& m_device;
        CommandAllocatorMTL& m_allocator;
        CommandBufferReset m_resetMode = CommandBufferReset::PerCommandBuffer;
        std::vector<Slot> m_slots;
        uint32_t m_activeSlot = 0;

        NS::SharedPtr<MTL4::ArgumentTable> m_computeArgTable;
        NS::SharedPtr<MTL4::ArgumentTable> m_vertexArgTable;
        NS::SharedPtr<MTL4::ArgumentTable> m_fragmentArgTable;
        NS::SharedPtr<MTL4::ArgumentTable> m_objectArgTable;
        NS::SharedPtr<MTL4::ArgumentTable> m_meshArgTable;
        NS::SharedPtr<MTL4::ComputeCommandEncoder> m_computeEncoder;
        NS::SharedPtr<MTL4::RenderCommandEncoder> m_renderEncoder;

        std::vector<DebugLabelTarget> m_debugLabelStack;
        uint32_t m_activeCbDebugDepth = 0;
        uint32_t m_activeComputeEncDebugDepth = 0;
        uint32_t m_activeRenderEncDebugDepth = 0;

        MTL::Stages m_pendingQueueBarrierStages = 0;
        bool m_hasEncodedWorkSinceLastBarrier = false;

        // Bound descriptor heaps & push data (256-byte TLAB in pushRingBuffer)
        uint64_t m_resourceHeapAddr = 0;
        uint64_t m_samplerHeapAddr = 0;
        uint64_t m_pushGpuAddr = 0;

        // Bound pipelines
        PipelineMTL* m_graphicsPipeline = nullptr;
        PipelineMTL* m_computePipeline = nullptr;
        MTL::RenderPipelineState* m_lastBoundRenderPso = nullptr;
        MTL::ComputePipelineState* m_lastBoundComputePso = nullptr;

        // Bound vertex/index buffers
        std::array<uint64_t, 8> m_vertexBufferAddrs{};
        uint64_t m_indexBufferAddr = 0;
        uint64_t m_indexBufferSize = 0;

        // Active render pass metadata
        RenderDesc m_pendingRenderDesc{};
        bool m_inRenderPass = false;
        bool m_hasOpenedRenderEncoderForPass = false;
        std::vector<MTL::PixelFormat> m_activeColorFormats;
        bool m_activeHasDepth = false;
        uint32_t m_activeRenderWidth = 0;
        uint32_t m_activeRenderHeight = 0;
        uint32_t m_activeSampleCount = 1;

        // Dynamic graphics state
        MTL::Viewport m_viewport{ 0.0, 0.0, 1.0, 1.0, 0.0, 1.0 };
        MTL::ScissorRect m_scissor{ 0, 0, 1, 1 };
        bool m_hasViewport = false;
        bool m_hasScissor = false;
        CullMode m_cullMode = CullMode::None;
        FrontFace m_frontFace = FrontFace::CounterClockWise;
        PolygonMode m_polygonMode = PolygonMode::Fill;
        bool m_depthTestEnable = false;
        bool m_depthWriteEnable = false;
        CompareOp m_depthCompareOp = CompareOp::Always;
        bool m_depthClampEnable = false;
        bool m_depthBiasEnable = false;
        float m_depthBiasConstant = 0.0f;
        float m_depthBiasClamp = 0.0f;
        float m_depthBiasSlope = 0.0f;
        uint32_t m_sampleCount = 1;
        bool m_alphaToCoverage = false;
        bool m_alphaToOne = false;
        bool m_rasterizerDiscard = false;
        std::array<bool, 8> m_colorBlendEnable{};
        std::array<ColorBlendEquation, 8> m_colorBlendEquation{};
        std::array<uint32_t, 8> m_colorWriteMask{
            ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All,
            ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All
        };
    };
}
