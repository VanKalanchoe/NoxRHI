#pragma once
#include <span>

#include "NRITypes.h"

namespace NRI
{
    class Pipeline; // Forward declaration
    class Texture;
    class Swapchain;
    class DescriptorHeap;
    class Buffer;
    class AccelerationStructure;
    class QueryPool;
    struct AccelerationStructureBuildDesc;
    
    enum class TextureLayout : uint8_t;

    enum class LoadOP{ load, clear, dontCare, none };
    enum class StoreOP{ store, dontCare, none };
    struct ClearColor{ float r, g, b, a; };
    struct ClearDepth{ float depth; uint32_t stencil; };
    struct Rect2D{ int32_t x, y; uint32_t width, height; }; // (the layout of NriRect2D)
    
    struct RenderAttachDesc
    {
        Swapchain* attachmentSwapchain;
        Texture* attachment;
        Texture* resolve;
        Swapchain* resolveSwapchain;
        uint32_t   resolveImageIndex = 0;
        LoadOP loadOP;
        StoreOP storeOP;
        ClearColor clearColor;
        ClearDepth clearDepth;
    };
    
    struct RenderDesc
    {
        Extent2D renderArea;
        std::vector<RenderAttachDesc> colorAttachments;
        RenderAttachDesc depthAttachment;
        bool isSwapchainPass = false;
    };
    
    enum class PipelineBindPoint
    {
        Graphics,
        Compute,
        RayTracing
    };

    struct StridedDeviceAddressRegion
    {
        uint64_t deviceAddress = 0;
        uint64_t stride = 0;
        uint64_t size = 0;
    };
    
    enum class PrimitiveTopology
    {
        TriangleList,
    };
    
    enum class PolygonMode
    {
        Fill,
        Line // needs the fillModeNonSolid feature (enabled by DeviceVK)
    };
    
    enum class CullMode
    {
        None,
        Back,
        Front
    };

    enum class FrontFace
    {
        ClockWise,
        CounterClockWise
    };
    
    enum class BlendFactor
    {
        One,
        Zero,
        SrcAlpha,
        OneMinusSrcAlpha,
        OneMinusSrcColor,
        SrcColor
    };
    
    enum class BlendOp
    {
        Add
    };
    
    struct  ColorBlendEquation
    {
        BlendFactor srcColorBlendFactor;
        BlendFactor dstColorBlendFactor;
        BlendOp     colorBlendOp;
        BlendFactor srcAlphaBlendFactor;
        BlendFactor dstAlphaBlendFactor;
        BlendOp     alphaBlendOp;
    };
    
    namespace ColorComponent 
    {
        constexpr uint32_t R = 0x00000001;
        constexpr uint32_t G = 0x00000002;
        constexpr uint32_t B = 0x00000004;
        constexpr uint32_t A = 0x00000008;
        constexpr uint32_t All = R | G | B | A;
    }
    
    struct BufferCopyRegion
    {
        uint64_t srcOffset = 0;
        uint64_t dstOffset = 0;
        uint64_t size      = 0;
    };
    
    // How a resource is used on either side of a barrier (synchronization2 access and pipeline stages). Image layouts stay
    // General (unified image layouts), so a barrier only tells the driver what changes hands.
    namespace AccessBits
    {
        constexpr uint32_t None = 0;
        constexpr uint32_t ShaderRead = 1 << 0;                 // sampled or storage read, buffer device address read
        constexpr uint32_t ShaderWrite = 1 << 1;                // storage write
        constexpr uint32_t ColorAttachmentRead = 1 << 2;
        constexpr uint32_t ColorAttachmentWrite = 1 << 3;
        constexpr uint32_t DepthStencilRead = 1 << 4;
        constexpr uint32_t DepthStencilWrite = 1 << 5;
        constexpr uint32_t TransferRead = 1 << 6;
        constexpr uint32_t TransferWrite = 1 << 7;
        constexpr uint32_t AccelerationStructureRead = 1 << 8;
        constexpr uint32_t AccelerationStructureWrite = 1 << 9;
        constexpr uint32_t IndirectRead = 1 << 10; // draw/dispatch arguments and draw counts
    }

    namespace StageBits
    {
        constexpr uint32_t None = 0;
        constexpr uint32_t Task = 1 << 0;
        constexpr uint32_t Mesh = 1 << 1;
        constexpr uint32_t Fragment = 1 << 2;
        constexpr uint32_t Compute = 1 << 3;
        constexpr uint32_t ColorAttachmentOutput = 1 << 4;
        constexpr uint32_t FragmentTests = 1 << 5; // early + late
        constexpr uint32_t Transfer = 1 << 6;      // copies and blits
        constexpr uint32_t AccelerationStructureBuild = 1 << 7;
        constexpr uint32_t Indirect = 1 << 8; // fetch of indirect arguments and draw counts
        constexpr uint32_t RayTracing = 1 << 9;
        constexpr uint32_t Vertex = 1 << 10;
    }

    struct ResourceState
    {
        uint32_t access = AccessBits::None;
        uint32_t stages = StageBits::None;
    };

    // Whole texture (all mips and layers).
    struct TextureBarrierDesc
    {
        Texture* texture = nullptr;
        ResourceState before;
        ResourceState after;
        uint32_t mipOffset = 0; // mips [mipOffset, mipOffset + mipCount), 0: every mip (a pass-local split: NriTextureBarrierDesc)
        uint32_t mipCount = 0;
    };

    struct BufferBarrierDesc
    {
        Buffer* buffer = nullptr;
        ResourceState before;
        ResourceState after;
    };

    enum class AccelerationStructureBarrierType : uint8_t
    {
        BuildToBuild,      // build write -> the next build's read (TLAS over BLAS) or write (shared scratch)
        BuildToShaderRead, // TLAS build/update write -> Fragment/Compute shader ray query read
        TransferToBuild    // Instance buffer transfer/write -> TLAS build read
    };
    
    class CommandBuffer
    {
    public:
        virtual ~CommandBuffer() = default;
        
        virtual void begin(uint32_t index = 0, bool oneTimeSubmit = false) = 0;
        virtual void end(uint32_t index = 0) = 0;
        virtual void beginRendering(RenderDesc& desc) = 0;
        virtual void endRendering() = 0;
        virtual void bindPipeline(PipelineBindPoint bindPoint, Pipeline& pipeline) = 0;
        
        virtual void setViewport(Extent2D swapChainExtent) = 0;
        virtual void setScissor(Extent2D swapChainExtent) = 0;
        virtual void setViewportWithCount(const ViewportBounds& bounds, float minDepth, float maxDepth) = 0;
        virtual void setScissorWithCount(const Extent2D& swapChainExtent) = 0;
        // A scissor rectangle at an offset (a tile of a shadow atlas).
        virtual void setScissorRect(int32_t x, int32_t y, uint32_t width, uint32_t height) = 0;
        // Rectangles of a colour attachment of the rendering in progress cleared to `color` (nriCmdClearColorRects).
        virtual void clearColorRects(uint32_t colorAttachmentIndex, const ClearColor& color, const Rect2D* rects, uint32_t rectCount) = 0;
        virtual void setVertexInput() = 0;
        virtual void setPrimitiveTopology(const PrimitiveTopology& topology) = 0;
        virtual void setPrimitiveRestartEnable(bool enable) = 0;
        virtual void setRasterizerDiscardEnable(bool enable) = 0;
        virtual void setPolygonMode(const PolygonMode& polygon) = 0;
        virtual void setCullMode(const CullMode& cullMode) = 0;
        virtual void setFrontFace(const FrontFace& frontFace) = 0;
        virtual void setDepthBiasEnable(bool enable) = 0;
        // Slope-scaled depth bias (shadow map depth passes): constant in units of the depth format's resolution, slope times the
        // triangle's depth slope, the sum clamped to `clamp` (0: no clamp). Applies while setDepthBiasEnable(true).
        virtual void setDepthBias(float constantFactor, float clamp, float slopeFactor) = 0;
        virtual void setDepthClampEnable(bool enable) = 0;
        virtual void setLineWidth(float lineWidth) = 0;
        virtual void setRasterizationSamples(uint32_t sampleCount) = 0;
        virtual void setSampleMask(uint32_t sampleCount, uint32_t sampleMask) = 0;
        virtual void setAlphaToCoverageEnable(bool enable) = 0;
        virtual void setAlphaToOneEnableEXT(bool enable) = 0;
        virtual void setDepthTestEnable(bool enable) = 0;
        virtual void setDepthWriteEnable(bool enable) = 0;
        virtual void setDepthCompareOp(const CompareOp& compareOp) = 0;
        virtual void setDepthBoundsTestEnable(bool enable) = 0;
        virtual void setStencilTestEnable(bool enable) = 0;
        virtual void setColorBlendEnable(uint32_t firstAttachment, bool enable) = 0;
        virtual void setColorBlendEquation(uint32_t firstAttachment, const ColorBlendEquation& blendEquation) = 0;
        virtual void setColorWriteMask(uint32_t firstAttachment, uint32_t colorWriteMask) = 0;
        virtual void setLogicOpEnable(bool enable) = 0;
        
        virtual void bindDescriptorHeaps(DescriptorHeap* resourceHeap, DescriptorHeap* samplerHeap) = 0;
        // After code outside NoxRHI recorded into this command buffer (NRD, Streamline / DLSS): binds again what that code may have
        // replaced -- the descriptor heaps bound last (and on D3D12 the root signature), and forgets the cached pipeline, so the next
        // bindPipeline really binds. NRD binds its own pipelines, descriptor sets and (D3D12) heaps; Streamline runs with manual hooking
        // and no command-list state tracking, so it restores nothing (NVIDIA's NRD sample calls RestoreBindings for the same reason).
        virtual void restoreBindingsAfterExternalWork() {}
        virtual void pushData(const void* data, uint32_t size) = 0;
        virtual void bindVertexBuffers(uint32_t firstBinding, Buffer& buffer, uint64_t offset) = 0;
        virtual void bindIndexBuffer(Buffer& buffer, uint64_t offet) = 0;
        virtual void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) = 0;
        virtual void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) = 0;
        virtual void drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) = 0;
        virtual void drawMeshTasksIndirect(Buffer& indirectBuffer, uint64_t offset, uint32_t drawCount, uint32_t stride) = 0;
        virtual void drawMeshTasksIndirect(uint64_t indirectBufferDeviceAddress, uint64_t offset, uint32_t drawCount, uint32_t stride) = 0;
        // Draw count read from countBuffer at countOffset (uint32_t, GPU-written), at most maxDrawCount.
        virtual void drawMeshTasksIndirectCount(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) = 0;
        virtual void drawMeshTasksIndirectCountWithDrawId(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride) = 0;
        virtual void dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) = 0;
        virtual void dispatchIndirect(Buffer& indirectBuffer, uint64_t offset) = 0;
        virtual void traceRays(const StridedDeviceAddressRegion& rayGen, const StridedDeviceAddressRegion& miss, const StridedDeviceAddressRegion& hitGroup, const StridedDeviceAddressRegion& callable, uint32_t width, uint32_t height, uint32_t depth = 1) = 0;
        
        virtual void copyBuffer(class Buffer& srcBuffer, class Buffer& dstBuffer, const BufferCopyRegion& region = {}) = 0;
        // Repeats a 32-bit value over a range (a transfer write).
        virtual void fillBuffer(class Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value) = 0;
        // Several regions in one copy (e.g. scattering changed records from staging into a persistent buffer).
        virtual void copyBuffer(class Buffer& srcBuffer, class Buffer& dstBuffer, std::span<const BufferCopyRegion> regions) = 0;
        
        virtual void transitionTextureLayout(Texture& texture, TextureLayout oldLayout, TextureLayout newLayout) = 0;
        virtual void transitionSwapchainLayout(Swapchain& swapchain, uint32_t imageIndex, TextureLayout oldLayout, TextureLayout newLayout) = 0;
        virtual void resolveImage(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) = 0;
        // Direct (non-MSAA) same-format image copy, e.g. snapshotting the current G-buffer into a
        // "previous frame" texture for temporal reprojection validity checks.
        virtual void copyTexture(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height) = 0;
        // Whole mips from one image to another of the same format (a streamed texture moving to a new image): source mip
        // srcFirstMip + i to destination mip dstFirstMip + i, both in the general layout. Copy work only (transfer queue).
        virtual void copyTextureMips(Texture& srcTexture, uint32_t srcFirstMip, Texture& dstTexture, uint32_t dstFirstMip, uint32_t mipCount) = 0;
        
        virtual void buildAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& dstAS) = 0;
        virtual void updateAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& srcAS, AccelerationStructure& dstAS) = 0;
        virtual void accelerationStructureBarrier(AccelerationStructureBarrierType barrierType = AccelerationStructureBarrierType::BuildToShaderRead) = 0;
        // Compaction: the compacted size of each structure (built with AllowCompaction, a BuildToBuild barrier after the
        // build) into consecutive queries, reset first; then a copy into a structure created with that size. A copy runs
        // at the build stage: a BuildToBuild barrier orders it before the builds and traces that read the copy.
        virtual void resetQueries(QueryPool& pool, uint32_t first, uint32_t count) = 0;
        virtual void writeCompactedSizes(std::span<AccelerationStructure* const> structures, QueryPool& pool, uint32_t firstQuery) = 0;
        virtual void copyAccelerationStructure(AccelerationStructure& src, AccelerationStructure& dst, bool compact) = 0;
        virtual void executionBarrier() = 0;
        // Copies after this start once the copies before it have written (transfer stages only, so a transfer queue can
        // record it where executionBarrier's attachment accesses are not supported).
        virtual void transferBarrier() = 0;
        // Barriers scoped to the given resources, recorded as one pipeline barrier.
        virtual void resourceBarriers(std::span<const TextureBarrierDesc> textures, std::span<const BufferBarrierDesc> buffers) = 0;

        // Named regions for capture tools (RenderDoc, Nsight) and validation messages; no-op without debug utils.
        virtual void beginDebugLabel(const char* label) = 0;
        virtual void endDebugLabel() = 0;

        // Parallel recording deferred state tracking (D3D12 resolves initial transitions into a pre-chunk fixup list; no-op on Vulkan).
        virtual void setDeferredStateTracking(bool enable) { (void)enable; }
        virtual bool resolveDeferredBarriers(CommandBuffer& fixupCmd) { (void)fixupCmd; return false; }
    };
}
