// A pipeline whose build failed (a packaged game's shader cache without a binary and no compiler -- Noxiouse's crash on 2026-12-11):
// binding it records nothing, the draws / dispatches / ray traces after it are skipped until the next bind, the shader group queries
// answer like an empty pipeline, and nriPipelineHasFailed / nri::Pipeline::hasFailed say so. No GPU: counted by a command buffer here.
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "CHandles.h"
#include "NRI/NRI.h"
#include "NRI/Extensions/NRIMeshShader.h"
#include "NRI/Extensions/NRIRayTracing.h"

namespace
{
    using namespace NRI;

    int s_failures = 0;
    void Check(bool condition, const char* what)
    {
        std::printf("%s %s\n", condition ? "ok  " : "FAIL", what);
        if (!condition)
            ++s_failures;
    }

    class TestPipeline final : public NRI::Pipeline
    {
    public:
        explicit TestPipeline(std::string error, bool building = false) : m_error(std::move(error)), m_building(building) {}
        std::string buildError() const override { return m_error; }
        bool buildFailed() const override { return !m_building && !m_error.empty(); }
        const std::vector<uint8_t>& getShaderGroupHandles() const override { static const std::vector<uint8_t> handles(64, 1); return handles; }
        uint32_t getShaderGroupHandleSize() const override { return 32; }
    private:
        std::string m_error;
        bool m_building = false;
    };

    // A device whose pipeline builds throw, as D3D12's and the synchronous Vulkan / Metal builds do on a missing binary (API None, so
    // nriCreatePipeline calls createPipelineNoCompiler).
    class ThrowingDevice final : public NRI::Device
    {
    public:
        std::unique_ptr<Swapchain> createSwapchain(const SwapchainDesc&) override { return nullptr; }
        std::unique_ptr<Pipeline> createPipeline(const PipelineDesc& desc, ShaderCompiler&) override { return createPipelineNoCompiler(desc); }
        std::unique_ptr<Pipeline> createPipelineNoCompiler(const PipelineDesc&) override
        {
            throw std::runtime_error("No precompiled binary for 'ReSTIRDIFinalShadingGraphMask.slang' and slang.dll is not available");
        }
        std::unique_ptr<CommandAllocator> createCommandAllocator(CommandBufferReset, QueueType) override { return nullptr; }
        std::unique_ptr<TimelineSemaphore> createTimelineSemaphore(uint64_t) override { return nullptr; }
        bool hasDedicatedTransferQueue() const override { return false; }
        std::unique_ptr<Texture2D> createTexture(const TextureDesc&) override { return nullptr; }
        std::unique_ptr<Buffer> createBuffer(const BufferDesc&) override { return nullptr; }
        std::unique_ptr<DescriptorHeap> createDescriptorHeap(const DescriptorHeapDesc&) override { return nullptr; }
        AccelerationStructureBuildSizes getAccelerationStructureBuildSizes(const AccelerationStructureBuildDesc&) override { return {}; }
        std::unique_ptr<AccelerationStructure> createAccelerationStructure(const AccelerationStructureDesc&) override { return nullptr; }
        std::unique_ptr<QueryPool> createQueryPool(const QueryPoolDesc&) override { return nullptr; }
        std::unique_ptr<GpuProfiler> createGpuProfiler(uint32_t) override { return nullptr; }
        void beginFrame(uint32_t) override {}
        bool isMemoryBudgetSupported() const override { return false; }
        void getMemoryStats(std::vector<MemoryHeapStats>&) const override {}
        uint64_t getTextureBytes() const override { return 0; }
        void shutdown() override {}
        uint32_t getMSAASampleCount() const override { return 1; }
        void submitAndWait(CommandBuffer&, uint32_t) override {}
        void submitCommandBuffers(std::span<CommandBuffer* const>, Swapchain&, uint32_t, uint32_t, std::span<const TimelinePoint>) override {}
        void submit(QueueType, std::span<CommandBuffer* const>, std::span<const TimelinePoint>, std::span<const TimelinePoint>) override {}
        void waitIdle() override {}
        GraphicsAPI getAPI() const override { return GraphicsAPI::None; }
    };

    class CountingCommandBuffer final : public NRI::CommandBuffer
    {
    public:
        int Binds = 0;
        int Work = 0;
        void begin(uint32_t, bool) override {}
        void end(uint32_t) override {}
        void beginRendering(RenderDesc&) override {}
        void endRendering() override {}
        void bindPipeline(PipelineBindPoint, Pipeline&) override { ++Binds; }

        void setViewport(Extent2D) override {}
        void setScissor(Extent2D) override {}
        void setViewportWithCount(const ViewportBounds&, float, float) override {}
        void setScissorWithCount(const Extent2D&) override {}
        void setScissorRect(int32_t, int32_t, uint32_t, uint32_t) override {}
        void clearColorRects(uint32_t, const ClearColor&, const Rect2D*, uint32_t) override {}
        void setVertexInput() override {}
        void setPrimitiveTopology(const PrimitiveTopology&) override {}
        void setPrimitiveRestartEnable(bool) override {}
        void setRasterizerDiscardEnable(bool) override {}
        void setPolygonMode(const PolygonMode&) override {}
        void setCullMode(const CullMode&) override {}
        void setFrontFace(const FrontFace&) override {}
        void setDepthBiasEnable(bool) override {}
        void setDepthBias(float, float, float) override {}
        void setDepthClampEnable(bool) override {}
        void setLineWidth(float) override {}
        void setRasterizationSamples(uint32_t) override {}
        void setSampleMask(uint32_t, uint32_t) override {}
        void setAlphaToCoverageEnable(bool) override {}
        void setAlphaToOneEnableEXT(bool) override {}
        void setDepthTestEnable(bool) override {}
        void setDepthWriteEnable(bool) override {}
        void setDepthCompareOp(const CompareOp&) override {}
        void setDepthBoundsTestEnable(bool) override {}
        void setStencilTestEnable(bool) override {}
        void setColorBlendEnable(uint32_t, bool) override {}
        void setColorBlendEquation(uint32_t, const ColorBlendEquation&) override {}
        void setColorWriteMask(uint32_t, uint32_t) override {}
        void setLogicOpEnable(bool) override {}

        void bindDescriptorHeaps(DescriptorHeap*, DescriptorHeap*) override {}
        void pushData(const void*, uint32_t) override {}
        void bindVertexBuffers(uint32_t, Buffer&, uint64_t) override {}
        void bindIndexBuffer(Buffer&, uint64_t) override {}
        void draw(uint32_t, uint32_t, uint32_t, uint32_t) override { ++Work; }
        void drawIndexed(uint32_t, uint32_t, uint32_t, int32_t, uint32_t) override {}
        void drawMeshTasks(uint32_t, uint32_t, uint32_t) override { ++Work; }
        void drawMeshTasksIndirect(Buffer&, uint64_t, uint32_t, uint32_t) override {}
        void drawMeshTasksIndirect(uint64_t, uint64_t, uint32_t, uint32_t) override {}
        void drawMeshTasksIndirectCount(Buffer&, uint64_t, Buffer&, uint64_t, uint32_t, uint32_t) override {}
        void drawMeshTasksIndirectCountWithDrawId(Buffer&, uint64_t, Buffer&, uint64_t, uint32_t, uint32_t) override {}
        void dispatch(uint32_t, uint32_t, uint32_t) override { ++Work; }
        void dispatchIndirect(Buffer&, uint64_t) override { ++Work; }
        void traceRays(const StridedDeviceAddressRegion&, const StridedDeviceAddressRegion&,
                       const StridedDeviceAddressRegion&, const StridedDeviceAddressRegion&,
                       uint32_t, uint32_t, uint32_t) override { ++Work; }

        void copyBuffer(Buffer&, Buffer&, const BufferCopyRegion&) override {}
        void fillBuffer(Buffer&, uint64_t, uint64_t, uint32_t) override {}
        void copyBuffer(Buffer&, Buffer&, std::span<const BufferCopyRegion>) override {}

        void transitionTextureLayout(Texture&, TextureLayout, TextureLayout) override {}
        void transitionSwapchainLayout(Swapchain&, uint32_t, TextureLayout, TextureLayout) override {}
        void resolveImage(Texture&, Texture&, uint32_t, uint32_t) override {}
        void copyTexture(Texture&, Texture&, uint32_t, uint32_t) override {}
        void copyTextureMips(Texture&, uint32_t, Texture&, uint32_t, uint32_t) override {}

        void buildAccelerationStructure(const AccelerationStructureBuildDesc&, uint64_t, AccelerationStructure&) override {}
        void updateAccelerationStructure(const AccelerationStructureBuildDesc&, uint64_t, AccelerationStructure&, AccelerationStructure&) override {}
        void accelerationStructureBarrier(AccelerationStructureBarrierType) override {}
        void resetQueries(QueryPool&, uint32_t, uint32_t) override {}
        void writeCompactedSizes(std::span<AccelerationStructure* const>, QueryPool&, uint32_t) override {}
        void copyAccelerationStructure(AccelerationStructure&, AccelerationStructure&, bool) override {}
        void executionBarrier() override {}
        void transferBarrier() override {}
        void resourceBarriers(std::span<const TextureBarrierDesc>, std::span<const BufferBarrierDesc>) override {}

        void beginDebugLabel(const char*) override {}
        void endDebugLabel() override {}
    };

}

int main()
{
    auto counting = std::make_shared<CountingCommandBuffer>();
    NriCommandBuffer_T cmd{ nullptr, nullptr, counting };
    NriPipeline_T good{ nullptr, std::make_shared<TestPipeline>("") };
    NriPipeline_T failed{ nullptr, std::make_shared<TestPipeline>("No precompiled binary for 'X.slang' and slang.dll is not available") };

    Check(!nriPipelineHasFailed(&good), "a pipeline that built has not failed");
    Check(nriPipelineHasFailed(&failed), "a pipeline whose build failed has failed");
    NriPipeline_T building{ nullptr, std::make_shared<TestPipeline>("will fail", true) };
    Check(!nriPipelineHasFailed(&building), "a pipeline still building has not failed yet (nriPipelineHasFailed does not wait)");

    nriCmdBegin(&cmd, 0, true);
    nriCmdBindPipeline(&cmd, NRI_PIPELINE_BIND_POINT_GRAPHICS, &good);
    nriCmdDraw(&cmd, 3, 1, 0, 0);
    Check(counting->Binds == 1 && counting->Work == 1, "a good pipeline is bound and its draw recorded");

    nriCmdBindPipeline(&cmd, NRI_PIPELINE_BIND_POINT_GRAPHICS, &failed);
    nriCmdDraw(&cmd, 3, 1, 0, 0);
    nriCmdDispatch(&cmd, 1, 1, 1);
    nriCmdDrawMeshTasks(&cmd, 1, 1, 1);
    nriCmdTraceRays(&cmd, nullptr, nullptr, nullptr, nullptr, 8, 8, 1);
    Check(counting->Binds == 1, "a failed pipeline is not bound");
    Check(counting->Work == 1, "the draws, dispatches and ray traces after it are skipped");
    Check(failed.failureLogged.load(), "its failure is reported (once)");

    nriCmdBindPipeline(&cmd, NRI_PIPELINE_BIND_POINT_COMPUTE, &good);
    nriCmdDispatch(&cmd, 1, 1, 1);
    Check(counting->Binds == 2 && counting->Work == 2, "the next good bind records work again");

    nriCmdBindPipeline(&cmd, NRI_PIPELINE_BIND_POINT_GRAPHICS, &failed);
    nriCmdBegin(&cmd, 0, true);
    nriCmdDraw(&cmd, 3, 1, 0, 0);
    Check(counting->Work == 3, "beginning the command buffer again clears the skip");

    uint32_t bytes = 99;
    Check(nriGetPipelineShaderGroupHandles(&failed, &bytes) == nullptr && bytes == 0, "a failed pipeline has no shader group handles");
    Check(nriGetPipelineShaderGroupHandleSize(&failed) == 0, "nor a handle size");
    Check(nriGetPipelineShaderGroupHandles(&good, &bytes) != nullptr && bytes == 64, "a good pipeline keeps its handles");

    // A create that throws (D3D12, ray tracing, buildNow) gives back a pipeline that did not build -- the engine's start-up crashed on it.
    NriDevice_T device{ std::make_shared<ThrowingDevice>() };
    NriPipelineDesc desc{};
    desc.type = NRI_PIPELINE_COMPUTE;
    NriPipeline created = nullptr;
    Check(nriCreatePipeline(&device, &desc, nullptr, &created) == NRI_SUCCESS && created != nullptr, "a create that fails still gives a pipeline");
    Check(nriPipelineHasFailed(created), "which has failed");
    Check(std::string(nriGetPipelineError(created)).find("No precompiled binary") != std::string::npos, "and says why");
    Check(std::string(nriGetPipelineError(&good)).empty(), "a pipeline that built has no error");
    const int workBefore = counting->Work;
    nriCmdBindPipeline(&cmd, NRI_PIPELINE_BIND_POINT_COMPUTE, created);
    nriCmdDispatch(&cmd, 1, 1, 1);
    Check(counting->Work == workBefore, "its dispatch is skipped");
    delete created; // (nriDestroyPipeline defers through the device's deletion queue; this device has none to drain)

    desc.forceCompile = true; // a hot reload keeps the pipeline that works: the error is returned
    NriPipeline reloaded = nullptr;
    Check(nriCreatePipeline(&device, &desc, nullptr, &reloaded) == NRI_ERROR_INTERNAL && reloaded == nullptr, "a hot reload that fails returns the error");

    std::printf("%s (%d failed)\n", s_failures == 0 ? "PipelineFailure: passed" : "PipelineFailure: FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
