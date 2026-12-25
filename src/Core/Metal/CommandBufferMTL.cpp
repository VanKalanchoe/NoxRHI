#include "CommandBufferMTL.h"
#include "AccelerationStructureMTL.h"
#include "BufferMTL.h"
#include "CommandAllocatorMTL.h"
#include "DescriptorHeapMTL.h"
#include "DeviceMTL.h"
#include "PipelineMTL.h"
#include "QueryPoolMTL.h"
#include "SwapchainMTL.h"
#include "TextureMTL.h"
#include "../Log.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace NRI
{
    namespace
    {
        constexpr MTL::Stages kComputeEncoderStages =
            MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure;
        constexpr MTL::Stages kRenderEncoderStages =
            MTL::StageVertex | MTL::StageFragment | MTL::StageObject | MTL::StageMesh;
    }

    CommandBufferMTL::CommandBufferMTL(DeviceMTL& device, CommandAllocatorMTL& allocator, uint32_t framesInFlight, CommandBufferReset resetMode)
        : m_device(device), m_allocator(allocator), m_resetMode(resetMode)
    {
        ScopedAutoreleasePool pool;

        const uint32_t count = std::max(framesInFlight, 1u);
        m_slots.resize(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            m_slots[i].commandBuffer = NS::TransferPtr(m_device.getNativeDevice()->newCommandBuffer());
            if (!m_slots[i].commandBuffer)
                throw std::runtime_error("Metal 4: failed to create MTL4::CommandBuffer.");

            if (m_resetMode == CommandBufferReset::PerCommandBuffer)
            {
                m_slots[i].ownAllocator = NS::TransferPtr(m_device.getNativeDevice()->newCommandAllocator());
                if (!m_slots[i].ownAllocator)
                    throw std::runtime_error("Metal 4: failed to create per-slot MTL4::CommandAllocator.");
            }

            m_slots[i].pushRingBuffer = NS::TransferPtr(
                m_device.getNativeDevice()->newBuffer(static_cast<NS::UInteger>(kPushRingSize), MTL::ResourceStorageModeShared));
            if (!m_slots[i].pushRingBuffer)
                throw std::runtime_error("Metal 4: failed to allocate push data ring buffer.");
            std::memset(m_slots[i].pushRingBuffer->contents(), 0, kMetalTlabBytes);
            m_slots[i].pushOffset = kMetalTlabBytes;
            m_device.addResidentAllocation(m_slots[i].pushRingBuffer.get());
        }

        NS::Error* error = nullptr;
        auto argDesc = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
        argDesc->setMaxBufferBindCount(16);
        argDesc->setMaxTextureBindCount(0);
        argDesc->setMaxSamplerStateBindCount(0);
        argDesc->setInitializeBindings(true);
        auto makeArgTable = [&]() -> NS::SharedPtr<MTL4::ArgumentTable>
        {
            auto tbl = NS::TransferPtr(m_device.getNativeDevice()->newArgumentTable(argDesc.get(), &error));
            if (!tbl)
                throw std::runtime_error("Metal 4: failed to create MTL4::ArgumentTable: " + MetalErrorString(error));
            return tbl;
        };
        m_computeArgTable = makeArgTable();
        m_vertexArgTable = makeArgTable();
        m_fragmentArgTable = makeArgTable();
        m_objectArgTable = makeArgTable();
        m_meshArgTable = makeArgTable();
    }

    CommandBufferMTL::~CommandBufferMTL()
    {
        m_computeEncoder.reset();
        m_renderEncoder.reset();
        m_computeArgTable.reset();
        m_vertexArgTable.reset();
        m_fragmentArgTable.reset();
        m_objectArgTable.reset();
        m_meshArgTable.reset();

        std::vector<NS::SharedPtr<MTL::Buffer>> rings;
        std::vector<NS::SharedPtr<MTL::IndirectCommandBuffer>> icbs;
        rings.reserve(m_slots.size() * 2);
        for (auto& slot : m_slots)
        {
            if (slot.pushRingBuffer)
                rings.push_back(std::move(slot.pushRingBuffer));
            if (slot.convertedInstancesBuffer)
                rings.push_back(std::move(slot.convertedInstancesBuffer));
            if (slot.indirectRangeBuffer)
                rings.push_back(std::move(slot.indirectRangeBuffer));
            if (slot.sanitizedIndirectArgsBuffer)
                rings.push_back(std::move(slot.sanitizedIndirectArgsBuffer));
            if (slot.perDrawTlabBuffer)
                rings.push_back(std::move(slot.perDrawTlabBuffer));
            for (auto& icb : slot.indirectMeshIcbs)
            {
                if (icb)
                    icbs.push_back(std::move(icb));
            }
            slot.indirectMeshIcbs.clear();
            slot.segments.clear();
            slot.commandBuffer.reset();
            slot.ownAllocator.reset();
            // Release external objects (e.g. MTL4FX scalers) only after command buffers referencing them are destroyed.
            slot.retainedExternalObjects.clear();
        }
        m_slots.clear();

        if (!rings.empty() || !icbs.empty())
        {
            DeviceMTL* dev = &m_device;
            dev->enqueueDeferredDeletion([dev, rings = std::move(rings), icbs = std::move(icbs)]() mutable
            {
                for (auto& r : rings)
                {
                    dev->unregisterBufferRange(static_cast<uint64_t>(r->gpuAddress()));
                    dev->removeResidentAllocation(r.get());
                }
                for (auto& icb : icbs)
                    dev->removeResidentAllocation(icb.get());
                icbs.clear();
                rings.clear();
            });
        }
    }

    MTL4::RenderCommandEncoder* CommandBufferMTL::getActiveRenderEncoder()
    {
        return m_inRenderPass ? ensureRenderEncoder() : nullptr;
    }

    MTL4::CommandBuffer* CommandBufferMTL::getNativeCommandBuffer(uint32_t slotIndex) const
    {
        const uint32_t idx = slotIndex < m_slots.size() ? slotIndex : 0u;
        return m_slots[idx].commandBuffer.get();
    }

    void CommandBufferMTL::writeTimestamp(MTL4::CounterHeap* counterHeap, uint32_t index)
    {
        if (!counterHeap)
            return;
        if (m_renderEncoder)
        {
            m_renderEncoder->writeTimestamp(MTL4::TimestampGranularityRelaxed, MTL::RenderStageFragment, counterHeap, index);
            return;
        }
        if (m_computeEncoder)
        {
            m_computeEncoder->writeTimestamp(MTL4::TimestampGranularityRelaxed, counterHeap, index);
            return;
        }
        currentActiveMtl4CommandBuffer()->writeTimestampIntoHeap(counterHeap, index);
    }

    MTL4::CommandBuffer* CommandBufferMTL::currentActiveMtl4CommandBuffer()
    {
        Slot& slot = m_slots[m_activeSlot];
        if (slot.segments.empty() || slot.segments.back().isLegacyRt)
        {
            Segment seg;
            seg.isLegacyRt = false;
            if (slot.segments.empty())
                seg.mtl4CmdBuf = slot.commandBuffer;
            else
                seg.mtl4CmdBuf = NS::TransferPtr(m_device.getNativeDevice()->newCommandBuffer());

            MTL4::CommandAllocator* alloc = (m_resetMode == CommandBufferReset::PerCommandBuffer)
                ? slot.ownAllocator.get()
                : m_allocator.getNativeAllocator();
            if (MTL4::CommandBufferOptions* opts = m_device.getCommandBufferOptions())
                seg.mtl4CmdBuf->beginCommandBuffer(alloc, opts);
            else
                seg.mtl4CmdBuf->beginCommandBuffer(alloc);
            slot.segments.push_back(std::move(seg));
            slot.mtl4Recording = true;
            m_pendingQueueBarrierStages = 0;
        }
        return slot.segments.back().mtl4CmdBuf.get();
    }

    void CommandBufferMTL::enqueueLegacyRtOp(std::function<void(MTL::AccelerationStructureCommandEncoder*)> op)
    {
        Slot& slot = m_slots[m_activeSlot];
        if (m_inRenderPass || m_renderEncoder)
            endRendering();
        if (m_computeEncoder)
            endComputeEncoder();

        if (slot.mtl4Recording && !slot.segments.empty() && !slot.segments.back().isLegacyRt)
        {
            flushOpenCommandBufferDebugGroups();
            slot.segments.back().mtl4CmdBuf->endCommandBuffer();
            slot.mtl4Recording = false;
        }

        if (slot.segments.empty() || !slot.segments.back().isLegacyRt)
        {
            Segment seg;
            seg.isLegacyRt = true;
            slot.segments.push_back(std::move(seg));
        }
        slot.segments.back().legacyRtOps.push_back(std::move(op));
    }

    void CommandBufferMTL::submitToQueue(uint32_t slotIndex)
    {
        const uint32_t idx = slotIndex < m_slots.size() ? slotIndex : 0u;
        Slot& slot = m_slots[idx];
        MTL4::CommandQueue* q4 = m_device.getNativeQueue();
        MTL::CommandQueue* q3 = m_device.getLegacyRtQueue();
        MTL::SharedEvent* bridge = m_device.getBridgeEvent();

        bool lastWasLegacy = false;
        bool hasPriorWork = false;
        for (const Segment& seg : slot.segments)
        {
            if (!seg.isLegacyRt)
            {
                if (!seg.mtl4CmdBuf)
                    continue;
                if (hasPriorWork && lastWasLegacy && bridge)
                {
                    // Already signaled by the legacy RT command buffer below; wait before running Metal 4.
                }
                const MTL4::CommandBuffer* cbs[1] = { seg.mtl4CmdBuf.get() };
                if (MTL4::CommitOptions* opts = m_device.getCommitOptions())
                    q4->commit(cbs, 1, opts);
                else
                    q4->commit(cbs, 1);
                lastWasLegacy = false;
                hasPriorWork = true;
            }
            else if (q3 && !seg.legacyRtOps.empty())
            {
                uint64_t waitVal = 0;
                if (hasPriorWork && !lastWasLegacy && bridge)
                {
                    waitVal = m_device.nextBridgeEventValue();
                    q4->signalEvent(bridge, waitVal);
                }

                MTL::CommandBuffer* cb3 = q3->commandBuffer();
                if (waitVal != 0 && bridge)
                    cb3->encodeWait(bridge, waitVal);

                MTL::AccelerationStructureCommandEncoder* ase = cb3->accelerationStructureCommandEncoder();
                for (const auto& op : seg.legacyRtOps)
                    op(ase);
                ase->endEncoding();

                const uint64_t doneVal = m_device.nextBridgeEventValue();
                if (bridge)
                    cb3->encodeSignalEvent(bridge, doneVal);
                cb3->commit();
                if (bridge)
                    q4->wait(bridge, doneVal);

                lastWasLegacy = true;
                hasPriorWork = true;
            }
        }
    }

    MTL4::ComputeCommandEncoder* CommandBufferMTL::ensureComputeEncoder()
    {
        if (m_renderEncoder)
            throw std::runtime_error("Metal 4: cannot open compute/copy encoder while a render pass is active.");
        if (!m_computeEncoder)
        {
            MTL4::CommandBuffer* cb = currentActiveMtl4CommandBuffer();
            m_computeEncoder = NS::RetainPtr(cb->computeCommandEncoder());
            m_lastBoundComputePso = nullptr;
            if (m_pendingQueueBarrierStages != 0)
            {
                m_computeEncoder->barrierAfterQueueStages(m_pendingQueueBarrierStages, kComputeEncoderStages, MTL4::VisibilityOptionDevice);
                m_pendingQueueBarrierStages = 0;
            }
        }
        return m_computeEncoder.get();
    }

    void CommandBufferMTL::endComputeEncoder()
    {
        if (m_computeEncoder)
        {
            while (m_activeComputeEncDebugDepth > 0)
            {
                m_computeEncoder->popDebugGroup();
                --m_activeComputeEncDebugDepth;
            }
            m_computeEncoder->endEncoding();
            m_computeEncoder.reset();
            m_lastBoundComputePso = nullptr;
            if (m_hasEncodedWorkSinceLastBarrier)
                m_pendingQueueBarrierStages |= kComputeEncoderStages;
        }
    }

    void CommandBufferMTL::begin(uint32_t index, bool /*oneTimeSubmit*/)
    {
        ScopedAutoreleasePool pool;
        m_activeSlot = index < m_slots.size() ? index : 0u;
        Slot& slot = m_slots[m_activeSlot];
        slot.pushOffset = kMetalTlabBytes;
        slot.convertedInstancesOffset = 0;
        slot.indirectMeshIcbCursor = 0;
        slot.indirectRangeOffset = 0;
        slot.sanitizedIndirectArgsOffset = 0;
        slot.perDrawTlabOffset = 0;
        slot.segments.clear();
        slot.retainedExternalObjects.clear();
        slot.mtl4Recording = false;

        MTL4::CommandAllocator* alloc = (m_resetMode == CommandBufferReset::PerCommandBuffer)
            ? slot.ownAllocator.get()
            : m_allocator.getNativeAllocator();
        if (m_resetMode == CommandBufferReset::PerCommandBuffer && alloc)
            alloc->reset();

        currentActiveMtl4CommandBuffer();
        m_computeEncoder.reset();
        m_renderEncoder.reset();
        m_inRenderPass = false;
        m_hasOpenedRenderEncoderForPass = false;
        m_graphicsPipeline = nullptr;
        m_computePipeline = nullptr;
        m_lastBoundRenderPso = nullptr;
        m_lastBoundComputePso = nullptr;
        m_pendingQueueBarrierStages = 0;
        m_hasEncodedWorkSinceLastBarrier = false;
        m_pushGpuAddr = 0;
        m_hasViewport = false;
        m_hasScissor = false;
        m_cullMode = CullMode::None;
        m_frontFace = FrontFace::CounterClockWise;
        m_polygonMode = PolygonMode::Fill;
        m_depthTestEnable = false;
        m_depthWriteEnable = false;
        m_depthCompareOp = CompareOp::Always;
        m_depthClampEnable = false;
        m_depthBiasEnable = false;
        m_depthBiasConstant = 0.0f;
        m_depthBiasClamp = 0.0f;
        m_depthBiasSlope = 0.0f;
        m_sampleCount = 1;
        m_alphaToCoverage = false;
        m_alphaToOne = false;
        m_rasterizerDiscard = false;
        m_colorBlendEnable.fill(false);
        m_colorBlendEquation.fill(ColorBlendEquation{});
        m_colorWriteMask.fill(ColorComponent::All);
        m_debugLabelStack.clear();
        m_activeCbDebugDepth = 0;
        m_activeComputeEncDebugDepth = 0;
        m_activeRenderEncDebugDepth = 0;
    }

    void CommandBufferMTL::end(uint32_t index)
    {
        ScopedAutoreleasePool pool;
        if (m_inRenderPass || m_renderEncoder)
            endRendering();
        if (m_computeEncoder)
            endComputeEncoder();

        const uint32_t slotIdx = index < m_slots.size() ? index : m_activeSlot;
        Slot& slot = m_slots[slotIdx];
        if (slot.mtl4Recording && !slot.segments.empty() && !slot.segments.back().isLegacyRt)
        {
            flushOpenCommandBufferDebugGroups();
            slot.segments.back().mtl4CmdBuf->endCommandBuffer();
            slot.mtl4Recording = false;
        }
        m_debugLabelStack.clear();
    }

    void CommandBufferMTL::beginRendering(RenderDesc& desc)
    {
        ScopedAutoreleasePool pool;
        endComputeEncoder();

        m_pendingRenderDesc = desc;
        m_inRenderPass = true;
        m_hasOpenedRenderEncoderForPass = false;

        m_activeColorFormats.clear();
        m_activeHasDepth = false;
        m_activeRenderWidth = desc.renderArea.width;
        m_activeRenderHeight = desc.renderArea.height;
        m_activeSampleCount = 1;

        for (size_t i = 0; i < desc.colorAttachments.size(); ++i)
        {
            const RenderAttachDesc& ca = desc.colorAttachments[i];
            MTL::PixelFormat targetFmt = MTL::PixelFormatBGRA8Unorm_sRGB;
            uint32_t targetSamples = 1;
            bool valid = false;

            if (ca.attachment)
            {
                auto* texMtl = static_cast<TextureMTL*>(ca.attachment);
                valid = texMtl->getNativeTexture() != nullptr;
                targetFmt = texMtl->getPixelFormat();
                targetSamples = texMtl->getSampleCount();
            }
            else if (ca.attachmentSwapchain)
            {
                auto* scMtl = static_cast<SwapchainMTL*>(ca.attachmentSwapchain);
                valid = scMtl->getDrawableTexture(ca.resolveImageIndex) != nullptr;
                targetFmt = scMtl->getPixelFormat();
                targetSamples = 1;
            }
            if (!valid)
                continue;

            m_activeColorFormats.push_back(targetFmt);
            m_activeSampleCount = std::max(m_activeSampleCount, targetSamples);
        }

        if (desc.depthAttachment.attachment)
        {
            auto* depthMtl = static_cast<TextureMTL*>(desc.depthAttachment.attachment);
            m_activeHasDepth = true;
            m_activeSampleCount = std::max(m_activeSampleCount, depthMtl->getSampleCount());
        }
    }

    MTL4::RenderCommandEncoder* CommandBufferMTL::ensureRenderEncoder()
    {
        if (m_renderEncoder)
            return m_renderEncoder.get();
        if (!m_inRenderPass)
            return nullptr;

        ScopedAutoreleasePool pool;
        endComputeEncoder();

        const RenderDesc& desc = m_pendingRenderDesc;
        const bool resumingMidPass = m_hasOpenedRenderEncoderForPass;

        auto passDesc = NS::TransferPtr(MTL4::RenderPassDescriptor::alloc()->init());
        for (size_t i = 0; i < desc.colorAttachments.size(); ++i)
        {
            const RenderAttachDesc& ca = desc.colorAttachments[i];
            MTL::Texture* targetTex = nullptr;
            if (ca.attachment)
                targetTex = static_cast<TextureMTL*>(ca.attachment)->getNativeTexture();
            else if (ca.attachmentSwapchain)
            {
                auto* scMtl = static_cast<SwapchainMTL*>(ca.attachmentSwapchain);
                targetTex = scMtl->getDrawableTexture(ca.resolveImageIndex);
            }
            if (!targetTex)
                continue;

            MTL::Texture* resolveTex = nullptr;
            if (ca.resolve)
                resolveTex = static_cast<TextureMTL*>(ca.resolve)->getNativeTexture();
            else if (ca.resolveSwapchain)
            {
                auto* scMtl = static_cast<SwapchainMTL*>(ca.resolveSwapchain);
                resolveTex = scMtl->getDrawableTexture(ca.resolveImageIndex);
            }

            MTL::RenderPassColorAttachmentDescriptor* att = passDesc->colorAttachments()->object(i);
            att->setTexture(targetTex);
            att->setLoadAction(resumingMidPass ? MTL::LoadActionLoad : ToMetalLoadAction(ca.loadOP));
            const bool hasResolve = (resolveTex != nullptr);
            att->setStoreAction(ToMetalStoreAction(ca.storeOP, hasResolve));
            att->setClearColor(MTL::ClearColor::Make(ca.clearColor.r, ca.clearColor.g, ca.clearColor.b, ca.clearColor.a));
            if (hasResolve)
                att->setResolveTexture(resolveTex);
        }

        if (desc.depthAttachment.attachment)
        {
            auto* depthMtl = static_cast<TextureMTL*>(desc.depthAttachment.attachment);
            MTL::RenderPassDepthAttachmentDescriptor* da = passDesc->depthAttachment();
            da->setTexture(depthMtl->getNativeTexture());
            da->setLoadAction(resumingMidPass ? MTL::LoadActionLoad : ToMetalLoadAction(desc.depthAttachment.loadOP));
            da->setStoreAction(ToMetalStoreAction(desc.depthAttachment.storeOP, false));
            da->setClearDepth(desc.depthAttachment.clearDepth.depth);
        }

        if (m_activeRenderWidth > 0 && m_activeRenderHeight > 0)
        {
            passDesc->setRenderTargetWidth(m_activeRenderWidth);
            passDesc->setRenderTargetHeight(m_activeRenderHeight);
        }
        passDesc->setDefaultRasterSampleCount(m_activeSampleCount);

        MTL4::CommandBuffer* cb = currentActiveMtl4CommandBuffer();
        m_renderEncoder = NS::RetainPtr(cb->renderCommandEncoder(passDesc.get()));
        if (!m_renderEncoder)
            throw std::runtime_error("Metal 4: failed to create MTL4::RenderCommandEncoder.");

        if (m_pendingQueueBarrierStages != 0)
        {
            m_renderEncoder->barrierAfterQueueStages(m_pendingQueueBarrierStages, kRenderEncoderStages, MTL4::VisibilityOptionDevice);
            m_pendingQueueBarrierStages = 0;
        }

        m_hasOpenedRenderEncoderForPass = true;
        m_lastBoundRenderPso = nullptr;
        m_hasEncodedWorkSinceLastBarrier = true;
        return m_renderEncoder.get();
    }

    void CommandBufferMTL::endRendering()
    {
        if (!m_inRenderPass && !m_renderEncoder)
            return;
        // Execute clear-only passes that had no draws before endRendering().
        if (m_inRenderPass && !m_renderEncoder && !m_hasOpenedRenderEncoderForPass)
            ensureRenderEncoder();

        if (m_renderEncoder)
        {
            while (m_activeRenderEncDebugDepth > 0)
            {
                m_renderEncoder->popDebugGroup();
                --m_activeRenderEncDebugDepth;
            }
            m_renderEncoder->endEncoding();
            m_renderEncoder.reset();
            m_lastBoundRenderPso = nullptr;
            m_pendingQueueBarrierStages |= kRenderEncoderStages;
        }
        m_inRenderPass = false;
        m_hasOpenedRenderEncoderForPass = false;
    }

    void CommandBufferMTL::bindPipeline(PipelineBindPoint bindPoint, Pipeline& pipeline)
    {
        auto* mtlPipe = static_cast<PipelineMTL*>(&pipeline);
        mtlPipe->ensureBuilt();
        if (bindPoint == PipelineBindPoint::Compute)
        {
            m_computePipeline = mtlPipe;
            m_lastBoundComputePso = nullptr;
        }
        else if (bindPoint == PipelineBindPoint::Graphics)
        {
            m_graphicsPipeline = mtlPipe;
            m_lastBoundRenderPso = nullptr;
        }
    }

    void CommandBufferMTL::setViewport(Extent2D extent)
    {
        m_viewport = MTL::Viewport{ 0.0, 0.0, static_cast<double>(extent.width), static_cast<double>(extent.height), 0.0, 1.0 };
        m_hasViewport = true;
        if (m_renderEncoder)
            m_renderEncoder->setViewport(m_viewport);
    }

    void CommandBufferMTL::setScissor(Extent2D extent)
    {
        m_scissor = MTL::ScissorRect{ 0, 0, extent.width, extent.height };
        m_hasScissor = true;
        if (m_renderEncoder)
            m_renderEncoder->setScissorRect(m_scissor);
    }

    void CommandBufferMTL::setViewportWithCount(const ViewportBounds& bounds, float minDepth, float maxDepth)
    {
        double originY = bounds.y;
        double height = bounds.height;
        if (height < 0.0)
        {
            // NoxRHI's +Y-up convention passes negative height for Vulkan's Y-flip; Metal (like D3D12) is already +Y-up.
            originY += height;
            height = -height;
        }
        m_viewport = MTL::Viewport{ bounds.x, originY, bounds.width, height, minDepth, maxDepth };
        m_hasViewport = true;
        if (m_renderEncoder)
            m_renderEncoder->setViewport(m_viewport);
    }

    void CommandBufferMTL::setScissorWithCount(const Extent2D& extent)
    {
        setScissor(extent);
    }

    void CommandBufferMTL::setScissorRect(int32_t x, int32_t y, uint32_t width, uint32_t height)
    {
        const uint32_t cx = x < 0 ? 0u : static_cast<uint32_t>(x);
        const uint32_t cy = y < 0 ? 0u : static_cast<uint32_t>(y);
        m_scissor = MTL::ScissorRect{ cx, cy, width, height };
        m_hasScissor = true;
        if (m_renderEncoder)
            m_renderEncoder->setScissorRect(m_scissor);
    }

    void CommandBufferMTL::clearColorRects(uint32_t colorAttachmentIndex, const ClearColor& color, const Rect2D* rects, uint32_t rectCount)
    {
        if (!m_inRenderPass || !rects || rectCount == 0 || colorAttachmentIndex != 0 || m_activeColorFormats.empty())
            return;
        ensureRenderEncoder();
        if (!m_renderEncoder)
            return;

        MTL::RenderPipelineState* clearPso = m_device.getClearRectPipeline(m_activeColorFormats[0], m_activeSampleCount);
        if (!clearPso)
            return;

        const float rgba[4] = { color.r, color.g, color.b, color.a };
        const uint64_t clearPushAddr = allocPushRing(rgba, sizeof(rgba));

        m_renderEncoder->setRenderPipelineState(clearPso);
        m_lastBoundRenderPso = nullptr;
        m_renderEncoder->setCullMode(MTL::CullModeNone);
        if (m_activeHasDepth)
        {
            if (MTL::DepthStencilState* noDepth = m_device.getDepthStencilState(false, false, CompareOp::Always))
                m_renderEncoder->setDepthStencilState(noDepth);
        }
        m_renderEncoder->setViewport(MTL::Viewport{
            0.0, 0.0, static_cast<double>(std::max(m_activeRenderWidth, 1u)), static_cast<double>(std::max(m_activeRenderHeight, 1u)), 0.0, 1.0
        });
        m_fragmentArgTable->setAddress(clearPushAddr, 0);
        m_renderEncoder->setArgumentTable(m_fragmentArgTable.get(), MTL::RenderStageFragment);

        for (uint32_t i = 0; i < rectCount; ++i)
        {
            const uint32_t rx = rects[i].x < 0 ? 0u : static_cast<uint32_t>(rects[i].x);
            const uint32_t ry = rects[i].y < 0 ? 0u : static_cast<uint32_t>(rects[i].y);
            if (rx >= m_activeRenderWidth || ry >= m_activeRenderHeight || rects[i].width == 0 || rects[i].height == 0)
                continue;
            const uint32_t rw = std::min(rects[i].width, m_activeRenderWidth - rx);
            const uint32_t rh = std::min(rects[i].height, m_activeRenderHeight - ry);
            m_renderEncoder->setScissorRect(MTL::ScissorRect{ rx, ry, rw, rh });
            m_renderEncoder->drawPrimitives(MTL::PrimitiveTypeTriangle, 0, 3);
        }
    }

    void CommandBufferMTL::setVertexInput() {}
    void CommandBufferMTL::setPrimitiveTopology(const PrimitiveTopology& /*topology*/) {}
    void CommandBufferMTL::setPrimitiveRestartEnable(bool /*enable*/) {}
    void CommandBufferMTL::setRasterizerDiscardEnable(bool enable) { m_rasterizerDiscard = enable; }
    void CommandBufferMTL::setPolygonMode(const PolygonMode& polygon)
    {
        m_polygonMode = polygon;
        if (m_renderEncoder)
            m_renderEncoder->setTriangleFillMode(polygon == PolygonMode::Line ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill);
    }

    void CommandBufferMTL::setCullMode(const CullMode& cullMode)
    {
        m_cullMode = cullMode;
        if (m_renderEncoder)
            m_renderEncoder->setCullMode(ToMetalCullMode(cullMode));
    }

    void CommandBufferMTL::setFrontFace(const FrontFace& frontFace)
    {
        m_frontFace = frontFace;
        if (m_renderEncoder)
            m_renderEncoder->setFrontFacingWinding(ToMetalWinding(frontFace));
    }

    void CommandBufferMTL::setDepthBiasEnable(bool enable)
    {
        m_depthBiasEnable = enable;
        if (m_renderEncoder)
            m_renderEncoder->setDepthBias(enable ? m_depthBiasConstant : 0.0f, enable ? m_depthBiasSlope : 0.0f, enable ? m_depthBiasClamp : 0.0f);
    }

    void CommandBufferMTL::setDepthBias(float constantFactor, float clamp, float slopeFactor)
    {
        m_depthBiasConstant = constantFactor;
        m_depthBiasClamp = clamp;
        m_depthBiasSlope = slopeFactor;
        if (m_renderEncoder && m_depthBiasEnable)
            m_renderEncoder->setDepthBias(m_depthBiasConstant, m_depthBiasSlope, m_depthBiasClamp);
    }

    void CommandBufferMTL::setDepthClampEnable(bool enable)
    {
        m_depthClampEnable = enable;
        if (m_renderEncoder)
            m_renderEncoder->setDepthClipMode(enable ? MTL::DepthClipModeClamp : MTL::DepthClipModeClip);
    }

    void CommandBufferMTL::setLineWidth(float /*lineWidth*/) {}
    void CommandBufferMTL::setRasterizationSamples(uint32_t sampleCount) { m_sampleCount = std::max(sampleCount, 1u); }
    void CommandBufferMTL::setSampleMask(uint32_t /*sampleCount*/, uint32_t /*sampleMask*/) {}
    void CommandBufferMTL::setAlphaToCoverageEnable(bool enable) { m_alphaToCoverage = enable; }
    void CommandBufferMTL::setAlphaToOneEnableEXT(bool enable) { m_alphaToOne = enable; }
    void CommandBufferMTL::setDepthTestEnable(bool enable) { m_depthTestEnable = enable; }
    void CommandBufferMTL::setDepthWriteEnable(bool enable) { m_depthWriteEnable = enable; }
    void CommandBufferMTL::setDepthCompareOp(const CompareOp& compareOp) { m_depthCompareOp = compareOp; }
    void CommandBufferMTL::setDepthBoundsTestEnable(bool /*enable*/) {}
    void CommandBufferMTL::setStencilTestEnable(bool /*enable*/) {}

    void CommandBufferMTL::setColorBlendEnable(uint32_t firstAttachment, bool enable)
    {
        if (firstAttachment < m_colorBlendEnable.size())
            m_colorBlendEnable[firstAttachment] = enable;
    }

    void CommandBufferMTL::setColorBlendEquation(uint32_t firstAttachment, const ColorBlendEquation& blendEquation)
    {
        if (firstAttachment < m_colorBlendEquation.size())
            m_colorBlendEquation[firstAttachment] = blendEquation;
    }

    void CommandBufferMTL::setColorWriteMask(uint32_t firstAttachment, uint32_t colorWriteMask)
    {
        if (firstAttachment < m_colorWriteMask.size())
            m_colorWriteMask[firstAttachment] = colorWriteMask;
    }

    void CommandBufferMTL::setLogicOpEnable(bool /*enable*/) {}

    void CommandBufferMTL::bindDescriptorHeaps(DescriptorHeap* resourceHeap, DescriptorHeap* samplerHeap)
    {
        m_resourceHeapAddr = resourceHeap ? static_cast<DescriptorHeapMTL*>(resourceHeap)->getGPUAddress() : 0;
        m_samplerHeapAddr = samplerHeap ? static_cast<DescriptorHeapMTL*>(samplerHeap)->getGPUAddress() : 0;
    }

    void CommandBufferMTL::restoreBindingsAfterExternalWork()
    {
        m_lastBoundRenderPso = nullptr;
        m_lastBoundComputePso = nullptr;
    }

    uint64_t CommandBufferMTL::allocPushRing(const void* data, uint32_t size)
    {
        if (!data || size == 0)
            return 0;
        Slot& slot = m_slots[m_activeSlot];
        const uint64_t alignedSize = (static_cast<uint64_t>(size) + 15ull) & ~15ull;
        if (slot.pushOffset + alignedSize > kPushRingSize)
            throw std::runtime_error("Metal 4: command buffer push data ring exceeded 1 MB.");

        auto* dst = static_cast<uint8_t*>(slot.pushRingBuffer->contents()) + slot.pushOffset;
        std::memcpy(dst, data, size);
        const uint64_t gpuAddr = static_cast<uint64_t>(slot.pushRingBuffer->gpuAddress()) + slot.pushOffset;
        slot.pushOffset += alignedSize;
        return gpuAddr;
    }

    void CommandBufferMTL::pushData(const void* data, uint32_t size)
    {
        if (!data || size == 0)
            return;
        alignas(16) uint8_t tlab[kMetalTlabBytes]{};
        const uint32_t copyBytes = std::min<uint32_t>(size, kMetalPushDataMaxBytes);
        std::memcpy(tlab, data, copyBytes);
        m_pushGpuAddr = allocPushRing(tlab, kMetalTlabBytes);
    }

    void CommandBufferMTL::bindVertexBuffers(uint32_t firstBinding, Buffer& buffer, uint64_t offset)
    {
        if (firstBinding < m_vertexBufferAddrs.size())
            m_vertexBufferAddrs[firstBinding] = buffer.getDeviceAddress() + offset;
    }

    void CommandBufferMTL::bindIndexBuffer(Buffer& buffer, uint64_t offset)
    {
        m_indexBufferAddr = buffer.getDeviceAddress() + offset;
        m_indexBufferSize = buffer.getSize() > offset ? buffer.getSize() - offset : 0;
    }

    void CommandBufferMTL::populateArgumentTable(MTL4::ArgumentTable* table, uint64_t tlabAddr)
    {
        if (!table)
            return;
        if (m_resourceHeapAddr != 0)
            table->setAddress(m_resourceHeapAddr, kIRDescriptorHeapBindPoint);
        if (m_samplerHeapAddr != 0)
            table->setAddress(m_samplerHeapAddr, kIRSamplerHeapBindPoint);
        const uint64_t effectiveTlab = tlabAddr != 0
            ? tlabAddr
            : static_cast<uint64_t>(m_slots[m_activeSlot].pushRingBuffer->gpuAddress());
        table->setAddress(effectiveTlab, kIRArgumentBufferBindPoint);
    }

    void CommandBufferMTL::bindArgumentsForCompute(MTL4::ComputeCommandEncoder* enc)
    {
        populateArgumentTable(m_computeArgTable.get(), m_pushGpuAddr);
        enc->setArgumentTable(m_computeArgTable.get());
    }

    void CommandBufferMTL::applyGraphicsStateBeforeDraw()
    {
        if (!m_renderEncoder || !m_graphicsPipeline)
            return;

        const uint32_t effectiveSamples = std::max(m_sampleCount, m_activeSampleCount);
        MTL::RenderPipelineState* pso = m_graphicsPipeline->resolveGraphicsPipeline(
            m_activeColorFormats,
            effectiveSamples,
            m_colorBlendEnable,
            m_colorBlendEquation,
            m_colorWriteMask,
            m_alphaToCoverage,
            m_alphaToOne,
            !m_rasterizerDiscard);

        if (pso && pso != m_lastBoundRenderPso)
        {
            m_renderEncoder->setRenderPipelineState(pso);
            m_lastBoundRenderPso = pso;
        }

        if (m_hasViewport)
            m_renderEncoder->setViewport(m_viewport);
        else if (m_activeRenderWidth > 0 && m_activeRenderHeight > 0)
            m_renderEncoder->setViewport(MTL::Viewport{ 0.0, 0.0, static_cast<double>(m_activeRenderWidth), static_cast<double>(m_activeRenderHeight), 0.0, 1.0 });

        if (m_hasScissor)
            m_renderEncoder->setScissorRect(m_scissor);
        else if (m_activeRenderWidth > 0 && m_activeRenderHeight > 0)
            m_renderEncoder->setScissorRect(MTL::ScissorRect{ 0, 0, m_activeRenderWidth, m_activeRenderHeight });

        m_renderEncoder->setCullMode(ToMetalCullMode(m_cullMode));
        m_renderEncoder->setFrontFacingWinding(ToMetalWinding(m_frontFace));
        m_renderEncoder->setTriangleFillMode(m_polygonMode == PolygonMode::Line ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill);
        m_renderEncoder->setDepthClipMode(m_depthClampEnable ? MTL::DepthClipModeClamp : MTL::DepthClipModeClip);
        if (m_depthBiasEnable)
            m_renderEncoder->setDepthBias(m_depthBiasConstant, m_depthBiasSlope, m_depthBiasClamp);

        if (m_activeHasDepth)
        {
            MTL::DepthStencilState* dss = m_device.getDepthStencilState(m_depthTestEnable, m_depthWriteEnable, m_depthCompareOp);
            if (dss)
                m_renderEncoder->setDepthStencilState(dss);
        }

        if (m_graphicsPipeline->hasMeshShaders())
        {
            populateArgumentTable(m_objectArgTable.get(), m_pushGpuAddr);
            m_renderEncoder->setArgumentTable(m_objectArgTable.get(), MTL::RenderStageObject);

            populateArgumentTable(m_meshArgTable.get(), m_pushGpuAddr);
            m_renderEncoder->setArgumentTable(m_meshArgTable.get(), MTL::RenderStageMesh);

            populateArgumentTable(m_fragmentArgTable.get(), m_pushGpuAddr);
            m_renderEncoder->setArgumentTable(m_fragmentArgTable.get(), MTL::RenderStageFragment);
        }
        else
        {
            populateArgumentTable(m_vertexArgTable.get(), m_pushGpuAddr);
            m_renderEncoder->setArgumentTable(m_vertexArgTable.get(), MTL::RenderStageVertex);

            populateArgumentTable(m_fragmentArgTable.get(), m_pushGpuAddr);
            m_renderEncoder->setArgumentTable(m_fragmentArgTable.get(), MTL::RenderStageFragment);
        }
    }

    void CommandBufferMTL::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
    {
        if (!m_inRenderPass || !m_graphicsPipeline)
            return;
        ensureRenderEncoder();
        applyGraphicsStateBeforeDraw();
        if (m_graphicsPipeline->vertexNeedsDrawParams())
        {
            IRRuntimeDrawParams dp{};
            dp.draw = IRRuntimeDrawArgument{ vertexCount, instanceCount, firstVertex, firstInstance };
            const uint16_t idxType = kIRNonIndexedDraw;
            m_vertexArgTable->setAddress(allocPushRing(&dp, sizeof(dp)), kIRArgumentBufferDrawArgumentsBindPoint);
            m_vertexArgTable->setAddress(allocPushRing(&idxType, sizeof(idxType)), kIRArgumentBufferUniformsBindPoint);
            m_renderEncoder->setArgumentTable(m_vertexArgTable.get(), MTL::RenderStageVertex);
        }
        m_renderEncoder->drawPrimitives(MTL::PrimitiveTypeTriangle, firstVertex, vertexCount, instanceCount, firstInstance);
    }

    void CommandBufferMTL::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance)
    {
        if (!m_inRenderPass || !m_graphicsPipeline || m_indexBufferAddr == 0)
            return;
        ensureRenderEncoder();
        applyGraphicsStateBeforeDraw();
        const uint64_t byteOffset = static_cast<uint64_t>(firstIndex) * sizeof(uint32_t);
        const uint64_t remaining = m_indexBufferSize > byteOffset ? m_indexBufferSize - byteOffset : 0;
        if (m_graphicsPipeline->vertexNeedsDrawParams())
        {
            IRRuntimeDrawParams dp{};
            dp.drawIndexed = IRRuntimeDrawIndexedArgument{ indexCount, instanceCount, firstIndex, vertexOffset, firstInstance };
            const uint16_t idxType = static_cast<uint16_t>(MTL::IndexTypeUInt32 + 1);
            m_vertexArgTable->setAddress(allocPushRing(&dp, sizeof(dp)), kIRArgumentBufferDrawArgumentsBindPoint);
            m_vertexArgTable->setAddress(allocPushRing(&idxType, sizeof(idxType)), kIRArgumentBufferUniformsBindPoint);
            m_renderEncoder->setArgumentTable(m_vertexArgTable.get(), MTL::RenderStageVertex);
        }
        m_renderEncoder->drawIndexedPrimitives(
            MTL::PrimitiveTypeTriangle,
            indexCount,
            MTL::IndexTypeUInt32,
            m_indexBufferAddr + byteOffset,
            static_cast<NS::UInteger>(remaining),
            instanceCount,
            vertexOffset,
            firstInstance);
    }

    void CommandBufferMTL::drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
    {
        if (!m_inRenderPass || !m_graphicsPipeline || !m_graphicsPipeline->hasMeshShaders())
            return;
        ensureRenderEncoder();
        applyGraphicsStateBeforeDraw();
        m_renderEncoder->drawMeshThreadgroups(
            MTL::Size::Make(groupCountX, groupCountY, groupCountZ),
            m_graphicsPipeline->getObjectThreadgroupSize(),
            m_graphicsPipeline->getMeshThreadgroupSize());
    }

    void CommandBufferMTL::drawMeshTasksIndirect(Buffer& indirectBuffer, uint64_t offset, uint32_t drawCount, uint32_t stride)
    {
        drawMeshTasksIndirect(indirectBuffer.getDeviceAddress(), offset, drawCount, stride);
    }

    void CommandBufferMTL::drawMeshTasksIndirect(uint64_t indirectBufferDeviceAddress, uint64_t offset, uint32_t drawCount, uint32_t stride)
    {
        if (!m_inRenderPass || !m_graphicsPipeline || !m_graphicsPipeline->hasMeshShaders())
            return;
        ensureRenderEncoder();
        applyGraphicsStateBeforeDraw();
        const uint32_t step = stride != 0 ? stride : 12u;
        for (uint32_t i = 0; i < drawCount; ++i)
        {
            m_renderEncoder->drawMeshThreadgroups(
                indirectBufferDeviceAddress + offset + static_cast<uint64_t>(i) * step,
                m_graphicsPipeline->getObjectThreadgroupSize(),
                m_graphicsPipeline->getMeshThreadgroupSize());
        }
    }

    void CommandBufferMTL::drawMeshTasksIndirectCountImpl(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset,
                                                          uint32_t maxDrawCount, uint32_t stride, uint32_t argByteOffset)
    {
        if (!m_inRenderPass || !m_graphicsPipeline || !m_graphicsPipeline->hasMeshShaders() || maxDrawCount == 0)
            return;

        ScopedAutoreleasePool pool;

        // If a render encoder is already active in this pass, pause it so we can run the ICB preparation compute shader
        // and resume with LoadActionLoad afterwards. When this is the first draw in the pass, no render encoder is open yet.
        if (m_renderEncoder)
        {
            while (m_activeRenderEncDebugDepth > 0)
            {
                m_renderEncoder->popDebugGroup();
                --m_activeRenderEncDebugDepth;
            }
            m_renderEncoder->endEncoding();
            m_renderEncoder.reset();
            m_lastBoundRenderPso = nullptr;
            m_pendingQueueBarrierStages |= kRenderEncoderStages;
        }

        const bool needsPerDrawId = (argByteOffset > 0u);

        if (!m_device.supportsMeshIndirectCommandBuffers() || needsPerDrawId)
        {
            // Apple7/Apple8 (M1/M2) do not support mesh shaders in ICBs, and WithDrawId draws patch per-draw
            // uint32_t drawID (offset 0 of each indirect command record) into b1 (byte 252) of a per-draw TLAB.
            MTL::ComputePipelineState* sanitizePso = m_device.getSanitizeIndirectMeshDrawsPipeline();
            if (!sanitizePso)
                return;

            Slot& slot = m_slots[m_activeSlot];
            const uint64_t neededBytes = static_cast<uint64_t>(maxDrawCount) * 12ull;
            const uint64_t alignedBytes = (neededBytes + 15ull) & ~15ull;
            const uint64_t required = slot.sanitizedIndirectArgsOffset + alignedBytes;
            if (!slot.sanitizedIndirectArgsBuffer || required > slot.sanitizedIndirectArgsCapacity)
            {
                const uint64_t newCap = std::max<uint64_t>(required * 2ull, 64ull * 1024ull);
                auto newBuf = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(
                    static_cast<NS::UInteger>(newCap), MTL::ResourceStorageModePrivate));
                if (!newBuf)
                    throw std::runtime_error("Metal 4: failed to allocate sanitized indirect mesh args buffer.");
                m_device.addResidentAllocation(newBuf.get());
                if (slot.sanitizedIndirectArgsBuffer)
                {
                    auto oldBuf = std::move(slot.sanitizedIndirectArgsBuffer);
                    DeviceMTL* dev = &m_device;
                    dev->enqueueDeferredDeletion([dev, oldBuf = std::move(oldBuf)]() mutable
                    {
                        dev->removeResidentAllocation(oldBuf.get());
                        oldBuf.reset();
                    });
                }
                slot.sanitizedIndirectArgsBuffer = std::move(newBuf);
                slot.sanitizedIndirectArgsCapacity = newCap;
                slot.sanitizedIndirectArgsOffset = 0;
            }

            const uint64_t dstAddr = static_cast<uint64_t>(slot.sanitizedIndirectArgsBuffer->gpuAddress()) + slot.sanitizedIndirectArgsOffset;
            slot.sanitizedIndirectArgsOffset += alignedBytes;

            uint64_t dstTlabAddr = 0;
            if (needsPerDrawId)
            {
                const uint64_t tlabBytes = static_cast<uint64_t>(maxDrawCount) * kMetalTlabBytes;
                const uint64_t tlabReq = slot.perDrawTlabOffset + tlabBytes;
                if (!slot.perDrawTlabBuffer || tlabReq > slot.perDrawTlabCapacity)
                {
                    const uint64_t newCap = std::max<uint64_t>(tlabReq * 2ull, 256ull * 1024ull);
                    auto newBuf = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(
                        static_cast<NS::UInteger>(newCap), MTL::ResourceStorageModePrivate));
                    if (!newBuf)
                        throw std::runtime_error("Metal 4: failed to allocate per-draw TLAB buffer.");
                    m_device.addResidentAllocation(newBuf.get());
                    if (slot.perDrawTlabBuffer)
                    {
                        auto oldBuf = std::move(slot.perDrawTlabBuffer);
                        DeviceMTL* dev = &m_device;
                        dev->enqueueDeferredDeletion([dev, oldBuf = std::move(oldBuf)]() mutable
                        {
                            dev->removeResidentAllocation(oldBuf.get());
                            oldBuf.reset();
                        });
                    }
                    slot.perDrawTlabBuffer = std::move(newBuf);
                    slot.perDrawTlabCapacity = newCap;
                    slot.perDrawTlabOffset = 0;
                }
                dstTlabAddr = static_cast<uint64_t>(slot.perDrawTlabBuffer->gpuAddress()) + slot.perDrawTlabOffset;
                slot.perDrawTlabOffset += tlabBytes;
            }

            const uint64_t baseTlabAddr = m_pushGpuAddr != 0
                ? m_pushGpuAddr
                : static_cast<uint64_t>(slot.pushRingBuffer->gpuAddress());

            struct SanitizeMeshParams
            {
                uint64_t indirectAddr;
                uint64_t countAddr;
                uint64_t dstAddr;
                uint64_t baseTlabAddr;
                uint64_t dstTlabAddr;
                uint32_t maxDrawCount;
                uint32_t stride;
                uint32_t argByteOffset;
                uint32_t pad;
            } params{
                indirectBuffer.getDeviceAddress() + offset,
                countBuffer.getDeviceAddress() + countOffset,
                dstAddr,
                baseTlabAddr,
                dstTlabAddr,
                maxDrawCount,
                stride,
                argByteOffset,
                0u
            };

            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            const uint64_t sanitizePushAddr = allocPushRing(&params, sizeof(params));
            enc->setComputePipelineState(sanitizePso);
            m_lastBoundComputePso = nullptr;
            m_computeArgTable->setAddress(sanitizePushAddr, 0);
            enc->setArgumentTable(m_computeArgTable.get());
            const uint32_t groups = (maxDrawCount + 63u) / 64u;
            enc->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(64, 1, 1));
            m_hasEncodedWorkSinceLastBarrier = true;
            endComputeEncoder();

            ensureRenderEncoder();
            applyGraphicsStateBeforeDraw();
            const MTL::Size objTg = m_graphicsPipeline->getObjectThreadgroupSize();
            const MTL::Size meshTg = m_graphicsPipeline->getMeshThreadgroupSize();
            for (uint32_t i = 0; i < maxDrawCount; ++i)
            {
                if (needsPerDrawId)
                {
                    const uint64_t tlabAddr = dstTlabAddr + static_cast<uint64_t>(i) * kMetalTlabBytes;
                    m_objectArgTable->setAddress(tlabAddr, kIRArgumentBufferBindPoint);
                    m_renderEncoder->setArgumentTable(m_objectArgTable.get(), MTL::RenderStageObject);
                    m_meshArgTable->setAddress(tlabAddr, kIRArgumentBufferBindPoint);
                    m_renderEncoder->setArgumentTable(m_meshArgTable.get(), MTL::RenderStageMesh);
                    m_fragmentArgTable->setAddress(tlabAddr, kIRArgumentBufferBindPoint);
                    m_renderEncoder->setArgumentTable(m_fragmentArgTable.get(), MTL::RenderStageFragment);
                }
                m_renderEncoder->drawMeshThreadgroups(dstAddr + static_cast<uint64_t>(i) * 12ull, objTg, meshTg);
            }
            return;
        }

        MTL::ComputePipelineState* encodePso = m_device.getEncodeIndirectMeshDrawsPipeline();
        if (!encodePso)
            return;

        Slot& slot = m_slots[m_activeSlot];
        constexpr uint64_t kRangeBufferBytes = 64ull * 1024ull;
        if (!slot.indirectRangeBuffer)
        {
            slot.indirectRangeBuffer = NS::TransferPtr(
                m_device.getNativeDevice()->newBuffer(static_cast<NS::UInteger>(kRangeBufferBytes), MTL::ResourceStorageModePrivate));
            if (!slot.indirectRangeBuffer)
                throw std::runtime_error("Metal 4: failed to allocate indirect execution range buffer.");
            m_device.addResidentAllocation(slot.indirectRangeBuffer.get());
        }
        if (slot.indirectRangeOffset + 16ull > kRangeBufferBytes)
            throw std::runtime_error("Metal 4: exceeded per-frame indirect-count draw limit.");
        const uint64_t rangeGpuAddr = static_cast<uint64_t>(slot.indirectRangeBuffer->gpuAddress()) + slot.indirectRangeOffset;
        slot.indirectRangeOffset += 16ull;

        const size_t icbIdx = slot.indirectMeshIcbCursor++;
        if (slot.indirectMeshIcbs.size() <= icbIdx)
            slot.indirectMeshIcbs.resize(icbIdx + 1);

        if (!slot.indirectMeshIcbs[icbIdx] || slot.indirectMeshIcbs[icbIdx]->size() < maxDrawCount)
        {
            if (slot.indirectMeshIcbs[icbIdx])
            {
                auto oldIcb = std::move(slot.indirectMeshIcbs[icbIdx]);
                DeviceMTL* dev = &m_device;
                dev->enqueueDeferredDeletion([dev, oldIcb = std::move(oldIcb)]() mutable
                {
                    dev->removeResidentAllocation(oldIcb.get());
                    oldIcb.reset();
                });
            }

            auto icbDesc = NS::TransferPtr(MTL::IndirectCommandBufferDescriptor::alloc()->init());
            icbDesc->setCommandTypes(MTL::IndirectCommandTypeDrawMeshThreadgroups);
            icbDesc->setInheritBuffers(true);
            icbDesc->setInheritPipelineState(true);
            icbDesc->setInheritCullMode(true);
            icbDesc->setInheritDepthBias(true);
            icbDesc->setInheritDepthClipMode(true);
            icbDesc->setInheritDepthStencilState(true);
            icbDesc->setInheritFrontFacingWinding(true);
            icbDesc->setInheritTriangleFillMode(true);
            icbDesc->setMaxObjectBufferBindCount(0);
            icbDesc->setMaxMeshBufferBindCount(0);
            icbDesc->setMaxFragmentBufferBindCount(0);

            const NS::UInteger allocCount = std::max<NS::UInteger>(maxDrawCount, 64u);
            auto newIcb = NS::TransferPtr(m_device.getNativeDevice()->newIndirectCommandBuffer(
                icbDesc.get(), allocCount, MTL::ResourceStorageModePrivate));
            if (!newIcb)
                throw std::runtime_error("Metal 4: failed to create MTL::IndirectCommandBuffer for indirect-count mesh draws.");
            m_device.addResidentAllocation(newIcb.get());
            slot.indirectMeshIcbs[icbIdx] = std::move(newIcb);
        }

        MTL::IndirectCommandBuffer* icb = slot.indirectMeshIcbs[icbIdx].get();
        const MTL::Size objTg = m_graphicsPipeline->getObjectThreadgroupSize();
        const MTL::Size meshTg = m_graphicsPipeline->getMeshThreadgroupSize();

        struct IndirectMeshParams
        {
            MTL::ResourceID icb;
            uint64_t indirectAddr;
            uint64_t countAddr;
            uint64_t rangeAddr;
            uint32_t maxDrawCount;
            uint32_t stride;
            uint32_t argByteOffset;
            uint32_t objTgX;
            uint32_t objTgY;
            uint32_t objTgZ;
            uint32_t meshTgX;
            uint32_t meshTgY;
            uint32_t meshTgZ;
            uint32_t pad;
        } params{
            icb->gpuResourceID(),
            indirectBuffer.getDeviceAddress() + offset,
            countBuffer.getDeviceAddress() + countOffset,
            rangeGpuAddr,
            maxDrawCount,
            stride,
            argByteOffset,
            static_cast<uint32_t>(objTg.width),
            static_cast<uint32_t>(objTg.height),
            static_cast<uint32_t>(objTg.depth),
            static_cast<uint32_t>(meshTg.width),
            static_cast<uint32_t>(meshTg.height),
            static_cast<uint32_t>(meshTg.depth),
            0u
        };

        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        enc->resetCommandsInBuffer(icb, NS::Range::Make(0, maxDrawCount));
        enc->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch, MTL4::VisibilityOptionDevice);

        const uint64_t encodePushAddr = allocPushRing(&params, sizeof(params));
        enc->setComputePipelineState(encodePso);
        m_lastBoundComputePso = nullptr;
        m_computeArgTable->setAddress(encodePushAddr, 0);
        enc->setArgumentTable(m_computeArgTable.get());
        const uint32_t groups = (maxDrawCount + 63u) / 64u;
        enc->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(64, 1, 1));
        m_hasEncodedWorkSinceLastBarrier = true;
        endComputeEncoder();

        ensureRenderEncoder();
        applyGraphicsStateBeforeDraw();
        m_renderEncoder->executeCommandsInBuffer(icb, rangeGpuAddr);
    }

    void CommandBufferMTL::drawMeshTasksIndirectCount(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset,
                                                      uint32_t maxDrawCount, uint32_t stride)
    {
        const uint32_t effectiveStride = stride != 0 ? stride : 12u;
        drawMeshTasksIndirectCountImpl(indirectBuffer, offset, countBuffer, countOffset, maxDrawCount, effectiveStride, 0u);
    }

    void CommandBufferMTL::drawMeshTasksIndirectCountWithDrawId(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset,
                                                                uint32_t maxDrawCount, uint32_t stride)
    {
        const uint32_t effectiveStride = stride != 0 ? stride : 16u;
        drawMeshTasksIndirectCountImpl(indirectBuffer, offset, countBuffer, countOffset, maxDrawCount, effectiveStride, sizeof(uint32_t));
    }

    void CommandBufferMTL::dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
    {
        if (!m_computePipeline)
            return;
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        MTL::ComputePipelineState* pso = m_computePipeline->getComputePipeline();
        if (!pso)
            return;
        if (pso != m_lastBoundComputePso)
        {
            enc->setComputePipelineState(pso);
            m_lastBoundComputePso = pso;
        }
        bindArgumentsForCompute(enc);
        enc->dispatchThreadgroups(
            MTL::Size::Make(groupCountX, groupCountY, groupCountZ),
            m_computePipeline->getComputeThreadgroupSize());
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::dispatchIndirect(Buffer& indirectBuffer, uint64_t offset)
    {
        if (!m_computePipeline)
            return;
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        MTL::ComputePipelineState* pso = m_computePipeline->getComputePipeline();
        if (!pso)
            return;
        if (pso != m_lastBoundComputePso)
        {
            enc->setComputePipelineState(pso);
            m_lastBoundComputePso = pso;
        }
        bindArgumentsForCompute(enc);
        enc->dispatchThreadgroups(
            indirectBuffer.getDeviceAddress() + offset,
            m_computePipeline->getComputeThreadgroupSize());
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::traceRays(const StridedDeviceAddressRegion&, const StridedDeviceAddressRegion&, const StridedDeviceAddressRegion&,
                                     const StridedDeviceAddressRegion&, uint32_t, uint32_t, uint32_t)
    {
        NRI_LOG_ERROR("Metal 4: TraceRays pipelines are not supported on Metal (use inline RayQuery).");
    }

    void CommandBufferMTL::copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, const BufferCopyRegion& region)
    {
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        auto& src = static_cast<BufferMTL&>(srcBuffer);
        auto& dst = static_cast<BufferMTL&>(dstBuffer);
        const uint64_t copySize = region.size != 0 ? region.size : std::min(src.getSize() - region.srcOffset, dst.getSize() - region.dstOffset);
        if (copySize == 0)
            return;
        enc->copyFromBuffer(
            src.getNativeBuffer(),
            static_cast<NS::UInteger>(region.srcOffset),
            dst.getNativeBuffer(),
            static_cast<NS::UInteger>(region.dstOffset),
            static_cast<NS::UInteger>(copySize));
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, std::span<const BufferCopyRegion> regions)
    {
        for (const BufferCopyRegion& r : regions)
            copyBuffer(srcBuffer, dstBuffer, r);
    }

    void CommandBufferMTL::fillBuffer(Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value)
    {
        auto& dst = static_cast<BufferMTL&>(buffer);
        const uint64_t fillSize = size == ~0ull ? (dst.getSize() - offset) : std::min(size, dst.getSize() - offset);
        if (fillSize == 0)
            return;

        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        const uint8_t b0 = static_cast<uint8_t>(value & 0xFFu);
        const uint32_t repeated = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b0) << 8) |
                                  (static_cast<uint32_t>(b0) << 16) | (static_cast<uint32_t>(b0) << 24);
        if (value == repeated)
        {
            enc->fillBuffer(dst.getNativeBuffer(), NS::Range::Make(static_cast<NS::UInteger>(offset), static_cast<NS::UInteger>(fillSize)), b0);
            m_hasEncodedWorkSinceLastBarrier = true;
            return;
        }

        // General 32-bit pattern fill via internal Metal 4 compute kernel.
        if (MTL::ComputePipelineState* fillPso = m_device.getFillBufferU32Pipeline())
        {
            struct FillParams
            {
                uint64_t dstAddress;
                uint32_t wordCount;
                uint32_t value;
            } params{ dst.getDeviceAddress() + offset, static_cast<uint32_t>(fillSize / 4ull), value };

            const uint64_t fillPushAddr = allocPushRing(&params, sizeof(params));
            enc->setComputePipelineState(fillPso);
            m_lastBoundComputePso = nullptr;
            m_computeArgTable->setAddress(fillPushAddr, 0);
            enc->setArgumentTable(m_computeArgTable.get());
            const uint32_t groups = (params.wordCount + 63u) / 64u;
            if (groups > 0)
                enc->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(64, 1, 1));
            m_hasEncodedWorkSinceLastBarrier = true;
        }
    }

    void CommandBufferMTL::transitionTextureLayout(Texture&, TextureLayout, TextureLayout)
    {
        // Metal 4 does not use explicit image layouts; synchronization is handled by stage barriers.
    }

    void CommandBufferMTL::transitionSwapchainLayout(Swapchain&, uint32_t, TextureLayout, TextureLayout)
    {
    }

    void CommandBufferMTL::resolveImage(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height)
    {
        ScopedAutoreleasePool pool;
        endComputeEncoder();

        auto& src = static_cast<TextureMTL&>(srcTexture);
        auto& dst = static_cast<TextureMTL&>(dstTexture);

        auto passDesc = NS::TransferPtr(MTL4::RenderPassDescriptor::alloc()->init());
        MTL::RenderPassColorAttachmentDescriptor* att = passDesc->colorAttachments()->object(0);
        att->setTexture(src.getNativeTexture());
        att->setResolveTexture(dst.getNativeTexture());
        att->setLoadAction(MTL::LoadActionLoad);
        att->setStoreAction(MTL::StoreActionMultisampleResolve);
        passDesc->setRenderTargetWidth(width);
        passDesc->setRenderTargetHeight(height);
        passDesc->setDefaultRasterSampleCount(src.getSampleCount());

        MTL4::CommandBuffer* cb = currentActiveMtl4CommandBuffer();
        if (MTL4::RenderCommandEncoder* enc = cb->renderCommandEncoder(passDesc.get()))
        {
            if (m_pendingQueueBarrierStages != 0)
            {
                enc->barrierAfterQueueStages(m_pendingQueueBarrierStages, kRenderEncoderStages, MTL4::VisibilityOptionDevice);
                m_pendingQueueBarrierStages = 0;
            }
            enc->endEncoding();
            m_pendingQueueBarrierStages |= kRenderEncoderStages;
            m_hasEncodedWorkSinceLastBarrier = true;
        }
    }

    void CommandBufferMTL::copyTexture(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height)
    {
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        auto& src = static_cast<TextureMTL&>(srcTexture);
        auto& dst = static_cast<TextureMTL&>(dstTexture);
        enc->copyFromTexture(
            src.getNativeTexture(), 0, 0, MTL::Origin::Make(0, 0, 0), MTL::Size::Make(width, height, 1),
            dst.getNativeTexture(), 0, 0, MTL::Origin::Make(0, 0, 0));
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::copyTextureMips(Texture& srcTexture, uint32_t srcFirstMip, Texture& dstTexture, uint32_t dstFirstMip, uint32_t mipCount)
    {
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        auto& src = static_cast<TextureMTL&>(srcTexture);
        auto& dst = static_cast<TextureMTL&>(dstTexture);
        enc->copyFromTexture(src.getNativeTexture(), 0, srcFirstMip, dst.getNativeTexture(), 0, dstFirstMip, 1, mipCount);
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    uint64_t CommandBufferMTL::convertInstancesOnGpu(MTL4::ComputeCommandEncoder* enc, uint64_t srcAddress, uint32_t instanceCount, uint64_t& outByteSize)
    {
        outByteSize = static_cast<uint64_t>(instanceCount) * sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor);
        if (instanceCount == 0 || srcAddress == 0)
            return 0;

        Slot& slot = m_slots[m_activeSlot];
        const uint64_t alignedSize = (outByteSize + 15ull) & ~15ull;
        const uint64_t required = slot.convertedInstancesOffset + alignedSize;
        if (!slot.convertedInstancesBuffer || required > slot.convertedInstancesCapacity)
        {
            const uint64_t newCap = std::max<uint64_t>(required * 2ull, 64ull * 1024ull);
            auto newBuf = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(static_cast<NS::UInteger>(newCap), MTL::ResourceStorageModePrivate));
            if (!newBuf)
                throw std::runtime_error("Metal 4: failed to allocate converted TLAS instance buffer.");
            m_device.addResidentAllocation(newBuf.get());
            m_device.registerBufferRange(newBuf.get(), static_cast<uint64_t>(newBuf->gpuAddress()), newCap);
            if (slot.convertedInstancesBuffer)
            {
                const uint64_t oldAddr = static_cast<uint64_t>(slot.convertedInstancesBuffer->gpuAddress());
                auto oldBuf = std::move(slot.convertedInstancesBuffer);
                DeviceMTL* dev = &m_device;
                dev->enqueueDeferredDeletion([dev, oldAddr, oldBuf = std::move(oldBuf)]() mutable
                {
                    dev->unregisterBufferRange(oldAddr);
                    dev->removeResidentAllocation(oldBuf.get());
                    oldBuf.reset();
                });
            }
            slot.convertedInstancesBuffer = std::move(newBuf);
            slot.convertedInstancesCapacity = newCap;
            slot.convertedInstancesOffset = 0;
        }

        const uint64_t dstAddress = static_cast<uint64_t>(slot.convertedInstancesBuffer->gpuAddress()) + slot.convertedInstancesOffset;
        slot.convertedInstancesOffset += alignedSize;

        MTL::ComputePipelineState* convertPso = m_device.getConvertInstancesPipeline();
        if (!convertPso)
            throw std::runtime_error("Metal 4: failed to compile TLAS instance conversion compute shader.");

        struct ConvertParams
        {
            uint64_t srcAddress;
            uint64_t dstAddress;
            uint32_t count;
            uint32_t pad;
        } params{ srcAddress, dstAddress, instanceCount, 0u };

        const uint64_t convertPushAddr = allocPushRing(&params, sizeof(params));
        enc->setComputePipelineState(convertPso);
        m_lastBoundComputePso = nullptr;
        m_computeArgTable->setAddress(convertPushAddr, 0);
        enc->setArgumentTable(m_computeArgTable.get());
        const uint32_t groups = (instanceCount + 63u) / 64u;
        enc->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(64, 1, 1));
        enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageAccelerationStructure, MTL4::VisibilityOptionDevice);
        return dstAddress;
    }

    void CommandBufferMTL::buildAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& dstAS)
    {
        ScopedAutoreleasePool pool;
        auto& dstMtl = static_cast<AccelerationStructureMTL&>(dstAS);

        uint64_t convertedAddr = 0;
        uint64_t convertedSize = 0;
        if (buildDesc.type == AccelerationStructureType::TopLevel && buildDesc.instances.instanceCount > 0)
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            convertedAddr = convertInstancesOnGpu(enc, buildDesc.instances.instanceBufferAddress, buildDesc.instances.instanceCount, convertedSize);
        }

        if (m_device.supportsMetal4RayTracing())
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            auto mtl4Desc = AccelerationStructureMTL::buildMTL4Descriptor(m_device, buildDesc, convertedAddr, convertedSize);
            const uint64_t scratchSize = m_device.lookupRemainingBufferSize(scratchAddress);
            const MTL4::BufferRange scratchRange = scratchSize != 0 ? MTL4::BufferRange::Make(scratchAddress, scratchSize) : MTL4::BufferRange(scratchAddress);
            enc->buildAccelerationStructure(dstMtl.getNativeAS(), mtl4Desc.get(), scratchRange);
            m_hasEncodedWorkSinceLastBarrier = true;
            return;
        }

        auto mtl3Desc = AccelerationStructureMTL::buildMTL3Descriptor(m_device, buildDesc, convertedAddr);
        uint64_t scratchOffset = 0, scratchRemaining = 0;
        MTL::Buffer* scratchBuf = m_device.lookupBuffer(scratchAddress, scratchOffset, scratchRemaining);
        auto dstNative = NS::RetainPtr(dstMtl.getNativeAS());
        enqueueLegacyRtOp([dstNative, mtl3Desc, scratchBuf, scratchOffset](MTL::AccelerationStructureCommandEncoder* ase)
        {
            ase->buildAccelerationStructure(dstNative.get(), mtl3Desc.get(), scratchBuf, static_cast<NS::UInteger>(scratchOffset));
        });
    }

    void CommandBufferMTL::updateAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& srcAS, AccelerationStructure& dstAS)
    {
        ScopedAutoreleasePool pool;
        auto& srcMtl = static_cast<AccelerationStructureMTL&>(srcAS);
        auto& dstMtl = static_cast<AccelerationStructureMTL&>(dstAS);

        uint64_t convertedAddr = 0;
        uint64_t convertedSize = 0;
        if (buildDesc.type == AccelerationStructureType::TopLevel && buildDesc.instances.instanceCount > 0)
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            convertedAddr = convertInstancesOnGpu(enc, buildDesc.instances.instanceBufferAddress, buildDesc.instances.instanceCount, convertedSize);
        }

        if (m_device.supportsMetal4RayTracing())
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            auto mtl4Desc = AccelerationStructureMTL::buildMTL4Descriptor(m_device, buildDesc, convertedAddr, convertedSize);
            const uint64_t scratchSize = m_device.lookupRemainingBufferSize(scratchAddress);
            const MTL4::BufferRange scratchRange = scratchSize != 0 ? MTL4::BufferRange::Make(scratchAddress, scratchSize) : MTL4::BufferRange(scratchAddress);
            enc->refitAccelerationStructure(srcMtl.getNativeAS(), mtl4Desc.get(), dstMtl.getNativeAS(), scratchRange);
            m_hasEncodedWorkSinceLastBarrier = true;
            return;
        }

        auto mtl3Desc = AccelerationStructureMTL::buildMTL3Descriptor(m_device, buildDesc, convertedAddr);
        uint64_t scratchOffset = 0, scratchRemaining = 0;
        MTL::Buffer* scratchBuf = m_device.lookupBuffer(scratchAddress, scratchOffset, scratchRemaining);
        auto srcNative = NS::RetainPtr(srcMtl.getNativeAS());
        auto dstNative = NS::RetainPtr(dstMtl.getNativeAS());
        enqueueLegacyRtOp([srcNative, dstNative, mtl3Desc, scratchBuf, scratchOffset](MTL::AccelerationStructureCommandEncoder* ase)
        {
            ase->refitAccelerationStructure(srcNative.get(), mtl3Desc.get(), dstNative.get(), scratchBuf, static_cast<NS::UInteger>(scratchOffset));
        });
    }

    void CommandBufferMTL::accelerationStructureBarrier(AccelerationStructureBarrierType)
    {
        executionBarrier();
    }

    void CommandBufferMTL::resetQueries(QueryPool& pool, uint32_t first, uint32_t count)
    {
        if (count == 0)
            return;
        MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
        auto& poolMtl = static_cast<QueryPoolMTL&>(pool);
        enc->fillBuffer(poolMtl.getNativeBuffer(), NS::Range::Make(static_cast<NS::UInteger>(first) * sizeof(uint64_t), static_cast<NS::UInteger>(count) * sizeof(uint64_t)), 0xFF);
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::writeCompactedSizes(std::span<AccelerationStructure* const> structures, QueryPool& pool, uint32_t firstQuery)
    {
        if (structures.empty())
            return;
        auto& poolMtl = static_cast<QueryPoolMTL&>(pool);
        if (m_device.supportsMetal4RayTracing())
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            const uint64_t baseAddr = poolMtl.getGPUAddress();
            for (size_t i = 0; i < structures.size(); ++i)
            {
                if (!structures[i])
                    continue;
                auto* asMtl = static_cast<AccelerationStructureMTL*>(structures[i]);
                const uint64_t addr = baseAddr + static_cast<uint64_t>(firstQuery + i) * sizeof(uint64_t);
                enc->writeCompactedAccelerationStructureSize(asMtl->getNativeAS(), MTL4::BufferRange::Make(addr, sizeof(uint64_t)));
            }
            m_hasEncodedWorkSinceLastBarrier = true;
            return;
        }

        std::vector<NS::SharedPtr<MTL::AccelerationStructure>> targets;
        targets.reserve(structures.size());
        for (AccelerationStructure* s : structures)
            targets.push_back(s ? NS::RetainPtr(static_cast<AccelerationStructureMTL*>(s)->getNativeAS()) : NS::SharedPtr<MTL::AccelerationStructure>{});
        auto poolBuf = NS::RetainPtr(poolMtl.getNativeBuffer());
        enqueueLegacyRtOp([targets = std::move(targets), poolBuf, firstQuery](MTL::AccelerationStructureCommandEncoder* ase)
        {
            for (size_t i = 0; i < targets.size(); ++i)
            {
                if (!targets[i])
                    continue;
                ase->writeCompactedAccelerationStructureSize(targets[i].get(), poolBuf.get(), (firstQuery + i) * sizeof(uint64_t), MTL::DataTypeULong);
            }
        });
    }

    void CommandBufferMTL::copyAccelerationStructure(AccelerationStructure& src, AccelerationStructure& dst, bool compact)
    {
        auto& srcMtl = static_cast<AccelerationStructureMTL&>(src);
        auto& dstMtl = static_cast<AccelerationStructureMTL&>(dst);
        if (m_device.supportsMetal4RayTracing())
        {
            MTL4::ComputeCommandEncoder* enc = ensureComputeEncoder();
            if (compact)
                enc->copyAndCompactAccelerationStructure(srcMtl.getNativeAS(), dstMtl.getNativeAS());
            else
                enc->copyAccelerationStructure(srcMtl.getNativeAS(), dstMtl.getNativeAS());
            m_hasEncodedWorkSinceLastBarrier = true;
            return;
        }

        auto srcNative = NS::RetainPtr(srcMtl.getNativeAS());
        auto dstNative = NS::RetainPtr(dstMtl.getNativeAS());
        enqueueLegacyRtOp([srcNative, dstNative, compact](MTL::AccelerationStructureCommandEncoder* ase)
        {
            if (compact)
                ase->copyAndCompactAccelerationStructure(srcNative.get(), dstNative.get());
            else
                ase->copyAccelerationStructure(srcNative.get(), dstNative.get());
        });
    }

    void CommandBufferMTL::retainExternalObject(NS::Object* obj)
    {
        if (obj)
            m_slots[m_activeSlot].retainedExternalObjects.push_back(NS::RetainPtr(obj));
    }

    void CommandBufferMTL::markExternalWorkEncoded()
    {
        m_pendingQueueBarrierStages |= (kComputeEncoderStages | kRenderEncoderStages | MTL::StageMachineLearning);
        m_hasEncodedWorkSinceLastBarrier = true;
    }

    void CommandBufferMTL::executionBarrier()
    {
        if (m_computeEncoder)
        {
            m_computeEncoder->barrierAfterEncoderStages(kComputeEncoderStages, kComputeEncoderStages, MTL4::VisibilityOptionDevice);
            m_pendingQueueBarrierStages |= kComputeEncoderStages;
        }
        else if (m_renderEncoder)
        {
            m_renderEncoder->barrierAfterEncoderStages(kRenderEncoderStages, kRenderEncoderStages, MTL4::VisibilityOptionDevice);
        }
        else
        {
            m_pendingQueueBarrierStages |= (kComputeEncoderStages | kRenderEncoderStages | MTL::StageMachineLearning);
        }
    }

    void CommandBufferMTL::transferBarrier()
    {
        executionBarrier();
    }

    void CommandBufferMTL::resourceBarriers(std::span<const TextureBarrierDesc> textures, std::span<const BufferBarrierDesc> buffers)
    {
        constexpr uint32_t kWriteAccessMask =
            AccessBits::ShaderWrite | AccessBits::ColorAttachmentWrite | AccessBits::DepthStencilWrite |
            AccessBits::TransferWrite | AccessBits::AccelerationStructureWrite;

        auto toMetalStages = [](uint32_t stages) -> MTL::Stages
        {
            MTL::Stages out = 0;
            if (stages & (StageBits::Compute | StageBits::RayTracing))
                out |= MTL::StageDispatch;
            if (stages & StageBits::Transfer)
                out |= MTL::StageBlit;
            if (stages & StageBits::AccelerationStructureBuild)
                out |= MTL::StageAccelerationStructure;
            if (stages & StageBits::Vertex)
                out |= MTL::StageVertex;
            if (stages & StageBits::Task)
                out |= MTL::StageObject;
            if (stages & StageBits::Mesh)
                out |= MTL::StageMesh;
            if (stages & (StageBits::Fragment | StageBits::ColorAttachmentOutput | StageBits::FragmentTests))
                out |= MTL::StageFragment;
            if (stages & StageBits::Indirect)
                out |= MTL::StageDispatch | MTL::StageVertex | MTL::StageObject | MTL::StageMesh;
            return out;
        };

        MTL::Stages srcStages = 0;
        MTL::Stages dstStages = 0;
        bool hasDataHazard = false; // RAW or WAW: requires Device visibility (cache flush/invalidate)
        bool hasExecHazard = false; // WAR: requires stage ordering only (VisibilityOptionNone)

        auto accumulate = [&](const ResourceState& before, const ResourceState& after)
        {
            if (before.access == AccessBits::None)
                return;
            const bool beforeWrites = (before.access & kWriteAccessMask) != 0;
            const bool afterWrites = (after.access & kWriteAccessMask) != 0;
            if (!beforeWrites && !afterWrites)
                return; // Read-after-read: no barrier needed on Metal.

            if (beforeWrites)
                hasDataHazard = true;
            else
                hasExecHazard = true;
            srcStages |= toMetalStages(before.stages);
            dstStages |= toMetalStages(after.stages);
        };

        for (const TextureBarrierDesc& tb : textures)
            accumulate(tb.before, tb.after);
        for (const BufferBarrierDesc& bb : buffers)
            accumulate(bb.before, bb.after);

        if (!hasDataHazard && !hasExecHazard)
            return;

        if (srcStages == 0)
            srcStages = kComputeEncoderStages | kRenderEncoderStages;
        if (dstStages == 0)
            dstStages = kComputeEncoderStages | kRenderEncoderStages;

        const MTL4::VisibilityOptions visibility =
            hasDataHazard ? MTL4::VisibilityOptionDevice : MTL4::VisibilityOptionNone;

        if (m_computeEncoder)
        {
            const MTL::Stages encSrc = srcStages & kComputeEncoderStages;
            const MTL::Stages encDst = dstStages & kComputeEncoderStages;
            if (encSrc != 0 && encDst != 0)
                m_computeEncoder->barrierAfterEncoderStages(encSrc, encDst, visibility);
            if ((dstStages & kRenderEncoderStages) != 0)
                m_pendingQueueBarrierStages |= (encSrc != 0 ? encSrc : kComputeEncoderStages);
        }
        else if (m_renderEncoder)
        {
            const MTL::Stages encSrc = srcStages & kRenderEncoderStages;
            const MTL::Stages encDst = dstStages & kRenderEncoderStages;
            if (encSrc != 0 && encDst != 0)
                m_renderEncoder->barrierAfterEncoderStages(encSrc, encDst, visibility);
        }
        else
        {
            m_pendingQueueBarrierStages |= srcStages;
        }
    }

    void CommandBufferMTL::flushOpenCommandBufferDebugGroups()
    {
        Slot& slot = m_slots[m_activeSlot];
        if (!slot.mtl4Recording || slot.segments.empty() || slot.segments.back().isLegacyRt)
        {
            m_activeCbDebugDepth = 0;
            return;
        }
        while (m_activeCbDebugDepth > 0)
        {
            slot.segments.back().mtl4CmdBuf->popDebugGroup();
            --m_activeCbDebugDepth;
        }
    }

    void CommandBufferMTL::beginDebugLabel(const char* label)
    {
        if (!label)
        {
            m_debugLabelStack.push_back(DebugLabelTarget::None);
            return;
        }
        ScopedAutoreleasePool pool;
        NS::String* str = NS::String::string(label, NS::UTF8StringEncoding);
        Slot& slot = m_slots[m_activeSlot];
        if (m_renderEncoder)
        {
            m_renderEncoder->pushDebugGroup(str);
            m_debugLabelStack.push_back(DebugLabelTarget::RenderEncoder);
            ++m_activeRenderEncDebugDepth;
        }
        else if (m_computeEncoder)
        {
            m_computeEncoder->pushDebugGroup(str);
            m_debugLabelStack.push_back(DebugLabelTarget::ComputeEncoder);
            ++m_activeComputeEncDebugDepth;
        }
        else if (slot.mtl4Recording && !slot.segments.empty() && !slot.segments.back().isLegacyRt)
        {
            slot.segments.back().mtl4CmdBuf->pushDebugGroup(str);
            m_debugLabelStack.push_back(DebugLabelTarget::CmdBuf);
            ++m_activeCbDebugDepth;
        }
        else
        {
            m_debugLabelStack.push_back(DebugLabelTarget::None);
        }
    }

    void CommandBufferMTL::endDebugLabel()
    {
        if (m_debugLabelStack.empty())
            return;
        const DebugLabelTarget target = m_debugLabelStack.back();
        m_debugLabelStack.pop_back();

        Slot& slot = m_slots[m_activeSlot];
        if (target == DebugLabelTarget::RenderEncoder)
        {
            if (m_renderEncoder && m_activeRenderEncDebugDepth > 0)
            {
                m_renderEncoder->popDebugGroup();
                --m_activeRenderEncDebugDepth;
            }
        }
        else if (target == DebugLabelTarget::ComputeEncoder)
        {
            if (m_computeEncoder && m_activeComputeEncDebugDepth > 0)
            {
                m_computeEncoder->popDebugGroup();
                --m_activeComputeEncDebugDepth;
            }
        }
        else if (target == DebugLabelTarget::CmdBuf)
        {
            if (m_activeCbDebugDepth > 0 && slot.mtl4Recording && !slot.segments.empty() && !slot.segments.back().isLegacyRt)
            {
                if (m_computeEncoder)
                    endComputeEncoder();
                slot.segments.back().mtl4CmdBuf->popDebugGroup();
                --m_activeCbDebugDepth;
            }
        }
    }
}
