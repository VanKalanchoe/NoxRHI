#include "CommandBufferVK.h"

#include "CommandAllocatorVK.h"
#include "DeviceVK.h"
#include "BufferVK.h"
#include "TextureVK.h"
#include "SwapchainVK.h"
#include "PipelineVK.h"
#include "DescriptorHeapVK.h"
#include "QueryPoolVK.h"
#include "AccelerationStructureVK.h"
#include "../Log.h"

namespace NRI
{
    static vk::PrimitiveTopology translateTopologyToVk(const PrimitiveTopology& topology)
    {
        switch (topology)
        {
        case PrimitiveTopology::TriangleList:  return vk::PrimitiveTopology::eTriangleList;
        }
        return vk::PrimitiveTopology::eTriangleList; // Default fallback
    }
    
    static vk::PolygonMode translatePolygonToVk(const PolygonMode& polygon)
    {
        switch (polygon)
        {
            case PolygonMode::Fill: return vk::PolygonMode::eFill;
            case PolygonMode::Line: return vk::PolygonMode::eLine;
        }
        return vk::PolygonMode::eFill;
    }
    
    static vk::CullModeFlagBits translateCullModeToVk(const CullMode& cullMode)
    {
        switch (cullMode)
        {
            case CullMode::None:  return vk::CullModeFlagBits::eNone;
            case CullMode::Back:  return vk::CullModeFlagBits::eBack;
            case CullMode::Front: return vk::CullModeFlagBits::eFront;
        }
        return vk::CullModeFlagBits::eBack;
    }
    
    static vk::FrontFace translateFrontFaceToVk(const FrontFace& frontFace)
    {
        switch (frontFace)
        {
            case FrontFace::ClockWise: return vk::FrontFace::eClockwise;
            case FrontFace::CounterClockWise: return vk::FrontFace::eCounterClockwise;
        }
    }
    
    static vk::CompareOp translateCompareOpToVk(const CompareOp& compareOp)
    {
        switch (compareOp)
        {
        case CompareOp::Never : return vk::CompareOp::eNever;
        case CompareOp::Less : return vk::CompareOp::eLess;
        case CompareOp::Equal : return vk::CompareOp::eEqual;
        case CompareOp::LessOrEqual : return vk::CompareOp::eLessOrEqual;
        case CompareOp::Greater : return vk::CompareOp::eGreater;
        case CompareOp::NotEqual : return vk::CompareOp::eNotEqual;
        case CompareOp::GreaterOrEqual : return vk::CompareOp::eGreaterOrEqual;
        case CompareOp::Always : return vk::CompareOp::eAlways;
        }
    }
    
    static vk::BlendFactor translateBlendFactor(BlendFactor factor)
    {
        switch (factor)
        {
        case BlendFactor::Zero:         return vk::BlendFactor::eZero;
        case BlendFactor::One:         return vk::BlendFactor::eOne;
        case BlendFactor::SrcAlpha:         return vk::BlendFactor::eSrcAlpha;
        case BlendFactor::OneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
        case BlendFactor::OneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
        case BlendFactor::SrcColor: return vk::BlendFactor::eSrcColor;
        }
        return vk::BlendFactor::eOne;
    }

    static vk::BlendOp translateBlendOp(BlendOp op)
    {
        switch (op)
        {
        case BlendOp::Add:             return vk::BlendOp::eAdd;
        }
        return vk::BlendOp::eAdd;
    }
    
    CommandBufferVK::CommandBufferVK(DeviceVK& device, CommandAllocatorVK& allocator, uint32_t cbCount)
        : m_deviceVK(device), m_resetOnBegin(allocator.getResetMode() == CommandBufferReset::PerCommandBuffer), m_queueFamily(allocator.getQueueFamily())
    {
        vk::CommandBufferAllocateInfo allocInfo
        {
            .commandPool = *allocator.getNativePool(),
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = cbCount
        };
        m_commandBuffers = vk::raii::CommandBuffers(m_deviceVK.getDevice(), allocInfo);
    }

    void CommandBufferVK::begin(uint32_t index, bool oneTimeSubmit)
    {
        m_currentFrameIndex = index;
        m_boundResourceHeap = m_boundSamplerHeap = nullptr;
        m_labelStack.clear();

        if (m_resetOnBegin)
            m_commandBuffers[index].reset();

        vk::CommandBufferBeginInfo beginInfo{};
        if (oneTimeSubmit) beginInfo.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
        m_commandBuffers[index].begin(beginInfo);
    }

    void CommandBufferVK::end(uint32_t index)
    {
        // Safety check: Ensure the renderer is closing the exact frame slot it opened!
        assert(index == m_currentFrameIndex && "Attempting to end a frame slot that wasn't actively being recorded!");

        m_commandBuffers[index].end();
    }

    void CommandBufferVK::beginRendering(RenderDesc& desc)
    {
        auto translateLoadOp = [](LoadOP op)
        {
            switch (op)
            {
            case LoadOP::load: return vk::AttachmentLoadOp::eLoad;
            case LoadOP::clear: return vk::AttachmentLoadOp::eClear;
            case LoadOP::dontCare: return vk::AttachmentLoadOp::eDontCare;
            default: return vk::AttachmentLoadOp::eNoneEXT;
            }
        };

        auto translateStoreOp = [](StoreOP op)
        {
            switch (op)
            {
            case StoreOP::store: return vk::AttachmentStoreOp::eStore;
            case StoreOP::dontCare: return vk::AttachmentStoreOp::eDontCare;
            default: return vk::AttachmentStoreOp::eNoneEXT;
            }
        };

        std::vector<vk::RenderingAttachmentInfo> vkColorAttachments;
        vkColorAttachments.reserve(desc.colorAttachments.size());
        
        for (const auto& colorDesc : desc.colorAttachments)
        {
            vk::ImageView mainView = nullptr;
            bool isIntegerFormat = false;
            
            if (colorDesc.attachment)
            {
                auto* textureVK = static_cast<TextureVK*>(colorDesc.attachment);
                mainView = textureVK->getNativeView();
                
                if (textureVK->getFormat() == vk::Format::eR32Sint ||
                    textureVK->getFormat() == vk::Format::eR32G32Uint ||
                    textureVK->getFormat() == vk::Format::eR32G32B32A32Uint)
                    isIntegerFormat = true;
            }
            else if (colorDesc.attachmentSwapchain)
            {
                mainView = dynamic_cast<SwapchainVK*>(colorDesc.attachmentSwapchain)->getNativeView(colorDesc.resolveImageIndex);
            }

            vk::ClearValue vkClearColor = vk::ClearColorValue(
                colorDesc.clearColor.r, colorDesc.clearColor.g, colorDesc.clearColor.b, colorDesc.clearColor.a
            );

            vk::RenderingAttachmentInfo colorAttachmentInfo
            {
                .imageView = mainView,
                .imageLayout = vk::ImageLayout::eGeneral,
                .loadOp = translateLoadOp(colorDesc.loadOP),
                .storeOp = translateStoreOp(colorDesc.storeOP),
                .clearValue = vkClearColor
            };

            // Handle Resolve Target (MSAA) if provided
            vk::ImageView resolveView = nullptr;
            if (colorDesc.resolve)
            {
                resolveView = static_cast<TextureVK*>(colorDesc.resolve)->getNativeView();
            }
            else if (colorDesc.resolveSwapchain)
            {
                resolveView = static_cast<SwapchainVK*>(colorDesc.resolveSwapchain)->getNativeView(colorDesc.resolveImageIndex);
            }

            if (resolveView)
            {
                if (isIntegerFormat)
                    colorAttachmentInfo.resolveMode = vk::ResolveModeFlagBits::eSampleZero;
                else
                    colorAttachmentInfo.resolveMode = vk::ResolveModeFlagBits::eAverage;
                
                colorAttachmentInfo.resolveImageView = resolveView;
                colorAttachmentInfo.resolveImageLayout = vk::ImageLayout::eGeneral;
            }

            vkColorAttachments.push_back(colorAttachmentInfo);
        }

        vk::RenderingAttachmentInfo depthAttachmentInfo{};
        bool hasDepth = (desc.depthAttachment.attachment != nullptr);

        if (hasDepth)
        {
            vk::ImageView depthView = static_cast<TextureVK*>(desc.depthAttachment.attachment)->getNativeView();

            vk::ClearValue vkClearDepth = vk::ClearDepthStencilValue
            (
                desc.depthAttachment.clearDepth.depth, desc.depthAttachment.clearDepth.stencil
            );

            depthAttachmentInfo =
            {
                .imageView = depthView,
                .imageLayout = vk::ImageLayout::eGeneral,
                .loadOp = translateLoadOp(desc.depthAttachment.loadOP),
                .storeOp = translateStoreOp(desc.depthAttachment.storeOP),
                .clearValue = vkClearDepth
            };
        }

        vk::RenderingInfo renderingInfo =
        {
            .renderArea = {.offset = {0, 0}, .extent = {desc.renderArea.width, desc.renderArea.height}},
            .layerCount = 1,
            .colorAttachmentCount = static_cast<uint32_t>(vkColorAttachments.size()),
            .pColorAttachments = vkColorAttachments.data(),
            .pDepthAttachment = hasDepth ? &depthAttachmentInfo : nullptr
        };

        m_commandBuffers[m_currentFrameIndex].beginRendering(renderingInfo);
    }

    void CommandBufferVK::endRendering()
    {
        m_commandBuffers[m_currentFrameIndex].endRendering();
    }
    
    void CommandBufferVK::copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, const BufferCopyRegion& region)
    {
        auto* srcVK = dynamic_cast<BufferVK*>(&srcBuffer);
        auto* dstVK = dynamic_cast<BufferVK*>(&dstBuffer);
        
        uint64_t copySize = region.size;
        if (copySize == 0)
        {
            copySize = std::min(srcVK->getSize() - region.srcOffset, dstVK->getSize() - region.dstOffset);
        }
        
        vk::BufferCopy copyRegion
        {
            .srcOffset = region.srcOffset,
            .dstOffset = region.dstOffset,
            .size = copySize
        };

        m_commandBuffers[m_currentFrameIndex].copyBuffer(*srcVK->getNativeBuffer(), *dstVK->getNativeBuffer(), copyRegion);
    }

    void CommandBufferVK::copyBuffer(Buffer& srcBuffer, Buffer& dstBuffer, std::span<const BufferCopyRegion> regions)
    {
        if (regions.empty())
            return;

        auto* srcVK = static_cast<BufferVK*>(&srcBuffer);
        auto* dstVK = static_cast<BufferVK*>(&dstBuffer);

        m_copyRegionScratch.clear();
        for (const BufferCopyRegion& region : regions)
            m_copyRegionScratch.push_back(vk::BufferCopy{ .srcOffset = region.srcOffset, .dstOffset = region.dstOffset, .size = region.size });

        m_commandBuffers[m_currentFrameIndex].copyBuffer(*srcVK->getNativeBuffer(), *dstVK->getNativeBuffer(), m_copyRegionScratch);
    }

    void CommandBufferVK::bindPipeline(PipelineBindPoint bindPoint, Pipeline& pipeline)
    {
        auto* vkPip = dynamic_cast<PipelineVK*>(&pipeline);
        // GPU crash diagnostics: which shaders the work after this point runs (the crash report's last markers name them).
        if (m_deviceVK.areCheckpointsEnabled())
            m_commandBuffers[m_currentFrameIndex].setCheckpointNV(m_deviceVK.internMarker(std::string("bind ") + vkPip->getDebugName()));

        if (vkPip->isShaderObject())
        {
            // For Graphics: binds all graphics stages ({Vert, TessCtrl, TessEval, Geom, Frag, Task, Mesh}) with active shaders and null handles
            // For Compute: binds 1 stage ({Compute}) with 1 shader handle
            m_commandBuffers[m_currentFrameIndex].bindShadersEXT(vkPip->getStages(), vkPip->getRawShaders());
        }
        else
        {
            auto toVkPipelineBindPoint = [](PipelineBindPoint point)
            {
                switch (point)
                {
                case PipelineBindPoint::Graphics:
                    return vk::PipelineBindPoint::eGraphics;

                case PipelineBindPoint::Compute:
                    return vk::PipelineBindPoint::eCompute;

                case PipelineBindPoint::RayTracing:
                    return vk::PipelineBindPoint::eRayTracingKHR;
                }

                throw std::runtime_error("Unknown PipelineBindPoint");
            };

            vk::PipelineBindPoint vkBindPoint = toVkPipelineBindPoint(bindPoint);

            m_commandBuffers[m_currentFrameIndex].bindPipeline(vkBindPoint, vkPip->getNativePipeline());
        }
    }

    void CommandBufferVK::setViewport(Extent2D swapChainExtent)
    {
        m_commandBuffers[m_currentFrameIndex].setViewport(0, vk::Viewport(0.0f, 0.0f, static_cast<float>(swapChainExtent.width), static_cast<float>(swapChainExtent.height), 0.0f, 1.0f));
    }

    void CommandBufferVK::setScissor(Extent2D swapChainExtent)
    {
        m_commandBuffers[m_currentFrameIndex].setScissor(0, vk::Rect2D(vk::Offset2D(0, 0), {.width = swapChainExtent.width, .height = swapChainExtent.height}));
    }
    
    void CommandBufferVK::setViewportWithCount(const ViewportBounds& bounds, float minDepth, float maxDepth)
    {
        vk::Viewport viewport(bounds.x, bounds.y, bounds.width, bounds.height, minDepth, maxDepth);
        m_commandBuffers[m_currentFrameIndex].setViewportWithCount(viewport);
    }

    void CommandBufferVK::setScissorWithCount(const Extent2D& swapChainExtent)
    {
        vk::Rect2D scissor(vk::Offset2D(0, 0), {.width = swapChainExtent.width, .height = swapChainExtent.height});
        
        m_commandBuffers[m_currentFrameIndex].setScissorWithCount(scissor);
    }
    
    void CommandBufferVK::setScissorRect(int32_t x, int32_t y, uint32_t width, uint32_t height)
    {
        m_commandBuffers[m_currentFrameIndex].setScissorWithCount(vk::Rect2D(vk::Offset2D(x, y), vk::Extent2D(width, height)));
    }

    void CommandBufferVK::clearColorRects(uint32_t colorAttachmentIndex, const ClearColor& color, const Rect2D* rects, uint32_t rectCount)
    {
        const vk::ClearAttachment attachment{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .colorAttachment = colorAttachmentIndex,
            .clearValue = vk::ClearValue{ vk::ClearColorValue{ std::array<float, 4>{ color.r, color.g, color.b, color.a } } }
        };
        std::vector<vk::ClearRect> clearRects;
        clearRects.reserve(rectCount);
        for (uint32_t i = 0; i < rectCount; ++i)
        {
            if (rects[i].width == 0 || rects[i].height == 0)
                continue; // (an empty rect is invalid usage in Vulkan)
            clearRects.push_back(vk::ClearRect{ .rect = vk::Rect2D(vk::Offset2D(rects[i].x, rects[i].y), vk::Extent2D(rects[i].width, rects[i].height)),
                                                .baseArrayLayer = 0, .layerCount = 1 });
        }
        if (!clearRects.empty())
            m_commandBuffers[m_currentFrameIndex].clearAttachments(attachment, clearRects);
    }

    void CommandBufferVK::setVertexInput()
    {
        m_commandBuffers[m_currentFrameIndex].setVertexInputEXT({}, {});
    }
    
    void CommandBufferVK::setPrimitiveTopology(const PrimitiveTopology& topology)
    {
        vk::PrimitiveTopology vkTopolgy = translateTopologyToVk(topology);
        m_commandBuffers[m_currentFrameIndex].setPrimitiveTopology(vkTopolgy);
    }
    
    void CommandBufferVK::setPrimitiveRestartEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setPrimitiveRestartEnable(enable);
    }
    
    void CommandBufferVK::setRasterizerDiscardEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setRasterizerDiscardEnable(enable);
    }
    
    void CommandBufferVK::setPolygonMode(const PolygonMode& polygon)
    {
        vk::PolygonMode vkPolygon = translatePolygonToVk(polygon);
        m_commandBuffers[m_currentFrameIndex].setPolygonModeEXT(vkPolygon);
    }
    
    void CommandBufferVK::setCullMode(const CullMode& cullMode)
    {
        vk::CullModeFlagBits vkCullMode = translateCullModeToVk(cullMode);
        m_commandBuffers[m_currentFrameIndex].setCullMode(vkCullMode);
    }
    
    void CommandBufferVK::setFrontFace(const FrontFace& frontFace)
    {
        vk::FrontFace vkFrontFace = translateFrontFaceToVk(frontFace);
        m_commandBuffers[m_currentFrameIndex].setFrontFace(vkFrontFace);
    }
    
    void CommandBufferVK::setDepthBiasEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthBiasEnable(enable);
    }
    
    void CommandBufferVK::setDepthBias(float constantFactor, float clamp, float slopeFactor)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthBias(constantFactor, clamp, slopeFactor);
    }

    void CommandBufferVK::setDepthClampEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthClampEnableEXT(enable);
    }
    
    void CommandBufferVK::setLineWidth(float lineWidth)
    {
        m_commandBuffers[m_currentFrameIndex].setLineWidth(lineWidth);
    }
    
    void CommandBufferVK::setRasterizationSamples(uint32_t sampleCount)
    {
        m_commandBuffers[m_currentFrameIndex].setRasterizationSamplesEXT(static_cast<vk::SampleCountFlagBits>(sampleCount));
    }
    
    void CommandBufferVK::setSampleMask(uint32_t sampleCount, uint32_t sampleMask)
    {
        m_commandBuffers[m_currentFrameIndex].setSampleMaskEXT(static_cast<vk::SampleCountFlagBits>(sampleCount), sampleMask);
    }
    
    void CommandBufferVK::setAlphaToCoverageEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setAlphaToCoverageEnableEXT(enable);
    }
    
    void CommandBufferVK::setAlphaToOneEnableEXT(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setAlphaToOneEnableEXT(enable);
    }
    
    void CommandBufferVK::setDepthTestEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthTestEnable(enable);
    }
    
    void CommandBufferVK::setDepthWriteEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthWriteEnable(enable);
    }
    
    void CommandBufferVK::setDepthCompareOp(const CompareOp& compareOp)
    {
        vk::CompareOp vkCompareOp = translateCompareOpToVk(compareOp);
        m_commandBuffers[m_currentFrameIndex].setDepthCompareOp(vkCompareOp);
    }
    
    void CommandBufferVK::setDepthBoundsTestEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setDepthBoundsTestEnable(enable);
    }
    
    void CommandBufferVK::setStencilTestEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setStencilTestEnable(enable);
    }
    
    void CommandBufferVK::setColorBlendEnable(uint32_t firstAttachment, bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setColorBlendEnableEXT(firstAttachment, enable);
    }
    
    void CommandBufferVK::setColorBlendEquation(uint32_t firstAttachment, const ColorBlendEquation& blendEquation)
    {
        vk::ColorBlendEquationEXT vkBlendQuation
        {
            .srcColorBlendFactor = translateBlendFactor(blendEquation.srcColorBlendFactor),
            .dstColorBlendFactor = translateBlendFactor(blendEquation.dstColorBlendFactor),
            .colorBlendOp = translateBlendOp(blendEquation.colorBlendOp),
            .srcAlphaBlendFactor = translateBlendFactor(blendEquation.srcAlphaBlendFactor),
            .dstAlphaBlendFactor = translateBlendFactor(blendEquation.dstAlphaBlendFactor),
            .alphaBlendOp = translateBlendOp(blendEquation.alphaBlendOp),
        };
        m_commandBuffers[m_currentFrameIndex].setColorBlendEquationEXT(firstAttachment, vkBlendQuation);
    }
    
    void CommandBufferVK::setColorWriteMask(uint32_t firstAttachment, uint32_t colorWriteMask)
    {
        vk::ColorComponentFlags vkColorMask(colorWriteMask);
        m_commandBuffers[m_currentFrameIndex].setColorWriteMaskEXT(firstAttachment, vkColorMask);
    }
    
    void CommandBufferVK::setLogicOpEnable(bool enable)
    {
        m_commandBuffers[m_currentFrameIndex].setLogicOpEnableEXT(enable);
    }

    /*void CommandBufferVK::set()
    {
        
    }*/
    
    void CommandBufferVK::restoreBindingsAfterExternalWork()
    {
        // NRD and DLSS bind classic descriptor sets and pipelines; NoxRHI's shaders read through VK_EXT_descriptor_heap's heaps, bound
        // again here. (Pipelines and push data are bound by every pass that uses them.)
        if (m_boundResourceHeap || m_boundSamplerHeap)
            bindDescriptorHeaps(m_boundResourceHeap, m_boundSamplerHeap);
    }

    void CommandBufferVK::bindDescriptorHeaps(DescriptorHeap* resourceHeap, DescriptorHeap* samplerHeap)
    {
        if (resourceHeap)
            m_boundResourceHeap = resourceHeap;
        if (samplerHeap)
            m_boundSamplerHeap = samplerHeap;
        if (resourceHeap)
        {
            // Bind the heap containing resources (buffers and images)
            vk::BindHeapInfoEXT bindHeapInfoRes
            {
                .heapRange = 
            {
                    .address = resourceHeap->getGPUAddress(),
                    .size = resourceHeap->getSize()
                },
                // Put the reserved range after our descriptors, simplifies some calculations
                .reservedRangeOffset = resourceHeap->getReservedRangeOffset(),
                .reservedRangeSize = resourceHeap->getReservedRangeSize(),
            };
            m_commandBuffers[m_currentFrameIndex].bindResourceHeapEXT(bindHeapInfoRes);
        }

        if (samplerHeap)
        {
            // Bind the heap containing samplers
            vk::BindHeapInfoEXT bindHeapInfoSamplers
            {
                .heapRange = 
            {
                    .address = samplerHeap->getGPUAddress(),
                    .size = samplerHeap->getSize()
                },
                // Put the reserved range after our descriptors, simplifies some calculations
                .reservedRangeOffset = samplerHeap->getReservedRangeOffset(),
                .reservedRangeSize = samplerHeap->getReservedRangeSize(),
            };
            m_commandBuffers[m_currentFrameIndex].bindSamplerHeapEXT(bindHeapInfoSamplers);
        }
    }
    
    void CommandBufferVK::pushData(const void* data, uint32_t size)
    {
        vk::PushDataInfoEXT pushDataInfo
        {
            .data = {.address = data, .size = size}
        };
        m_commandBuffers[m_currentFrameIndex].pushDataEXT(pushDataInfo);
    }

    void CommandBufferVK::bindVertexBuffers(uint32_t firstBinding, Buffer& buffer, uint64_t offset)
    {
        auto& vkBuffer = dynamic_cast<BufferVK&>(buffer);
        m_commandBuffers[m_currentFrameIndex].bindVertexBuffers(firstBinding, *vkBuffer.getNativeBuffer(), offset);
    }

    void CommandBufferVK::bindIndexBuffer(Buffer& buffer, uint64_t offet)
    {
        auto& vkBuffer = dynamic_cast<BufferVK&>(buffer);
        m_commandBuffers[m_currentFrameIndex].bindIndexBuffer(vkBuffer.getNativeBuffer(), offet, vk::IndexType::eUint32);
    }
    
    void CommandBufferVK::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
    {
        m_commandBuffers[m_currentFrameIndex].draw(vertexCount, instanceCount, firstVertex, firstInstance);
    }

    void CommandBufferVK::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance)
    {
        m_commandBuffers[m_currentFrameIndex].drawIndexed(indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    }
    
    void CommandBufferVK::drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
    {
        m_commandBuffers[m_currentFrameIndex].drawMeshTasksEXT(groupCountX, groupCountY, groupCountZ);
    }
    
    void CommandBufferVK::drawMeshTasksIndirect(Buffer& indirectBuffer, uint64_t offset, uint32_t drawCount, uint32_t stride)
    {
        auto& vkBuffer = dynamic_cast<BufferVK&>(indirectBuffer);
        
        m_commandBuffers[m_currentFrameIndex].drawMeshTasksIndirectEXT(vkBuffer.getNativeBuffer(), offset, drawCount, stride);
    }
    
    void CommandBufferVK::drawMeshTasksIndirectCount(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride)
    {
        auto& vkBuffer = dynamic_cast<BufferVK&>(indirectBuffer);
        auto& vkCountBuffer = dynamic_cast<BufferVK&>(countBuffer);

        m_commandBuffers[m_currentFrameIndex].drawMeshTasksIndirectCountEXT(vkBuffer.getNativeBuffer(), offset, vkCountBuffer.getNativeBuffer(), countOffset, maxDrawCount, stride);
    }

    void CommandBufferVK::drawMeshTasksIndirectCountWithDrawId(Buffer& indirectBuffer, uint64_t offset, Buffer& countBuffer, uint64_t countOffset, uint32_t maxDrawCount, uint32_t stride)
    {
        auto& vkBuffer = dynamic_cast<BufferVK&>(indirectBuffer);
        auto& vkCountBuffer = dynamic_cast<BufferVK&>(countBuffer);
        const uint32_t effectiveStride = stride ? stride : 16u;
        // Skip the leading uint32_t drawID in each record; Vulkan shaders use hardware SV_DrawIndex.
        m_commandBuffers[m_currentFrameIndex].drawMeshTasksIndirectCountEXT(vkBuffer.getNativeBuffer(), offset + sizeof(uint32_t), vkCountBuffer.getNativeBuffer(), countOffset, maxDrawCount, effectiveStride);
    }

    void CommandBufferVK::dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
    {
        m_commandBuffers[m_currentFrameIndex].dispatch(groupCountX, groupCountY, groupCountZ);
    }

    void CommandBufferVK::dispatchIndirect(Buffer& indirectBuffer, uint64_t offset)
    {
        m_commandBuffers[m_currentFrameIndex].dispatchIndirect(dynamic_cast<BufferVK&>(indirectBuffer).getNativeBuffer(), offset);
    }

    void CommandBufferVK::traceRays(const StridedDeviceAddressRegion& rayGen, const StridedDeviceAddressRegion& miss, const StridedDeviceAddressRegion& hitGroup, const StridedDeviceAddressRegion& callable, uint32_t width, uint32_t height, uint32_t depth)
    {
        vk::StridedDeviceAddressRegionKHR vkRaygen{
            .deviceAddress = rayGen.deviceAddress,
            .stride = rayGen.stride,
            .size = rayGen.size,
        };
        vk::StridedDeviceAddressRegionKHR vkMiss{
            .deviceAddress = miss.deviceAddress,
            .stride = miss.stride,
            .size = miss.size,
        };
        vk::StridedDeviceAddressRegionKHR vkHitGroup{
            .deviceAddress = hitGroup.deviceAddress,
            .stride = hitGroup.stride,
            .size = hitGroup.size,
        };
        vk::StridedDeviceAddressRegionKHR vkCallable{
            .deviceAddress = callable.deviceAddress,
            .stride = callable.stride,
            .size = callable.size,
        };

        m_commandBuffers[m_currentFrameIndex].traceRaysKHR(vkRaygen, vkMiss, vkHitGroup, vkCallable, width, height, depth);
    }
    
    void CommandBufferVK::drawMeshTasksIndirect(uint64_t indirectBufferDeviceAddress, uint64_t offset, uint32_t drawCount, uint32_t stride)
    {
        // Nothing calls this yet: the device-address form of the indirect draw was not supported on the GPU it was written
        // on, so it has never run. The renderer draws with drawMeshTasksIndirectCount.
        NRI_ASSERT(false, "CommandBufferVK::drawMeshTasksIndirect by device address has never been tested");
        vk::DrawIndirect2InfoKHR drawInfo = 
        {
            .pNext = nullptr,
            .addressRange = 
            {
                .address = indirectBufferDeviceAddress + offset,
                .size = static_cast<vk::DeviceSize>(drawCount) * stride,
                .stride = stride,
            },
            .addressFlags = {},
            .drawCount = drawCount,
        };
        
        m_commandBuffers[m_currentFrameIndex].drawMeshTasksIndirect2EXT(drawInfo);
    }

    void CommandBufferVK::transitionTextureLayout(Texture& texture, TextureLayout oldLayout, TextureLayout newLayout)
    {
        auto* vkTex = dynamic_cast<TextureVK*>(&texture);

        vk::ImageAspectFlags imageAspectFlags = (vkTex->getUsage() == TextureUsage::DepthStencilAttachment)
                                                    ? vk::ImageAspectFlagBits::eDepth
                                                    : vk::ImageAspectFlagBits::eColor;

        submitImageBarrier(vkTex->getNativeImage(), oldLayout, newLayout, imageAspectFlags, vkTex->getArrayLayers(), vkTex->getMipLevels());
    }

    void CommandBufferVK::transitionSwapchainLayout(Swapchain& swapchain, uint32_t imageIndex, TextureLayout oldLayout, TextureLayout newLayout)
    {
        auto* vkSwapchain = dynamic_cast<SwapchainVK*>(&swapchain);
        vk::Image rawImage = vkSwapchain->getNativeImage(imageIndex);

        if (oldLayout == TextureLayout::Undefined && newLayout == TextureLayout::ColorAttachment)
        {
            // DeviceVK::submitCommandBuffers waits on presentCompleteSemaphore at eColorAttachmentOutput;
            // matching srcStageMask to eColorAttachmentOutput keeps this transition ordered after acquire.
            vk::ImageMemoryBarrier2 barrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                .oldLayout = translateLayoutToVk(oldLayout),
                .newLayout = translateLayoutToVk(newLayout),
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = rawImage,
                .subresourceRange = {
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1
                }
            };
            m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(vk::DependencyInfo{
                .imageMemoryBarrierCount = 1,
                .pImageMemoryBarriers = &barrier
            });
            return;
        }

        if (oldLayout == TextureLayout::ColorAttachment && newLayout == TextureLayout::Present)
        {
            vk::ImageMemoryBarrier2 barrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eNone,
                .dstAccessMask = vk::AccessFlagBits2::eNone,
                .oldLayout = translateLayoutToVk(oldLayout),
                .newLayout = translateLayoutToVk(newLayout),
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = rawImage,
                .subresourceRange = {
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1
                }
            };
            m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(vk::DependencyInfo{
                .imageMemoryBarrierCount = 1,
                .pImageMemoryBarriers = &barrier
            });
            return;
        }

        submitImageBarrier(rawImage, oldLayout, newLayout, vk::ImageAspectFlagBits::eColor, 1, 1);
    }
    
    void CommandBufferVK::resolveImage(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height)
    {
        auto* vkSrc = dynamic_cast<TextureVK*>(&srcTexture);
        auto* vkDst = dynamic_cast<TextureVK*>(&dstTexture);
        
        vk::ImageResolve resolveRegion
        {
          .srcSubresource = 
              {
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = 1,
              },
            .srcOffset = {0, 0, 0},
            .dstSubresource = 
                {
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
                },
            .dstOffset = {0, 0, 0},
            .extent = { width, height, 1},
        };
        
        m_commandBuffers[m_currentFrameIndex].resolveImage
        (
            vkSrc->getNativeImage(), 
            vk::ImageLayout::eGeneral, 
            vkDst->getNativeImage(), 
            vk::ImageLayout::eGeneral, 
            resolveRegion
        );
    }

    void CommandBufferVK::fillBuffer(Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value)
    {
        m_commandBuffers[m_currentFrameIndex].fillBuffer(dynamic_cast<BufferVK&>(buffer).getNativeBuffer(), offset, size, value);
    }

    void CommandBufferVK::copyTextureMips(Texture& srcTexture, uint32_t srcFirstMip, Texture& dstTexture, uint32_t dstFirstMip, uint32_t mipCount)
    {
        auto* vkSrc = dynamic_cast<TextureVK*>(&srcTexture);
        auto* vkDst = dynamic_cast<TextureVK*>(&dstTexture);

        std::vector<vk::ImageCopy2> regions;
        regions.reserve(mipCount);
        for (uint32_t mip = 0; mip < mipCount; ++mip)
        {
            const uint32_t srcMip = srcFirstMip + mip;
            regions.push_back(vk::ImageCopy2{
                .srcSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = srcMip, .baseArrayLayer = 0, .layerCount = 1 },
                .srcOffset = { 0, 0, 0 },
                .dstSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = dstFirstMip + mip, .baseArrayLayer = 0, .layerCount = 1 },
                .dstOffset = { 0, 0, 0 },
                .extent = { std::max(1u, srcTexture.GetWidth() >> srcMip), std::max(1u, srcTexture.GetHeight() >> srcMip), 1 }
            });
        }

        m_commandBuffers[m_currentFrameIndex].copyImage2(vk::CopyImageInfo2{
            .srcImage = vkSrc->getNativeImage(),
            .srcImageLayout = vk::ImageLayout::eGeneral,
            .dstImage = vkDst->getNativeImage(),
            .dstImageLayout = vk::ImageLayout::eGeneral,
            .regionCount = static_cast<uint32_t>(regions.size()),
            .pRegions = regions.data()
        });
    }

    void CommandBufferVK::copyTexture(Texture& srcTexture, Texture& dstTexture, uint32_t width, uint32_t height)
    {
        auto* vkSrc = dynamic_cast<TextureVK*>(&srcTexture);
        auto* vkDst = dynamic_cast<TextureVK*>(&dstTexture);

        vk::ImageAspectFlags srcAspect = (vkSrc->getUsage() == TextureUsage::DepthStencilAttachment)
                                              ? vk::ImageAspectFlagBits::eDepth
                                              : vk::ImageAspectFlagBits::eColor;
        vk::ImageAspectFlags dstAspect = (vkDst->getUsage() == TextureUsage::DepthStencilAttachment)
                                              ? vk::ImageAspectFlagBits::eDepth
                                              : vk::ImageAspectFlagBits::eColor;

        vk::ImageCopy copyRegion
        {
            .srcSubresource =
            {
                .aspectMask = srcAspect,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .srcOffset = {0, 0, 0},
            .dstSubresource =
            {
                .aspectMask = dstAspect,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .dstOffset = {0, 0, 0},
            .extent = { width, height, 1 },
        };

        m_commandBuffers[m_currentFrameIndex].copyImage
        (
            vkSrc->getNativeImage(),
            vk::ImageLayout::eGeneral,
            vkDst->getNativeImage(),
            vk::ImageLayout::eGeneral,
            copyRegion
        );
    }

    void CommandBufferVK::submitImageBarrier(vk::Image image, TextureLayout oldLayout, TextureLayout newLayout, vk::ImageAspectFlags aspectFlags,
        uint32_t arrayLayers, uint32_t mipLevels)
    {
        vk::PipelineStageFlags2 srcStageMask = vk::PipelineStageFlagBits2::eNone;
        vk::PipelineStageFlags2 dstStageMask = vk::PipelineStageFlagBits2::eNone;
        vk::AccessFlags2 srcAccessMask = vk::AccessFlagBits2::eNone;
        vk::AccessFlags2 dstAccessMask = vk::AccessFlagBits2::eNone;

        getSyncFlags(oldLayout, true, srcStageMask, srcAccessMask);
        getSyncFlags(newLayout, false, dstStageMask, dstAccessMask);

        vk::ImageMemoryBarrier2 barrier =
        {
            .srcStageMask = srcStageMask,
            .srcAccessMask = srcAccessMask,
            .dstStageMask = dstStageMask,
            .dstAccessMask = dstAccessMask,
            .oldLayout = translateLayoutToVk(oldLayout),
            .newLayout = translateLayoutToVk(newLayout),
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = {
                .aspectMask = aspectFlags,
                .baseMipLevel = 0,
                .levelCount = mipLevels,
                .baseArrayLayer = 0,
                .layerCount = arrayLayers
            }
        };

        vk::DependencyInfo dependencyInfo =
        {
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier
        };

        m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(dependencyInfo);
    }

    void CommandBufferVK::getSyncFlags(TextureLayout layout, bool isSource, vk::PipelineStageFlags2& stageMask, vk::AccessFlags2& accessMask) const
    {
        switch (layout)
        {
        case TextureLayout::Undefined:
            stageMask = vk::PipelineStageFlagBits2::eAllCommands;
            accessMask = {};
            break;
            
        case TextureLayout::General: // <--- Add this case!
            stageMask = vk::PipelineStageFlagBits2::eAllCommands;
            accessMask = isSource ? (vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eColorAttachmentWrite)
                                  : (vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eTransferRead);
            break;

        case TextureLayout::ColorAttachment:
            stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
            accessMask = vk::AccessFlagBits2::eColorAttachmentWrite;
            break;

        case TextureLayout::DepthAttachment:
            stageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests;
            accessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
            break;

        case TextureLayout::ShaderResource:
            stageMask = vk::PipelineStageFlagBits2::eFragmentShader;
            accessMask = vk::AccessFlagBits2::eShaderRead;
            break;
            
        case TextureLayout::TransferSrc:
            stageMask = vk::PipelineStageFlagBits2::eTransfer;
            accessMask = vk::AccessFlagBits2::eTransferRead;
            break;
            
        case TextureLayout::TransferDst:
            stageMask = vk::PipelineStageFlagBits2::eTransfer;
            accessMask = vk::AccessFlagBits2::eTransferWrite;
            break;

        case TextureLayout::Present:
            stageMask = vk::PipelineStageFlagBits2::eBottomOfPipe;
            accessMask = {};
            break;

        default:
            stageMask = vk::PipelineStageFlagBits2::eAllCommands;
            accessMask = {};
            break;
        }
    }

    vk::ImageLayout CommandBufferVK::translateLayoutToVk(TextureLayout layout) const
    {
        switch (layout)
        {
        case TextureLayout::Undefined: return vk::ImageLayout::eUndefined;
        case TextureLayout::Present: return vk::ImageLayout::ePresentSrcKHR;
        default:
            return vk::ImageLayout::eGeneral;
        }
    }

    void CommandBufferVK::buildOrUpdateAccelerationStructure(
            vk::BuildAccelerationStructureModeKHR mode,
            const AccelerationStructureBuildDesc& buildDesc,
            uint64_t scratchAddress,
            AccelerationStructure* srcAS,
            AccelerationStructure& dstAS)
        {
            auto* dstVK = static_cast<AccelerationStructureVK*>(&dstAS);
            auto* srcVK = srcAS ? static_cast<AccelerationStructureVK*>(srcAS) : nullptr;

            vk::BuildAccelerationStructureFlagsKHR vkFlags = toVkBuildFlags(buildDesc.flags);

            if (buildDesc.type == AccelerationStructureType::BottomLevel)
            {
                std::vector<vk::AccelerationStructureGeometryKHR> geometries;
                geometries.reserve(buildDesc.triangles.size());
                std::vector<vk::AccelerationStructureBuildRangeInfoKHR> ranges;
                ranges.reserve(buildDesc.triangles.size());
                std::vector<vk::AccelerationStructureGeometryTrianglesDataKHR> triData;
                triData.reserve(buildDesc.triangles.size());

                for (const auto& tri : buildDesc.triangles)
                {
                    triData.push_back(vk::AccelerationStructureGeometryTrianglesDataKHR{
                        .vertexFormat = vk::Format::eR32G32B32Sfloat,
                        .vertexData   = tri.vertexBufferAddress,
                        .vertexStride = tri.vertexStride,
                        .maxVertex    = tri.maxVertex,
                        .indexType    = vk::IndexType::eUint32,
                        .indexData    = tri.indexBufferAddress
                    });

                    vk::AccelerationStructureGeometryKHR geometry{
                        .geometryType = vk::GeometryTypeKHR::eTriangles,
                        .geometry     = triData.back(),
                        .flags        = tri.isOpaque ? vk::GeometryFlagBitsKHR::eOpaque : vk::GeometryFlagsKHR{}
                    };
                    geometries.push_back(geometry);

                    vk::AccelerationStructureBuildRangeInfoKHR range{
                        .primitiveCount  = tri.primitiveCount,
                        .primitiveOffset = tri.primitiveOffset,
                        .firstVertex     = tri.firstVertex,
                        .transformOffset = 0
                    };
                    ranges.push_back(range);
                }
                for (const AccelerationStructureAabbsDesc& boxes : buildDesc.aabbs)
                {
                    geometries.push_back(vk::AccelerationStructureGeometryKHR{
                        .geometryType = vk::GeometryTypeKHR::eAabbs,
                        .geometry     = vk::AccelerationStructureGeometryAabbsDataKHR{ .data = boxes.aabbBufferAddress, .stride = boxes.stride },
                        .flags        = boxes.isOpaque ? vk::GeometryFlagBitsKHR::eOpaque : vk::GeometryFlagsKHR{}
                    });
                    ranges.push_back(vk::AccelerationStructureBuildRangeInfoKHR{ .primitiveCount = boxes.primitiveCount });
                }

                vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
                    .type                     = vk::AccelerationStructureTypeKHR::eBottomLevel,
                    .flags                    = vkFlags,
                    .mode                     = mode,
                    .srcAccelerationStructure = (srcVK && mode == vk::BuildAccelerationStructureModeKHR::eUpdate) ? *srcVK->getNativeHandle() : vk::AccelerationStructureKHR{},
                    .dstAccelerationStructure = *dstVK->getNativeHandle(),
                    .geometryCount            = static_cast<uint32_t>(geometries.size()),
                    .pGeometries              = geometries.data()
                };
                buildInfo.scratchData.deviceAddress = scratchAddress;

                const vk::AccelerationStructureBuildRangeInfoKHR* pRangeData = ranges.data();
                m_commandBuffers[m_currentFrameIndex].buildAccelerationStructuresKHR({ buildInfo }, { pRangeData });
            }
            else // TopLevel
            {
                vk::AccelerationStructureGeometryInstancesDataKHR instancesData{
                    .arrayOfPointers = vk::False,
                    .data            = buildDesc.instances.instanceBufferAddress
                };

                vk::AccelerationStructureGeometryKHR geometry{
                    .geometryType = vk::GeometryTypeKHR::eInstances,
                    .geometry     = instancesData
                };

                vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
                    .type                     = vk::AccelerationStructureTypeKHR::eTopLevel,
                    .flags                    = vkFlags,
                    .mode                     = mode,
                    .srcAccelerationStructure = (srcVK && mode == vk::BuildAccelerationStructureModeKHR::eUpdate) ? *srcVK->getNativeHandle() : vk::AccelerationStructureKHR{},
                    .dstAccelerationStructure = *dstVK->getNativeHandle(),
                    .geometryCount            = 1,
                    .pGeometries              = &geometry
                };
                buildInfo.scratchData.deviceAddress = scratchAddress;

                vk::AccelerationStructureBuildRangeInfoKHR range{
                    .primitiveCount  = buildDesc.instances.instanceCount,
                    .primitiveOffset = 0,
                    .firstVertex     = 0,
                    .transformOffset = 0
                };
                const vk::AccelerationStructureBuildRangeInfoKHR* pRangeData = &range;
                m_commandBuffers[m_currentFrameIndex].buildAccelerationStructuresKHR({ buildInfo }, { pRangeData });
            }
        }

        void CommandBufferVK::buildAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& dstAS)
        {
            buildOrUpdateAccelerationStructure(vk::BuildAccelerationStructureModeKHR::eBuild, buildDesc, scratchAddress, nullptr, dstAS);
        }

        void CommandBufferVK::updateAccelerationStructure(const AccelerationStructureBuildDesc& buildDesc, uint64_t scratchAddress, AccelerationStructure& srcAS, AccelerationStructure& dstAS)
        {
            buildOrUpdateAccelerationStructure(vk::BuildAccelerationStructureModeKHR::eUpdate, buildDesc, scratchAddress, &srcAS, dstAS);
        }

        void CommandBufferVK::resetQueries(QueryPool& pool, uint32_t first, uint32_t count)
        {
            m_commandBuffers[m_currentFrameIndex].resetQueryPool(*static_cast<QueryPoolVK&>(pool).getNativePool(), first, count);
        }

        void CommandBufferVK::writeCompactedSizes(std::span<AccelerationStructure* const> structures, QueryPool& pool, uint32_t firstQuery)
        {
            std::vector<vk::AccelerationStructureKHR> handles;
            handles.reserve(structures.size());
            for (AccelerationStructure* structure : structures)
                handles.push_back(*static_cast<AccelerationStructureVK*>(structure)->getNativeHandle());

            const QueryPoolVK& poolVK = static_cast<QueryPoolVK&>(pool);
            m_commandBuffers[m_currentFrameIndex].writeAccelerationStructuresPropertiesKHR(handles, vk::QueryType::eAccelerationStructureCompactedSizeKHR,
                                                                                           *poolVK.getNativePool(), firstQuery);
        }

        void CommandBufferVK::copyAccelerationStructure(AccelerationStructure& src, AccelerationStructure& dst, bool compact)
        {
            m_commandBuffers[m_currentFrameIndex].copyAccelerationStructureKHR(vk::CopyAccelerationStructureInfoKHR{
                .src = *static_cast<AccelerationStructureVK&>(src).getNativeHandle(),
                .dst = *static_cast<AccelerationStructureVK&>(dst).getNativeHandle(),
                .mode = compact ? vk::CopyAccelerationStructureModeKHR::eCompact : vk::CopyAccelerationStructureModeKHR::eClone
            });
        }

        void CommandBufferVK::accelerationStructureBarrier(AccelerationStructureBarrierType barrierType)
        {
            vk::MemoryBarrier2 barrier{};

            switch (barrierType)
            {
            case AccelerationStructureBarrierType::BuildToBuild:
                // The next build reads what this one built (a TLAS over its BLAS) or writes memory this one wrote (builds
                // recorded one after another share a scratch buffer): both directions.
                barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
                barrier.srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
                barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
                barrier.dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
                break;

            case AccelerationStructureBarrierType::BuildToShaderRead:
                barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
                barrier.srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
                // (every stage that can trace or query: ray tracing pipelines and ray queries in any graphics or compute shader)
                barrier.dstStageMask  = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader |
                                        vk::PipelineStageFlagBits2::eRayTracingShaderKHR | vk::PipelineStageFlagBits2::eVertexShader |
                                        vk::PipelineStageFlagBits2::eTaskShaderEXT | vk::PipelineStageFlagBits2::eMeshShaderEXT;
                barrier.dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead;
                break;

            case AccelerationStructureBarrierType::TransferToBuild:
                barrier.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eAllCommands;
                barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eMemoryWrite;
                barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
                // Build inputs (vertex/index/instance buffers) are read as shader read at the build stage.
                barrier.dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eAccelerationStructureWriteKHR |
                                        vk::AccessFlagBits2::eShaderRead;
                break;
            }

            vk::DependencyInfo depInfo{
                .memoryBarrierCount = 1,
                .pMemoryBarriers    = &barrier
            };

            m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(depInfo);
        }

    void CommandBufferVK::transferBarrier()
    {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
            .dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite
        };
        m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(vk::DependencyInfo{ .memoryBarrierCount = 1, .pMemoryBarriers = &barrier });
    }

    void CommandBufferVK::executionBarrier()
    {
        vk::MemoryBarrier2 barrier = {
            .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eColorAttachmentRead |
vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eDepthStencilAttachmentRead | vk::AccessFlagBits2::eDepthStencilAttachmentWrite
        };

        vk::DependencyInfo depInfo = {
            .memoryBarrierCount = 1,
            .pMemoryBarriers    = &barrier
        };

        m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(depInfo);
    }

    namespace
    {
        vk::AccessFlags2 translateAccessBits(uint32_t access)
        {
            vk::AccessFlags2 flags = vk::AccessFlagBits2::eNone;
            if (access & AccessBits::ShaderRead) flags |= vk::AccessFlagBits2::eShaderRead;
            if (access & AccessBits::ShaderWrite) flags |= vk::AccessFlagBits2::eShaderWrite;
            if (access & AccessBits::ColorAttachmentRead) flags |= vk::AccessFlagBits2::eColorAttachmentRead;
            if (access & AccessBits::ColorAttachmentWrite) flags |= vk::AccessFlagBits2::eColorAttachmentWrite;
            if (access & AccessBits::DepthStencilRead) flags |= vk::AccessFlagBits2::eDepthStencilAttachmentRead;
            if (access & AccessBits::DepthStencilWrite) flags |= vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
            if (access & AccessBits::TransferRead) flags |= vk::AccessFlagBits2::eTransferRead;
            if (access & AccessBits::TransferWrite) flags |= vk::AccessFlagBits2::eTransferWrite;
            if (access & AccessBits::AccelerationStructureRead) flags |= vk::AccessFlagBits2::eAccelerationStructureReadKHR;
            if (access & AccessBits::AccelerationStructureWrite) flags |= vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
            if (access & AccessBits::IndirectRead) flags |= vk::AccessFlagBits2::eIndirectCommandRead;
            return flags;
        }

        vk::PipelineStageFlags2 translateStageBits(uint32_t stages)
        {
            vk::PipelineStageFlags2 flags = vk::PipelineStageFlagBits2::eNone;
            if (stages & StageBits::Vertex) flags |= vk::PipelineStageFlagBits2::eVertexShader;
            if (stages & StageBits::Task) flags |= vk::PipelineStageFlagBits2::eTaskShaderEXT;
            if (stages & StageBits::Mesh) flags |= vk::PipelineStageFlagBits2::eMeshShaderEXT;
            if (stages & StageBits::Fragment) flags |= vk::PipelineStageFlagBits2::eFragmentShader;
            if (stages & StageBits::Compute) flags |= vk::PipelineStageFlagBits2::eComputeShader;
            if (stages & StageBits::RayTracing) flags |= vk::PipelineStageFlagBits2::eRayTracingShaderKHR;
            if (stages & StageBits::ColorAttachmentOutput) flags |= vk::PipelineStageFlagBits2::eColorAttachmentOutput;
            if (stages & StageBits::FragmentTests) flags |= vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests;
            if (stages & StageBits::Transfer) flags |= vk::PipelineStageFlagBits2::eTransfer;
            if (stages & StageBits::AccelerationStructureBuild) flags |= vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
            if (stages & StageBits::Indirect) flags |= vk::PipelineStageFlagBits2::eDrawIndirect;
            return flags;
        }
    }

    void CommandBufferVK::resourceBarriers(std::span<const TextureBarrierDesc> textures, std::span<const BufferBarrierDesc> buffers)
    {
        m_imageBarrierScratch.clear();
        for (const TextureBarrierDesc& desc : textures)
        {
            auto* texture = static_cast<TextureVK*>(desc.texture);
            // (every layout is GENERAL: a mip range only narrows the dependency)
            const uint32_t mipLevels = texture->getMipLevels();
            const uint32_t baseMip = desc.mipCount != 0 ? std::min(desc.mipOffset, mipLevels - 1) : 0;
            const uint32_t levelCount = desc.mipCount != 0 ? std::min(desc.mipCount, mipLevels - baseMip) : mipLevels;
            vk::ImageAspectFlags aspectMask = vk::ImageAspectFlagBits::eColor;
            if (texture->getUsage() == TextureUsage::DepthStencilAttachment)
            {
                aspectMask = vk::ImageAspectFlagBits::eDepth;
                const vk::Format fmt = texture->getFormat();
                if (fmt == vk::Format::eD32SfloatS8Uint || fmt == vk::Format::eD24UnormS8Uint)
                    aspectMask |= vk::ImageAspectFlagBits::eStencil;
            }
            m_imageBarrierScratch.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = translateStageBits(desc.before.stages),
                .srcAccessMask = translateAccessBits(desc.before.access),
                .dstStageMask = translateStageBits(desc.after.stages),
                .dstAccessMask = translateAccessBits(desc.after.access),
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *texture->getNativeImage(),
                .subresourceRange = {
                    .aspectMask = aspectMask,
                    .baseMipLevel = baseMip,
                    .levelCount = levelCount,
                    .baseArrayLayer = 0,
                    .layerCount = texture->getArrayLayers()
                }
            });
        }

        m_bufferBarrierScratch.clear();
        for (const BufferBarrierDesc& desc : buffers)
        {
            auto* buffer = static_cast<BufferVK*>(desc.buffer);
            m_bufferBarrierScratch.push_back(vk::BufferMemoryBarrier2{
                .srcStageMask = translateStageBits(desc.before.stages),
                .srcAccessMask = translateAccessBits(desc.before.access),
                .dstStageMask = translateStageBits(desc.after.stages),
                .dstAccessMask = translateAccessBits(desc.after.access),
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = *buffer->getNativeBuffer(),
                .offset = 0,
                .size = VK_WHOLE_SIZE
            });
        }

        if (m_imageBarrierScratch.empty() && m_bufferBarrierScratch.empty())
            return;

        const vk::DependencyInfo dependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(m_bufferBarrierScratch.size()),
            .pBufferMemoryBarriers = m_bufferBarrierScratch.data(),
            .imageMemoryBarrierCount = static_cast<uint32_t>(m_imageBarrierScratch.size()),
            .pImageMemoryBarriers = m_imageBarrierScratch.data()
        };
        m_commandBuffers[m_currentFrameIndex].pipelineBarrier2(dependencyInfo);
    }

    void CommandBufferVK::beginDebugLabel(const char* label)
    {
        if (m_deviceVK.isDebugUtilsEnabled())
            m_commandBuffers[m_currentFrameIndex].beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{ .pLabelName = label });
        // GPU crash diagnostics: a checkpoint where the labelled work (a render graph pass) starts and one where it ends -- a lost
        // device's report names the pass each queue was in (DeviceVK::reportDeviceLost).
        if (m_deviceVK.areCheckpointsEnabled())
        {
            const char* name = label ? label : "(unnamed)";
            m_labelStack.push_back(name);
            m_commandBuffers[m_currentFrameIndex].setCheckpointNV(m_deviceVK.internMarker(std::string("begin '") + name + "'"));
        }
    }

    void CommandBufferVK::endDebugLabel()
    {
        if (m_deviceVK.isDebugUtilsEnabled())
            m_commandBuffers[m_currentFrameIndex].endDebugUtilsLabelEXT();
        if (m_deviceVK.areCheckpointsEnabled() && !m_labelStack.empty())
        {
            m_commandBuffers[m_currentFrameIndex].setCheckpointNV(m_deviceVK.internMarker(std::string("end '") + m_labelStack.back() + "'"));
            m_labelStack.pop_back();
        }
    }
}
