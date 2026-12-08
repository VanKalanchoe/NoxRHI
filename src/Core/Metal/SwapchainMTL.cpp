#include "SwapchainMTL.h"
#include "DeviceMTL.h"
#include "../Log.h"

#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace NRI
{
    namespace
    {
        CA::MetalLayer* resolveMetalLayer(void* rawHandle)
        {
            if (!rawHandle)
                return nullptr;

            id obj = static_cast<id>(rawHandle);
            Class metalLayerCls = objc_getClass("CAMetalLayer");
            auto isKindOf = reinterpret_cast<BOOL(*)(id, SEL, Class)>(objc_msgSend);
            auto respondsTo = reinterpret_cast<BOOL(*)(id, SEL, SEL)>(objc_msgSend);

            if (metalLayerCls && isKindOf(obj, sel_registerName("isKindOfClass:"), metalLayerCls))
                return reinterpret_cast<CA::MetalLayer*>(obj);

            // Support NSWindow* (e.g. Dear ImGui multi-viewport PlatformHandleRaw) by resolving its contentView.
            SEL contentViewSel = sel_registerName("contentView");
            if (respondsTo(obj, sel_registerName("respondsToSelector:"), contentViewSel))
            {
                id view = reinterpret_cast<id(*)(id, SEL)>(objc_msgSend)(obj, contentViewSel);
                if (view)
                    obj = view;
            }

            // Support NSView* by ensuring it is layer-hosting with a CAMetalLayer.
            // AppKit requires setLayer: BEFORE setWantsLayer:YES to create a layer-hosting view; calling setWantsLayer:YES
            // first makes a layer-backed view whose default CALayer can override the layer on resize.
            SEL setWantsLayerSel = sel_registerName("setWantsLayer:");
            SEL layerSel = sel_registerName("layer");
            SEL setLayerSel = sel_registerName("setLayer:");
            if (respondsTo(obj, sel_registerName("respondsToSelector:"), setWantsLayerSel) &&
                respondsTo(obj, sel_registerName("respondsToSelector:"), layerSel))
            {
                id existingLayer = reinterpret_cast<id(*)(id, SEL)>(objc_msgSend)(obj, layerSel);
                if (existingLayer && metalLayerCls && isKindOf(existingLayer, sel_registerName("isKindOfClass:"), metalLayerCls))
                {
                    reinterpret_cast<void(*)(id, SEL, BOOL)>(objc_msgSend)(obj, setWantsLayerSel, YES);
                    return reinterpret_cast<CA::MetalLayer*>(existingLayer);
                }
                if (metalLayerCls)
                {
                    id newLayer = reinterpret_cast<id(*)(Class, SEL)>(objc_msgSend)(metalLayerCls, sel_registerName("layer"));
                    reinterpret_cast<void(*)(id, SEL, id)>(objc_msgSend)(obj, setLayerSel, newLayer);
                    reinterpret_cast<void(*)(id, SEL, BOOL)>(objc_msgSend)(obj, setWantsLayerSel, YES);
                    return reinterpret_cast<CA::MetalLayer*>(newLayer);
                }
            }

            return reinterpret_cast<CA::MetalLayer*>(rawHandle);
        }
    }

    SwapchainMTL::SwapchainMTL(DeviceMTL& device, const SwapchainDesc& desc)
        : m_device(device)
    {
        ScopedAutoreleasePool pool;

        void* rawHandle = desc.Window.hwnd ? desc.Window.hwnd : m_device.getPrimaryMetalLayer();
        CA::MetalLayer* resolvedLayer = resolveMetalLayer(rawHandle);
        if (!resolvedLayer)
            throw std::runtime_error("Metal 4: Swapchain requires a CAMetalLayer*, NSView*, or NSWindow* in NativeWindowHandle::hwnd.");

        m_layer = NS::RetainPtr(resolvedLayer);
        m_layer->setDevice(m_device.getNativeDevice());
        m_layer->setPixelFormat(m_pixelFormat);
        m_layer->setFramebufferOnly(true);
        m_layer->setDisplaySyncEnabled(desc.VSync);
        m_layer->setMaximumDrawableCount(3);
        m_layer->setAllowsNextDrawableTimeout(true);

        const uint32_t w = std::max(desc.Width, 1u);
        const uint32_t h = std::max(desc.Height, 1u);
        m_extent = { w, h };
        m_layer->setDrawableSize(CGSizeMake(static_cast<double>(w), static_cast<double>(h)));

        m_layerResidencySet = m_layer->residencySet();
        if (m_layerResidencySet && m_device.getNativeQueue())
            m_device.getNativeQueue()->addResidencySet(m_layerResidencySet);

        m_frameEvent = NS::TransferPtr(m_device.getNativeDevice()->newSharedEvent());
        m_frameEvent->setSignaledValue(0);

        NRI_LOG_INFO("Metal 4 swapchain created: {}x{}, VSync={}", w, h, desc.VSync ? "on" : "off");
    }

    SwapchainMTL::~SwapchainMTL()
    {
        m_device.waitIdle();
        for (auto& d : m_drawables)
            d.reset();
        if (m_layerResidencySet && m_device.getNativeQueue())
        {
            m_device.getNativeQueue()->removeResidencySet(m_layerResidencySet);
            m_layerResidencySet = nullptr;
        }
        m_frameEvent.reset();
        m_layer.reset();
    }

    FrameResult SwapchainMTL::acquireNextImage(uint32_t frameIndex, uint32_t& outImageIndex)
    {
        ScopedAutoreleasePool pool;

        const uint32_t slot = frameIndex % kMaxSlots;
        if (m_frameEvent && m_slotFenceValues[slot] > 0)
        {
            if (m_frameEvent->signaledValue() < m_slotFenceValues[slot])
                m_frameEvent->waitUntilSignaledValue(m_slotFenceValues[slot], UINT64_MAX);
        }

        const CGSize layerSize = m_layer->drawableSize();
        const uint32_t curW = static_cast<uint32_t>(std::llround(layerSize.width));
        const uint32_t curH = static_cast<uint32_t>(std::llround(layerSize.height));
        if (curW == 0 || curH == 0)
            return FrameResult::ResizeRequired;
        if (curW != m_extent.width || curH != m_extent.height)
            return FrameResult::ResizeRequired;

        CA::MetalDrawable* next = m_layer->nextDrawable();
        if (!next)
            return FrameResult::ResizeRequired;

        m_drawables[slot] = NS::RetainPtr(next);
        m_currentImageIndex = slot;
        outImageIndex = slot;
        return FrameResult::Success;
    }

    FrameResult SwapchainMTL::present(uint32_t /*frameIndex*/, uint32_t imageIndex)
    {
        ScopedAutoreleasePool pool;
        const uint32_t slot = imageIndex % kMaxSlots;
        if (m_drawables[slot])
        {
            m_drawables[slot]->present();
            m_drawables[slot].reset();
        }
        return FrameResult::Success;
    }

    CA::MetalDrawable* SwapchainMTL::getDrawable(uint32_t imageIndex) const
    {
        return m_drawables[imageIndex % kMaxSlots].get();
    }

    MTL::Texture* SwapchainMTL::getDrawableTexture(uint32_t imageIndex) const
    {
        CA::MetalDrawable* d = getDrawable(imageIndex);
        return d ? d->texture() : nullptr;
    }

    void SwapchainMTL::signalSlotCompletion(uint32_t frameIndex)
    {
        if (!m_frameEvent || !m_device.getNativeQueue())
            return;
        const uint32_t slot = frameIndex % kMaxSlots;
        const uint64_t val = m_nextSignalValue.fetch_add(1, std::memory_order_relaxed) + 1;
        m_slotFenceValues[slot] = val;
        m_device.getNativeQueue()->signalEvent(m_frameEvent.get(), val);
    }
}
