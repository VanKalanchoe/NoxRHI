#pragma once

#include "../Swapchain.h"
#include "MetalCommon.h"

#include <array>
#include <atomic>

namespace NRI
{
    class DeviceMTL;

    class SwapchainMTL final : public Swapchain
    {
    public:
        static constexpr uint32_t kMaxSlots = 4;

        SwapchainMTL(DeviceMTL& device, const SwapchainDesc& desc);
        ~SwapchainMTL() override;

        Extent2D getExtent() const override { return m_extent; }
        FrameResult acquireNextImage(uint32_t frameIndex, uint32_t& outImageIndex) override;
        FrameResult present(uint32_t frameIndex, uint32_t imageIndex) override;

        CA::MetalLayer* getNativeLayer() const { return m_layer.get(); }
        CA::MetalDrawable* getDrawable(uint32_t imageIndex) const;
        MTL::Texture* getDrawableTexture(uint32_t imageIndex) const;
        MTL::PixelFormat getPixelFormat() const { return m_pixelFormat; }
        uint32_t getCurrentImageIndex() const { return m_currentImageIndex; }

        void signalSlotCompletion(uint32_t frameIndex);

    private:
        DeviceMTL& m_device;
        NS::SharedPtr<CA::MetalLayer> m_layer;
        MTL::ResidencySet* m_layerResidencySet = nullptr; // non-owning; owned by CAMetalLayer
        Extent2D m_extent{};
        MTL::PixelFormat m_pixelFormat = MTL::PixelFormatBGRA8Unorm_sRGB;

        NS::SharedPtr<MTL::SharedEvent> m_frameEvent;
        std::atomic<uint64_t> m_nextSignalValue{ 0 };
        std::array<uint64_t, kMaxSlots> m_slotFenceValues{};
        std::array<NS::SharedPtr<CA::MetalDrawable>, kMaxSlots> m_drawables;
        uint32_t m_currentImageIndex = 0;
    };
}
