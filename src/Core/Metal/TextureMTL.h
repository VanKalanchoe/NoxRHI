#pragma once

#include "../Texture.h"
#include "MetalCommon.h"

#include <unordered_map>

namespace NRI
{
    class DeviceMTL;

    class TextureMTL final : public Texture2D
    {
    public:
        TextureMTL(DeviceMTL& device, const TextureDesc& desc);
        ~TextureMTL() override;

        uint32_t GetWidth() const override { return m_width; }
        uint32_t GetHeight() const override { return m_height; }
        uint32_t GetDescriptorIndexSlot() const override { return m_descriptorSlot; }
        void setDescriptorSlot(uint32_t slot) { m_descriptorSlot = slot; }

        void uploadFromBuffer(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint32_t width, uint32_t height, uint32_t mipLevels, const std::vector<size_t>& mipOffsets) override;
        void recordUpload(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint64_t stagingOffset, const std::vector<size_t>& mipOffsets) override;
        void recordInitialLayout(CommandBuffer& cmdBuffer) override;
        void recordRegionUploads(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, std::span<const TextureRegionUpload> regions) override;
        void copyImageToBuffer(CommandBuffer& commandBuffer, Buffer& dstBuffer, uint32_t x, uint32_t y, uint32_t width, uint32_t height) override;
        void blitTo(CommandBuffer& commandBuffer, Texture2D& dst) override;
        void generateMipmaps(CommandBuffer& commandBuffer) override;

        uint32_t getMipLevels() const override { return m_mipLevels; }
        uint32_t getArrayLayers() const override { return m_arrayLayers; }
        uint32_t getDepth() const override { return m_depth; }
        TextureUsage getUsage() const override { return m_usage; }

        MTL::Texture* getNativeTexture() const { return m_texture.get(); }
        MTL::Texture* getMipView(uint32_t mipLevel);
        MTL::Texture* getStorageMipView(uint32_t mipLevel);
        MTL::PixelFormat getPixelFormat() const { return m_pixelFormat; }
        ImageFormat getImageFormat() const { return m_format; }
        uint32_t getSampleCount() const { return m_sampleCount; }
        uint32_t getSliceCount() const;
        bool isCubeMap() const { return m_isCubeMap; }

    private:
        DeviceMTL& m_device;
        NS::SharedPtr<MTL::Texture> m_texture;
        std::unordered_map<uint32_t, NS::SharedPtr<MTL::Texture>> m_mipViews;
        std::unordered_map<uint32_t, NS::SharedPtr<MTL::Texture>> m_storageMipViews;
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        uint32_t m_depth = 1;
        uint32_t m_mipLevels = 1;
        uint32_t m_arrayLayers = 1;
        uint32_t m_sampleCount = 1;
        uint32_t m_descriptorSlot = ~0u;
        uint64_t m_estimatedBytes = 0;
        ImageFormat m_format = ImageFormat::RGBA8;
        MTL::PixelFormat m_pixelFormat = MTL::PixelFormatRGBA8Unorm;
        TextureUsage m_usage = TextureUsage::ShaderResource;
        bool m_isCubeMap = false;
    };
}
