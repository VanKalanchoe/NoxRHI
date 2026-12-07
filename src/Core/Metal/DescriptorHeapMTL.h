#pragma once

#include "../DescriptorHeap.h"
#include "MetalCommon.h"

#include <mutex>
#include <vector>

namespace NRI
{
    class DeviceMTL;

    // Matches nox_gpu.slang's NoxMetalResourceHeap and NoxMetalSamplerHeap layouts (Tier 2 Argument Buffers).
    class DescriptorHeapMTL final : public DescriptorHeap
    {
    public:
        static constexpr uint32_t kMaxTextures = 4096;
        static constexpr uint32_t kMaxTlases = 64;
        static constexpr uint32_t kMaxSamplers = 256;

        struct ResourceHeapLayout
        {
            MTL::ResourceID textures[kMaxTextures];
            MTL::ResourceID rwTextures[kMaxTextures];
            MTL::ResourceID rwTexturesInt[kMaxTextures];
            MTL::ResourceID tlases[kMaxTlases];
        };

        struct SamplerHeapLayout
        {
            MTL::ResourceID samplers[kMaxSamplers];
        };

        DescriptorHeapMTL(DeviceMTL& device, const DescriptorHeapDesc& desc);
        ~DescriptorHeapMTL() override;

        void registerTexture(Texture& texture, TextureUsage usageOverride = TextureUsage::Default) override;
        uint32_t registerStorageTextureMip(Texture& texture, uint32_t mipLevel) override;
        void unregisterTexture(uint32_t slot) override;
        uint32_t registerBuffer(Buffer& buffer, uint64_t size) override;
        uint32_t registerStorageBuffer(Buffer& buffer, uint64_t size) override;
        void unregisterBuffer(uint32_t slot) override;
        uint32_t registerAccelerationStructure(AccelerationStructure& as, uint32_t slot = ~0u) override;

        uint32_t getImageHeapIndexOffset() const override { return 0; }
        uint64_t getSize() const override { return m_bufferSize; }
        uint64_t getReservedRangeOffset() const override { return 0; }
        uint64_t getReservedRangeSize() const override { return 0; }
        uint64_t getGPUAddress() const override;

        DescriptorHeapType getType() const { return m_type; }
        MTL::Buffer* getNativeBuffer() const { return m_buffer.get(); }

    private:
        uint32_t allocateTextureSlot();
        uint32_t allocateBufferSlot();

        DeviceMTL& m_device;
        DescriptorHeapType m_type = DescriptorHeapType::Resource;
        NS::SharedPtr<MTL::Buffer> m_buffer;
        uint64_t m_bufferSize = 0;

        std::mutex m_mutex;
        uint32_t m_nextTextureSlot = 0;
        std::vector<uint32_t> m_freeTextureSlots;
        uint32_t m_nextBufferSlot = 0;
        std::vector<uint32_t> m_freeBufferSlots;
        uint32_t m_nextTlasSlot = 0;
        std::vector<NS::SharedPtr<MTL::SamplerState>> m_samplers;
    };
}
