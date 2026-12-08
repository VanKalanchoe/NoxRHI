#pragma once

#include "../DescriptorHeap.h"
#include "MetalCommon.h"

#include <mutex>
#include <vector>

namespace NRI
{
    class DeviceMTL;

    // Flat bindless descriptor heaps using Apple Metal Shader Converter's IRDescriptorTableEntry layout,
    // matching DescriptorHeapD3D12's SM 6.6 ResourceDescriptorHeap / SamplerDescriptorHeap 1-to-1.
    class DescriptorHeapMTL final : public DescriptorHeap
    {
    public:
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
        uint32_t allocateSlot();
        void freeSlot(uint32_t slot);

        DeviceMTL& m_device;
        DescriptorHeapType m_type = DescriptorHeapType::Resource;
        uint32_t m_numDescriptors = 0;
        NS::SharedPtr<MTL::Buffer> m_buffer;
        uint64_t m_bufferSize = 0;

        std::mutex m_mutex;
        uint32_t m_nextFreeSlot = 0;
        std::vector<uint32_t> m_freeSlots;
        std::vector<NS::SharedPtr<MTL::SamplerState>> m_samplers;
    };
}
