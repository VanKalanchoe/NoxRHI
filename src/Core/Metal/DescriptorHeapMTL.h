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

        // First 4 fields MUST remain in this exact order/size for shaders that only declare the core 4-field layout.
        struct ResourceHeapLayout
        {
            MTL::ResourceID textures[kMaxTextures];           // Texture2D<float4>
            MTL::ResourceID rwTextures[kMaxTextures];         // RWTexture2D<float4>
            MTL::ResourceID rwTexturesInt[kMaxTextures];      // RWTexture2D<int>
            MTL::ResourceID tlases[kMaxTlases];               // RaytracingAccelerationStructure
            // Extended bindless texture views:
            MTL::ResourceID texturesCube[kMaxTextures];       // TextureCube<float4>
            MTL::ResourceID textures2DArray[kMaxTextures];    // Texture2DArray<float4>
            MTL::ResourceID textures3D[kMaxTextures];         // Texture3D<float4>
            MTL::ResourceID texturesFloat[kMaxTextures];      // Texture2D<float>
            MTL::ResourceID texturesFloat2[kMaxTextures];     // Texture2D<float2>
            MTL::ResourceID texturesUint2[kMaxTextures];      // Texture2D<uint2>
            MTL::ResourceID texturesUint4[kMaxTextures];      // Texture2D<uint4>
            MTL::ResourceID texturesInt4[kMaxTextures];       // Texture2D<int4>
            MTL::ResourceID rwTexturesFloat[kMaxTextures];    // RWTexture2D<float>
            MTL::ResourceID rwTexturesFloat2[kMaxTextures];   // RWTexture2D<float2>
            MTL::ResourceID rwTexturesUint2[kMaxTextures];    // RWTexture2D<uint2>
            MTL::ResourceID rwTexturesUint4[kMaxTextures];    // RWTexture2D<uint4>
            MTL::ResourceID rwTextures2DArray[kMaxTextures];  // RWTexture2DArray<float4> (includes cubemap 2DArray views)
            MTL::ResourceID rwTextures2DArrayFloat[kMaxTextures]; // RWTexture2DArray<float>
            MTL::ResourceID rwTextures3D[kMaxTextures];       // RWTexture3D<float4>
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
