#include "DescriptorHeapMTL.h"
#include "AccelerationStructureMTL.h"
#include "BufferMTL.h"
#include "DeviceMTL.h"
#include "TextureMTL.h"
#include "../Log.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace NRI
{
    DescriptorHeapMTL::DescriptorHeapMTL(DeviceMTL& device, const DescriptorHeapDesc& desc)
        : m_device(device), m_type(desc.type)
    {
        ScopedAutoreleasePool pool;

        m_bufferSize = (m_type == DescriptorHeapType::Resource) ? sizeof(ResourceHeapLayout) : sizeof(SamplerHeapLayout);
        m_buffer = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(static_cast<NS::UInteger>(m_bufferSize), MTL::ResourceStorageModeShared));
        if (!m_buffer)
            throw std::runtime_error("Metal 4: failed to allocate descriptor heap argument buffer.");

        std::memset(m_buffer->contents(), 0, static_cast<size_t>(m_bufferSize));
        m_device.addResidentAllocation(m_buffer.get());

        if (m_type == DescriptorHeapType::Sampler)
        {
            auto* layout = static_cast<SamplerHeapLayout*>(m_buffer->contents());
            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(desc.samplers.size()), kMaxSamplers);
            m_samplers.reserve(count);
            for (uint32_t i = 0; i < count; ++i)
            {
                const SamplerDesc& s = desc.samplers[i];
                auto sd = NS::TransferPtr(MTL::SamplerDescriptor::alloc()->init());
                sd->setMinFilter(ToMetalFilter(s.minFilter));
                sd->setMagFilter(ToMetalFilter(s.magFilter));
                sd->setMipFilter(ToMetalMipFilter(s.mipmapMode));
                sd->setSAddressMode(ToMetalAddressMode(s.addressModeU));
                sd->setTAddressMode(ToMetalAddressMode(s.addressModeV));
                sd->setRAddressMode(ToMetalAddressMode(s.addressModeW));
                sd->setMaxAnisotropy(s.anisotropyEnable ? std::clamp<NS::UInteger>(static_cast<NS::UInteger>(s.maxAnisotropy), 1, 16) : 1);
                sd->setCompareFunction(s.compareEnable ? ToMetalCompareFunction(s.compareOp) : MTL::CompareFunctionNever);
                sd->setLodMinClamp(s.minLod);
                sd->setLodMaxClamp(s.maxLod);
                sd->setBorderColor(ToMetalBorderColor(s.borderColor));
                sd->setSupportArgumentBuffers(true);

                auto sampler = NS::TransferPtr(m_device.getNativeDevice()->newSamplerState(sd.get()));
                if (!sampler)
                    throw std::runtime_error("Metal 4: failed to create MTL::SamplerState.");

                layout->samplers[i] = sampler->gpuResourceID();
                m_samplers.push_back(std::move(sampler));
            }
        }
    }

    DescriptorHeapMTL::~DescriptorHeapMTL()
    {
        if (!m_buffer)
            return;
        auto buf = std::move(m_buffer);
        auto samplers = std::move(m_samplers);
        DeviceMTL* dev = &m_device;
        dev->enqueueDeferredDeletion([dev, buf = std::move(buf), samplers = std::move(samplers)]() mutable
        {
            dev->removeResidentAllocation(buf.get());
            buf.reset();
            samplers.clear();
        });
    }

    uint32_t DescriptorHeapMTL::allocateTextureSlot()
    {
        if (!m_freeTextureSlots.empty())
        {
            const uint32_t slot = m_freeTextureSlots.back();
            m_freeTextureSlots.pop_back();
            return slot;
        }
        if (m_nextTextureSlot >= kMaxTextures)
            throw std::runtime_error("Metal 4: resource descriptor heap exceeded 4096 texture slots.");
        return m_nextTextureSlot++;
    }

    uint32_t DescriptorHeapMTL::allocateBufferSlot()
    {
        if (!m_freeBufferSlots.empty())
        {
            const uint32_t slot = m_freeBufferSlots.back();
            m_freeBufferSlots.pop_back();
            return slot;
        }
        return m_nextBufferSlot++;
    }

    void DescriptorHeapMTL::registerTexture(Texture& texture, TextureUsage /*usageOverride*/)
    {
        if (m_type != DescriptorHeapType::Resource)
            return;
        auto& texMtl = static_cast<TextureMTL&>(texture);
        std::lock_guard lock(m_mutex);
        uint32_t slot = texMtl.GetDescriptorIndexSlot();
        if (slot == ~0u || slot >= kMaxTextures)
        {
            slot = allocateTextureSlot();
            texMtl.setDescriptorSlot(slot);
        }
        const MTL::ResourceID id = texMtl.getNativeTexture()->gpuResourceID();
        auto* layout = static_cast<ResourceHeapLayout*>(m_buffer->contents());
        layout->textures[slot] = id;
        layout->rwTextures[slot] = id;
        layout->rwTexturesInt[slot] = id;
    }

    uint32_t DescriptorHeapMTL::registerStorageTextureMip(Texture& texture, uint32_t mipLevel)
    {
        if (m_type != DescriptorHeapType::Resource)
            return 0;
        auto& texMtl = static_cast<TextureMTL&>(texture);
        MTL::Texture* view = texMtl.getMipView(mipLevel);
        std::lock_guard lock(m_mutex);
        const uint32_t slot = allocateTextureSlot();
        const MTL::ResourceID id = view->gpuResourceID();
        auto* layout = static_cast<ResourceHeapLayout*>(m_buffer->contents());
        layout->textures[slot] = id;
        layout->rwTextures[slot] = id;
        layout->rwTexturesInt[slot] = id;
        return slot;
    }

    void DescriptorHeapMTL::unregisterTexture(uint32_t slot)
    {
        if (m_type != DescriptorHeapType::Resource || slot >= kMaxTextures)
            return;
        std::lock_guard lock(m_mutex);
        auto* layout = static_cast<ResourceHeapLayout*>(m_buffer->contents());
        layout->textures[slot] = MTL::ResourceID{ 0 };
        layout->rwTextures[slot] = MTL::ResourceID{ 0 };
        layout->rwTexturesInt[slot] = MTL::ResourceID{ 0 };
        m_freeTextureSlots.push_back(slot);
    }

    uint32_t DescriptorHeapMTL::registerBuffer(Buffer& /*buffer*/, uint64_t /*size*/)
    {
        // Metal shaders read/write buffers directly via 64-bit MTL::Buffer::gpuAddress pointers.
        std::lock_guard lock(m_mutex);
        return allocateBufferSlot();
    }

    uint32_t DescriptorHeapMTL::registerStorageBuffer(Buffer& buffer, uint64_t size)
    {
        return registerBuffer(buffer, size);
    }

    void DescriptorHeapMTL::unregisterBuffer(uint32_t slot)
    {
        std::lock_guard lock(m_mutex);
        m_freeBufferSlots.push_back(slot);
    }

    uint32_t DescriptorHeapMTL::registerAccelerationStructure(AccelerationStructure& as, uint32_t slot)
    {
        if (m_type != DescriptorHeapType::Resource)
            return 0;
        auto& asMtl = static_cast<AccelerationStructureMTL&>(as);
        std::lock_guard lock(m_mutex);
        if (slot == ~0u)
            slot = m_nextTlasSlot++;
        if (slot >= kMaxTlases)
            throw std::runtime_error("Metal 4: TLAS descriptor slot exceeds 64.");
        auto* layout = static_cast<ResourceHeapLayout*>(m_buffer->contents());
        layout->tlases[slot] = asMtl.getNativeAS()->gpuResourceID();
        return slot;
    }

    uint64_t DescriptorHeapMTL::getGPUAddress() const
    {
        return m_buffer ? static_cast<uint64_t>(m_buffer->gpuAddress()) : 0;
    }
}
