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

        if (m_type == DescriptorHeapType::Resource)
        {
            m_numDescriptors = desc.maxImageDescriptors + desc.maxBufferDescriptors;
            if (m_numDescriptors == 0)
                m_numDescriptors = 65536;
        }
        else
        {
            m_numDescriptors = std::max(desc.maxSamplerDescriptors, 2048u);
        }

        m_bufferSize = static_cast<uint64_t>(m_numDescriptors) * sizeof(IRDescriptorTableEntry);
        m_buffer = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(
            static_cast<NS::UInteger>(m_bufferSize), MTL::ResourceStorageModeShared));
        if (!m_buffer)
            throw std::runtime_error("Metal 4: failed to allocate descriptor heap buffer.");

        std::memset(m_buffer->contents(), 0, static_cast<size_t>(m_bufferSize));
        m_device.addResidentAllocation(m_buffer.get());

        if (m_type == DescriptorHeapType::Sampler && !desc.samplers.empty())
        {
            auto* entries = static_cast<IRDescriptorTableEntry*>(m_buffer->contents());
            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(desc.samplers.size()), m_numDescriptors);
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

                IRDescriptorTableSetSampler(&entries[i], sampler.get(), s.mipLodBias);
                m_samplers.push_back(std::move(sampler));
            }
            m_nextFreeSlot = count;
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

    uint32_t DescriptorHeapMTL::allocateSlot()
    {
        if (!m_freeSlots.empty())
        {
            const uint32_t slot = m_freeSlots.back();
            m_freeSlots.pop_back();
            return slot;
        }
        if (m_nextFreeSlot < m_numDescriptors)
            return m_nextFreeSlot++;
        throw std::runtime_error("Metal 4: descriptor heap exhausted (" + std::to_string(m_numDescriptors) + " slots).");
    }

    void DescriptorHeapMTL::freeSlot(uint32_t slot)
    {
        if (slot < m_numDescriptors)
        {
            if (std::find(m_freeSlots.begin(), m_freeSlots.end(), slot) == m_freeSlots.end())
                m_freeSlots.push_back(slot);
        }
    }

    void DescriptorHeapMTL::registerTexture(Texture& texture, TextureUsage usageOverride)
    {
        if (m_type != DescriptorHeapType::Resource)
            return;
        auto& texMtl = static_cast<TextureMTL&>(texture);
        const TextureUsage effectiveUsage = (usageOverride != TextureUsage::Default) ? usageOverride : texMtl.getUsage();
        const bool forStorage = (effectiveUsage == TextureUsage::Storage);

        MTL::Texture* view = texMtl.getIRDescriptorView(forStorage, forStorage ? 0u : ~0u);

        std::lock_guard lock(m_mutex);
        uint32_t slot = texMtl.GetDescriptorIndexSlot();
        if (slot == ~0u)
            slot = allocateSlot();
        auto* entries = static_cast<IRDescriptorTableEntry*>(m_buffer->contents());
        if (view)
            IRDescriptorTableSetTexture(&entries[slot], view, 0.0f, 0u);
        texMtl.setDescriptorSlot(slot);
    }

    uint32_t DescriptorHeapMTL::registerStorageTextureMip(Texture& texture, uint32_t mipLevel)
    {
        if (m_type != DescriptorHeapType::Resource)
            return 0;
        auto& texMtl = static_cast<TextureMTL&>(texture);
        MTL::Texture* view = texMtl.getIRDescriptorView(true, mipLevel);

        std::lock_guard lock(m_mutex);
        const uint32_t slot = allocateSlot();
        auto* entries = static_cast<IRDescriptorTableEntry*>(m_buffer->contents());
        if (view)
            IRDescriptorTableSetTexture(&entries[slot], view, 0.0f, 0u);
        return slot;
    }

    void DescriptorHeapMTL::unregisterTexture(uint32_t slot)
    {
        if (m_type != DescriptorHeapType::Resource || slot == ~0u)
            return;
        std::lock_guard lock(m_mutex);
        freeSlot(slot);
    }

    uint32_t DescriptorHeapMTL::registerBuffer(Buffer& buffer, uint64_t size)
    {
        if (m_type != DescriptorHeapType::Resource)
            return 0;
        auto& bufMtl = static_cast<BufferMTL&>(buffer);
        MTL::Buffer* nativeBuf = bufMtl.getNativeBuffer();

        std::lock_guard lock(m_mutex);
        const uint32_t slot = allocateSlot();
        if (nativeBuf)
        {
            IRBufferView bv{};
            bv.buffer = nativeBuf;
            bv.bufferOffset = 0;
            bv.bufferSize = size > 0 ? size : bufMtl.getSize();
            bv.textureBufferView = nullptr;
            bv.textureViewOffsetInElements = 0;
            bv.typedBuffer = false;
            auto* entries = static_cast<IRDescriptorTableEntry*>(m_buffer->contents());
            IRDescriptorTableSetBufferView(&entries[slot], &bv);
        }
        return slot;
    }

    uint32_t DescriptorHeapMTL::registerStorageBuffer(Buffer& buffer, uint64_t size)
    {
        return registerBuffer(buffer, size);
    }

    void DescriptorHeapMTL::unregisterBuffer(uint32_t slot)
    {
        if (m_type != DescriptorHeapType::Resource || slot == ~0u)
            return;
        std::lock_guard lock(m_mutex);
        freeSlot(slot);
    }

    uint32_t DescriptorHeapMTL::registerAccelerationStructure(AccelerationStructure& as, uint32_t slot)
    {
        if (m_type != DescriptorHeapType::Resource)
            return 0;
        auto& asMtl = static_cast<AccelerationStructureMTL&>(as);
        const uint64_t headerAddr = asMtl.getIRHeaderGpuAddress();

        std::lock_guard lock(m_mutex);
        uint32_t assignedSlot = ~0u;
        if (slot == ~0u)
        {
            assignedSlot = allocateSlot();
        }
        else
        {
            if (slot >= m_numDescriptors)
                throw std::runtime_error("Metal 4: TLAS descriptor slot exceeds heap capacity.");
            std::erase(m_freeSlots, slot);
            if (slot >= m_nextFreeSlot)
                m_nextFreeSlot = slot + 1;
            assignedSlot = slot;
        }
        auto* entries = static_cast<IRDescriptorTableEntry*>(m_buffer->contents());
        IRDescriptorTableSetAccelerationStructure(&entries[assignedSlot], headerAddr);
        return assignedSlot;
    }

    uint64_t DescriptorHeapMTL::getGPUAddress() const
    {
        return m_buffer ? static_cast<uint64_t>(m_buffer->gpuAddress()) : 0;
    }
}
