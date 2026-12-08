#include "DescriptorHeapVK.h"
#include "DeviceVK.h"
#include "TextureVK.h"
#include "BufferVK.h"
#include "AccelerationStructureVK.h"
#include "../Log.h"

namespace NRI
{
    vk::Filter filterToVK(Filter f)
    {
        switch (f)
        {
        case Filter::Linear : return vk::Filter::eLinear;
        case Filter::Nearest : return vk::Filter::eNearest;
        }
        return vk::Filter::eLinear;
    }
    
    vk::SamplerMipmapMode mipMapModeToVK(SamplerMipmapMode s)
    {
        switch (s)
        {
        case SamplerMipmapMode::Linear : return vk::SamplerMipmapMode::eLinear;
        case SamplerMipmapMode::Nearest : return vk::SamplerMipmapMode::eNearest;
        }
    }
    
    vk::SamplerAddressMode adressModeToVK(SamplerAddressMode a)
    {
        switch (a)
        {
        case SamplerAddressMode::Repeat : return vk::SamplerAddressMode::eRepeat;
        case SamplerAddressMode::ClampToEdge : return vk::SamplerAddressMode::eClampToEdge;
        case SamplerAddressMode::ClampToBorder : return vk::SamplerAddressMode::eClampToBorder;
        case SamplerAddressMode::MirrorClampToEdge : return vk::SamplerAddressMode::eMirrorClampToEdge;
        case SamplerAddressMode::MirroredRepeat : return vk::SamplerAddressMode::eMirroredRepeat;
        }
    }
    
    vk::CompareOp compareToVK(CompareOp c)
    {
        switch (c)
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
    
    vk::BorderColor borderColorToVK(BorderColor bc)
    {
        switch (bc)
        {
        case BorderColor::FloatTransparentBlack : return vk::BorderColor::eFloatTransparentBlack;
        case BorderColor::IntTransparentBlack : return vk::BorderColor::eIntTransparentBlack;
        case BorderColor::FloatOpaqueBlack : return vk::BorderColor::eFloatOpaqueBlack;
        case BorderColor::IntOpaqueBlack : return vk::BorderColor::eIntOpaqueBlack;
        case BorderColor::FloatOpaqueWhite : return vk::BorderColor::eFloatOpaqueWhite;
        case BorderColor::IntOpaqueWhite : return vk::BorderColor::eIntOpaqueWhite;
        }
    }

    uint64_t DescriptorHeapVK::alignSize(uint64_t value, uint64_t alignment) const
    {
        return (value + alignment - 1) & ~(alignment - 1);
    }

    DescriptorHeapVK::DescriptorHeapVK(DeviceVK& device, const DescriptorHeapDesc& desc)
        : m_deviceVK(device), m_type(desc.type)
    {
        auto deviceProps2 = m_deviceVK.getPhysicalDevice().getProperties2<
            vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDescriptorHeapPropertiesEXT>();
        m_heapProps = deviceProps2.get<vk::PhysicalDeviceDescriptorHeapPropertiesEXT>();

        uint64_t totalSize = 0;

        if (m_type == DescriptorHeapType::Sampler)
        {
            m_samplerDescSize = alignSize(m_heapProps.samplerDescriptorSize, m_heapProps.samplerDescriptorAlignment);
            totalSize = alignSize(m_samplerDescSize * desc.maxSamplerDescriptors + m_heapProps.minSamplerHeapReservedRange, m_heapProps.samplerHeapAlignment);
            m_reservedRangeSize = m_heapProps.minSamplerHeapReservedRange;

            m_reservedRangeOffset = totalSize - m_heapProps.minSamplerHeapReservedRange;
        }
        else // Resource
        {
            m_maxBufferDescriptors = desc.maxBufferDescriptors;
            m_maxImageDescriptors = desc.maxImageDescriptors;
            
            m_bufferDescSize = alignSize(m_heapProps.bufferDescriptorSize, m_heapProps.bufferDescriptorAlignment);
            m_imageDescSize = alignSize(m_heapProps.imageDescriptorSize, m_heapProps.imageDescriptorAlignment);

            // 1. Images start at offset 0 so all shaders can index textures with raw slot index (offset 0)
            m_imageHeapOffset = 0;
            m_imageHeapIndexOffset = 0;

            // 2. Buffers / Acceleration Structures are placed after images
            m_bufferHeapOffset = alignSize(desc.maxImageDescriptors * m_imageDescSize, m_heapProps.bufferDescriptorAlignment);
            uint64_t bufferHeapSize = alignSize(desc.maxBufferDescriptors * m_bufferDescSize, m_heapProps.resourceHeapAlignment);

            totalSize = alignSize(m_bufferHeapOffset + bufferHeapSize + m_heapProps.minResourceHeapReservedRange, m_heapProps.resourceHeapAlignment);

            m_reservedRangeSize = m_heapProps.minResourceHeapReservedRange;
            m_reservedRangeOffset = totalSize - m_heapProps.minResourceHeapReservedRange;
        }

        // 1. Map allocation calls right into your custom abstraction class!
        m_heapBuffer = m_deviceVK.createBuffer(BufferDesc{
            .size = totalSize,
            .usage = BufferUsage::DescriptorHeap
        });

        // 2. Map it persistently using your wrapper's map API
        m_mappedPtr = m_heapBuffer->map(0, totalSize);

        // Pre-populate samplers if this is a Sampler Heap
        if (m_type == DescriptorHeapType::Sampler)
        {
            if (desc.samplers.empty())
            {
                NRI_ASSERT(false, "Sampler heap descriptor has no samplers");
            }
            
            std::vector<vk::SamplerCreateInfo> samplerCreateInfos;
            samplerCreateInfos.reserve(desc.samplers.size());
            
            vk::PhysicalDeviceProperties properties = m_deviceVK.getPhysicalDevice().getProperties();
            
            for (const auto& s : desc.samplers)
            {
                samplerCreateInfos.push_back(vk::SamplerCreateInfo{
                    .magFilter = filterToVK(s.magFilter),
                    .minFilter = filterToVK(s.minFilter),
                    .mipmapMode = mipMapModeToVK(s.mipmapMode),
                    .addressModeU = adressModeToVK(s.addressModeU),
                    .addressModeV = adressModeToVK(s.addressModeV),
                    .addressModeW = adressModeToVK(s.addressModeW),
                    .mipLodBias = s.mipLodBias,
                    .anisotropyEnable = s.anisotropyEnable,
                    .maxAnisotropy =  s.anisotropyEnable ? std::min(s.maxAnisotropy, properties.limits.maxSamplerAnisotropy) : 1.0f,
                    .compareEnable = s.compareEnable,
                    .compareOp = compareToVK(s.compareOp),
                    .minLod = s.minLod, // static_cast<float>(mipLevels / 2);
                    .maxLod = s.maxLod,
                    .borderColor = borderColorToVK(s.borderColor),
                    /*.maxLod = (float)textures[0].mipLevels,*/
                });
            }

            std::vector<vk::HostAddressRangeEXT> hostAddressRangesSamplers(samplerCreateInfos.size());
            for (size_t i = 0; i < samplerCreateInfos.size(); i++)
            {
                hostAddressRangesSamplers[i] = vk::HostAddressRangeEXT{
                    .address = static_cast<uint8_t*>(m_mappedPtr) + m_samplerDescSize * i,
                    .size = m_samplerDescSize
                };
            }
            m_deviceVK.getDevice().writeSamplerDescriptorsEXT(samplerCreateInfos, hostAddressRangesSamplers);
        }

        m_size = totalSize;
    }

    void DescriptorHeapVK::registerTexture(Texture& texture, TextureUsage usageOverride)
    {
        auto* vkTex = dynamic_cast<TextureVK*>(&texture);
        
        uint32_t slot = vkTex->GetDescriptorIndexSlot();
        if (slot == ~0u)
        {
            if (!m_freeImageSlots.empty())
            {
                slot = m_freeImageSlots.back();
                m_freeImageSlots.pop_back();
            }
            else
            {
                NRI_ASSERT(m_allocatedImageCount < m_maxImageDescriptors, "DescriptorHeapVK: image descriptor heap exhausted!");
                slot = m_allocatedImageCount++;
            }
            vkTex->setDescriptorIndexSlot(slot);
            vkTex->setDescriptorHeap(this, m_aliveFlag);
            if (slot >= m_imageSlotOwners.size())
                m_imageSlotOwners.resize(slot + 1, nullptr);
            m_imageSlotOwners[slot] = vkTex;
        }
        
        TextureUsage activeUsage = (usageOverride != TextureUsage::Default) ? usageOverride : vkTex->getUsage();
        bool isStorage = (activeUsage == TextureUsage::Storage);

        vk::ImageViewCreateInfo viewInfo = vkTex->getNativeViewInfo();
        // Vulkan Spec Constraint: Storage images CANNOT use eCube or eCubeArray view types.
        // RWTexture2DArray storage writes require e2DArray.
        if (isStorage)
        {
            if (viewInfo.viewType == vk::ImageViewType::eCube || viewInfo.viewType == vk::ImageViewType::eCubeArray)
            {
                viewInfo.viewType = vk::ImageViewType::e2DArray;
            }
            viewInfo.subresourceRange.baseMipLevel = 0;
            viewInfo.subresourceRange.levelCount = 1; // ✅ VULKAN SPEC: Storage images must have levelCount = 1
        }
        
        vk::ImageDescriptorInfoEXT imageDescriptorInfo
        {
            .pView = &viewInfo,
            .layout = vk::ImageLayout::eGeneral
        };

        vk::ResourceDescriptorInfoEXT info{};
        info.type = isStorage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        info.data.pImage = &imageDescriptorInfo;
        
        vk::HostAddressRangeEXT hostRange
        {
            .address = static_cast<uint8_t*>(m_mappedPtr) + m_imageHeapOffset + (m_imageDescSize * slot),
            .size = m_imageDescSize
        };

        m_deviceVK.getDevice().writeResourceDescriptorsEXT(info, hostRange);
    }

    uint32_t DescriptorHeapVK::registerStorageTextureMip(Texture& texture, uint32_t mipLevel)
    {
        auto* vkTex = dynamic_cast<TextureVK*>(&texture);

        uint32_t slot;
        if (!m_freeImageSlots.empty())
        {
            slot = m_freeImageSlots.back();
            m_freeImageSlots.pop_back();
        }
        else
        {
            NRI_ASSERT(m_allocatedImageCount < m_maxImageDescriptors, "DescriptorHeapVK: image descriptor heap exhausted!");
            slot = m_allocatedImageCount++;
        }
        if (slot < m_imageSlotOwners.size())
            m_imageSlotOwners[slot] = nullptr; // (a mip view: its owner unregisters the slot itself)

        // Configure the image view to target specifically this mip level
        vk::ImageViewCreateInfo viewInfo = vkTex->getNativeViewInfo();
        if (viewInfo.viewType != vk::ImageViewType::e3D)
            viewInfo.viewType = vk::ImageViewType::e2DArray;
        viewInfo.subresourceRange.baseMipLevel = mipLevel;
        viewInfo.subresourceRange.levelCount = 1;

        vk::ImageDescriptorInfoEXT imageDescriptorInfo
        {
            .pView = &viewInfo,
            .layout = vk::ImageLayout::eGeneral
        };

        vk::ResourceDescriptorInfoEXT info{};
        info.type = vk::DescriptorType::eStorageImage;
        info.data.pImage = &imageDescriptorInfo;

        vk::HostAddressRangeEXT hostRange
        {
            .address = static_cast<uint8_t*>(m_mappedPtr) + m_imageHeapOffset + (m_imageDescSize * slot),
            .size = m_imageDescSize
        };

        m_deviceVK.getDevice().writeResourceDescriptorsEXT(info, hostRange);
        return slot;
    }

    void DescriptorHeapVK::unregisterTexture(uint32_t slot)
    {
        if (slot == ~0u)
            return;

        // Prevent duplicate entries in the free list!
        if (std::find(m_freeImageSlots.begin(), m_freeImageSlots.end(), slot) != m_freeImageSlots.end())
        {
            return;
        }

        // The texture that held it forgets it: freed by hand (a renderer replacing its final image), the texture's own destruction --
        // deferred past the frames in flight -- would free it again later, after a new texture took it, and the next registration
        // would overwrite that texture's descriptor (NoxRuntime showed the motion vectors instead of the picture).
        if (slot < m_imageSlotOwners.size() && m_imageSlotOwners[slot])
        {
            TextureVK* owner = m_imageSlotOwners[slot];
            m_imageSlotOwners[slot] = nullptr;
            owner->forgetDescriptorSlot();
        }

        // 4. Push this index slot back into the recycling bin so another texture can grab it
        m_freeImageSlots.push_back(slot);
    }

    uint64_t DescriptorHeapVK::getBufferDeviceAddress(vk::raii::Buffer& buffer/*vks::Buffer &buffer*/) const
    {
        vk::BufferDeviceAddressInfo addressInfo{.buffer = buffer};

        return m_deviceVK.getDevice().getBufferAddress(addressInfo);
    }

    uint32_t DescriptorHeapVK::registerBuffer(Buffer& buffer, uint64_t size)
    {
        auto* vkBuf = dynamic_cast<BufferVK*>(&buffer);

        uint32_t slot;
        if (!m_freeBufferSlots.empty())
        {
            slot = m_freeBufferSlots.back();
            m_freeBufferSlots.pop_back();
        }
        else
        {
            NRI_ASSERT(m_allocatedBufferCount < m_maxBufferDescriptors, "DescriptorHeapVK: buffer descriptor heap exhausted!");
            slot = m_allocatedBufferCount++;
        }

        vk::DeviceAddressRangeEXT addressRange
        {
            .address = getBufferDeviceAddress(vkBuf->getNativeBuffer()), // Utilizing your buffer address tracker
            .size = size
        };

        vk::ResourceDescriptorInfoEXT info{};
        info.type = vk::DescriptorType::eStorageBuffer;
        info.data.pAddressRange = &addressRange;


        vk::HostAddressRangeEXT hostRange{
            .address = static_cast<uint8_t*>(m_mappedPtr) + m_bufferHeapOffset + (m_bufferDescSize * slot),
            .size = m_bufferDescSize
        };

        m_deviceVK.getDevice().writeResourceDescriptorsEXT(info, hostRange);
        return slot;
    }

    void DescriptorHeapVK::unregisterBuffer(uint32_t slot)
    {
        if (slot == ~0u || slot >= m_maxBufferDescriptors)
            return;
        if (std::find(m_freeBufferSlots.begin(), m_freeBufferSlots.end(), slot) != m_freeBufferSlots.end())
            return;
        // Do not overwrite GPU-visible descriptor memory immediately while in-flight frames may still read it.
        m_freeBufferSlots.push_back(slot);
    }

    uint32_t DescriptorHeapVK::registerAccelerationStructure(AccelerationStructure& as, uint32_t slot)
    {
        if (slot == ~0u)
        {
            if (!m_freeBufferSlots.empty())
            {
                slot = m_freeBufferSlots.back();
                m_freeBufferSlots.pop_back();
            }
            else
            {
                NRI_ASSERT(m_allocatedBufferCount < m_maxBufferDescriptors, "DescriptorHeapVK: buffer descriptor heap exhausted!");
                slot = m_allocatedBufferCount++;
            }
        }
        else
        {
            std::erase(m_freeBufferSlots, slot);
            if (slot >= m_allocatedBufferCount)
                m_allocatedBufferCount = slot + 1;
        }

        NRI_ASSERT(slot < m_maxBufferDescriptors, "DescriptorHeapVK: acceleration structure slot out of bounds!");

        vk::DeviceAddressRangeEXT addressRange
        {
            .address = as.getDeviceAddress(),
            .size    = as.getSize()
        };

        vk::ResourceDescriptorInfoEXT info{};
        info.type = vk::DescriptorType::eAccelerationStructureKHR;
        info.data.pAddressRange = &addressRange;

        vk::HostAddressRangeEXT hostRange{
            .address = static_cast<uint8_t*>(m_mappedPtr) + m_bufferHeapOffset + (m_bufferDescSize * slot),
            .size    = m_bufferDescSize
        };

        NRI_ASSERT(static_cast<uint8_t*>(hostRange.address) + hostRange.size <= static_cast<uint8_t*>(m_mappedPtr) + m_size,
                        "DescriptorHeapVK: write range exceeds mapped buffer size!");

        m_deviceVK.getDevice().writeResourceDescriptorsEXT(info, hostRange);
        return slot; // Return the assigned buffer slot (0, 1, ...)
    }
}