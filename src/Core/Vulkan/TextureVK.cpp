#include "TextureVK.h"
#include <stdexcept>

#include <algorithm>

#include "DeviceVK.h"
#include "CommandBufferVK.h"
#include "BufferVK.h"
#include "../Log.h"

namespace NRI
{   
    static vk::Format MapToVulkanFormat(ImageFormat format)
    {
        switch (format)
        {
        case ImageFormat::RGB8: return vk::Format::eR8G8B8A8Unorm;
        case ImageFormat::SRGB8: return vk::Format::eR8G8B8A8Srgb;
            
        case ImageFormat::RGBA8:  return vk::Format::eR8G8B8A8Unorm;
        case ImageFormat::SRGBA8: return vk::Format::eR8G8B8A8Srgb;
            
        case ImageFormat::R16_SFLOAT: return vk::Format::eR16Sfloat;
        case ImageFormat::R32_SFLOAT: return vk::Format::eR32Sfloat;
        case ImageFormat::R10G10B10A2_UNORM: return vk::Format::eA2B10G10R10UnormPack32;
        case ImageFormat::R16G16: return vk::Format::eR16G16Unorm;
        case ImageFormat::R32SINT: return vk::Format::eR32Sint;
        case ImageFormat::R32G32_UINT: return vk::Format::eR32G32Uint;
        case ImageFormat::R32G32B32A32_UINT: return vk::Format::eR32G32B32A32Uint;
        case ImageFormat::R32G32_SFLOAT: return vk::Format::eR32G32Sfloat;
            
        case ImageFormat::R16G16_SFLOAT: return vk::Format::eR16G16Sfloat;
        case ImageFormat::R16G16B16A16_SFLOAT: return vk::Format::eR16G16B16A16Sfloat;
        case ImageFormat::R32G32B32A32_SFLOAT: return vk::Format::eR32G32B32A32Sfloat;
        case ImageFormat::R8_UNORM: return vk::Format::eR8Unorm;
        case ImageFormat::B10G11R11_UFLOAT: return vk::Format::eB10G11R11UfloatPack32;
            
        // tinyddsloader formats
        case ImageFormat::BC1_UNorm: return vk::Format::eBc1RgbaUnormBlock;
        case ImageFormat::BC1_UNorm_SRGB: return vk::Format::eBc1RgbaSrgbBlock;
        case ImageFormat::BC2_UNorm: return vk::Format::eBc2UnormBlock;
        case ImageFormat::BC2_UNorm_SRGB: return vk::Format::eBc2SrgbBlock;
        case ImageFormat::BC3_UNorm: return vk::Format::eBc3UnormBlock;
        case ImageFormat::BC3_UNorm_SRGB: return vk::Format::eBc3SrgbBlock;
        case ImageFormat::BC4_UNorm: return vk::Format::eBc4UnormBlock;
        case ImageFormat::BC4_SNorm: return vk::Format::eBc4SnormBlock;
        case ImageFormat::BC5_UNorm: return vk::Format::eBc5UnormBlock;
        case ImageFormat::BC5_SNorm: return vk::Format::eBc5SnormBlock;
        case ImageFormat::BC6H_UF16: return vk::Format::eBc6HUfloatBlock;
        case ImageFormat::BC6H_SF16: return vk::Format::eBc6HSfloatBlock;
        case ImageFormat::BC7_UNorm: return vk::Format::eBc7UnormBlock;
        case ImageFormat::BC7_UNorm_SRGB: return vk::Format::eBc7SrgbBlock;
            
        default: return vk::Format::eR8G8B8A8Srgb;
        }
    }
    
    static vk::Format MapToVulkanFormat(uint32_t format)
    {
        // For KTX2 files, we can get the format directly
        vk::Format textureFormat = static_cast<vk::Format>(format);
        if (textureFormat == vk::Format::eUndefined)
        {
            // If the format is undefined, fall back to a reasonable default
            textureFormat = vk::Format::eR8G8B8A8Unorm;
        }
        
        return textureFormat;
    }
    
    TextureVK::TextureVK(DeviceVK& device, const TextureDesc& desc) : m_deviceVK(device)
    {
        m_desc = desc; // used for image transition layout in commandbuffer colorattachments
        m_deviceVK.addTextureBytes(static_cast<int64_t>(estimateTextureBytes(desc)));

        // Assumes there is only color depth and shader aka png textures
        vk::Format format = vk::Format::eUndefined;
        vk::ImageAspectFlags aspectFlags;
        vk::ImageUsageFlags usageFlags;
        if (desc.usage == TextureUsage::ShaderResource)
        {
            format = desc.directFormat == UINT32_MAX ? MapToVulkanFormat(desc.format) : MapToVulkanFormat(desc.directFormat)/*vk::Format::eR8G8B8A8Srgb*/;
            aspectFlags = vk::ImageAspectFlagBits::eColor;
            usageFlags = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
        }
        else if (desc.usage == TextureUsage::ColorAttachment)
        {
            format = desc.format == ImageFormat::Surface ? m_deviceVK.getSurfaceFormat().format : MapToVulkanFormat(desc.format);
            aspectFlags = vk::ImageAspectFlagBits::eColor;
            usageFlags = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
            // Only add eStorage if not the surface sRGB swapchain format (prevents VK_ERROR_FORMAT_NOT_SUPPORTED on m_sceneResource),
            // and not on a multisampled target (storage images must be single-sampled unless shaderStorageImageMultisample is on)
            if (desc.format != ImageFormat::Surface && desc.sampleCount <= 1)
            {
              usageFlags |= vk::ImageUsageFlagBits::eStorage;
            }
        }
        else if (desc.usage == TextureUsage::ColorResolveAttachment)
        {
            format = desc.format == ImageFormat::Surface ? m_deviceVK.getSurfaceFormat().format : MapToVulkanFormat(desc.format);
            aspectFlags = vk::ImageAspectFlagBits::eColor;
            usageFlags = vk::ImageUsageFlagBits::eTransientAttachment | vk::ImageUsageFlagBits::eColorAttachment;
        }
        else if (desc.usage == TextureUsage::DepthStencilAttachment)
        {
            format = m_deviceVK.getDepthFormat();
            aspectFlags = vk::ImageAspectFlagBits::eDepth;
            usageFlags = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled |
                         vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
        }
        else if (desc.usage == TextureUsage::Storage)
        {
            format = desc.directFormat == UINT32_MAX ? MapToVulkanFormat(desc.format) : MapToVulkanFormat(desc.directFormat);
            aspectFlags = vk::ImageAspectFlagBits::eColor;
            usageFlags = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc |
                         vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
        }
        else
        {
            // (TextureUsage::Default is the descriptor heap's sentinel, not a usage a texture can be created with)
            throw std::runtime_error("TextureVK: a texture needs a usage (ShaderResource, ColorAttachment, ColorResolveAttachment, "
                                     "DepthStencilAttachment or Storage), not TextureUsage::Default");
        }

        m_format = format;
        
        const bool is3D = desc.depth > 1;
        const uint32_t effectiveLayers = resolveTextureArrayLayers(desc);
        const uint32_t effectiveDepth = is3D ? desc.depth : 1u;

        vk::ImageCreateFlags createFlags{};
        if (desc.isCubeMap && !is3D)
        {
            createFlags |= vk::ImageCreateFlagBits::eCubeCompatible;
        }

        vk::ImageCreateInfo imageInfo
        {
            .flags = createFlags,
            .imageType = is3D ? vk::ImageType::e3D : vk::ImageType::e2D,
            .format = format,
            .extent = { desc.width, desc.height, effectiveDepth },
            .mipLevels = desc.mipLevels,
            .arrayLayers = effectiveLayers,
            .samples = static_cast<vk::SampleCountFlagBits>(desc.sampleCount),
            .tiling = vk::ImageTiling::eOptimal,
            .usage = usageFlags,
            .sharingMode = vk::SharingMode::eExclusive
        };
        const std::span<const uint32_t> sharedFamilies = m_deviceVK.getSharedQueueFamilies();
        // (Async compute: every image, so the compute queue may use any of them.)
        if ((desc.sharedAcrossQueues || m_deviceVK.hasAsyncComputeQueue()) && sharedFamilies.size() > 1)
        {
            imageInfo.sharingMode = vk::SharingMode::eConcurrent;
            imageInfo.queueFamilyIndexCount = static_cast<uint32_t>(sharedFamilies.size());
            imageInfo.pQueueFamilyIndices = sharedFamilies.data();
        }
        m_imageResource.image = m_deviceVK.getAllocator().createImage(imageInfo).image;

        vk::ImageViewType viewType = vk::ImageViewType::e2D;
        if (is3D)
        {
            viewType = vk::ImageViewType::e3D;
        }
        else if (desc.isCubeMap)
        {
            viewType = vk::ImageViewType::eCube;
        }
        else if (desc.arrayLayers > 1)
        {
            viewType = vk::ImageViewType::e2DArray;
        }
        
        m_viewCreateInfo =
        {
            .image = *m_imageResource.image,
            .viewType = viewType,
            .format = format,
            .subresourceRange =
            {
                .aspectMask = aspectFlags,
                .baseMipLevel = 0,
                .levelCount = desc.mipLevels,
                .baseArrayLayer = 0,
                .layerCount = effectiveLayers
            }
        };

        if (is3D)
        {
            m_imageResource.view = vk::raii::ImageView(m_deviceVK.getDevice(), m_viewCreateInfo);
        }
        else
        {
            m_imageResource.view = m_deviceVK.createImageView(*m_imageResource.image, format, aspectFlags, 1);
        }
        
        // VK_KHR_unified_image_layouts:
            // Automatically initialize attachment and storage textures to eGeneral upon creation! An uploaded image
            // (sharedAcrossQueues) records that transition in its upload instead, so creating it submits nothing.
            if (!desc.sharedAcrossQueues)
            {
                vk::CommandPoolCreateInfo poolInfo{
                    .flags = vk::CommandPoolCreateFlagBits::eTransient,
                    .queueFamilyIndex = m_deviceVK.getQueueIndex()
                };
                vk::raii::CommandPool tempPool(m_deviceVK.getDevice(), poolInfo);

                vk::CommandBufferAllocateInfo allocInfo{
                    .commandPool = *tempPool,
                    .level = vk::CommandBufferLevel::ePrimary,
                    .commandBufferCount = 1
                };
                vk::raii::CommandBuffers tempCmdBuffers(m_deviceVK.getDevice(), allocInfo);
                auto& tempCmd = tempCmdBuffers[0];

                tempCmd.begin({ .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit });

                vk::ImageMemoryBarrier2 barrier{
                    .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                    .srcAccessMask = {},
                    .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
                    .oldLayout = vk::ImageLayout::eUndefined,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *m_imageResource.image,
                    .subresourceRange = {
                        .aspectMask = aspectFlags,
                        .baseMipLevel = 0,
                        .levelCount = desc.mipLevels,
                        .baseArrayLayer = 0,
                        .layerCount = effectiveLayers
                    }
                };

                vk::DependencyInfo depInfo{
                    .imageMemoryBarrierCount = 1,
                    .pImageMemoryBarriers = &barrier
                };
                tempCmd.pipelineBarrier2(depInfo);

                tempCmd.end();

                vk::SubmitInfo submitInfo{
                    .commandBufferCount = 1,
                    .pCommandBuffers = &*tempCmd
                };
                {
                    std::lock_guard queueLock(m_deviceVK.getQueueMutex(QueueType::Graphics));
                    m_deviceVK.getQueue().submit(submitInfo);
                    m_deviceVK.getQueue().waitIdle();
                }
            }
    }

    TextureVK::~TextureVK()
    {
        if (!m_deviceVK.isShuttingDown() && m_deviceVK.isDeviceInit())
            m_deviceVK.addTextureBytes(-static_cast<int64_t>(estimateTextureBytes(m_desc)));

        if (m_boundHeap && m_imageResource.descriptorIndexSlot != ~0u)
        {
            if (auto alive = m_heapAlive.lock(); alive && *alive)
                m_boundHeap->unregisterTexture(m_imageResource.descriptorIndexSlot);
            m_imageResource.descriptorIndexSlot = ~0u;
        }
    }

    void TextureVK::recordUpload(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint64_t stagingOffset, const std::vector<size_t>& mipOffsets)
    {
        vk::raii::CommandBuffer& cb = static_cast<CommandBufferVK&>(cmdBuffer).getActiveNativeBuffer();
        const vk::raii::Buffer& source = static_cast<BufferVK&>(stagingBuffer).getNativeBuffer();

        recordInitialLayout(cmdBuffer);

        std::vector<vk::BufferImageCopy> regions;
        regions.reserve(mipOffsets.size());
        const bool is3D = m_desc.depth > 1;
        const uint32_t layerCount = resolveTextureArrayLayers(m_desc);
        for (uint32_t mip = 0; mip < mipOffsets.size(); ++mip)
        {
            regions.push_back(vk::BufferImageCopy{
                .bufferOffset = stagingOffset + mipOffsets[mip],
                .imageSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = mip, .baseArrayLayer = 0,
                                      .layerCount = layerCount },
                .imageExtent = { std::max(1u, m_desc.width >> mip), std::max(1u, m_desc.height >> mip),
                                 is3D ? std::max(1u, m_desc.depth >> mip) : 1u }
            });
        }
        cb.copyBufferToImage(*source, *m_imageResource.image, vk::ImageLayout::eGeneral, regions);
    }

    void TextureVK::recordInitialLayout(CommandBuffer& cmdBuffer)
    {
        vk::raii::CommandBuffer& cb = static_cast<CommandBufferVK&>(cmdBuffer).getActiveNativeBuffer();

        // Out of the initial layout, into the one every later use reads in (VK_KHR_unified_image_layouts).
        const vk::ImageMemoryBarrier2 toGeneral{
            .srcStageMask = vk::PipelineStageFlagBits2::eNone,
            .srcAccessMask = {},
            .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
            .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *m_imageResource.image,
            .subresourceRange = { .aspectMask = vk::ImageAspectFlagBits::eColor, .baseMipLevel = 0, .levelCount = m_desc.mipLevels,
                                  .baseArrayLayer = 0, .layerCount = resolveTextureArrayLayers(m_desc) }
        };
        cb.pipelineBarrier2(vk::DependencyInfo{ .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &toGeneral });
    }

    void TextureVK::recordRegionUploads(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, std::span<const TextureRegionUpload> regions)
    {
        if (regions.empty())
            return;
        vk::raii::CommandBuffer& cb = static_cast<CommandBufferVK&>(cmdBuffer).getActiveNativeBuffer();
        const vk::raii::Buffer& source = static_cast<BufferVK&>(stagingBuffer).getNativeBuffer();

        uint32_t blockBytes = 4, blockSize = 1;
        imageFormatBlock(m_desc.format, blockBytes, blockSize);
        std::vector<vk::BufferImageCopy> copies;
        copies.reserve(regions.size());
        for (const TextureRegionUpload& region : regions)
        {
            copies.push_back(vk::BufferImageCopy{
                .bufferOffset = region.stagingOffset,
                .bufferRowLength = region.rowPitch != 0 ? region.rowPitch / blockBytes * blockSize : 0, // (in texels; 0: tightly packed)
                .imageSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
                .imageOffset = { static_cast<int32_t>(region.x), static_cast<int32_t>(region.y), 0 },
                .imageExtent = { region.width, region.height, 1 }
            });
        }
        cb.copyBufferToImage(*source, *m_imageResource.image, vk::ImageLayout::eGeneral, copies);
    }

    void TextureVK::uploadFromBuffer(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint32_t width, uint32_t height, uint32_t mipLevels, const std::vector<size_t>& mipOffsets)
    {
        auto* cmdBufferVK = dynamic_cast<CommandBufferVK*>(&cmdBuffer);
        auto* stagingBufferVK = dynamic_cast<BufferVK*>(&stagingBuffer);

        vk::raii::CommandBuffer& cb = cmdBufferVK->getActiveNativeBuffer();
        vk::raii::Buffer& nativeBuffer = stagingBufferVK->getNativeBuffer();
        
        std::vector<vk::BufferImageCopy> copyRegions;
        
        if (m_desc.arrayLayers > 1 && !mipOffsets.empty())
        {
            // Array/cubemap uploads are packed mip-major, layer-contiguous. The
            // importer provides one offset per mip, so derive each layer's stride
            // from the next mip boundary (or the staging buffer size for the last).
            for (uint32_t i = 0; i < mipOffsets.size(); ++i)
            {
                const size_t mipBegin = mipOffsets[i];
                const size_t mipEnd = i + 1 < mipOffsets.size() ? mipOffsets[i + 1] : stagingBuffer.getSize();
                const size_t layerSize = (mipEnd - mipBegin) / m_desc.arrayLayers;
                for (uint32_t layer = 0; layer < m_desc.arrayLayers; ++layer)
                {
                    copyRegions.push_back(vk::BufferImageCopy
                    {
                        .bufferOffset = mipBegin + layerSize * layer,
                        .bufferRowLength = 0,
                        .bufferImageHeight = 0,
                        .imageSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i, .baseArrayLayer = layer, .layerCount = 1 },
                        .imageOffset = {0, 0, 0},
                        .imageExtent = { std::max(1u, width >> i), std::max(1u, height >> i), 1 }
                    });
                }
            }
        }
        else if (mipOffsets.empty() || mipOffsets.size() <= 1)
        {
            // STB Fallback: Only one base level provided
            copyRegions.push_back(vk::BufferImageCopy
            {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
                .imageOffset = {0, 0, 0},
                .imageExtent = { width, height, 1 }
            });
        }
        else
        {
            // DDS/KTX Path: Multiple pre-calculated levels provided
            for (uint32_t i = 0; i < mipOffsets.size(); i++)
            {
                copyRegions.push_back(vk::BufferImageCopy
                {
                    .bufferOffset = mipOffsets[i],
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource = { .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i, .baseArrayLayer = 0, .layerCount = 1 },
                    .imageOffset = {0, 0, 0},
                    .imageExtent = { std::max(1u, width >> i), std::max(1u, height >> i), 1 }
                });
            }
        }
        copyBufferToImage(cb, nativeBuffer, copyRegions);
        
        if (mipLevels > 1 && copyRegions.size() == 1)
            generateMipmaps(cb, m_format, width, height, mipLevels);
        else
        {
            // Simple execution barrier to make sure transfer writes finish before shaders read:
            vk::ImageMemoryBarrier barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = m_imageResource.image,
                .subresourceRange = {
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = mipLevels,
                    .baseArrayLayer = 0,
                    .layerCount = m_desc.arrayLayers
                }
            };
            cb.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, barrier);
        }
    }

    void TextureVK::generateMipmaps(vk::raii::CommandBuffer& commandBuffer, vk::Format imageFormat, int32_t texWidth, int32_t texHeight, uint32_t mipLevels)
    {
        vk::FormatProperties formatProperties = m_deviceVK.getPhysicalDevice().getFormatProperties(imageFormat);

        if (!(formatProperties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear))
        {
            throw std::runtime_error("texture image format does not support linear blitting!");
        }

        uint32_t layers = m_desc.arrayLayers; // 6 for Cubemaps, 1 for 2D textures

        for (uint32_t layer = 0; layer < layers; ++layer)
        {
            int32_t mipWidth = texWidth;
            int32_t mipHeight = texHeight;

            for (uint32_t i = 1; i < mipLevels; i++)
            {
                vk::ImageMemoryBarrier barrier = {
                    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                    .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                    .image = m_imageResource.image
                };
                barrier.subresourceRange.aspectMask = vk::ImageAspectFlagBits::eColor;
                barrier.subresourceRange.baseArrayLayer = layer;
                barrier.subresourceRange.layerCount = 1;
                barrier.subresourceRange.baseMipLevel = i - 1;
                barrier.subresourceRange.levelCount = 1;

                commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, barrier);

                vk::ArrayWrapper1D<vk::Offset3D, 2> offsets, dstOffsets;
                offsets[0] = vk::Offset3D(0, 0, 0);
                offsets[1] = vk::Offset3D(mipWidth, mipHeight, 1);
                dstOffsets[0] = vk::Offset3D(0, 0, 0);
                dstOffsets[1] = vk::Offset3D(mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1);

                vk::ImageBlit blit = {.srcSubresource = {}, .srcOffsets = offsets, .dstSubresource = {}, .dstOffsets = dstOffsets};
                blit.srcSubresource = vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, i - 1, layer, 1);
                blit.dstSubresource = vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, i, layer, 1);

                commandBuffer.blitImage(m_imageResource.image, vk::ImageLayout::eGeneral, m_imageResource.image, vk::ImageLayout::eGeneral, {blit}, vk::Filter::eLinear);

                barrier.oldLayout = vk::ImageLayout::eGeneral;
                barrier.newLayout = vk::ImageLayout::eGeneral;
                barrier.srcAccessMask = vk::AccessFlagBits::eTransferRead;
                barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

                commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, barrier);

                if (mipWidth > 1) mipWidth /= 2;
                if (mipHeight > 1) mipHeight /= 2;
            }

            vk::ImageMemoryBarrier lastBarrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = m_imageResource.image
            };
            lastBarrier.subresourceRange.aspectMask = vk::ImageAspectFlagBits::eColor;
            lastBarrier.subresourceRange.baseArrayLayer = layer;
            lastBarrier.subresourceRange.layerCount = 1;
            lastBarrier.subresourceRange.baseMipLevel = mipLevels - 1;
            lastBarrier.subresourceRange.levelCount = 1;

            commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, lastBarrier);
        }
    }
    
    void TextureVK::copyBufferToImage(vk::raii::CommandBuffer& commandBuffer, const vk::raii::Buffer& buffer, std::vector<vk::BufferImageCopy>& regions)
    {
        commandBuffer.copyBufferToImage(buffer, m_imageResource.image, vk::ImageLayout::eGeneral, regions);
    }
    
    void TextureVK::copyImageToBuffer(CommandBuffer& commandBuffer, Buffer& dstBuffer, uint32_t x, uint32_t y, uint32_t width, uint32_t height)
    {
        auto* cmdBufferVK = dynamic_cast<CommandBufferVK*>(&commandBuffer);
        vk::raii::CommandBuffer& cb = cmdBufferVK->getActiveNativeBuffer();
        
        auto* dstBufferVK = dynamic_cast<BufferVK*>(&dstBuffer);
        vk::raii::Buffer& nativeBuffer = dstBufferVK->getNativeBuffer();
        
        vk::BufferImageCopy region = 
        {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = { .aspectMask = getUsage() == TextureUsage::DepthStencilAttachment ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
                                  .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
            .imageOffset = { static_cast<int32_t>(x), static_cast<int32_t>(y), 0 },
            .imageExtent = { width, height, 1 }
        };
        
        cb.copyImageToBuffer(m_imageResource.image, vk::ImageLayout::eGeneral, nativeBuffer, region);
    }

    void TextureVK::blitTo(CommandBuffer& commandBuffer, Texture2D& dst)
    {
        auto* cmdBufferVK = dynamic_cast<CommandBufferVK*>(&commandBuffer);
        vk::raii::CommandBuffer& cb = cmdBufferVK->getActiveNativeBuffer();

        auto* dstVK = dynamic_cast<TextureVK*>(&dst);

        // Depth and integer-ID formats only support nearest filtering in Vulkan anyway - which is
        // exactly what we want here, this is a resolution change, not a quality resample.
        vk::ImageAspectFlags aspectMask =
            (m_desc.usage == TextureUsage::DepthStencilAttachment) ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor;

        vk::ImageBlit region{
            .srcSubresource = {.aspectMask = aspectMask, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .srcOffsets = std::array<vk::Offset3D, 2>{
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<int32_t>(m_desc.width), static_cast<int32_t>(m_desc.height), 1}
            },
            .dstSubresource = {.aspectMask = aspectMask, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .dstOffsets = std::array<vk::Offset3D, 2>{
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<int32_t>(dstVK->m_desc.width), static_cast<int32_t>(dstVK->m_desc.height), 1}
            }
        };

        cb.blitImage(m_imageResource.image, vk::ImageLayout::eGeneral, dstVK->m_imageResource.image, vk::ImageLayout::eGeneral,
                     {region}, vk::Filter::eNearest);
    }

    void TextureVK::generateMipmaps(CommandBuffer& commandBuffer)
    {
        auto* vkCmd = dynamic_cast<CommandBufferVK*>(&commandBuffer);
        // Must be the CURRENT frame's active command buffer, not always slot 0 - blitTo (right
        // above) already gets this right via getActiveNativeBuffer(). Recording onto a fixed
        // slot 0 works by coincidence for a single-time command buffer (always its own slot 0),
        // but corrupts real frames whenever the multi-buffered main command buffer isn't
        // currently on frame-in-flight index 0: the barrier lands on a buffer that was never
        // vkBeginCommandBuffer'd this frame ("was recorded, but vkBeginCommandBuffer() was not
        // called" validation error).
        generateMipmaps(vkCmd->getActiveNativeBuffer(), m_format, m_desc.width, m_desc.height, m_desc.mipLevels);
    }
}
