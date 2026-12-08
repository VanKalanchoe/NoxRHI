#include "TextureMTL.h"
#include "BufferMTL.h"
#include "CommandBufferMTL.h"
#include "DeviceMTL.h"

#include <algorithm>
#include <stdexcept>

namespace NRI
{
    TextureMTL::TextureMTL(DeviceMTL& device, const TextureDesc& desc)
        : m_device(device)
        , m_width(std::max(desc.width, 1u))
        , m_height(std::max(desc.height, 1u))
        , m_depth(std::max(desc.depth, 1u))
        , m_mipLevels(std::max(desc.mipLevels, 1u))
        , m_arrayLayers(std::max(desc.arrayLayers, 1u))
        , m_sampleCount(std::max(desc.sampleCount, 1u))
        , m_format(desc.format)
        , m_usage(desc.usage)
        , m_isCubeMap(desc.isCubeMap)
    {
        ScopedAutoreleasePool pool;

        if (desc.directFormat != UINT32_MAX)
        {
            m_pixelFormat = ToMetalPixelFormatFromVkFormat(desc.directFormat);
            if (m_pixelFormat == MTL::PixelFormatInvalid)
                m_pixelFormat = ToMetalPixelFormat(desc.format, desc.usage);
        }
        else
        {
            m_pixelFormat = ToMetalPixelFormat(desc.format, desc.usage);
        }

        if (m_pixelFormat == MTL::PixelFormatInvalid)
            throw std::runtime_error("Metal 4: unsupported texture pixel format.");

        auto td = NS::TransferPtr(MTL::TextureDescriptor::alloc()->init());
        td->setPixelFormat(m_pixelFormat);
        td->setWidth(m_width);
        td->setHeight(m_height);
        td->setMipmapLevelCount(m_mipLevels);
        td->setStorageMode(MTL::StorageModePrivate);

        if (m_depth > 1)
        {
            td->setTextureType(MTL::TextureType3D);
            td->setDepth(m_depth);
        }
        else if (m_sampleCount > 1)
        {
            td->setTextureType(MTL::TextureType2DMultisample);
            td->setSampleCount(m_sampleCount);
            td->setMipmapLevelCount(1);
            m_mipLevels = 1;
        }
        else if (m_isCubeMap)
        {
            const uint32_t cubeCount = getSliceCount() / 6;
            if (cubeCount > 1)
            {
                td->setTextureType(MTL::TextureTypeCubeArray);
                td->setArrayLength(cubeCount);
            }
            else
            {
                td->setTextureType(MTL::TextureTypeCube);
                td->setArrayLength(1);
            }
        }
        else if (m_arrayLayers > 1)
        {
            td->setTextureType(MTL::TextureType2DArray);
            td->setArrayLength(m_arrayLayers);
        }
        else
        {
            td->setTextureType(MTL::TextureType2D);
        }

        MTL::TextureUsage mtlUsage = MTL::TextureUsageShaderRead;
        const bool isCompressed = (m_format >= ImageFormat::BC1_UNorm && m_format <= ImageFormat::BC7_UNorm_SRGB);
        const bool isSRGB = (m_format == ImageFormat::Surface || m_format == ImageFormat::SRGBA8 || m_format == ImageFormat::SRGB8 ||
                             m_pixelFormat == MTL::PixelFormatRGBA8Unorm_sRGB || m_pixelFormat == MTL::PixelFormatBGRA8Unorm_sRGB);

        // Keep usage flags minimal (matching TextureD3D12) and omit TextureUsagePixelFormatView:
        // same-format texture type views (2D -> 2DArray, Cube -> CubeArray) do not require PixelFormatView,
        // and unnecessary ShaderWrite / RenderTarget / PixelFormatView flags disable Apple Silicon lossless compression.
        if (m_usage == TextureUsage::ColorAttachment || m_usage == TextureUsage::ColorResolveAttachment)
        {
            mtlUsage |= MTL::TextureUsageRenderTarget;
            if (m_usage == TextureUsage::ColorAttachment && m_format != ImageFormat::Surface && !isCompressed && !isSRGB && m_sampleCount <= 1)
                mtlUsage |= MTL::TextureUsageShaderWrite;
        }
        else if (m_usage == TextureUsage::DepthStencilAttachment)
        {
            mtlUsage |= MTL::TextureUsageRenderTarget;
        }
        else if (m_usage == TextureUsage::Storage)
        {
            mtlUsage |= MTL::TextureUsageShaderWrite;
            if (m_format == ImageFormat::R32SINT && m_sampleCount <= 1)
                mtlUsage |= MTL::TextureUsageShaderAtomic;
        }

        td->setUsage(mtlUsage);

        m_texture = NS::TransferPtr(m_device.getNativeDevice()->newTexture(td.get()));
        if (!m_texture)
            throw std::runtime_error("Metal 4: failed to create MTL::Texture.");

        m_device.addResidentAllocation(m_texture.get());
        m_estimatedBytes = estimateTextureBytes(desc);
        m_device.addTextureBytes(static_cast<int64_t>(m_estimatedBytes));
    }

    TextureMTL::~TextureMTL()
    {
        if (m_estimatedBytes > 0)
            m_device.addTextureBytes(-static_cast<int64_t>(m_estimatedBytes));
        if (!m_texture)
            return;

        auto tex = std::move(m_texture);
        std::unordered_map<uint64_t, NS::SharedPtr<MTL::Texture>> irViews;
        {
            std::lock_guard lock(m_viewsMutex);
            irViews = std::move(m_irDescriptorViews);
        }
        DeviceMTL* dev = &m_device;
        dev->enqueueDeferredDeletion([dev, tex = std::move(tex), irViews = std::move(irViews)]() mutable
        {
            for (auto& [_, view] : irViews)
            {
                if (view)
                    dev->removeResidentAllocation(view.get());
            }
            irViews.clear();
            dev->removeResidentAllocation(tex.get());
            tex.reset();
        });
    }

    uint32_t TextureMTL::getSliceCount() const
    {
        if (m_depth > 1)
            return 1;
        if (m_isCubeMap)
            return (m_arrayLayers >= 6 && (m_arrayLayers % 6) == 0) ? m_arrayLayers : (m_arrayLayers * 6);
        return m_arrayLayers;
    }

    MTL::Texture* TextureMTL::getIRDescriptorView(bool forStorage, uint32_t mipLevel)
    {
        if (!m_texture)
            return nullptr;

        // Apple Metal Shader Converter translates 2D/RW2D -> TextureType2DArray, Cube -> TextureTypeCubeArray,
        // and MSAA 2D -> TextureType2DMultisampleArray so a single AIR intrinsic covers arrayed and non-arrayed resources.
        MTL::TextureType targetType = MTL::TextureType2DArray;
        if (m_depth > 1)
            targetType = MTL::TextureType3D;
        else if (m_sampleCount > 1)
            targetType = MTL::TextureType2DMultisampleArray;
        else if (m_isCubeMap)
            targetType = forStorage ? MTL::TextureType2DArray : MTL::TextureTypeCubeArray;

        const bool allMips = (mipLevel == ~0u);
        const uint32_t firstMip = allMips ? 0u : std::min(mipLevel, m_mipLevels - 1u);
        const uint32_t mipCount = allMips ? m_mipLevels : 1u;

        if (m_texture->textureType() == targetType && firstMip == 0u && mipCount == m_mipLevels)
            return m_texture.get();

        const uint64_t key = (static_cast<uint64_t>(targetType) << 32) |
                             (static_cast<uint64_t>(firstMip) << 16) |
                             static_cast<uint64_t>(mipCount);

        std::lock_guard lock(m_viewsMutex);
        if (auto it = m_irDescriptorViews.find(key); it != m_irDescriptorViews.end())
            return it->second.get();

        ScopedAutoreleasePool pool;
        auto view = NS::TransferPtr(m_texture->newTextureView(
            m_pixelFormat,
            targetType,
            NS::Range::Make(firstMip, mipCount),
            NS::Range::Make(0, getSliceCount())));
        if (!view)
            return m_texture.get();

        m_device.addResidentAllocation(view.get());
        MTL::Texture* raw = view.get();
        m_irDescriptorViews.emplace(key, std::move(view));
        return raw;
    }

    void TextureMTL::uploadFromBuffer(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint32_t /*width*/, uint32_t /*height*/,
                                      uint32_t mipLevels, const std::vector<size_t>& mipOffsets)
    {
        std::vector<size_t> offsets = mipOffsets;
        if (offsets.size() > mipLevels)
            offsets.resize(mipLevels);
        recordUpload(cmdBuffer, stagingBuffer, 0, offsets);
    }

    void TextureMTL::recordUpload(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, uint64_t stagingOffset, const std::vector<size_t>& mipOffsets)
    {
        auto& cmd = static_cast<CommandBufferMTL&>(cmdBuffer);
        auto& buf = static_cast<BufferMTL&>(stagingBuffer);
        MTL4::ComputeCommandEncoder* enc = cmd.ensureComputeEncoder();

        uint32_t blockBytes = 4;
        uint32_t blockSize = 1;
        imageFormatBlock(m_format, blockBytes, blockSize);

        const uint32_t mips = mipOffsets.empty() ? 1u : std::min<uint32_t>(static_cast<uint32_t>(mipOffsets.size()), m_mipLevels);
        const uint32_t slices = getSliceCount();

        for (uint32_t mip = 0; mip < mips; ++mip)
        {
            const uint32_t w = std::max(1u, m_width >> mip);
            const uint32_t h = std::max(1u, m_height >> mip);
            const uint32_t d = std::max(1u, m_depth >> mip);
            const uint32_t blocksX = (w + blockSize - 1) / blockSize;
            const uint32_t blocksY = (h + blockSize - 1) / blockSize;
            const uint64_t bytesPerRow = static_cast<uint64_t>(blocksX) * blockBytes;
            const uint64_t bytesPerImage = bytesPerRow * blocksY;
            const uint64_t baseOffset = stagingOffset + (mip < mipOffsets.size() ? mipOffsets[mip] : 0);

            for (uint32_t slice = 0; slice < slices; ++slice)
            {
                enc->copyFromBuffer(
                    buf.getNativeBuffer(),
                    static_cast<NS::UInteger>(baseOffset + slice * bytesPerImage),
                    static_cast<NS::UInteger>(bytesPerRow),
                    static_cast<NS::UInteger>(bytesPerImage),
                    MTL::Size::Make(w, h, d),
                    m_texture.get(),
                    slice,
                    mip,
                    MTL::Origin::Make(0, 0, 0));
            }
        }
        cmd.markComputeWorkEncoded();
    }

    void TextureMTL::recordInitialLayout(CommandBuffer& /*cmdBuffer*/)
    {
        // Metal textures do not require explicit layout transitions.
    }

    void TextureMTL::recordRegionUploads(CommandBuffer& cmdBuffer, Buffer& stagingBuffer, std::span<const TextureRegionUpload> regions)
    {
        if (regions.empty())
            return;
        auto& cmd = static_cast<CommandBufferMTL&>(cmdBuffer);
        auto& buf = static_cast<BufferMTL&>(stagingBuffer);
        MTL4::ComputeCommandEncoder* enc = cmd.ensureComputeEncoder();

        uint32_t blockBytes = 4;
        uint32_t blockSize = 1;
        imageFormatBlock(m_format, blockBytes, blockSize);

        for (const TextureRegionUpload& r : regions)
        {
            const uint32_t blocksX = (r.width + blockSize - 1) / blockSize;
            const uint32_t blocksY = (r.height + blockSize - 1) / blockSize;
            const uint64_t bytesPerRow = r.rowPitch != 0 ? r.rowPitch : static_cast<uint64_t>(blocksX) * blockBytes;
            const uint64_t bytesPerImage = bytesPerRow * blocksY;
            enc->copyFromBuffer(
                buf.getNativeBuffer(),
                static_cast<NS::UInteger>(r.stagingOffset),
                static_cast<NS::UInteger>(bytesPerRow),
                static_cast<NS::UInteger>(bytesPerImage),
                MTL::Size::Make(r.width, r.height, 1),
                m_texture.get(),
                0,
                0,
                MTL::Origin::Make(r.x, r.y, 0));
        }
        cmd.markComputeWorkEncoded();
    }

    void TextureMTL::copyImageToBuffer(CommandBuffer& commandBuffer, Buffer& dstBuffer, uint32_t x, uint32_t y, uint32_t width, uint32_t height)
    {
        auto& cmd = static_cast<CommandBufferMTL&>(commandBuffer);
        auto& buf = static_cast<BufferMTL&>(dstBuffer);
        MTL4::ComputeCommandEncoder* enc = cmd.ensureComputeEncoder();

        uint32_t blockBytes = 4;
        uint32_t blockSize = 1;
        imageFormatBlock(m_format, blockBytes, blockSize);

        const uint32_t blocksX = (width + blockSize - 1) / blockSize;
        const uint32_t blocksY = (height + blockSize - 1) / blockSize;
        const uint64_t bytesPerRow = static_cast<uint64_t>(blocksX) * blockBytes;
        const uint64_t bytesPerImage = bytesPerRow * blocksY;

        enc->copyFromTexture(
            m_texture.get(),
            0,
            0,
            MTL::Origin::Make(x, y, 0),
            MTL::Size::Make(width, height, 1),
            buf.getNativeBuffer(),
            0,
            static_cast<NS::UInteger>(bytesPerRow),
            static_cast<NS::UInteger>(bytesPerImage));
        cmd.markComputeWorkEncoded();
    }

    void TextureMTL::blitTo(CommandBuffer& commandBuffer, Texture2D& dst)
    {
        auto& cmd = static_cast<CommandBufferMTL&>(commandBuffer);
        auto& dstTex = static_cast<TextureMTL&>(dst);
        MTL4::ComputeCommandEncoder* enc = cmd.ensureComputeEncoder();
        const uint32_t w = std::min(m_width, dstTex.GetWidth());
        const uint32_t h = std::min(m_height, dstTex.GetHeight());
        enc->copyFromTexture(
            m_texture.get(), 0, 0, MTL::Origin::Make(0, 0, 0), MTL::Size::Make(w, h, 1),
            dstTex.getNativeTexture(), 0, 0, MTL::Origin::Make(0, 0, 0));
        cmd.markComputeWorkEncoded();
    }

    void TextureMTL::generateMipmaps(CommandBuffer& commandBuffer)
    {
        if (m_mipLevels <= 1)
            return;
        auto& cmd = static_cast<CommandBufferMTL&>(commandBuffer);
        MTL4::ComputeCommandEncoder* enc = cmd.ensureComputeEncoder();
        enc->generateMipmaps(m_texture.get());
        cmd.markComputeWorkEncoded();
    }
}
