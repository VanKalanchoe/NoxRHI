#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace NRI
{
    class CommandBuffer;
    class Buffer;

    enum class ImageFormat
    {
        None = 0,
        Surface,
        RGB8,
        SRGB8,

        RGBA8,
        SRGBA8,

        R16_SFLOAT,
        R32_SFLOAT,
        R10G10B10A2_UNORM,
        R16G16,
        R32SINT,
        R32G32_UINT,
        R32G32_SFLOAT,
        R32G32B32A32_UINT,

        R16G16_SFLOAT,
        R16G16B16A16_SFLOAT,
        R32G32B32A32_SFLOAT,

        // tinyddsloader formats
        BC1_UNorm,
        BC1_UNorm_SRGB,
        BC2_UNorm,
        BC2_UNorm_SRGB,
        BC3_UNorm,
        BC3_UNorm_SRGB,
        BC4_UNorm,
        BC4_SNorm,
        BC5_UNorm,
        BC5_SNorm,
        BC6H_UF16,
        BC6H_SF16,
        BC7_UNorm,
        BC7_UNorm_SRGB,

        // Appended (the values above are stored in cooked files): one 8-bit channel (UI glyph coverage).
        R8_UNORM,
        // Light in 4 bytes: three small floats, no sign and no alpha (reads 1).
        B10G11R11_UFLOAT
    };

    enum class TextureLayout : uint8_t
    {
        Undefined,
        ColorAttachment,
        DepthAttachment,
        ShaderResource,
        TransferSrc,
        TransferDst,
        Present,
        General
    };

    enum class TextureUsage : uint8_t
    {
        Default = 0, // Sentinel value for descriptor heap registration
        ColorAttachment,
        DepthStencilAttachment,
        ShaderResource, // For regular textures
        ColorResolveAttachment,
        Storage
    };

    struct TextureDesc
    {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t arrayLayers = 1;
        bool isCubeMap = false;
        uint32_t mipLevels = 1;
        uint32_t sampleCount = 1; // For MSAA
        TextureUsage usage = TextureUsage::ColorAttachment;
        ImageFormat format = ImageFormat::None;
        uint32_t directFormat = UINT32_MAX;
        // Uploaded on the transfer queue and sampled on the graphics queue (concurrent sharing). Such an image is left in
        // its initial layout: the upload records the transition, so creating it submits nothing.
        bool sharedAcrossQueues = false;
        uint32_t depth = 1;
    };

    // A rectangle of a texture's mip 0 from a staging buffer (rows tightly packed; x, y, width, height multiples of the block size).
    struct TextureRegionUpload
    {
        uint64_t stagingOffset = 0;
        uint32_t x = 0;
        uint32_t y = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        // Bytes from one row's start to the next in staging; 0: the backend's default (Vulkan: tightly packed; D3D12: rows padded
        // to 256 bytes). Set it (a multiple of 256) for an upload both read the same way.
        uint32_t rowPitch = 0;
    };

    // Bytes per texel, or per 4x4 block for the BC formats (blockSize 4). False for the formats without a fixed texel size here
    // (None, Surface, the 3-byte RGB8 ones).
    inline bool imageFormatBlock(ImageFormat format, uint32_t& outBlockBytes, uint32_t& outBlockSize)
    {
        outBlockBytes = 4;
        outBlockSize = 1;
        switch (format)
        {
        case ImageFormat::None:
        case ImageFormat::Surface:
        case ImageFormat::RGB8:
        case ImageFormat::SRGB8: return false;
        case ImageFormat::R16_SFLOAT: outBlockBytes = 2; break;
        case ImageFormat::R32G32_UINT:
        case ImageFormat::R32G32_SFLOAT:
        case ImageFormat::R16G16B16A16_SFLOAT: outBlockBytes = 8; break;
        case ImageFormat::R32G32B32A32_UINT:
        case ImageFormat::R32G32B32A32_SFLOAT: outBlockBytes = 16; break;
        case ImageFormat::R8_UNORM: outBlockBytes = 1; break;
        case ImageFormat::B10G11R11_UFLOAT: outBlockBytes = 4; break;
        case ImageFormat::BC1_UNorm:
        case ImageFormat::BC1_UNorm_SRGB:
        case ImageFormat::BC4_UNorm:
        case ImageFormat::BC4_SNorm: outBlockBytes = 8; outBlockSize = 4; break;
        case ImageFormat::BC2_UNorm:
        case ImageFormat::BC2_UNorm_SRGB:
        case ImageFormat::BC3_UNorm:
        case ImageFormat::BC3_UNorm_SRGB:
        case ImageFormat::BC5_UNorm:
        case ImageFormat::BC5_SNorm:
        case ImageFormat::BC6H_UF16:
        case ImageFormat::BC6H_SF16:
        case ImageFormat::BC7_UNorm:
        case ImageFormat::BC7_UNorm_SRGB: outBlockBytes = 16; outBlockSize = 4; break;
        default: break;
        }
        return true;
    }

    // Resolves effective 2D array slice count across Vulkan, D3D12, and Metal:
    // - 3D textures (depth > 1): 1 slice
    // - Cubemaps: accepts either face count (6, 12, ...) or cube count (default 1 -> 6 faces)
    inline uint32_t resolveTextureArrayLayers(const TextureDesc& desc)
    {
        if (desc.depth > 1)
            return 1u;
        const uint32_t layers = std::max(1u, desc.arrayLayers);
        if (desc.isCubeMap)
            return (layers >= 6u && (layers % 6u) == 0u) ? layers : (layers * 6u);
        return layers;
    }

    // What a texture costs in device memory: the mip chain of every layer, without the driver's alignment (images are
    // their own allocations, so this is what the memory categories account for).
    inline uint64_t estimateTextureBytes(const TextureDesc& desc)
    {
        uint32_t blockBytes32 = 4; // bytes per pixel, or per 4x4 block for the BC formats
        uint32_t blockSize = 1;
        imageFormatBlock(desc.format, blockBytes32, blockSize);
        const uint64_t blockBytes = blockBytes32;

        uint64_t bytes = 0;
        uint64_t width = desc.width;
        uint64_t height = desc.height;
        uint64_t depth = std::max<uint64_t>(desc.depth, 1);
        for (uint32_t mip = 0; mip < desc.mipLevels; ++mip)
        {
            const uint64_t blocksX = (std::max<uint64_t>(width, 1) + blockSize - 1) / blockSize;
            const uint64_t blocksY = (std::max<uint64_t>(height, 1) + blockSize - 1) / blockSize;
            bytes += blocksX * blocksY * std::max<uint64_t>(depth, 1) * blockBytes;
            width /= 2;
            height /= 2;
            depth /= 2;
        }

        const uint64_t layers = resolveTextureArrayLayers(desc);
        const uint64_t samples = std::max<uint64_t>(desc.sampleCount, 1);
        return bytes * layers * samples;
    }

    class Texture
    {
    public:
        virtual ~Texture() = default;

        virtual uint32_t GetWidth() const = 0;
        virtual uint32_t GetHeight() const = 0;
        virtual uint32_t GetDescriptorIndexSlot() const = 0;
    };

    class Texture2D : public Texture
    {
    public:
        virtual void uploadFromBuffer(class CommandBuffer& cmdBuffer, class Buffer& stagingBuffer, uint32_t width, uint32_t height, uint32_t mipLevels, const std::vector<size_t>& mipOffsets) = 0;
        virtual void recordUpload(class CommandBuffer& cmdBuffer, class Buffer& stagingBuffer, uint64_t stagingOffset,
                                  const std::vector<size_t>& mipOffsets) = 0;
        virtual void recordInitialLayout(class CommandBuffer& cmdBuffer) = 0;
        virtual void recordRegionUploads(class CommandBuffer& cmdBuffer, class Buffer& stagingBuffer, std::span<const TextureRegionUpload> regions) = 0;
        virtual void copyImageToBuffer(CommandBuffer& commandBuffer, Buffer& dstBuffer, uint32_t x, uint32_t y, uint32_t width, uint32_t height) = 0;
        virtual void blitTo(CommandBuffer& commandBuffer, Texture2D& dst) = 0;
        virtual void generateMipmaps(CommandBuffer& commandBuffer) = 0;

        [[nodiscard]] virtual uint32_t getMipLevels() const = 0;
        [[nodiscard]] virtual uint32_t getArrayLayers() const = 0;
        [[nodiscard]] virtual uint32_t getDepth() const { return 1; }
        [[nodiscard]] virtual TextureUsage getUsage() const = 0;
    };
}
