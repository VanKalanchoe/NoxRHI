#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <Metal/MTL4AccelerationStructure.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "../CommandBuffer.h"
#include "../Sampler.h"
#include "../Texture.h"

#include <string>

namespace NRI
{
    struct ScopedAutoreleasePool
    {
        NS::AutoreleasePool* pool = nullptr;

        ScopedAutoreleasePool() : pool(NS::AutoreleasePool::alloc()->init()) {}
        ~ScopedAutoreleasePool()
        {
            if (pool)
                pool->release();
        }

        ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
        ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
    };

    inline std::string MetalErrorString(const NS::Error* error)
    {
        if (!error)
            return "unknown Metal error";
        const NS::String* desc = error->localizedDescription();
        return desc && desc->utf8String() ? std::string(desc->utf8String()) : "unknown Metal error";
    }

    inline MTL::PixelFormat ToMetalPixelFormat(ImageFormat format, TextureUsage usage = TextureUsage::Default)
    {
        if (usage == TextureUsage::DepthStencilAttachment && format == ImageFormat::None)
            return MTL::PixelFormatDepth32Float;

        switch (format)
        {
        case ImageFormat::None:              return MTL::PixelFormatInvalid;
        case ImageFormat::Surface:           return MTL::PixelFormatBGRA8Unorm_sRGB;
        case ImageFormat::RGB8:              return MTL::PixelFormatRGBA8Unorm;
        case ImageFormat::SRGB8:             return MTL::PixelFormatRGBA8Unorm_sRGB;
        case ImageFormat::RGBA8:             return MTL::PixelFormatRGBA8Unorm;
        case ImageFormat::SRGBA8:            return MTL::PixelFormatRGBA8Unorm_sRGB;
        case ImageFormat::R8_UNORM:          return MTL::PixelFormatR8Unorm;
        case ImageFormat::R16_SFLOAT:        return MTL::PixelFormatR16Float;
        case ImageFormat::R32_SFLOAT:
            return usage == TextureUsage::DepthStencilAttachment ? MTL::PixelFormatDepth32Float : MTL::PixelFormatR32Float;
        case ImageFormat::R10G10B10A2_UNORM: return MTL::PixelFormatRGB10A2Unorm;
        case ImageFormat::R16G16:            return MTL::PixelFormatRG16Unorm;
        case ImageFormat::R32SINT:           return MTL::PixelFormatR32Sint;
        case ImageFormat::R32G32_UINT:       return MTL::PixelFormatRG32Uint;
        case ImageFormat::R32G32_SFLOAT:     return MTL::PixelFormatRG32Float;
        case ImageFormat::R32G32B32A32_UINT: return MTL::PixelFormatRGBA32Uint;
        case ImageFormat::R16G16_SFLOAT:     return MTL::PixelFormatRG16Float;
        case ImageFormat::R16G16B16A16_SFLOAT: return MTL::PixelFormatRGBA16Float;
        case ImageFormat::R32G32B32A32_SFLOAT: return MTL::PixelFormatRGBA32Float;
        case ImageFormat::BC1_UNorm:         return MTL::PixelFormatBC1_RGBA;
        case ImageFormat::BC1_UNorm_SRGB:    return MTL::PixelFormatBC1_RGBA_sRGB;
        case ImageFormat::BC2_UNorm:         return MTL::PixelFormatBC2_RGBA;
        case ImageFormat::BC2_UNorm_SRGB:    return MTL::PixelFormatBC2_RGBA_sRGB;
        case ImageFormat::BC3_UNorm:         return MTL::PixelFormatBC3_RGBA;
        case ImageFormat::BC3_UNorm_SRGB:    return MTL::PixelFormatBC3_RGBA_sRGB;
        case ImageFormat::BC4_UNorm:         return MTL::PixelFormatBC4_RUnorm;
        case ImageFormat::BC4_SNorm:         return MTL::PixelFormatBC4_RSnorm;
        case ImageFormat::BC5_UNorm:         return MTL::PixelFormatBC5_RGUnorm;
        case ImageFormat::BC5_SNorm:         return MTL::PixelFormatBC5_RGSnorm;
        case ImageFormat::BC6H_UF16:         return MTL::PixelFormatBC6H_RGBUfloat;
        case ImageFormat::BC6H_SF16:         return MTL::PixelFormatBC6H_RGBFloat;
        case ImageFormat::BC7_UNorm:         return MTL::PixelFormatBC7_RGBAUnorm;
        case ImageFormat::BC7_UNorm_SRGB:    return MTL::PixelFormatBC7_RGBAUnorm_sRGB;
        }
        return MTL::PixelFormatInvalid;
    }

    inline MTL::CompareFunction ToMetalCompareFunction(CompareOp op)
    {
        switch (op)
        {
        case CompareOp::Never:          return MTL::CompareFunctionNever;
        case CompareOp::Less:           return MTL::CompareFunctionLess;
        case CompareOp::Equal:          return MTL::CompareFunctionEqual;
        case CompareOp::LessOrEqual:    return MTL::CompareFunctionLessEqual;
        case CompareOp::Greater:        return MTL::CompareFunctionGreater;
        case CompareOp::NotEqual:       return MTL::CompareFunctionNotEqual;
        case CompareOp::GreaterOrEqual: return MTL::CompareFunctionGreaterEqual;
        case CompareOp::Always:         return MTL::CompareFunctionAlways;
        }
        return MTL::CompareFunctionAlways;
    }

    inline MTL::LoadAction ToMetalLoadAction(LoadOP op)
    {
        switch (op)
        {
        case LoadOP::load:     return MTL::LoadActionLoad;
        case LoadOP::clear:    return MTL::LoadActionClear;
        case LoadOP::dontCare: return MTL::LoadActionDontCare;
        case LoadOP::none:     return MTL::LoadActionDontCare;
        }
        return MTL::LoadActionDontCare;
    }

    inline MTL::StoreAction ToMetalStoreAction(StoreOP op, bool hasResolve = false)
    {
        if (hasResolve)
            return op == StoreOP::store ? MTL::StoreActionStoreAndMultisampleResolve : MTL::StoreActionMultisampleResolve;
        switch (op)
        {
        case StoreOP::store:    return MTL::StoreActionStore;
        case StoreOP::dontCare: return MTL::StoreActionDontCare;
        case StoreOP::none:     return MTL::StoreActionDontCare;
        }
        return MTL::StoreActionStore;
    }

    inline MTL::CullMode ToMetalCullMode(CullMode mode)
    {
        switch (mode)
        {
        case CullMode::None:  return MTL::CullModeNone;
        case CullMode::Back:  return MTL::CullModeBack;
        case CullMode::Front: return MTL::CullModeFront;
        }
        return MTL::CullModeNone;
    }

    inline MTL::Winding ToMetalWinding(FrontFace face)
    {
        return face == FrontFace::ClockWise ? MTL::WindingClockwise : MTL::WindingCounterClockwise;
    }

    inline MTL::BlendFactor ToMetalBlendFactor(BlendFactor f)
    {
        switch (f)
        {
        case BlendFactor::One:              return MTL::BlendFactorOne;
        case BlendFactor::Zero:             return MTL::BlendFactorZero;
        case BlendFactor::SrcAlpha:         return MTL::BlendFactorSourceAlpha;
        case BlendFactor::OneMinusSrcAlpha: return MTL::BlendFactorOneMinusSourceAlpha;
        case BlendFactor::OneMinusSrcColor: return MTL::BlendFactorOneMinusSourceColor;
        case BlendFactor::SrcColor:         return MTL::BlendFactorSourceColor;
        }
        return MTL::BlendFactorOne;
    }

    inline MTL::ColorWriteMask ToMetalColorWriteMask(uint32_t mask)
    {
        MTL::ColorWriteMask out = MTL::ColorWriteMaskNone;
        if (mask & ColorComponent::R) out |= MTL::ColorWriteMaskRed;
        if (mask & ColorComponent::G) out |= MTL::ColorWriteMaskGreen;
        if (mask & ColorComponent::B) out |= MTL::ColorWriteMaskBlue;
        if (mask & ColorComponent::A) out |= MTL::ColorWriteMaskAlpha;
        return out;
    }

    inline MTL::SamplerMinMagFilter ToMetalFilter(Filter f)
    {
        return f == Filter::Nearest ? MTL::SamplerMinMagFilterNearest : MTL::SamplerMinMagFilterLinear;
    }

    inline MTL::SamplerMipFilter ToMetalMipFilter(SamplerMipmapMode m)
    {
        return m == SamplerMipmapMode::Nearest ? MTL::SamplerMipFilterNearest : MTL::SamplerMipFilterLinear;
    }

    inline MTL::SamplerAddressMode ToMetalAddressMode(SamplerAddressMode m)
    {
        switch (m)
        {
        case SamplerAddressMode::Repeat:            return MTL::SamplerAddressModeRepeat;
        case SamplerAddressMode::MirroredRepeat:    return MTL::SamplerAddressModeMirrorRepeat;
        case SamplerAddressMode::ClampToEdge:       return MTL::SamplerAddressModeClampToEdge;
        case SamplerAddressMode::ClampToBorder:     return MTL::SamplerAddressModeClampToBorderColor;
        case SamplerAddressMode::MirrorClampToEdge: return MTL::SamplerAddressModeMirrorClampToEdge;
        }
        return MTL::SamplerAddressModeRepeat;
    }

    inline MTL::SamplerBorderColor ToMetalBorderColor(BorderColor c)
    {
        switch (c)
        {
        case BorderColor::FloatTransparentBlack:
        case BorderColor::IntTransparentBlack:
            return MTL::SamplerBorderColorTransparentBlack;
        case BorderColor::FloatOpaqueBlack:
        case BorderColor::IntOpaqueBlack:
            return MTL::SamplerBorderColorOpaqueBlack;
        case BorderColor::FloatOpaqueWhite:
        case BorderColor::IntOpaqueWhite:
            return MTL::SamplerBorderColorOpaqueWhite;
        }
        return MTL::SamplerBorderColorOpaqueBlack;
    }
}
