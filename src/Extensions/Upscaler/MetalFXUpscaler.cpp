#include "MetalFXUpscaler.h"
#include "../../Core/Log.h"

#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)

#include "../../Core/Metal/CommandBufferMTL.h"
#include "../../Core/Metal/DeviceMTL.h"
#include "../../Core/Metal/MetalCommon.h"
#include "../../Core/Metal/TextureMTL.h"

#include <MetalFX/MetalFX.hpp>
#include <simd/simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace NRI
{
    namespace
    {
        float modeScaleFactor(NriUpscalerMode mode)
        {
            switch (mode)
            {
            case NRI_UPSCALER_MODE_OFF:
            case NRI_UPSCALER_MODE_DLAA:
                return 1.0f;
            case NRI_UPSCALER_MODE_QUALITY:
                return 1.0f / 1.5f;
            case NRI_UPSCALER_MODE_BALANCED:
                return 1.0f / 1.7f;
            case NRI_UPSCALER_MODE_PERFORMANCE:
                return 0.5f;
            case NRI_UPSCALER_MODE_ULTRA_PERFORMANCE:
                return 1.0f / 3.0f;
            }
            return 1.0f;
        }

        simd::float4x4 toSimdMat4(const float m[16])
        {
            bool anyNonZero = false;
            for (int i = 0; i < 16; ++i)
            {
                if (m[i] != 0.0f)
                {
                    anyNonZero = true;
                    break;
                }
            }
            if (!anyNonZero)
                return matrix_identity_float4x4;

            simd::float4x4 out;
            std::memcpy(&out, m, sizeof(float) * 16);
            return out;
        }
    }

    bool isMetalFXType(NriUpscalerType type)
    {
        return type == NRI_UPSCALER_TYPE_METALFX_TEMPORAL ||
               type == NRI_UPSCALER_TYPE_METALFX_DENOISED ||
               type == NRI_UPSCALER_TYPE_METALFX_SPATIAL;
    }

    bool isMetalFXUpscalerSupported(Device& device, NriUpscalerType type)
    {
        if (device.getAPI() != GraphicsAPI::Metal)
            return false;
        ScopedAutoreleasePool pool;
        auto& devMtl = static_cast<DeviceMTL&>(device);
        MTL::Device* mtlDev = devMtl.getNativeDevice();
        if (!mtlDev)
            return false;

        switch (type)
        {
        case NRI_UPSCALER_TYPE_METALFX_TEMPORAL:
            return MTLFX::TemporalScalerDescriptor::supportsMetal4FX(mtlDev);
        case NRI_UPSCALER_TYPE_METALFX_DENOISED:
            return MTLFX::TemporalDenoisedScalerDescriptor::supportsMetal4FX(mtlDev);
        case NRI_UPSCALER_TYPE_METALFX_SPATIAL:
            return MTLFX::SpatialScalerDescriptor::supportsMetal4FX(mtlDev);
        default:
            return false;
        }
    }

    struct MetalFXUpscaler::Impl
    {
        std::shared_ptr<Device> device;
        NriUpscalerType type = NRI_UPSCALER_TYPE_METALFX_TEMPORAL;
        bool pendingReset = true;

        // Cached scaler configuration
        uint32_t inW = 0, inH = 0, outW = 0, outH = 0;
        MTL::PixelFormat colorFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat depthFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat motionFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat outFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat diffAlbedoFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat specAlbedoFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat normalFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat roughnessFmt = MTL::PixelFormatInvalid;
        MTL::PixelFormat specHitDistFmt = MTL::PixelFormatInvalid;
        bool hasSpecHitDist = false;
        bool hdr = true;

        NS::SharedPtr<MTL4FX::TemporalScaler> temporalScaler;
        NS::SharedPtr<MTL4FX::TemporalDenoisedScaler> denoisedScaler;
        NS::SharedPtr<MTL4FX::SpatialScaler> spatialScaler;
        NS::SharedPtr<MTL::Fence> fence;

        // Scratch texture + compute kernel for unpacking roughness from packed NormalRoughness.a
        NS::SharedPtr<MTL::Texture> unpackedRoughnessTex;
        uint32_t unpackedW = 0, unpackedH = 0;
        NS::SharedPtr<MTL::ComputePipelineState> unpackRoughnessPso;
        NS::SharedPtr<MTL4::ArgumentTable> unpackArgTable;

        ~Impl()
        {
            if (device && device->getAPI() == GraphicsAPI::Metal)
            {
                auto& devMtl = static_cast<DeviceMTL&>(*device);
                auto oldTex = std::move(unpackedRoughnessTex);
                auto oldTemporal = std::move(temporalScaler);
                auto oldDenoised = std::move(denoisedScaler);
                auto oldSpatial = std::move(spatialScaler);
                auto oldArgTable = std::move(unpackArgTable);
                auto oldPso = std::move(unpackRoughnessPso);
                auto oldFence = std::move(fence);
                devMtl.enqueueDeferredDeletion([&devMtl,
                                                oldTex = std::move(oldTex),
                                                oldTemporal = std::move(oldTemporal),
                                                oldDenoised = std::move(oldDenoised),
                                                oldSpatial = std::move(oldSpatial),
                                                oldArgTable = std::move(oldArgTable),
                                                oldPso = std::move(oldPso),
                                                oldFence = std::move(oldFence)]() mutable
                {
                    if (oldTex)
                        devMtl.removeResidentAllocation(oldTex.get());
                    oldTex.reset();
                    oldTemporal.reset();
                    oldDenoised.reset();
                    oldSpatial.reset();
                    oldArgTable.reset();
                    oldPso.reset();
                    oldFence.reset();
                });
            }
            else
            {
                temporalScaler.reset();
                denoisedScaler.reset();
                spatialScaler.reset();
                unpackArgTable.reset();
                unpackRoughnessPso.reset();
                fence.reset();
            }
        }

        DeviceMTL* getDeviceMTL() const
        {
            return (device && device->getAPI() == GraphicsAPI::Metal) ? static_cast<DeviceMTL*>(device.get()) : nullptr;
        }

        bool ensureUnpackRoughnessResources(DeviceMTL& devMtl, uint32_t w, uint32_t h)
        {
            if (!unpackRoughnessPso)
            {
                static constexpr const char* kUnpackMsl = R"(
                    #include <metal_stdlib>
                    using namespace metal;
                    [[kernel]] void noxExtractAlphaToR16F(
                        texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]])
                    {
                        if (gid.x >= dst.get_width() || gid.y >= dst.get_height())
                            return;
                        dst.write(float4(src.read(gid).a, 0.0f, 0.0f, 1.0f), gid);
                    }
                )";

                NS::Error* error = nullptr;
                auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
                libDesc->setSource(NS::String::string(kUnpackMsl, NS::UTF8StringEncoding));
                auto lib = NS::TransferPtr(devMtl.getNativeCompiler()->newLibrary(libDesc.get(), &error));
                if (!lib)
                {
                    NRI_LOG_ERROR("MetalFX: failed to compile roughness unpack shader: {}", MetalErrorString(error));
                    return false;
                }
                auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                fnDesc->setLibrary(lib.get());
                fnDesc->setName(NS::String::string("noxExtractAlphaToR16F", NS::UTF8StringEncoding));

                auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
                pipeDesc->setComputeFunctionDescriptor(fnDesc.get());
                unpackRoughnessPso = NS::TransferPtr(devMtl.getNativeCompiler()->newComputePipelineState(pipeDesc.get(), nullptr, &error));
                if (!unpackRoughnessPso)
                {
                    NRI_LOG_ERROR("MetalFX: failed to create roughness unpack pipeline: {}", MetalErrorString(error));
                    return false;
                }
            }

            if (!unpackArgTable)
            {
                NS::Error* error = nullptr;
                auto argDesc = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
                argDesc->setMaxBufferBindCount(0);
                argDesc->setMaxTextureBindCount(2);
                argDesc->setMaxSamplerStateBindCount(0);
                argDesc->setInitializeBindings(true);
                unpackArgTable = NS::TransferPtr(devMtl.getNativeDevice()->newArgumentTable(argDesc.get(), &error));
                if (!unpackArgTable)
                {
                    NRI_LOG_ERROR("MetalFX: failed to create roughness unpack argument table: {}", MetalErrorString(error));
                    return false;
                }
            }

            if (!unpackedRoughnessTex || unpackedW != w || unpackedH != h)
            {
                if (unpackedRoughnessTex)
                {
                    auto oldTex = std::move(unpackedRoughnessTex);
                    devMtl.enqueueDeferredDeletion([&devMtl, oldTex = std::move(oldTex)]() mutable
                    {
                        devMtl.removeResidentAllocation(oldTex.get());
                        oldTex.reset();
                    });
                }
                auto td = NS::TransferPtr(MTL::TextureDescriptor::alloc()->init());
                td->setTextureType(MTL::TextureType2D);
                td->setPixelFormat(MTL::PixelFormatR16Float);
                td->setWidth(w);
                td->setHeight(h);
                td->setMipmapLevelCount(1);
                td->setStorageMode(MTL::StorageModePrivate);
                td->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
                unpackedRoughnessTex = NS::TransferPtr(devMtl.getNativeDevice()->newTexture(td.get()));
                if (!unpackedRoughnessTex)
                    return false;
                devMtl.addResidentAllocation(unpackedRoughnessTex.get());
                unpackedW = w;
                unpackedH = h;
            }
            return true;
        }
    };

    MetalFXUpscaler::MetalFXUpscaler(std::shared_ptr<Device> device, NriUpscalerType type)
        : m_impl(std::make_unique<Impl>())
    {
        m_impl->device = std::move(device);
        m_impl->type = type;
        if (auto* devMtl = m_impl->getDeviceMTL())
        {
            ScopedAutoreleasePool pool;
            m_impl->fence = NS::TransferPtr(devMtl->getNativeDevice()->newFence());
        }
    }

    MetalFXUpscaler::~MetalFXUpscaler() = default;

    NriResult MetalFXUpscaler::getOptimalSettings(NriUpscalerMode mode, Extent2D outputSize, NriUpscalerOptimalSettings& outSettings) const
    {
        auto* devMtl = m_impl->getDeviceMTL();
        float minScale = 0.5f;
        float maxScale = 1.0f;
        if (devMtl && devMtl->getNativeDevice())
        {
            if (m_impl->type == NRI_UPSCALER_TYPE_METALFX_DENOISED)
            {
                const float sMin = MTLFX::TemporalDenoisedScalerDescriptor::supportedInputContentMinScale(devMtl->getNativeDevice());
                const float sMax = MTLFX::TemporalDenoisedScalerDescriptor::supportedInputContentMaxScale(devMtl->getNativeDevice());
                if (sMax > 0.0f) minScale = 1.0f / sMax;
                if (sMin > 0.0f) maxScale = 1.0f / sMin;
            }
            else if (m_impl->type == NRI_UPSCALER_TYPE_METALFX_TEMPORAL)
            {
                const float sMin = MTLFX::TemporalScalerDescriptor::supportedInputContentMinScale(devMtl->getNativeDevice());
                const float sMax = MTLFX::TemporalScalerDescriptor::supportedInputContentMaxScale(devMtl->getNativeDevice());
                if (sMax > 0.0f) minScale = 1.0f / sMax;
                if (sMin > 0.0f) maxScale = 1.0f / sMin;
            }
        }
        minScale = std::clamp(minScale, 0.25f, 1.0f);
        maxScale = std::clamp(maxScale, minScale, 1.0f);

        const float scale = std::clamp(modeScaleFactor(mode), minScale, maxScale);
        auto scaled = [](uint32_t v, float s) -> uint32_t { return std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(v) * s))); };

        outSettings.renderSize = { scaled(outputSize.width, scale), scaled(outputSize.height, scale) };
        outSettings.minRenderSize = { scaled(outputSize.width, minScale), scaled(outputSize.height, minScale) };
        outSettings.maxRenderSize = { scaled(outputSize.width, maxScale), scaled(outputSize.height, maxScale) };
        outSettings.optimalSharpness = 0.0f;
        return NRI_SUCCESS;
    }

    void MetalFXUpscaler::reset()
    {
        m_impl->pendingReset = true;
    }

    bool MetalFXUpscaler::evaluate(CommandBuffer& cmd, const UpscalerTextures& textures, const NriUpscalerEvaluateDesc& desc)
    {
        auto* devMtl = m_impl->getDeviceMTL();
        if (!devMtl || !textures.inputColor || !textures.outputColor)
            return false;

        ScopedAutoreleasePool pool;

        auto& cmdMtl = static_cast<CommandBufferMTL&>(cmd);
        auto* inColorTex = static_cast<TextureMTL*>(textures.inputColor);
        auto* outColorTex = static_cast<TextureMTL*>(textures.outputColor);
        MTL::Texture* mtlInColor = inColorTex->getNativeTexture();
        MTL::Texture* mtlOutColor = outColorTex->getNativeTexture();
        if (!mtlInColor || !mtlOutColor)
            return false;

        const uint32_t inW = inColorTex->GetWidth();
        const uint32_t inH = inColorTex->GetHeight();
        const uint32_t outW = outColorTex->GetWidth();
        const uint32_t outH = outColorTex->GetHeight();
        const MTL::PixelFormat colorFmt = inColorTex->getPixelFormat();
        const MTL::PixelFormat outFmt = outColorTex->getPixelFormat();

        if (m_impl->type == NRI_UPSCALER_TYPE_METALFX_SPATIAL)
        {
            const bool isHdr = !desc.disableHDR;
            if (!m_impl->spatialScaler || m_impl->inW != inW || m_impl->inH != inH || m_impl->outW != outW || m_impl->outH != outH ||
                m_impl->colorFmt != colorFmt || m_impl->outFmt != outFmt || m_impl->hdr != isHdr)
            {
                auto sDesc = NS::TransferPtr(MTLFX::SpatialScalerDescriptor::alloc()->init());
                sDesc->setColorTextureFormat(colorFmt);
                sDesc->setOutputTextureFormat(outFmt);
                sDesc->setInputWidth(inW);
                sDesc->setInputHeight(inH);
                sDesc->setOutputWidth(outW);
                sDesc->setOutputHeight(outH);
                sDesc->setColorProcessingMode(isHdr ? MTLFX::SpatialScalerColorProcessingModeHDR : MTLFX::SpatialScalerColorProcessingModePerceptual);

                m_impl->spatialScaler = NS::TransferPtr(sDesc->newSpatialScaler(devMtl->getNativeDevice(), devMtl->getNativeCompiler()));
                if (!m_impl->spatialScaler)
                {
                    NRI_LOG_ERROR("MetalFX: failed to create MTL4FX::SpatialScaler ({}x{} -> {}x{}).", inW, inH, outW, outH);
                    return false;
                }
                m_impl->inW = inW; m_impl->inH = inH; m_impl->outW = outW; m_impl->outH = outH;
                m_impl->colorFmt = colorFmt; m_impl->outFmt = outFmt; m_impl->hdr = isHdr;
            }

            if (m_impl->fence)
            {
                MTL4::ComputeCommandEncoder* enc = cmdMtl.ensureComputeEncoder();
                enc->barrierAfterQueueStages(
                    MTL::StageVertex | MTL::StageFragment | MTL::StageObject | MTL::StageMesh |
                    MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
                    MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                enc->updateFence(m_impl->fence.get(), MTL::StageDispatch);
            }
            cmdMtl.endComputeEncoder();
            devMtl->commitResidencySetIfNeeded();
            m_impl->spatialScaler->setColorTexture(mtlInColor);
            m_impl->spatialScaler->setOutputTexture(mtlOutColor);
            m_impl->spatialScaler->setInputContentWidth(inW);
            m_impl->spatialScaler->setInputContentHeight(inH);
            m_impl->spatialScaler->setFence(m_impl->fence.get());
            m_impl->spatialScaler->encodeToCommandBuffer(cmdMtl.getCurrentRecordingCommandBuffer());
            cmdMtl.retainExternalObject(m_impl->spatialScaler.get());
            cmdMtl.markExternalWorkEncoded();
            return true;
        }

        // Temporal and Temporal Denoised scalers both require depth and motion vectors.
        if (!textures.depth || !textures.motionVectors)
        {
            NRI_LOG_ERROR("MetalFX: depth and motionVectors textures are required.");
            return false;
        }
        auto* depthTex = static_cast<TextureMTL*>(textures.depth);
        auto* motionTex = static_cast<TextureMTL*>(textures.motionVectors);
        MTL::Texture* mtlDepth = depthTex->getNativeTexture();
        MTL::Texture* mtlMotion = motionTex->getNativeTexture();
        if (!mtlDepth || !mtlMotion)
            return false;

        const MTL::PixelFormat depthFmt = depthTex->getPixelFormat();
        const MTL::PixelFormat motionFmt = motionTex->getPixelFormat();
        const float mvx = desc.motionVectorScale[0] != 0.0f ? desc.motionVectorScale[0] : 1.0f;
        const float mvy = desc.motionVectorScale[1] != 0.0f ? desc.motionVectorScale[1] : 1.0f;
        const float mtlMvScaleX = mvx * static_cast<float>(inW);
        const float mtlMvScaleY = mvy * static_cast<float>(inH);
        const bool doReset = desc.reset || m_impl->pendingReset;

        if (m_impl->type == NRI_UPSCALER_TYPE_METALFX_TEMPORAL)
        {
            if (!m_impl->temporalScaler || m_impl->inW != inW || m_impl->inH != inH || m_impl->outW != outW || m_impl->outH != outH ||
                m_impl->colorFmt != colorFmt || m_impl->depthFmt != depthFmt || m_impl->motionFmt != motionFmt || m_impl->outFmt != outFmt)
            {
                auto tDesc = NS::TransferPtr(MTLFX::TemporalScalerDescriptor::alloc()->init());
                tDesc->setColorTextureFormat(colorFmt);
                tDesc->setDepthTextureFormat(depthFmt);
                tDesc->setMotionTextureFormat(motionFmt);
                tDesc->setOutputTextureFormat(outFmt);
                tDesc->setInputWidth(inW);
                tDesc->setInputHeight(inH);
                tDesc->setOutputWidth(outW);
                tDesc->setOutputHeight(outH);
                tDesc->setAutoExposureEnabled(false);

                m_impl->temporalScaler = NS::TransferPtr(tDesc->newTemporalScaler(devMtl->getNativeDevice(), devMtl->getNativeCompiler()));
                if (!m_impl->temporalScaler)
                {
                    NRI_LOG_ERROR("MetalFX: failed to create MTL4FX::TemporalScaler ({}x{} -> {}x{}).", inW, inH, outW, outH);
                    return false;
                }
                m_impl->inW = inW; m_impl->inH = inH; m_impl->outW = outW; m_impl->outH = outH;
                m_impl->colorFmt = colorFmt; m_impl->depthFmt = depthFmt; m_impl->motionFmt = motionFmt; m_impl->outFmt = outFmt;
                m_impl->pendingReset = true;
            }

            if (m_impl->fence)
            {
                MTL4::ComputeCommandEncoder* enc = cmdMtl.ensureComputeEncoder();
                enc->barrierAfterQueueStages(
                    MTL::StageVertex | MTL::StageFragment | MTL::StageObject | MTL::StageMesh |
                    MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
                    MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                enc->updateFence(m_impl->fence.get(), MTL::StageDispatch);
                cmdMtl.endComputeEncoder();
            }
            else
            {
                cmdMtl.endComputeEncoder();
            }
            devMtl->commitResidencySetIfNeeded();
            m_impl->temporalScaler->setColorTexture(mtlInColor);
            m_impl->temporalScaler->setDepthTexture(mtlDepth);
            m_impl->temporalScaler->setMotionTexture(mtlMotion);
            m_impl->temporalScaler->setOutputTexture(mtlOutColor);
            m_impl->temporalScaler->setInputContentWidth(inW);
            m_impl->temporalScaler->setInputContentHeight(inH);
            m_impl->temporalScaler->setJitterOffsetX(desc.jitterOffset[0]);
            m_impl->temporalScaler->setJitterOffsetY(desc.jitterOffset[1]);
            m_impl->temporalScaler->setMotionVectorScaleX(mtlMvScaleX);
            m_impl->temporalScaler->setMotionVectorScaleY(mtlMvScaleY);
            m_impl->temporalScaler->setDepthReversed(true);
            m_impl->temporalScaler->setReset(doReset || m_impl->pendingReset);
            m_impl->temporalScaler->setFence(m_impl->fence.get());
            m_impl->temporalScaler->encodeToCommandBuffer(cmdMtl.getCurrentRecordingCommandBuffer());
            cmdMtl.retainExternalObject(m_impl->temporalScaler.get());
            m_impl->pendingReset = false;
            cmdMtl.markExternalWorkEncoded();
            return true;
        }

        // NRI_UPSCALER_TYPE_METALFX_DENOISED (MTL4FX::TemporalDenoisedScaler)
        if (!textures.albedo || !textures.specularAlbedo || !textures.normal)
        {
            NRI_LOG_ERROR("MetalFX Denoised: albedo, specularAlbedo, and normal textures are required.");
            return false;
        }

        auto* diffAlbedoTex = static_cast<TextureMTL*>(textures.albedo);
        auto* specAlbedoTex = static_cast<TextureMTL*>(textures.specularAlbedo);
        auto* normalTex = static_cast<TextureMTL*>(textures.normal);
        MTL::Texture* mtlDiffAlbedo = diffAlbedoTex->getNativeTexture();
        MTL::Texture* mtlSpecAlbedo = specAlbedoTex->getNativeTexture();
        MTL::Texture* mtlNormal = normalTex->getNativeTexture();
        if (!mtlDiffAlbedo || !mtlSpecAlbedo || !mtlNormal)
            return false;

        MTL::Texture* mtlRoughness = nullptr;
        MTL::PixelFormat roughnessFmt = MTL::PixelFormatR16Float;
        bool needUnpackRoughness = false;
        if (textures.roughness)
        {
            auto* roughTex = static_cast<TextureMTL*>(textures.roughness);
            mtlRoughness = roughTex->getNativeTexture();
            roughnessFmt = roughTex->getPixelFormat();
        }
        else if (desc.normalRoughnessPacked)
        {
            if (!m_impl->ensureUnpackRoughnessResources(*devMtl, inW, inH))
                return false;
            mtlRoughness = m_impl->unpackedRoughnessTex.get();
            roughnessFmt = MTL::PixelFormatR16Float;
            needUnpackRoughness = true;
        }
        else
        {
            NRI_LOG_ERROR("MetalFX Denoised: roughness texture (or normalRoughnessPacked=true) is required.");
            return false;
        }

        MTL::Texture* mtlSpecHitDist = nullptr;
        MTL::PixelFormat specHitDistFmt = MTL::PixelFormatInvalid;
        if (textures.specularHitDistance)
        {
            auto* hitTex = static_cast<TextureMTL*>(textures.specularHitDistance);
            mtlSpecHitDist = hitTex->getNativeTexture();
            specHitDistFmt = hitTex->getPixelFormat();
        }
        const bool hasSpecHitDist = (mtlSpecHitDist != nullptr);

        const MTL::PixelFormat diffAlbedoFmt = diffAlbedoTex->getPixelFormat();
        const MTL::PixelFormat specAlbedoFmt = specAlbedoTex->getPixelFormat();
        const MTL::PixelFormat normalFmt = normalTex->getPixelFormat();

        if (!m_impl->denoisedScaler || m_impl->inW != inW || m_impl->inH != inH || m_impl->outW != outW || m_impl->outH != outH ||
            m_impl->colorFmt != colorFmt || m_impl->depthFmt != depthFmt || m_impl->motionFmt != motionFmt || m_impl->outFmt != outFmt ||
            m_impl->diffAlbedoFmt != diffAlbedoFmt || m_impl->specAlbedoFmt != specAlbedoFmt || m_impl->normalFmt != normalFmt ||
            m_impl->roughnessFmt != roughnessFmt || m_impl->hasSpecHitDist != hasSpecHitDist || m_impl->specHitDistFmt != specHitDistFmt)
        {
            auto dDesc = NS::TransferPtr(MTLFX::TemporalDenoisedScalerDescriptor::alloc()->init());
            dDesc->setColorTextureFormat(colorFmt);
            dDesc->setDepthTextureFormat(depthFmt);
            dDesc->setMotionTextureFormat(motionFmt);
            dDesc->setDiffuseAlbedoTextureFormat(diffAlbedoFmt);
            dDesc->setSpecularAlbedoTextureFormat(specAlbedoFmt);
            dDesc->setNormalTextureFormat(normalFmt);
            dDesc->setRoughnessTextureFormat(roughnessFmt);
            if (hasSpecHitDist)
            {
                dDesc->setSpecularHitDistanceTextureEnabled(true);
                dDesc->setSpecularHitDistanceTextureFormat(specHitDistFmt);
            }
            dDesc->setOutputTextureFormat(outFmt);
            dDesc->setInputWidth(inW);
            dDesc->setInputHeight(inH);
            dDesc->setOutputWidth(outW);
            dDesc->setOutputHeight(outH);
            dDesc->setAutoExposureEnabled(false);

            m_impl->denoisedScaler = NS::TransferPtr(dDesc->newTemporalDenoisedScaler(devMtl->getNativeDevice(), devMtl->getNativeCompiler()));
            if (!m_impl->denoisedScaler)
            {
                NRI_LOG_ERROR("MetalFX: failed to create MTL4FX::TemporalDenoisedScaler ({}x{} -> {}x{}).", inW, inH, outW, outH);
                return false;
            }
            m_impl->inW = inW; m_impl->inH = inH; m_impl->outW = outW; m_impl->outH = outH;
            m_impl->colorFmt = colorFmt; m_impl->depthFmt = depthFmt; m_impl->motionFmt = motionFmt; m_impl->outFmt = outFmt;
            m_impl->diffAlbedoFmt = diffAlbedoFmt; m_impl->specAlbedoFmt = specAlbedoFmt; m_impl->normalFmt = normalFmt;
            m_impl->roughnessFmt = roughnessFmt; m_impl->hasSpecHitDist = hasSpecHitDist; m_impl->specHitDistFmt = specHitDistFmt;
            m_impl->pendingReset = true;
        }

        // Unpack roughness from normal.a into R16F scratch texture when packed, and synchronize via MTL::Fence.
        bool signaledFence = false;
        if (needUnpackRoughness)
        {
            MTL4::ComputeCommandEncoder* enc = cmdMtl.ensureComputeEncoder();
            enc->barrierAfterQueueStages(
                MTL::StageVertex | MTL::StageFragment | MTL::StageObject | MTL::StageMesh |
                MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
                MTL::StageDispatch,
                MTL4::VisibilityOptionDevice);
            enc->setComputePipelineState(m_impl->unpackRoughnessPso.get());
            m_impl->unpackArgTable->setTexture(mtlNormal->gpuResourceID(), 0);
            m_impl->unpackArgTable->setTexture(mtlRoughness->gpuResourceID(), 1);
            enc->setArgumentTable(m_impl->unpackArgTable.get());
            const uint32_t gx = (inW + 7u) / 8u;
            const uint32_t gy = (inH + 7u) / 8u;
            enc->dispatchThreadgroups(MTL::Size::Make(gx, gy, 1), MTL::Size::Make(8, 8, 1));
            if (m_impl->fence)
            {
                enc->updateFence(m_impl->fence.get(), MTL::StageDispatch);
                signaledFence = true;
            }
            cmdMtl.endComputeEncoder();
        }
        else
        {
            if (m_impl->fence)
            {
                MTL4::ComputeCommandEncoder* enc = cmdMtl.ensureComputeEncoder();
                enc->barrierAfterQueueStages(
                    MTL::StageVertex | MTL::StageFragment | MTL::StageObject | MTL::StageMesh |
                    MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
                    MTL::StageDispatch,
                    MTL4::VisibilityOptionDevice);
                enc->updateFence(m_impl->fence.get(), MTL::StageDispatch);
                signaledFence = true;
            }
            cmdMtl.endComputeEncoder();
        }

        devMtl->commitResidencySetIfNeeded();

        m_impl->denoisedScaler->setColorTexture(mtlInColor);
        m_impl->denoisedScaler->setDepthTexture(mtlDepth);
        m_impl->denoisedScaler->setMotionTexture(mtlMotion);
        m_impl->denoisedScaler->setDiffuseAlbedoTexture(mtlDiffAlbedo);
        m_impl->denoisedScaler->setSpecularAlbedoTexture(mtlSpecAlbedo);
        m_impl->denoisedScaler->setNormalTexture(mtlNormal);
        m_impl->denoisedScaler->setRoughnessTexture(mtlRoughness);
        if (hasSpecHitDist)
            m_impl->denoisedScaler->setSpecularHitDistanceTexture(mtlSpecHitDist);
        m_impl->denoisedScaler->setOutputTexture(mtlOutColor);
        m_impl->denoisedScaler->setWorldToViewMatrix(toSimdMat4(desc.view));
        m_impl->denoisedScaler->setViewToClipMatrix(toSimdMat4(desc.nonJitteredProj));
        m_impl->denoisedScaler->setJitterOffsetX(desc.jitterOffset[0]);
        m_impl->denoisedScaler->setJitterOffsetY(desc.jitterOffset[1]);
        m_impl->denoisedScaler->setMotionVectorScaleX(mtlMvScaleX);
        m_impl->denoisedScaler->setMotionVectorScaleY(mtlMvScaleY);
        m_impl->denoisedScaler->setDepthReversed(true);
        m_impl->denoisedScaler->setShouldResetHistory(doReset || m_impl->pendingReset);
        m_impl->denoisedScaler->setFence(signaledFence ? m_impl->fence.get() : nullptr);
        m_impl->denoisedScaler->encodeToCommandBuffer(cmdMtl.getCurrentRecordingCommandBuffer());
        cmdMtl.retainExternalObject(m_impl->denoisedScaler.get());

        m_impl->pendingReset = false;
        cmdMtl.markExternalWorkEncoded();
        return true;
    }
}

#else

namespace NRI
{
    struct MetalFXUpscaler::Impl {};

    bool isMetalFXType(NriUpscalerType type)
    {
        return type == NRI_UPSCALER_TYPE_METALFX_TEMPORAL ||
               type == NRI_UPSCALER_TYPE_METALFX_DENOISED ||
               type == NRI_UPSCALER_TYPE_METALFX_SPATIAL;
    }

    bool isMetalFXUpscalerSupported(Device&, NriUpscalerType) { return false; }

    MetalFXUpscaler::MetalFXUpscaler(std::shared_ptr<Device>, NriUpscalerType) : m_impl(std::make_unique<Impl>()) {}
    MetalFXUpscaler::~MetalFXUpscaler() = default;

    NriResult MetalFXUpscaler::getOptimalSettings(NriUpscalerMode, Extent2D outputSize, NriUpscalerOptimalSettings& outSettings) const
    {
        outSettings.renderSize = { outputSize.width, outputSize.height };
        outSettings.minRenderSize = { outputSize.width, outputSize.height };
        outSettings.maxRenderSize = { outputSize.width, outputSize.height };
        outSettings.optimalSharpness = 0.0f;
        return NRI_ERROR_UNSUPPORTED;
    }

    void MetalFXUpscaler::reset() {}
    bool MetalFXUpscaler::evaluate(CommandBuffer&, const UpscalerTextures&, const NriUpscalerEvaluateDesc&) { return false; }
}

#endif
