#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>

#if defined(_WIN32)
extern "C" {
    __declspec(dllexport) extern const uint32_t D3D12SDKVersion = 619;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\AgilitySDK\\";
}
#endif

static std::atomic<int> g_validationErrors{ 0 };

static void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
{
    (void)userData;
    const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
    std::fprintf(stderr, "[StreamlineNRDDemo][%s] %s\n", tag, message);
    if (level == NRI_LOG_ERROR)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void makeIdentity(float m[16])
{
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void makePerspectiveReverseZ(float fovRad, float aspect, float nearPlane, float out[16])
{
    std::memset(out, 0, sizeof(float) * 16);
    const float f = 1.0f / std::tan(fovRad * 0.5f);
    out[0] = f / aspect;
    out[5] = f;
    out[11] = -1.0f;
    out[14] = nearPlane;
}

static bool halfIsFinite(uint16_t h)
{
    return (h & 0x7C00u) != 0x7C00u;
}

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
#ifdef __APPLE__
    NriGraphicsAPI api = NRI_GRAPHICS_API_METAL;
#else
    NriGraphicsAPI api = NRI_GRAPHICS_API_VULKAN;
#endif
    uint32_t frameCount = 4;
#ifndef NDEBUG
    bool enableValidation = true;
#else
    bool enableValidation = false;
#endif
    bool enableStreamline = true;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--none") == 0)
            api = NRI_GRAPHICS_API_NONE;
        else if (std::strcmp(argv[i], "--vk") == 0 || std::strcmp(argv[i], "--vulkan") == 0)
            api = NRI_GRAPHICS_API_VULKAN;
        else if (std::strcmp(argv[i], "--dx12") == 0 || std::strcmp(argv[i], "--d3d12") == 0)
            api = NRI_GRAPHICS_API_D3D12;
        else if (std::strcmp(argv[i], "--metal") == 0 || std::strcmp(argv[i], "--mtl") == 0)
            api = NRI_GRAPHICS_API_METAL;
        else if (std::strcmp(argv[i], "--validation") == 0)
            enableValidation = true;
        else if (std::strcmp(argv[i], "--no-validation") == 0)
            enableValidation = false;
        else if (std::strcmp(argv[i], "--no-streamline") == 0)
            enableStreamline = false;
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            frameCount = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
    }

    int exitCode = 0;
    try
    {
        nri::DeviceDesc devDesc{};
        devDesc.api = api;
        devDesc.window.type = NRI_WINDOW_SYSTEM_HEADLESS;
        devDesc.enableValidation = enableValidation;
        devDesc.enableStreamline = enableStreamline && (api == NRI_GRAPHICS_API_VULKAN || api == NRI_GRAPHICS_API_D3D12);
        devDesc.shaderCacheDir = "shader_cache_streamline_nrd";
        devDesc.logCallback = onNriLog;

        nri::Device device = nri::createDevice(devDesc);

        const bool slInit = nri::isStreamlineInitialized(device);
        const bool dlssSR = nri::isUpscalerSupported(device, NRI_UPSCALER_TYPE_DLSS_SR);
        const bool dlssRR = nri::isUpscalerSupported(device, NRI_UPSCALER_TYPE_DLSS_RR);
        const bool metalfxTemp = nri::isUpscalerSupported(device, NRI_UPSCALER_TYPE_METALFX_TEMPORAL);
        const bool nrdAvail = nri::isDenoiserAvailable(device);

        const char* apiName = (api == NRI_GRAPHICS_API_D3D12) ? "D3D12"
                            : (api == NRI_GRAPHICS_API_VULKAN) ? "Vulkan"
                            : (api == NRI_GRAPHICS_API_METAL) ? "Metal 4"
                            : "None";
        std::printf("[StreamlineNRDDemo] API=%s | Streamline=%s | DLSS-SR=%s | DLSS-RR=%s | MetalFX=%s | NRD=%s\n",
                    apiName,
                    slInit ? "on" : "off",
                    dlssSR ? "supported" : "unavailable",
                    dlssRR ? "supported" : "unavailable",
                    metalfxTemp ? "supported" : "unavailable",
                    nrdAvail ? "available" : "unavailable");

        constexpr uint32_t kOutW = 1280;
        constexpr uint32_t kOutH = 720;
        nri::Upscaler upscaler;
        uint32_t kRenderW = 853;
        uint32_t kRenderH = 480;
        if (dlssSR)
            upscaler = nri::createUpscaler(device, NRI_UPSCALER_TYPE_DLSS_SR);
        else if (metalfxTemp)
            upscaler = nri::createUpscaler(device, NRI_UPSCALER_TYPE_METALFX_TEMPORAL);

        if (upscaler)
        {
            const nri::UpscalerOptimalSettings opt = upscaler.getOptimalSettings(NRI_UPSCALER_MODE_QUALITY, { kOutW, kOutH });
            kRenderW = opt.renderSize.width > 0 ? opt.renderSize.width : kOutW;
            kRenderH = opt.renderSize.height > 0 ? opt.renderSize.height : kOutH;
        }
        std::printf("[StreamlineNRDDemo] Output %ux%u -> Quality render extent %ux%u\n",
                    kOutW, kOutH, kRenderW, kRenderH);

        auto makeStorageTex = [&](uint32_t w, uint32_t h, NriImageFormat fmt)
        {
            return device.createTexture({
                .width = w,
                .height = h,
                .arrayLayers = 1,
                .mipLevels = 1,
                .sampleCount = 1,
                .usage = NRI_TEXTURE_USAGE_STORAGE,
                .format = fmt
            });
        };

        nri::Texture colorIn = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16B16A16_SFLOAT);
        nri::Texture depth = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R32_SFLOAT);
        nri::Texture motionVectors = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16_SFLOAT);
        nri::Texture normalRoughness = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R10G10B10A2_UNORM);
        nri::Texture viewZ = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16_SFLOAT);
        nri::Texture rawSpec = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16B16A16_SFLOAT);
        nri::Texture denoisedSpec = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16B16A16_SFLOAT);
        nri::Texture rawPenumbra = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16_SFLOAT);
        nri::Texture denoisedShadow = makeStorageTex(kRenderW, kRenderH, NRI_FORMAT_R16G16_SFLOAT);
        nri::Texture upscaledOut = makeStorageTex(kOutW, kOutH, NRI_FORMAT_R16G16B16A16_SFLOAT);

        nri::Denoiser denoiser;
        if (nrdAvail)
        {
            denoiser = nri::createDenoiser(device, {
                .width = kRenderW,
                .height = kRenderH,
                .instances = {
                    { 0u, NRI_DENOISER_SIGMA_SHADOW },
                    { 1u, NRI_DENOISER_REBLUR_SPECULAR }
                },
                .queuedFrameNum = 2
            });
        }

        nri::CommandAllocator alloc = device.createCommandAllocator(NRI_COMMAND_BUFFER_RESET_PER_COMMAND_BUFFER, NRI_QUEUE_GRAPHICS);
        nri::CommandBuffer cmd = alloc.allocateCommandBuffer(1);

        // Populate finite, physically valid synthetic inputs so NRD and the upscaler do not process uninitialized GPU memory.
        {
            const uint64_t pixelCount = static_cast<uint64_t>(kRenderW) * kRenderH;
            auto align512 = [](uint64_t v) { return (v + 511ull) & ~511ull; };
            const uint64_t offColor = 0;
            const uint64_t offDepth = align512(offColor + pixelCount * 8ull);
            const uint64_t offMv = align512(offDepth + pixelCount * 4ull);
            const uint64_t offNorm = align512(offMv + pixelCount * 4ull);
            const uint64_t offViewZ = align512(offNorm + pixelCount * 4ull);
            const uint64_t offSpec = align512(offViewZ + pixelCount * 2ull);
            const uint64_t offPen = align512(offSpec + pixelCount * 8ull);
            const uint64_t totalBytes = align512(offPen + pixelCount * 4ull);

            nri::Buffer staging = device.createBuffer({ .size = totalBytes, .usage = NRI_BUFFER_USAGE_STAGING });
            auto* dst = static_cast<uint8_t*>(staging.map(0, totalBytes));
            std::memset(dst, 0, totalBytes);

            auto* pColor = reinterpret_cast<uint16_t*>(dst + offColor);
            auto* pDepth = reinterpret_cast<float*>(dst + offDepth);
            auto* pNorm = reinterpret_cast<uint32_t*>(dst + offNorm);
            auto* pViewZ = reinterpret_cast<uint16_t*>(dst + offViewZ);
            auto* pSpec = reinterpret_cast<uint16_t*>(dst + offSpec);
            auto* pPen = reinterpret_cast<uint16_t*>(dst + offPen);
            // +Y packed normal (0.5, 1.0, 0.5) with 0.5 roughness in R10G10B10A2_UNORM
            const uint32_t packedNorm = (512u) | (1023u << 10) | (512u << 20) | (2u << 30);
            for (uint64_t i = 0; i < pixelCount; ++i)
            {
                pColor[i * 4 + 0] = 0x359Au; // ~0.35
                pColor[i * 4 + 1] = 0x3866u; // ~0.55
                pColor[i * 4 + 2] = 0x3A00u; // 0.75
                pColor[i * 4 + 3] = 0x3C00u; // 1.0
                pDepth[i] = 0.05f;           // reverse-Z depth = near / 2.0
                pNorm[i] = packedNorm;
                pViewZ[i] = 0xC000u;         // -2.0 in FP16
                pSpec[i * 4 + 0] = 0x3666u;  // ~0.4
                pSpec[i * 4 + 1] = 0x3800u;  // 0.5
                pSpec[i * 4 + 2] = 0x38CCu;  // ~0.6
                pSpec[i * 4 + 3] = 0x3800u;  // 0.5 normalized hit dist
                pPen[i * 2 + 0] = 0x3800u;   // 0.5
                pPen[i * 2 + 1] = 0x3C00u;   // 1.0
            }
            staging.unmap();

            const size_t zeroMip = 0;
            cmd.begin(0, true);
            colorIn.recordUpload(cmd.handle(), staging.handle(), offColor, { &zeroMip, 1 });
            depth.recordUpload(cmd.handle(), staging.handle(), offDepth, { &zeroMip, 1 });
            motionVectors.recordUpload(cmd.handle(), staging.handle(), offMv, { &zeroMip, 1 });
            normalRoughness.recordUpload(cmd.handle(), staging.handle(), offNorm, { &zeroMip, 1 });
            viewZ.recordUpload(cmd.handle(), staging.handle(), offViewZ, { &zeroMip, 1 });
            rawSpec.recordUpload(cmd.handle(), staging.handle(), offSpec, { &zeroMip, 1 });
            rawPenumbra.recordUpload(cmd.handle(), staging.handle(), offPen, { &zeroMip, 1 });

            const nri::ResourceState uploaded{ NRI_ACCESS_TRANSFER_WRITE, NRI_STAGE_TRANSFER };
            const nri::ResourceState csRead{ NRI_ACCESS_SHADER_READ, NRI_STAGE_COMPUTE };
            const nri::ResourceState csWrite{ NRI_ACCESS_SHADER_WRITE, NRI_STAGE_COMPUTE };
            const nri::TextureBarrierDesc initBarriers[] = {
                { colorIn.handle(), uploaded, csRead },
                { depth.handle(), uploaded, csRead },
                { motionVectors.handle(), uploaded, csRead },
                { normalRoughness.handle(), uploaded, csRead },
                { viewZ.handle(), uploaded, csRead },
                { rawSpec.handle(), uploaded, csRead },
                { rawPenumbra.handle(), uploaded, csRead },
                { denoisedSpec.handle(), {}, csWrite },
                { denoisedShadow.handle(), {}, csWrite },
                { upscaledOut.handle(), {}, csWrite }
            };
            cmd.resourceBarriers(initBarriers, {});
            cmd.end(0);
            device.submitAndWait(cmd, 0);
        }

        float view[16]{};
        float proj[16]{};
        makeIdentity(view);
        makePerspectiveReverseZ(0.785398f, static_cast<float>(kOutW) / static_cast<float>(kOutH), 0.1f, proj);

        for (uint32_t frame = 0; frame < frameCount && exitCode == 0; ++frame)
        {
            device.beginFrame(frame);
            cmd.begin(0, true);

            if (denoiser)
            {
                nri::DenoiserCommonSettings common{};
                std::memcpy(common.view, view, sizeof(view));
                std::memcpy(common.proj, proj, sizeof(proj));
                std::memcpy(common.prevView, view, sizeof(view));
                std::memcpy(common.prevProj, proj, sizeof(proj));
                common.frameIndex = frame;
                common.resetHistory = (frame == 0);
                denoiser.beginFrame(common);

                nri::DenoiserSigmaSettings sigma{};
                sigma.lightDirection[1] = -1.0f;
                denoiser.setSigmaSettings(0u, sigma);

                nri::DenoiserReblurSettings reblur{};
                denoiser.setReblurSettings(1u, reblur);

                nri::DenoiserResourcesDesc sigmaRes{};
                sigmaRes.inMotionVectors = motionVectors.handle();
                sigmaRes.inNormalRoughness = normalRoughness.handle();
                sigmaRes.inViewZ = viewZ.handle();
                sigmaRes.inPenumbra = rawPenumbra.handle();
                sigmaRes.outShadowTranslucent = denoisedShadow.handle();
                sigmaRes.restoreInitialState = true;
                if (!denoiser.denoise(cmd, 0u, sigmaRes))
                {
                    std::fprintf(stderr, "[StreamlineNRDDemo] NRD SIGMA denoise failed on frame %u\n", frame);
                    exitCode = 1;
                }

                nri::DenoiserResourcesDesc specRes{};
                specRes.inMotionVectors = motionVectors.handle();
                specRes.inNormalRoughness = normalRoughness.handle();
                specRes.inViewZ = viewZ.handle();
                specRes.inSpecRadianceHitDist = rawSpec.handle();
                specRes.outSpecRadianceHitDist = denoisedSpec.handle();
                specRes.restoreInitialState = true;
                if (exitCode == 0 && !denoiser.denoise(cmd, 1u, specRes))
                {
                    std::fprintf(stderr, "[StreamlineNRDDemo] NRD REBLUR denoise failed on frame %u\n", frame);
                    exitCode = 1;
                }
            }

            if (exitCode == 0 && upscaler)
            {
                nri::UpscalerEvaluateDesc evalDesc{};
                evalDesc.inputColor = colorIn.handle();
                evalDesc.outputColor = upscaledOut.handle();
                evalDesc.depth = depth.handle();
                evalDesc.motionVectors = motionVectors.handle();
                std::memcpy(evalDesc.nonJitteredProj, proj, sizeof(proj));
                std::memcpy(evalDesc.view, view, sizeof(view));
                std::memcpy(evalDesc.prevNonJitteredProj, proj, sizeof(proj));
                std::memcpy(evalDesc.prevView, view, sizeof(view));
                evalDesc.cameraUp[1] = 1.0f;
                evalDesc.cameraRight[0] = 1.0f;
                evalDesc.cameraFwd[2] = -1.0f;
                evalDesc.cameraNear = 0.1f;
                evalDesc.cameraFar = 10000.0f;
                evalDesc.cameraFovRad = 0.785398f;
                evalDesc.reset = (frame == 0);
                evalDesc.mode = NRI_UPSCALER_MODE_QUALITY;
                if (!upscaler.evaluate(cmd, evalDesc))
                {
                    std::fprintf(stderr, "[StreamlineNRDDemo] Upscaler evaluation failed on frame %u\n", frame);
                    exitCode = 1;
                }
            }

            cmd.end(0);
            if (exitCode == 0)
                device.submitAndWait(cmd, 0);
        }

        // Read back a 32x32 sample of the produced RGBA16F output to verify finite values (no NaN/Inf).
        if (exitCode == 0 && api != NRI_GRAPHICS_API_NONE && (upscaler || denoiser))
        {
            constexpr uint32_t kProbeSize = 32; // 32 * 8 = 256 bytes/row (matches D3D12 copy pitch alignment)
            const uint64_t probeBytes = static_cast<uint64_t>(kProbeSize) * kProbeSize * 8ull;
            nri::Buffer readback = device.createBuffer({ .size = probeBytes, .usage = NRI_BUFFER_USAGE_READBACK });
            nri::Texture& verifyTex = upscaler ? upscaledOut : denoisedSpec;

            cmd.begin(0, true);
            const nri::TextureBarrierDesc toRead{
                verifyTex.handle(),
                { NRI_ACCESS_SHADER_WRITE, NRI_STAGE_COMPUTE },
                { NRI_ACCESS_TRANSFER_READ, NRI_STAGE_TRANSFER }
            };
            cmd.resourceBarriers({ &toRead, 1 }, {});
            verifyTex.copyToBuffer(cmd.handle(), readback.handle(), 0, 0, kProbeSize, kProbeSize);
            cmd.end(0);
            device.submitAndWait(cmd, 0);

            const auto* words = static_cast<const uint16_t*>(readback.map(0, probeBytes));
            uint32_t nonFinite = 0;
            for (uint32_t i = 0; i < kProbeSize * kProbeSize * 4u; ++i)
                if (!halfIsFinite(words[i]))
                    ++nonFinite;
            readback.unmap();

            if (nonFinite > 0)
            {
                std::fprintf(stderr, "[StreamlineNRDDemo] Output readback contained %u non-finite FP16 channels!\n", nonFinite);
                exitCode = 1;
            }
            else
            {
                std::printf("[StreamlineNRDDemo] Verified %ux%u %s output readback: all channels finite.\n",
                            kProbeSize, kProbeSize, upscaler ? "upscaler" : "denoiser");
            }
        }

        device.waitIdle();
        denoiser.reset();
        upscaler.reset();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[StreamlineNRDDemo] Exception: %s\n", e.what());
        return 1;
    }

    const int errors = g_validationErrors.load(std::memory_order_relaxed);
    if (errors > 0)
    {
        std::fprintf(stderr, "[StreamlineNRDDemo] Failed with %d validation errors\n", errors);
        return 1;
    }

    if (exitCode != 0)
        return exitCode;

    std::printf("[StreamlineNRDDemo] Clean exit.\n");
    return 0;
}
