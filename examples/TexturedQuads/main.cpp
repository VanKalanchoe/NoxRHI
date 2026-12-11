#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <NRIHPP/NRI.hpp>
#include <NRIHPP/NRIExtensions.hpp>
#include <NRIRenderGraph/RenderGraph.h>

#include "../Common/ExampleWindow.h"

static std::atomic<int> g_validationErrors{ 0 };

static void NRI_CALL onNriLog(NriLogLevel level, const char* message, void* userData)
{
    (void)userData;
    const char* tag = level == NRI_LOG_ERROR ? "ERROR" : level == NRI_LOG_WARN ? "WARN" : "INFO";
    std::fprintf(stderr, "[TexturedQuads][%s] %s\n", tag, message);
    if (level == NRI_LOG_ERROR)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void onRgLog(nri::RGLogLevel level, std::string_view message, void* userData)
{
    (void)userData;
    const char* tag = level == nri::RGLogLevel::Error ? "ERROR" : level == nri::RGLogLevel::Warn ? "WARN" : "INFO";
    std::fprintf(stderr, "[TexturedQuads][RG][%s] %.*s\n", tag, static_cast<int>(message.size()), message.data());
    if (level == nri::RGLogLevel::Error)
        g_validationErrors.fetch_add(1, std::memory_order_relaxed);
}

static void applyBaselineDynamicState(nri::CommandBuffer& cmd)
{
    cmd.setVertexInput();
    cmd.setPrimitiveTopology(NRI_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    cmd.setPrimitiveRestartEnable(false);
    cmd.setRasterizerDiscardEnable(false);
    cmd.setPolygonMode(NRI_POLYGON_MODE_FILL);
    cmd.setCullMode(NRI_CULL_MODE_NONE);
    cmd.setFrontFace(NRI_FRONT_FACE_COUNTER_CLOCKWISE);
    cmd.setDepthBiasEnable(false);
    cmd.setDepthClampEnable(false);
    cmd.setLineWidth(1.0f);

    cmd.setRasterizationSamples(1);
    cmd.setSampleMask(1, 0xFFFFFFFFu);
    cmd.setAlphaToCoverageEnable(false);
    cmd.setAlphaToOneEnable(false);

    cmd.setDepthTestEnable(false);
    cmd.setDepthWriteEnable(false);
    cmd.setDepthCompareOp(NRI_COMPARE_ALWAYS);
    cmd.setDepthBoundsTestEnable(false);
    cmd.setStencilTestEnable(false);

    const nri::ColorBlendEquation blendEq{
        .srcColorBlendFactor = NRI_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = NRI_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = NRI_BLEND_OP_ADD,
        .srcAlphaBlendFactor = NRI_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = NRI_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp = NRI_BLEND_OP_ADD
    };
    cmd.setColorBlendEnable(0, true);
    cmd.setColorBlendEquation(0, blendEq);
    cmd.setColorWriteMask(0, nri::ColorComponent::All);
    cmd.setLogicOpEnable(false);
}

static std::filesystem::path resolveAssetPath(const std::filesystem::path& relPath)
{
    if (std::filesystem::exists(relPath))
        return relPath;
    if (const char* basePath = SDL_GetBasePath())
    {
        auto candidate = std::filesystem::path(basePath) / relPath;
        if (std::filesystem::exists(candidate))
            return candidate;
    }
    return relPath;
}

namespace
{
    constexpr uint32_t kFramesInFlight = 2;

    struct PushConstants
    {
        float center[2]{};
        float halfSize[2]{};
        uint32_t texSlot = 0;
        uint32_t pad[3]{};
    };

    struct AppState
    {
        nox::Window window;
        int width = 1024;
        int height = 768;
        int maxFrames = -1;
        bool vsync = false;
        bool resizeTest = false;
        bool needsResize = false;
        uint32_t frameNumber = 0;
        bool failed = false;
        float elapsedTime = 0.0f;
        std::chrono::steady_clock::time_point lastFrameTime = std::chrono::steady_clock::now();

        nri::Device device;
        nri::Swapchain swapchain;
        nri::DescriptorHeap resourceHeap;
        nri::DescriptorHeap samplerHeap;
        nri::ShaderCompiler compiler;
        nri::Pipeline quadPipeline;
        std::vector<nri::Texture> textures;
        std::array<uint32_t, 4> textureSlots{};
        std::array<float, 4> textureAspects{ 1.0f, 1.0f, 1.0f, 1.0f };
        nri::RenderGraph renderGraph;
    };
}

static void loadAndUploadTextures(AppState& state)
{
    static constexpr const char* kTextureFiles[4] = {
        "assets/textures/Checkerboard.png",
        "assets/textures/ChernoLogo.png",
        "assets/textures/Pacmanface.png",
        "assets/textures/viking_room.png"
    };

    auto srgbToLin = [](uint8_t c) -> float {
        const float s = c / 255.0f;
        return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
    };
    auto linToSrgb = [](float l) -> uint8_t {
        const float c = std::clamp(l, 0.0f, 1.0f);
        const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
        return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
    };

    struct LoadedImage
    {
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t mipLevels = 1;
        std::vector<std::vector<uint8_t>> mips;
        std::vector<size_t> mipRelOffsets;
        uint64_t stagingOffset = 0;
    };

    std::array<LoadedImage, 4> images{};
    uint64_t totalStagingBytes = 0;

    for (size_t i = 0; i < 4; ++i)
    {
        const std::filesystem::path imgPath = resolveAssetPath(kTextureFiles[i]);
        int w = 0, h = 0, channels = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load(imgPath.string().c_str(), &w, &h, &channels, 4), &stbi_image_free);
        if (!pixels || w <= 0 || h <= 0)
            throw std::runtime_error("Failed to load texture via stbi_load: " + imgPath.string());

        images[i].w = static_cast<uint32_t>(w);
        images[i].h = static_cast<uint32_t>(h);
        state.textureAspects[i] = static_cast<float>(w) / static_cast<float>(h);

        uint32_t mips = 1;
        for (uint32_t d = std::max(images[i].w, images[i].h); d > 1; d >>= 1)
            ++mips;
        images[i].mipLevels = mips;
        images[i].mips.resize(mips);
        images[i].mipRelOffsets.resize(mips);

        const size_t baseBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
        images[i].mips[0].assign(pixels.get(), pixels.get() + baseBytes);

        // Generate a full linear-space box-filtered mip chain so high-frequency textures like Checkerboard.png don't shimmer.
        uint32_t curW = images[i].w, curH = images[i].h;
        for (uint32_t m = 1; m < mips; ++m)
        {
            const uint32_t nextW = std::max(1u, curW >> 1);
            const uint32_t nextH = std::max(1u, curH >> 1);
            images[i].mips[m].resize(static_cast<size_t>(nextW) * nextH * 4u);
            const uint8_t* src = images[i].mips[m - 1].data();
            uint8_t* dst = images[i].mips[m].data();
            for (uint32_t y = 0; y < nextH; ++y)
                for (uint32_t x = 0; x < nextW; ++x)
                {
                    float r = 0, g = 0, b = 0, a = 0;
                    for (uint32_t dy = 0; dy < 2; ++dy)
                        for (uint32_t dx = 0; dx < 2; ++dx)
                        {
                            const uint32_t sx = std::min(curW - 1, x * 2 + dx);
                            const uint32_t sy = std::min(curH - 1, y * 2 + dy);
                            const uint8_t* p = src + (static_cast<size_t>(sy) * curW + sx) * 4u;
                            r += srgbToLin(p[0]);
                            g += srgbToLin(p[1]);
                            b += srgbToLin(p[2]);
                            a += p[3] / 255.0f;
                        }
                    uint8_t* o = dst + (static_cast<size_t>(y) * nextW + x) * 4u;
                    o[0] = linToSrgb(r * 0.25f);
                    o[1] = linToSrgb(g * 0.25f);
                    o[2] = linToSrgb(b * 0.25f);
                    o[3] = static_cast<uint8_t>(std::clamp(std::lround(a * 0.25f * 255.0f), 0l, 255l));
                }
            curW = nextW;
            curH = nextH;
        }

        // Align staging offsets to 512 bytes for D3D12 placement compatibility.
        totalStagingBytes = (totalStagingBytes + 511ull) & ~511ull;
        images[i].stagingOffset = totalStagingBytes;
        size_t rel = 0;
        for (uint32_t m = 0; m < mips; ++m)
        {
            rel = (rel + 511u) & ~size_t(511u);
            images[i].mipRelOffsets[m] = rel;
            rel += images[i].mips[m].size();
        }
        totalStagingBytes += rel;
    }

    nri::Buffer staging = state.device.createBuffer({
        .size = totalStagingBytes,
        .usage = NRI_BUFFER_USAGE_STAGING
    });
    auto* mapped = static_cast<uint8_t*>(staging.map(0, totalStagingBytes));
    for (const auto& img : images)
        for (uint32_t m = 0; m < img.mipLevels; ++m)
            std::memcpy(mapped + img.stagingOffset + img.mipRelOffsets[m], img.mips[m].data(), img.mips[m].size());
    staging.unmap();

    nri::CommandAllocator uploadAlloc = state.device.createCommandAllocator(
        NRI_COMMAND_BUFFER_RESET_WITH_ALLOCATOR, NRI_QUEUE_GRAPHICS);
    nri::CommandBuffer uploadCmd = uploadAlloc.allocateCommandBuffer(1);
    uploadCmd.begin(0, true);

    state.textures.reserve(4);
    std::vector<nri::TextureBarrierDesc> postBarriers;
    postBarriers.reserve(4);
    for (size_t i = 0; i < 4; ++i)
    {
        nri::Texture tex = state.device.createTexture({
            .width = images[i].w,
            .height = images[i].h,
            .arrayLayers = 1,
            .mipLevels = images[i].mipLevels,
            .sampleCount = 1,
            .usage = NRI_TEXTURE_USAGE_SHADER_RESOURCE,
            .format = NRI_FORMAT_SRGBA8,
            .sharedAcrossQueues = true
        });
        tex.recordUpload(uploadCmd.handle(), staging.handle(), images[i].stagingOffset, images[i].mipRelOffsets);
        postBarriers.push_back({
            tex.handle(),
            { NRI_ACCESS_TRANSFER_WRITE, NRI_STAGE_TRANSFER },
            { NRI_ACCESS_SHADER_READ, NRI_STAGE_FRAGMENT }
        });
        state.resourceHeap.registerTexture(tex);
        state.textureSlots[i] = tex.getDescriptorSlot();
        std::printf("[TexturedQuads] Loaded %s (%ux%u, %u mips) -> descriptor slot %u\n",
                    kTextureFiles[i], images[i].w, images[i].h, images[i].mipLevels, state.textureSlots[i]);
        state.textures.push_back(std::move(tex));
    }

    uploadCmd.resourceBarriers(postBarriers, {});
    uploadCmd.end(0);
    state.device.submitAndWait(uploadCmd, 0);
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv)
{
    auto state = std::make_unique<AppState>();
    NriGraphicsAPI api = nox::DefaultGraphicsAPI();
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            state->maxFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--resize-test") == 0)
            state->resizeTest = true;
        else if (std::strcmp(argv[i], "--vsync") == 0)
            state->vsync = true;
        else if (std::strcmp(argv[i], "--none") == 0)
            api = NRI_GRAPHICS_API_NONE;
        else if (std::strcmp(argv[i], "--vk") == 0 || std::strcmp(argv[i], "--vulkan") == 0)
            api = NRI_GRAPHICS_API_VULKAN;
        else if (std::strcmp(argv[i], "--dx12") == 0 || std::strcmp(argv[i], "--d3d12") == 0)
            api = NRI_GRAPHICS_API_D3D12;
        else if (std::strcmp(argv[i], "--metal") == 0 || std::strcmp(argv[i], "--mtl") == 0)
            api = NRI_GRAPHICS_API_METAL;
    }

    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    if (!state->window.Create("NoxRHI TexturedQuads (DescriptorHeap + Bindless Textures)", state->width, state->height, api))
        return SDL_APP_FAILURE;
    state->width = state->window.PixelWidth();
    state->height = state->window.PixelHeight();

    try
    {
#ifndef NDEBUG
        constexpr bool kEnableValidation = true;
#else
        constexpr bool kEnableValidation = false;
#endif
        nri::DeviceDesc devDesc{};
        devDesc.api = api;
        devDesc.window = state->window.NativeHandle();
        devDesc.enableValidation = kEnableValidation;
        devDesc.shaderCacheDir = "shader_cache_textured_quads";
        devDesc.logCallback = onNriLog;

        state->device = nri::createDevice(devDesc);
        state->swapchain = nri::createSwapchain(state->device, {
            static_cast<uint32_t>(state->width),
            static_cast<uint32_t>(state->height),
            state->vsync
        });

        state->resourceHeap = state->device.createDescriptorHeap({
            .type = NRI_DESCRIPTOR_HEAP_RESOURCE,
            .maxBufferDescriptors = 64,
            .maxImageDescriptors = 64
        });

        nri::SamplerDesc defaultSampler{};
        defaultSampler.magFilter = NRI_FILTER_LINEAR;
        defaultSampler.minFilter = NRI_FILTER_LINEAR;
        defaultSampler.addressModeU = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.addressModeV = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.addressModeW = NRI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
        defaultSampler.maxLod = 1000.0f;
        state->samplerHeap = state->device.createDescriptorHeap({
            .type = NRI_DESCRIPTOR_HEAP_SAMPLER,
            .maxSamplerDescriptors = 8,
            .samplers = { defaultSampler }
        });

        loadAndUploadTextures(*state);

        if (api != NRI_GRAPHICS_API_NONE)
        {
            state->compiler = nri::createSlangCompiler();
            state->compiler.setTargetAPI(api);
        }

        const std::string shaderPath = resolveAssetPath("textured_quads.slang").string();
        state->quadPipeline = state->device.createPipeline({
            .type = NRI_PIPELINE_GRAPHICS,
            .shaders = {
                { NRI_SHADER_STAGE_VERTEX, "vertMain", shaderPath },
                { NRI_SHADER_STAGE_FRAGMENT, "fragMain", shaderPath }
            },
            .colorFormats = { NRI_FORMAT_SURFACE },
            .buildNow = true
        }, state->compiler.handle());
        state->device.finishPipelineBuilds();
        state->quadPipeline.requireBuilt();

        state->renderGraph.SetLogCallback(onRgLog);
        state->renderGraph.SetValidationEnabled(kEnableValidation);
        state->renderGraph.Initialize(state->device, state->resourceHeap, kFramesInFlight);

        AppState* rawState = state.get();
        state->renderGraph.SetCommandBufferSetup([rawState](nri::CommandBuffer& cmd, nri::QueueType queue)
        {
            cmd.bindDescriptorHeaps(&rawState->resourceHeap, &rawState->samplerHeap);
            if (queue == NRI_QUEUE_GRAPHICS)
                applyBaselineDynamicState(cmd);
        });
        state->lastFrameTime = std::chrono::steady_clock::now();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[TexturedQuads] Init Exception: %s\n", e.what());
        state->failed = true;
        *appstate = state.release();
        return SDL_APP_FAILURE;
    }

    *appstate = state.release();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event)
{
    auto* state = static_cast<AppState*>(appstate);
    if (event->type == SDL_EVENT_QUIT)
        return SDL_APP_SUCCESS;
    if (event->type == SDL_EVENT_WINDOW_RESIZED || event->type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || event->type == SDL_EVENT_WINDOW_RESTORED)
    {
        state->window.GetPixelSize(state->width, state->height);
        state->needsResize = true;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate)
{
    auto* state = static_cast<AppState*>(appstate);
    if (state->maxFrames >= 0 && static_cast<int>(state->frameNumber) >= state->maxFrames)
        return g_validationErrors.load(std::memory_order_relaxed) > 0 ? SDL_APP_FAILURE : SDL_APP_SUCCESS;

    try
    {
        if (state->resizeTest && state->frameNumber == 4)
        {
            state->window.SetLogicalSize(1280, 800);
            state->width = state->window.PixelWidth();
            state->height = state->window.PixelHeight();
            state->needsResize = true;
        }

        if (state->window.IsMinimized() || state->width <= 0 || state->height <= 0)
        {
            SDL_Delay(16);
            state->lastFrameTime = std::chrono::steady_clock::now();
            return SDL_APP_CONTINUE;
        }

        if (state->needsResize)
        {
            state->window.GetPixelSize(state->width, state->height);
            if (state->width <= 0 || state->height <= 0)
            {
                SDL_Delay(16);
                state->lastFrameTime = std::chrono::steady_clock::now();
                return SDL_APP_CONTINUE;
            }
            state->device.waitIdle();
            state->renderGraph.ReleaseResources();
            state->swapchain.reset();
            state->swapchain = nri::createSwapchain(state->device, {
                static_cast<uint32_t>(state->width),
                static_cast<uint32_t>(state->height),
                state->vsync
            });
            state->needsResize = false;
        }

        const nri::Extent2D extent = state->swapchain.getExtent();
        if (extent.width == 0 || extent.height == 0)
        {
            state->needsResize = true;
            SDL_Delay(16);
            state->lastFrameTime = std::chrono::steady_clock::now();
            return SDL_APP_CONTINUE;
        }

        const uint32_t frameSlot = state->frameNumber % kFramesInFlight;
        uint32_t imageIndex = 0;
        if (state->swapchain.acquireNextImage(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
        {
            state->needsResize = true;
            return SDL_APP_CONTINUE;
        }

        const auto now = std::chrono::steady_clock::now();
        const float dt = state->frameNumber == 0 ? 0.0f : std::min(std::chrono::duration<float>(now - state->lastFrameTime).count(), 0.1f);
        state->lastFrameTime = now;
        state->elapsedTime += dt;

        state->device.beginFrame(state->frameNumber);
        state->renderGraph.Reset({ state->frameNumber, extent, extent });

        const float timeSec = state->elapsedTime;
        const float winAspect = extent.height > 0 ? static_cast<float>(extent.width) / static_cast<float>(extent.height) : 1.0f;

        state->renderGraph.AddPass("DrawTexturedQuads", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b)
            {
                b.SwapchainTarget(state->swapchain, imageIndex, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_STORE, { 0.015f, 0.018f, 0.028f, 1.0f });
                b.SetRenderArea(extent, nri::RGViewport::FlippedY);
            },
            [state, timeSec, winAspect](nri::RGPassContext& ctx)
            {
                nri::CommandBuffer& cmd = ctx.Cmd();
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, state->quadPipeline);
                static constexpr float kCenters[4][2] = {
                    { -0.48f,  0.48f }, {  0.48f,  0.48f },
                    { -0.48f, -0.48f }, {  0.48f, -0.48f }
                };
                const uint32_t imgOffset = state->resourceHeap.getImageHeapIndexOffset();
                // Draw each quad with a uniform bindless texture slot and aspect-fitted bounds (never overlaps in portrait or landscape).
                for (size_t i = 0; i < 4; ++i)
                {
                    float halfY = 0.38f;
                    float halfX = halfY * state->textureAspects[i] / std::max(winAspect, 0.25f);
                    if (halfX > 0.40f)
                    {
                        const float s = 0.40f / halfX;
                        halfX *= s;
                        halfY *= s;
                    }
                    const float pulse = 1.0f + 0.05f * std::sin(timeSec * 2.0f + static_cast<float>(i) * 1.5707963f);
                    PushConstants pc{};
                    pc.center[0] = kCenters[i][0];
                    pc.center[1] = kCenters[i][1];
                    pc.halfSize[0] = halfX * pulse;
                    pc.halfSize[1] = halfY * pulse;
                    pc.texSlot = imgOffset + state->textureSlots[i];
                    cmd.pushData(&pc, sizeof(pc));
                    cmd.draw(6, 1, 0, 0);
                }
            });

        state->renderGraph.Compile();
        const auto submissions = state->renderGraph.Execute(frameSlot);
        for (size_t s = 0; s < submissions.size(); ++s)
        {
            const auto& sub = submissions[s];
            if (s + 1 == submissions.size())
                state->device.submitCommandBuffers(sub.CommandBuffers, state->swapchain.handle(), frameSlot, imageIndex, sub.Waits);
            else
                state->device.submit(sub.Queue, sub.CommandBuffers, sub.Waits, sub.Signals);
        }

        if (state->swapchain.present(frameSlot, imageIndex) == NRI_FRAME_RESULT_RESIZE_REQUIRED)
            state->needsResize = true;

        ++state->frameNumber;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[TexturedQuads] Exception: %s\n", e.what());
        state->failed = true;
        return SDL_APP_FAILURE;
    }

    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result)
{
    auto* state = static_cast<AppState*>(appstate);
    if (state)
    {
        if (state->device.handle())
        {
            state->device.waitIdle();
            state->renderGraph.ReleaseResources();
        }
        state->textures.clear();
        state->quadPipeline.reset();
        state->compiler.reset();
        state->samplerHeap.reset();
        state->resourceHeap.reset();
        state->swapchain.reset();
        state->device.reset();
        state->window.Destroy();

        const int errors = g_validationErrors.load(std::memory_order_relaxed);
        const bool hadFailure = state->failed || result == SDL_APP_FAILURE || errors > 0;
        delete state;
        if (hadFailure)
        {
            std::fprintf(stderr, "[TexturedQuads] Failed with %d validation/NRI errors\n", errors);
            return;
        }
    }
    else if (result == SDL_APP_FAILURE)
    {
        std::fprintf(stderr, "[TexturedQuads] Failed during initialization.\n");
        return;
    }
    std::printf("[TexturedQuads] Clean exit.\n");
}
