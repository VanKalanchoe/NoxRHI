#include "NRI/Extensions/NRIWrapperMTL.h"
#include "../../Core/CHandles.h"

#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
#include "../../Core/Metal/DeviceMTL.h"
#include "../../Core/Metal/CommandBufferMTL.h"
#include "../../Core/Metal/TextureMTL.h"
#include "../../Core/Metal/BufferMTL.h"
#include "../../Core/Metal/DescriptorHeapMTL.h"
#include "../../Core/Metal/SwapchainMTL.h"
#include "../../Core/Metal/TimelineSemaphoreMTL.h"
#endif

extern "C" {

NriResult NRI_CALL nriGetDeviceNativeMTL(NriDevice device, NriDeviceNativeMTL* outNative)
{
    if (!device || !device->impl || !outNative)
        return NRI_ERROR_INVALID_ARGUMENT;
    *outNative = {};
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    auto* mtlDev = dynamic_cast<NRI::DeviceMTL*>(device->impl.get());
    if (!mtlDev)
        return NRI_ERROR_UNSUPPORTED;
    outNative->device = mtlDev->getNativeDevice();
    outNative->commandQueue = mtlDev->getNativeQueue();
    outNative->compiler = mtlDev->getNativeCompiler();
    outNative->residencySet = mtlDev->getGlobalResidencySet();
    outNative->primaryMetalLayer = mtlDev->getPrimaryMetalLayer();
    return NRI_SUCCESS;
#else
    return NRI_ERROR_UNSUPPORTED;
#endif
}

void* NRI_CALL nriGetCommandBufferNativeMTL(NriCommandBuffer cmd)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!cmd || !cmd->impl) return nullptr;
    if (auto* mtlCmd = dynamic_cast<NRI::CommandBufferMTL*>(cmd->impl.get()))
        return mtlCmd->getNativeCommandBuffer(0);
#endif
    return nullptr;
}

void* NRI_CALL nriGetRenderEncoderNativeMTL(NriCommandBuffer cmd)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!cmd || !cmd->impl) return nullptr;
    if (auto* mtlCmd = dynamic_cast<NRI::CommandBufferMTL*>(cmd->impl.get()))
        return mtlCmd->getActiveRenderEncoder();
#endif
    return nullptr;
}

void* NRI_CALL nriGetTextureNativeMTL(NriTexture texture)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!texture || !texture->impl) return nullptr;
    if (auto* mtlTex = dynamic_cast<NRI::TextureMTL*>(texture->impl.get()))
        return mtlTex->getNativeTexture();
#endif
    return nullptr;
}

uint32_t NRI_CALL nriGetTextureNativeFormatMTL(NriTexture texture)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!texture || !texture->impl) return 0;
    if (auto* mtlTex = dynamic_cast<NRI::TextureMTL*>(texture->impl.get()))
        return static_cast<uint32_t>(mtlTex->getPixelFormat());
#endif
    return 0;
}

void* NRI_CALL nriGetBufferNativeMTL(NriBuffer buffer)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!buffer || !buffer->impl) return nullptr;
    if (auto* mtlBuf = dynamic_cast<NRI::BufferMTL*>(buffer->impl.get()))
        return mtlBuf->getNativeBuffer();
#endif
    return nullptr;
}

void* NRI_CALL nriGetDescriptorHeapNativeMTL(NriDescriptorHeap heap)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!heap || !heap->impl) return nullptr;
    if (auto* mtlHeap = dynamic_cast<NRI::DescriptorHeapMTL*>(heap->impl.get()))
        return mtlHeap->getNativeBuffer();
#endif
    return nullptr;
}

void* NRI_CALL nriGetSwapchainNativeMTL(NriSwapchain swapchain)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!swapchain || !swapchain->impl) return nullptr;
    if (auto* mtlSwap = dynamic_cast<NRI::SwapchainMTL*>(swapchain->impl.get()))
        return mtlSwap->getNativeLayer();
#endif
    return nullptr;
}

void* NRI_CALL nriGetTimelineSemaphoreNativeMTL(NriTimelineSemaphore semaphore)
{
#if defined(__APPLE__) && defined(NRI_ENABLE_METAL)
    if (!semaphore || !semaphore->impl) return nullptr;
    if (auto* mtlSem = dynamic_cast<NRI::TimelineSemaphoreMTL*>(semaphore->impl.get()))
        return mtlSem->getNativeEvent();
#endif
    return nullptr;
}

} // extern "C"
