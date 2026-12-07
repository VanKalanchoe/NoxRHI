#pragma once

#include "../NRI.h"

NRI_EXTERN_C_BEGIN

typedef struct NriDeviceNativeMTL
{
    void* device;            // MTL::Device* / id<MTLDevice>
    void* commandQueue;      // MTL4::CommandQueue* / id<MTL4CommandQueue>
    void* compiler;          // MTL4::Compiler* / id<MTL4Compiler>
    void* residencySet;      // MTL::ResidencySet* / id<MTLResidencySet>
    void* primaryMetalLayer; // CA::MetalLayer* / CAMetalLayer*
} NriDeviceNativeMTL;

NRI_API NriResult NRI_CALL nriGetDeviceNativeMTL(NriDevice device, NriDeviceNativeMTL* outNative);
NRI_API void* NRI_CALL nriGetCommandBufferNativeMTL(NriCommandBuffer cmd);            // MTL4::CommandBuffer*
NRI_API void* NRI_CALL nriGetRenderEncoderNativeMTL(NriCommandBuffer cmd);            // Active MTL4::RenderCommandEncoder* (or NULL)
NRI_API void* NRI_CALL nriGetTextureNativeMTL(NriTexture texture);                    // MTL::Texture*
NRI_API uint32_t NRI_CALL nriGetTextureNativeFormatMTL(NriTexture texture);           // MTL::PixelFormat
NRI_API void* NRI_CALL nriGetBufferNativeMTL(NriBuffer buffer);                       // MTL::Buffer*
NRI_API void* NRI_CALL nriGetDescriptorHeapNativeMTL(NriDescriptorHeap heap);         // MTL::Buffer* (argument buffer)
NRI_API void* NRI_CALL nriGetSwapchainNativeMTL(NriSwapchain swapchain);              // CA::MetalLayer*
NRI_API void* NRI_CALL nriGetTimelineSemaphoreNativeMTL(NriTimelineSemaphore semaphore); // MTL::SharedEvent*

NRI_EXTERN_C_END
