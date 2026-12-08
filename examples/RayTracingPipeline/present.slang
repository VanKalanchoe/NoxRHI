// RayTracingPipeline's present: the ray traced image (a storage texture) drawn to the swapchain with one full-screen triangle. A file of
// its own: the ray tracing shaders' module holds ray tracing entry points only.

#include "nox_gpu.slang"

struct PresentPush
{
    uint imageSlot;
};

struct FullscreenOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
FullscreenOut vsFullscreen(uint vertexId : SV_VertexID)
{
    // Counter-clockwise fullscreen triangle in +Y-up NDC; uv (0,0) at the top-left on all APIs.
    const float2 uv = float2(vertexId & 2, (vertexId << 1) & 2);
    FullscreenOut o;
    o.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

[shader("fragment")]
float4 psPresent(FullscreenOut input, uniform PresentPush push) : SV_Target
{
    const float3 hdr = Tex2D(push.imageSlot).Sample(Sampler(1 /* linear clamp */), input.uv).rgb;
    // Reinhard tonemap in linear light; the sRGB swapchain applies the OETF.
    return float4(hdr / (1.0 + hdr), 1.0);
}
