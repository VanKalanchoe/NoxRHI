struct PushConstants
{
    float time;
    float aspectRatio;
};

struct VSOut
{
    float4 position : SV_Position;
    float3 color    : COLOR0;
};

[shader("vertex")]
VSOut vertMain(uint vertexId : SV_VertexID, uniform PushConstants pc)
{
    static const float2 positions[3] = {
        float2( 0.0,  0.65),
        float2(-0.563, -0.325),
        float2( 0.563, -0.325)
    };
    // Linear RGB colors for linear offscreen -> sRGB swapchain output.
    static const float3 colors[3] = {
        float3(0.95, 0.04, 0.04),
        float3(0.04, 0.92, 0.08),
        float3(0.04, 0.14, 0.95)
    };

    float2 p = positions[vertexId];
    float s = sin(pc.time);
    float c = cos(pc.time);
    float2 rotated = float2(p.x * c - p.y * s, p.x * s + p.y * c);
    rotated.x /= max(pc.aspectRatio, 0.25);

    VSOut outv;
    outv.position = float4(rotated, 0.0, 1.0);
    outv.color = colors[vertexId];
    return outv;
}

[shader("fragment")]
float4 fragMain(VSOut input) : SV_Target
{
    return float4(input.color, 1.0);
}

// --- Pass 2: fullscreen present sampling Pass 1's offscreen render target ---

struct PresentPush
{
    uint imageSlot;
};

struct FullscreenOut
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
FullscreenOut vsFullscreen(uint vertexId : SV_VertexID)
{
    const float2 uv = float2(vertexId & 2, (vertexId << 1) & 2);
    FullscreenOut o;
    o.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

[shader("fragment")]
float4 psPresent(FullscreenOut input, uniform PresentPush pc) : SV_Target
{
    Texture2D tex = Texture2D.Handle(uint2(pc.imageSlot, 0));
    SamplerState linearClamp = SamplerState.Handle(uint2(0, 0));
    return tex.Sample(linearClamp, input.uv);
}
