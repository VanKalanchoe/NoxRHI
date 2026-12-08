struct PushConstants
{
    float2 center;
    float2 halfSize;
    uint texSlot;
    uint pad0, pad1, pad2;
};

struct VSOut
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOut vertMain(uint vertexId : SV_VertexID, uniform PushConstants pc)
{
    // Two CCW triangles per quad
    static const float2 quadOffsets[6] = {
        float2(-1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0)
    };
    static const float2 quadUVs[6] = {
        float2(0.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(1.0, 0.0)
    };

    VSOut outv;
    outv.position = float4(pc.center + quadOffsets[vertexId] * pc.halfSize, 0.0, 1.0);
    outv.uv = quadUVs[vertexId];
    return outv;
}

[shader("fragment")]
float4 fragMain(VSOut input, uniform PushConstants pc) : SV_Target
{
    // Strictly uniform bindless texture slot per draw across Vulkan, D3D12, and Metal 4.
    Texture2D tex = Texture2D.Handle(uint2(pc.texSlot, 0));
    SamplerState linearSampler = SamplerState.Handle(uint2(0, 0));
    return tex.Sample(linearSampler, input.uv);
}
