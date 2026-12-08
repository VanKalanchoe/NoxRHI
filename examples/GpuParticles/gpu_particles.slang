// GpuParticles: a compute shader moves the particles in a read-write buffer, a vertex shader pulls them from the same buffer and
// draws each as a camera-facing additive billboard into an RGBA16F HDR target, and a fullscreen pass ACES-tonemaps to the swapchain.
// One source for Vulkan, D3D12, and Metal 4: buffers through nox_gpu.slang's BufferRef / RWBufferRef, no vertex buffers.

#include "nox_gpu.slang"

struct Particle
{
    float4 positionLife; // xyz: position, w: life left (1 -> 0)
    float3 velocity;
    uint seed;           // stored as uint (never bit-cast through float to avoid NaN/FTZ corruption)
};

struct Camera
{
    float4x4 viewProj;
    float4 right; // xyz: the camera's right vector in world space
    float4 up;    // xyz: the camera's up vector
};

// --- simulation ------------------------------------------------------------------------------------------------------------------------

struct SimulatePush
{
    uint64_t particlesRef;
    uint count;
    float time;
    float deltaTime;
    float pad;

    property RWBufferRef<Particle> particles { get { return RWBufferRef<Particle>(particlesRef); } }
};

uint Hash(uint x)
{
    x ^= x >> 16; x *= 0x7FEB352Du;
    x ^= x >> 15; x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

float Random(inout uint state)
{
    state = Hash(state);
    return float(state & 0xFFFFFF) / 16777216.0;
}

float3 Attractor(float time, float phase)
{
    return float3(sin(time * 0.61 + phase) * 1.1, cos(time * 0.83 + phase * 1.7) * 0.6, sin(time * 0.47 + phase * 0.6) * 0.9);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSimulate(uint3 id : SV_DispatchThreadID, uniform SimulatePush pc)
{
    if (id.x >= pc.count)
        return;
    Particle p = pc.particles.Load(id.x);
    float3 position = p.positionLife.xyz;
    float3 velocity = p.velocity;
    float life = p.positionLife.w - pc.deltaTime * 0.12;

    // Substepped semi-implicit integration with exponential damping so low frame rates stay stable.
    const uint steps = max(1u, min(8u, uint(ceil(pc.deltaTime * 60.0))));
    const float dt = pc.deltaTime / float(steps);
    const float damping = exp(-0.35 * dt);
    const float startTime = pc.time - pc.deltaTime;
    for (uint s = 0; s < steps; ++s)
    {
        const float t = startTime + dt * (float(s) + 0.5);
        float3 acceleration = float3(0.0, 0.0, 0.0);
        [unroll]
        for (int i = 0; i < 2; ++i)
        {
            const float3 toAttractor = Attractor(t, float(i) * 3.14159) - position;
            acceleration += toAttractor * (2.0 / (dot(toAttractor, toAttractor) + 0.08));
        }
        acceleration += float3(-position.z, 0.0, position.x) * 0.6 - position * 0.25;
        velocity = (velocity + acceleration * dt) * damping;
        position += velocity * dt;
    }

    if (life <= 0.0)
    {
        // Uniform sphere respawn around one of the attractors (explicit sequential RNG calls).
        uint seed = p.seed ^ Hash(uint(pc.time * 1000.0) + id.x);
        const float u1 = Random(seed);
        const float u2 = Random(seed);
        const float u3 = Random(seed);
        const float u4 = Random(seed);
        const float u5 = Random(seed);
        const float z = u1 * 2.0 - 1.0;
        const float phi = u2 * 6.2831853;
        const float r = sqrt(max(0.0, 1.0 - z * z));
        const float3 direction = float3(r * cos(phi), z, r * sin(phi));
        position = Attractor(pc.time, u3 < 0.5 ? 0.0 : 3.14159) + direction * 0.05;
        velocity = direction * (0.3 + 0.6 * u4);
        life = 0.6 + 0.4 * u5;
        p.seed = seed;
    }
    p.positionLife = float4(position, life);
    p.velocity = velocity;
    pc.particles.Store(id.x, p);
}

// --- drawing -----------------------------------------------------------------------------------------------------------------------------

struct DrawPush
{
    uint64_t particlesRef;
    uint64_t cameraRef;
    float size;
    uint pad;

    property BufferRef<Particle> particles { get { return BufferRef<Particle>(particlesRef); } }
    property BufferRef<Camera> camera { get { return BufferRef<Camera>(cameraRef); } }
};

struct VertexOut
{
    float4 position : SV_Position;
    float2 corner : TEXCOORD0; // -1 .. 1 across the billboard
    float4 color : COLOR0;
};

float3 SpeedColor(float speed)
{
    // slow: deep blue -> fast: orange / white (linear HDR radiance)
    const float t = saturate(speed * 0.45);
    return lerp(float3(0.05, 0.15, 0.9), float3(1.0, 0.45, 0.1), t) + float3(1.0, 1.0, 1.0) * pow(t, 6.0);
}

[shader("vertex")]
VertexOut vsParticle(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID, uniform DrawPush pc)
{
    // Instanced billboard: 6 vertices per particle instance, pulled from the buffer with no vertex buffer.
    const float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };
    const Particle p = pc.particles[instanceId];
    const Camera camera = pc.camera[0];
    const float2 corner = corners[vertexId];
    const float life = saturate(p.positionLife.w);
    const float size = pc.size * (0.4 + 0.6 * life);
    const float3 world = p.positionLife.xyz + (camera.right.xyz * corner.x + camera.up.xyz * corner.y) * size;

    VertexOut o;
    o.position = mul(camera.viewProj, float4(world, 1.0));
    o.corner = corner;
    o.color = float4(SpeedColor(length(p.velocity)), smoothstep(0.0, 0.15, life));
    return o;
}

[shader("fragment")]
float4 psParticle(VertexOut input) : SV_Target
{
    const float falloff = saturate(1.0 - dot(input.corner, input.corner));
    const float intensity = falloff * falloff * input.color.a * 0.35;
    return float4(input.color.rgb * intensity, intensity); // additive HDR
}

// --- present: ACES tonemap from HDR to the sRGB swapchain -------------------------------------------------------------------------------

struct PresentPush
{
    uint hdrSlot;
    float exposure;
};

struct FullscreenOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 Aces(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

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
    const float3 hdr = Tex2D(pc.hdrSlot).Sample(Sampler(1 /* linear clamp */), input.uv).rgb;
    return float4(Aces(hdr * pc.exposure), 1.0);
}
