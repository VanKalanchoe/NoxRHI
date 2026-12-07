// nox_gpu.slang -- one shader source for Vulkan, Direct3D 12, and Metal 4 with NoxRHI.
//
// NoxRHI's Slang compiler defines NOX_VULKAN for SPIR-V, NOX_DX12 for DXIL, and NOX_METAL for MSL. Everything that differs between
// the backends is in this file, so a shader that includes it has no #ifdefs of its own:
//
//   buffers   Vulkan and Metal reach them by 64-bit GPU address (pointers); D3D12 reaches them through bindless descriptors
//             (ByteAddressBuffer / RWByteAddressBuffer handles). BufferRef<T> / RWBufferRef<T> hold either, in 64 bits.
//   TLAS      by address on Vulkan, by descriptor slot on D3D12 and Metal (registerAccelerationStructure): LoadTlas.
//   textures  bindless handles on Vulkan/D3D12, Tier 2 Argument Buffer slots on Metal: Tex2D, RWTex2D, Sampler.
//   8-bit     DXIL has no 8-bit types: read bytes out of 32-bit words with LoadByte (the same code on all backends).
//   non-uniform texture indices: SampleNonUniform.
//
// Struct layout: Vulkan uses scalar layout (NoxRHI forces it), D3D12's ByteAddressBuffer.Load<T> uses C-like layout -- the same for
// structs of 32-bit scalars and vectors. Keep 64-bit members 8-byte aligned and use float4 rather than float3 in arrays of structs;
// ShaderCompat's csStructLayout checks a struct read through BufferRef on both APIs.

// PUSH DATA: keep BufferRef / RWBufferRef (and every other struct) out of push structs. On D3D12, push data is a constant buffer
// (root constants) with HLSL packing: a struct member starts a new 16-byte row, and so does the member after it -- while Vulkan (scalar
// layout) packs them tightly, so the two APIs would read different bytes. Store the reference as a plain uint64_t and expose the typed
// reference with a property, which costs no space:
//
//     struct DrawPush
//     {
//         uint64_t particlesRef;
//         property BufferRef<Particle> particles { get { return BufferRef<Particle>(particlesRef); } }
//     };
//
// Scalars and vectors in push data follow the same rule as constant buffers: a vector must not cross a 16-byte boundary on D3D12.

#ifdef NOX_METAL
// Metal 4 bindless argument tables (Tier 2 Argument Buffers):
//   buffer(0) = g_NoxResourceHeap (MTLResourceID arrays for sampled textures, storage textures, and TLAS)
//   buffer(1) = g_NoxSamplerHeap  (MTLResourceID array for samplers)
//   buffer(2) = EntryPointParams  (push data)
struct NoxMetalResourceHeap
{
    Texture2D<float4> textures[4096];
    RWTexture2D<float4> rwTextures[4096];
    RWTexture2D<int> rwTexturesInt[4096];
    RaytracingAccelerationStructure tlases[64];
    // Extended bindless texture views (must match DescriptorHeapMTL::ResourceHeapLayout):
    TextureCube<float4> texturesCube[4096];
    Texture2DArray<float4> textures2DArray[4096];
    Texture3D<float4> textures3D[4096];
    Texture2D<float> texturesFloat[4096];
    Texture2D<float2> texturesFloat2[4096];
    Texture2D<uint2> texturesUint2[4096];
    Texture2D<uint4> texturesUint4[4096];
    Texture2D<int4> texturesInt4[4096];
    RWTexture2D<float> rwTexturesFloat[4096];
    RWTexture2D<float2> rwTexturesFloat2[4096];
    RWTexture2D<uint2> rwTexturesUint2[4096];
    RWTexture2D<uint4> rwTexturesUint4[4096];
    RWTexture2DArray<float4> rwTextures2DArray[4096];
    RWTexture2DArray<float> rwTextures2DArrayFloat[4096];
    RWTexture3D<float4> rwTextures3D[4096];
};

struct NoxMetalSamplerHeap
{
    SamplerState samplers[256];
};

ParameterBlock<NoxMetalResourceHeap> g_NoxResourceHeap;
ParameterBlock<NoxMetalSamplerHeap> g_NoxSamplerHeap;
#endif

// A read-only buffer of T (D3D12: an SRV from registerBuffer; Vulkan/Metal: 64-bit GPU address).
struct BufferRef<T>
{
    uint64_t handle;

    __init(uint64_t h) { handle = h; }

    T Load(uint index)
    {
#if defined(NOX_VULKAN) || defined(NOX_METAL)
        return ((T*)handle)[index];
#else
        return ByteAddressBuffer.Handle(uint2(uint(handle), 0)).Load<T>(index * sizeof(T));
#endif
    }

    __subscript(uint index)->T { get { return Load(index); } }
};

// A read-write buffer of T (D3D12: a UAV from registerStorageBuffer; Vulkan/Metal: 64-bit GPU address).
struct RWBufferRef<T>
{
    uint64_t handle;

    __init(uint64_t h) { handle = h; }

    T Load(uint index)
    {
#if defined(NOX_VULKAN) || defined(NOX_METAL)
        return ((T*)handle)[index];
#else
        return RWByteAddressBuffer.Handle(uint2(uint(handle), 0)).Load<T>(index * sizeof(T));
#endif
    }

    void Store(uint index, T value)
    {
#if defined(NOX_VULKAN) || defined(NOX_METAL)
        ((T*)handle)[index] = value;
#else
        RWByteAddressBuffer.Handle(uint2(uint(handle), 0)).Store<T>(index * sizeof(T), value);
#endif
    }
};

// Atomics on a uint buffer (counters, append lists).
uint AtomicAdd(RWBufferRef<uint> buffer, uint index, uint value)
{
    uint previous = 0;
#if defined(NOX_VULKAN) || defined(NOX_METAL)
    InterlockedAdd(((uint*)buffer.handle)[index], value, previous);
#else
    RWByteAddressBuffer.Handle(uint2(uint(buffer.handle), 0)).InterlockedAdd(index * 4, value, previous);
#endif
    return previous;
}

// Writes `value` at [index] if it holds `compare`; returns what it held (claims a slot once, e.g. the first error report).
uint AtomicCompareExchange(RWBufferRef<uint> buffer, uint index, uint compare, uint value)
{
    uint previous = 0;
#if defined(NOX_VULKAN) || defined(NOX_METAL)
    InterlockedCompareExchange(((uint*)buffer.handle)[index], compare, value, previous);
#else
    RWByteAddressBuffer.Handle(uint2(uint(buffer.handle), 0)).InterlockedCompareExchange(index * 4, compare, value, previous);
#endif
    return previous;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// GPU checks: catch an out-of-range index before it faults the GPU. On Vulkan a buffer reference is a raw device address, so a bad index
// loses the device with no message; D3D12 reads through bounds-checked descriptors and returns 0, so the same bug looks fine there.
//   NOX_CHECK(condition, a, b)  -- when `condition` is false: counts a failure and reports the first one's line and the values a, b.
//   NoxIndex(index, count)      -- `index` when it is below `count`, else 0 (reported with index and count): the read stays in range.
// Both compile to nothing / to `index` unless the compiler defines NOX_SHADER_CHECKS (the examples: --shader-checks; any app:
// nriShaderCompilerSetDefine("NOX_SHADER_CHECKS", "1") plus NOX_CHECKS_SLOT). The report is an R32_SINT storage texture in the resource
// heap's image range at slot NOX_CHECKS_SLOT -- [0] failures, [1] first failure's line, [2] / [3] its values -- read back by the host.
#ifdef NOX_SHADER_CHECKS
#ifndef NOX_CHECKS_SLOT
#error NOX_SHADER_CHECKS needs NOX_CHECKS_SLOT: the image slot of the report texture
#endif
void NoxCheckFailed(uint line, uint a, uint b)
{
#ifdef NOX_METAL
    RWTexture2D<int> report = g_NoxResourceHeap.rwTexturesInt[NOX_CHECKS_SLOT];
#else
    RWTexture2D<int> report = RWTexture2D<int>.Handle(uint2(NOX_CHECKS_SLOT, 0));
#endif
    int previous;
    InterlockedAdd(report[uint2(0, 0)], 1, previous);
    int first;
    InterlockedCompareExchange(report[uint2(1, 0)], 0, int(line), first);
    if (first == 0)
    {
        report[uint2(2, 0)] = int(a);
        report[uint2(3, 0)] = int(b);
    }
}

uint NoxCheckedIndex(uint index, uint count, uint line)
{
    if (index < count)
        return index;
    NoxCheckFailed(line, index, count);
    return 0;
}

#define NOX_CHECK(condition, a, b) do { if (!(condition)) NoxCheckFailed(__LINE__, uint(a), uint(b)); } while (false)
#define NoxIndex(index, count) NoxCheckedIndex(uint(index), uint(count), __LINE__)
#else
#define NOX_CHECK(condition, a, b) do { } while (false)
#define NoxIndex(index, count) (index)
#endif

// One byte of a buffer of packed bytes (DXIL has no uint8_t: four bytes per word, little-endian, as the CPU wrote them).
uint LoadByte(BufferRef<uint> words, uint byteIndex)
{
    return (words.Load(byteIndex >> 2) >> ((byteIndex & 3) * 8)) & 0xFF;
}

// The top-level acceleration structure for ray queries.
RaytracingAccelerationStructure LoadTlas(uint64_t handle)
{
#ifdef NOX_VULKAN
    return RaytracingAccelerationStructure(handle);
#elif defined(NOX_METAL)
    return g_NoxResourceHeap.tlases[uint(handle)];
#else
    return RaytracingAccelerationStructure.Handle(uint2(uint(handle), 0));
#endif
}

// Matrices: plain float4x4 and mul(M, v), in buffers and push data alike. NoxRHI compiles with Slang's column-major matrix layout (HLSL's
// own default, what NVIDIA's NRD sample relies on), so a float4x4 is four columns in memory on both APIs -- the C++ side writes
// column-major matrices (glm, NVIDIA's MathLib, ExampleMath.h's Mat4). ShaderCompat's csMatrix and csStructLayout check it.

// Samples a texture whose slot may differ between the lanes of a wave (per-instance or per-pixel material textures).
//   D3D12: NonUniformResourceIndex reaches DXIL (CreateHandleFromHeap's nonUniformIndex flag).
//   Vulkan: Slang (checked with 2026.14.1 and 2026.22.1) emits no NonUniform decoration for an index into VK_EXT_descriptor_heap's heap,
//   so a non-uniform index is not legal there. Until it does, the lanes are served one slot at a time (scalarization): every pass of
//   the loop takes the slot of the first active lane, so each heap index is uniform across the wave. Gradients are taken before the
//   loop, because implicit derivatives are undefined in divergent control flow.
float4 SampleNonUniform(uint slot, SamplerState samplerState, float2 uv)
{
#ifdef NOX_VULKAN
    const float2 dx = ddx(uv), dy = ddy(uv);
    float4 result = float4(0.0, 0.0, 0.0, 0.0);
    for (;;)
    {
        const uint first = WaveReadLaneFirst(slot);
        if (first == slot)
        {
            result = Texture2D.Handle(uint2(first, 0)).SampleGrad(samplerState, uv, dx, dy);
            break;
        }
    }
    return result;
#elif defined(NOX_METAL)
    return g_NoxResourceHeap.textures[slot].Sample(samplerState, uv);
#else
    return Texture2D.Handle(uint2(NonUniformResourceIndex(slot), 0)).Sample(samplerState, uv);
#endif
}

// Bindless textures and samplers: the same on all APIs. `slot` is the texture's descriptor slot plus the heap's image offset
// (DescriptorHeap::getImageHeapIndexOffset, added on the host); storage slots come from registerStorageTextureMip.
#ifdef NOX_METAL
Texture2D Tex2D(uint slot) { return g_NoxResourceHeap.textures[slot]; }
Texture2D<float> Tex2DFloat(uint slot) { return g_NoxResourceHeap.texturesFloat[slot]; }
Texture2D<float2> Tex2DFloat2(uint slot) { return g_NoxResourceHeap.texturesFloat2[slot]; }
Texture2D<uint2> Tex2DUint2(uint slot) { return g_NoxResourceHeap.texturesUint2[slot]; }
Texture2D<uint4> Tex2DUint4(uint slot) { return g_NoxResourceHeap.texturesUint4[slot]; }
Texture2D<int4> Tex2DInt4(uint slot) { return g_NoxResourceHeap.texturesInt4[slot]; }
TextureCube TexCube(uint slot) { return g_NoxResourceHeap.texturesCube[slot]; }
Texture2DArray Tex2DArray(uint slot) { return g_NoxResourceHeap.textures2DArray[slot]; }
Texture3D Tex3D(uint slot) { return g_NoxResourceHeap.textures3D[slot]; }
RWTexture2D<float4> RWTex2D(uint slot) { return g_NoxResourceHeap.rwTextures[slot]; }
RWTexture2D<int> RWTex2DInt(uint slot) { return g_NoxResourceHeap.rwTexturesInt[slot]; }
RWTexture2D<float> RWTex2DFloat(uint slot) { return g_NoxResourceHeap.rwTexturesFloat[slot]; }
RWTexture2D<float2> RWTex2DFloat2(uint slot) { return g_NoxResourceHeap.rwTexturesFloat2[slot]; }
RWTexture2D<uint2> RWTex2DUint2(uint slot) { return g_NoxResourceHeap.rwTexturesUint2[slot]; }
RWTexture2D<uint4> RWTex2DUint4(uint slot) { return g_NoxResourceHeap.rwTexturesUint4[slot]; }
RWTexture2DArray<float4> RWTex2DArray(uint slot) { return g_NoxResourceHeap.rwTextures2DArray[slot]; }
RWTexture2DArray<float> RWTex2DArrayFloat(uint slot) { return g_NoxResourceHeap.rwTextures2DArrayFloat[slot]; }
RWTexture3D<float4> RWTex3D(uint slot) { return g_NoxResourceHeap.rwTextures3D[slot]; }
SamplerState Sampler(uint slot) { return g_NoxSamplerHeap.samplers[slot]; }
#else
Texture2D Tex2D(uint slot) { return Texture2D.Handle(uint2(slot, 0)); }
Texture2D<float> Tex2DFloat(uint slot) { return Texture2D<float>.Handle(uint2(slot, 0)); }
Texture2D<float2> Tex2DFloat2(uint slot) { return Texture2D<float2>.Handle(uint2(slot, 0)); }
Texture2D<uint2> Tex2DUint2(uint slot) { return Texture2D<uint2>.Handle(uint2(slot, 0)); }
Texture2D<uint4> Tex2DUint4(uint slot) { return Texture2D<uint4>.Handle(uint2(slot, 0)); }
Texture2D<int4> Tex2DInt4(uint slot) { return Texture2D<int4>.Handle(uint2(slot, 0)); }
TextureCube TexCube(uint slot) { return TextureCube.Handle(uint2(slot, 0)); }
Texture2DArray Tex2DArray(uint slot) { return Texture2DArray.Handle(uint2(slot, 0)); }
Texture3D Tex3D(uint slot) { return Texture3D.Handle(uint2(slot, 0)); }
RWTexture2D<float4> RWTex2D(uint slot) { return RWTexture2D<float4>.Handle(uint2(slot, 0)); }
RWTexture2D<int> RWTex2DInt(uint slot) { return RWTexture2D<int>.Handle(uint2(slot, 0)); }
RWTexture2D<float> RWTex2DFloat(uint slot) { return RWTexture2D<float>.Handle(uint2(slot, 0)); }
RWTexture2D<float2> RWTex2DFloat2(uint slot) { return RWTexture2D<float2>.Handle(uint2(slot, 0)); }
RWTexture2D<uint2> RWTex2DUint2(uint slot) { return RWTexture2D<uint2>.Handle(uint2(slot, 0)); }
RWTexture2D<uint4> RWTex2DUint4(uint slot) { return RWTexture2D<uint4>.Handle(uint2(slot, 0)); }
RWTexture2DArray<float4> RWTex2DArray(uint slot) { return RWTexture2DArray<float4>.Handle(uint2(slot, 0)); }
RWTexture2DArray<float> RWTex2DArrayFloat(uint slot) { return RWTexture2DArray<float>.Handle(uint2(slot, 0)); }
RWTexture3D<float4> RWTex3D(uint slot) { return RWTexture3D<float4>.Handle(uint2(slot, 0)); }
SamplerState Sampler(uint slot) { return SamplerState.Handle(uint2(slot, 0)); }
#endif
