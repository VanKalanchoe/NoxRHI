#include "DeviceMTL.h"
#include "AccelerationStructureMTL.h"
#include "BufferMTL.h"
#include "CommandAllocatorMTL.h"
#include "CommandBufferMTL.h"
#include "DescriptorHeapMTL.h"
#include "GpuProfilerMTL.h"
#include "PipelineMTL.h"
#include "QueryPoolMTL.h"
#include "SwapchainMTL.h"
#include "TextureMTL.h"
#include "TimelineSemaphoreMTL.h"
#include "../../Extensions/ShaderCompiler/ShaderCompiler.h"
#include "../Log.h"

#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace NRI
{
    DeviceMTL::DeviceMTL(const DeviceInitDesc& desc)
        : m_primaryMetalLayer(desc.window.type == WindowSystemType::Metal ? desc.window.hwnd : nullptr)
        , m_shaderCacheDir(desc.shaderCacheDir.empty() ? "shader_cache" : desc.shaderCacheDir)
    {
        ScopedAutoreleasePool pool;

        m_device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        if (!m_device)
            throw std::runtime_error("Metal 4: MTL::CreateSystemDefaultDevice() returned null.");

        if (!m_device->supportsFamily(MTL::GPUFamilyMetal4))
            throw std::runtime_error("Metal 4: GPU does not support MTLGPUFamilyMetal4.");

        NS::Error* error = nullptr;

        auto queueDesc = NS::TransferPtr(MTL4::CommandQueueDescriptor::alloc()->init());
        queueDesc->setLabel(NS::String::string("NoxRHI.MTL4CommandQueue", NS::UTF8StringEncoding));
        m_commandQueue = NS::TransferPtr(m_device->newMTL4CommandQueue(queueDesc.get(), &error));
        if (!m_commandQueue)
            throw std::runtime_error("Metal 4: failed to create MTL4CommandQueue: " + MetalErrorString(error));

        auto compilerDesc = NS::TransferPtr(MTL4::CompilerDescriptor::alloc()->init());
        compilerDesc->setLabel(NS::String::string("NoxRHI.MTL4Compiler", NS::UTF8StringEncoding));
        m_compiler = NS::TransferPtr(m_device->newCompiler(compilerDesc.get(), &error));
        if (!m_compiler)
            throw std::runtime_error("Metal 4: failed to create MTL4Compiler: " + MetalErrorString(error));

        // Global root signature for Apple Metal Shader Converter (matches DeviceD3D12 byte-for-byte):
        //   root param 0: 63 DWORD constants at b0, space0 (pushData, bytes 0..251 of TLAB)
        //   root param 1:  1 DWORD constant  at b1, space0 (NoxIndirectDrawId, bytes 252..255 of TLAB)
        //   SM 6.6 ResourceDescriptorHeap + SamplerDescriptorHeap directly indexed.
        {
            IRRootParameter1 params[2]{};
            params[0].ParameterType = IRRootParameterType32BitConstants;
            params[0].ShaderVisibility = IRShaderVisibilityAll;
            params[0].Constants.ShaderRegister = 0;
            params[0].Constants.RegisterSpace = 0;
            params[0].Constants.Num32BitValues = kMetalPushDataMaxBytes / sizeof(uint32_t);

            params[1].ParameterType = IRRootParameterType32BitConstants;
            params[1].ShaderVisibility = IRShaderVisibilityAll;
            params[1].Constants.ShaderRegister = 1;
            params[1].Constants.RegisterSpace = 0;
            params[1].Constants.Num32BitValues = 1;

            IRVersionedRootSignatureDescriptor rsDesc{};
            rsDesc.version = IRRootSignatureVersion_1_1;
            rsDesc.desc_1_1.NumParameters = 2;
            rsDesc.desc_1_1.pParameters = params;
            rsDesc.desc_1_1.Flags = static_cast<IRRootSignatureFlags>(
                IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed |
                IRRootSignatureFlagSamplerHeapDirectlyIndexed);

            IRError* irError = nullptr;
            m_globalRootSignature = IRRootSignatureCreateFromDescriptor(&rsDesc, &irError);
            if (!m_globalRootSignature)
            {
                const uint32_t code = irError ? IRErrorGetCode(irError) : 0u;
                if (irError)
                    IRErrorDestroy(irError);
                throw std::runtime_error("Metal 4: failed to create IRRootSignature (code " + std::to_string(code) + ").");
            }
        }

        auto residencyDesc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
        residencyDesc->setLabel(NS::String::string("NoxRHI.GlobalResidencySet", NS::UTF8StringEncoding));
        residencyDesc->setInitialCapacity(256);
        m_residencySet = NS::TransferPtr(m_device->newResidencySet(residencyDesc.get(), &error));
        if (!m_residencySet)
            throw std::runtime_error("Metal 4: failed to create MTLResidencySet: " + MetalErrorString(error));
        m_residencySet->commit();
        m_commandQueue->addResidencySet(m_residencySet.get());

        m_retirementEvent = NS::TransferPtr(m_device->newSharedEvent());
        m_retirementEvent->setSignaledValue(0);
        m_bridgeEvent = NS::TransferPtr(m_device->newSharedEvent());
        m_bridgeEvent->setSignaledValue(0);

        // Only attach MTL::LogState when explicitly requested (attaching a shader log buffer to every command buffer adds GPU overhead).
        {
            const char* shaderLogEnv = std::getenv("NRI_METAL_SHADER_LOG");
            if (shaderLogEnv && shaderLogEnv[0] == '1')
            {
                auto logDesc = NS::TransferPtr(MTL::LogStateDescriptor::alloc()->init());
                logDesc->setLevel(MTL::LogLevelInfo);
                logDesc->setBufferSize(64 * 1024);
                NS::Error* logErr = nullptr;
                m_logState = NS::TransferPtr(m_device->newLogState(logDesc.get(), &logErr));
                if (m_logState)
                {
                    m_logState->addLogHandler([](NS::String* subsystem, NS::String* category, MTL::LogLevel level, NS::String* message)
                    {
                        const char* sub = (subsystem && subsystem->utf8String()) ? subsystem->utf8String() : "Metal";
                        const char* cat = (category && category->utf8String()) ? category->utf8String() : "";
                        const char* msg = (message && message->utf8String()) ? message->utf8String() : "";
                        if (level >= MTL::LogLevelError)
                            NRI_LOG_ERROR("[Metal:{}/{}] {}", sub, cat, msg);
                        else if (level == MTL::LogLevelNotice)
                            NRI_LOG_WARN("[Metal:{}/{}] {}", sub, cat, msg);
                        else
                            NRI_LOG_INFO("[Metal:{}/{}] {}", sub, cat, msg);
                    });
                    m_cmdBufferOptions = NS::TransferPtr(MTL4::CommandBufferOptions::alloc()->init());
                    m_cmdBufferOptions->setLogState(m_logState.get());
                }
            }

            m_commitOptions = NS::TransferPtr(MTL4::CommitOptions::alloc()->init());
            if (m_commitOptions)
            {
                m_commitOptions->addFeedbackHandler([](MTL4::CommitFeedback* feedback)
                {
                    if (!feedback)
                        return;
                    if (NS::Error* err = feedback->error())
                        NRI_LOG_ERROR("Metal 4 GPU commit error: {}", MetalErrorString(err));
                });
            }
        }

        m_supportsMetal4RayTracing = m_device->supportsRaytracing() && m_device->supportsFamily(MTL::GPUFamilyApple9);
        m_supportsMeshIcb = m_device->supportsFamily(MTL::GPUFamilyApple9);
        if (m_device->supportsRaytracing() && !m_supportsMetal4RayTracing)
        {
            // Apple7/Apple8 (M1/M2): Metal 4 shaders support RayQuery, while AS builds use classic MTL::AccelerationStructureCommandEncoder.
            m_legacyRtQueue = NS::TransferPtr(m_device->newCommandQueue());
            if (m_legacyRtQueue)
                m_legacyRtQueue->addResidencySet(m_residencySet.get());
        }

        m_features.rayQuery = m_device->supportsRaytracing();
        m_features.rayTracingPipelines = false; // Metal uses inline RayQuery + function tables, not DXR/VK SBT pipelines
        m_features.hardwareRayTracing = m_supportsMetal4RayTracing;
        m_features.meshShaders = m_device->supportsFamily(MTL::GPUFamilyMetal3);
        m_features.sparseBuffers = false;
        m_features.multiDrawIndirectCount = true;
        m_features.timestampQueries = true;
        m_features.passBoundaryTimestampsOnly = true;
        m_features.unifiedMemory = m_device->hasUnifiedMemory();
        m_features.shaderFloat16 = true;
        m_features.shaderInt64 = true;
        m_features.waveSize = 32;
        m_features.maxPushDataSize = kMetalPushDataMaxBytes;

        const char* gpuName = m_device->name() && m_device->name()->utf8String() ? m_device->name()->utf8String() : "Unknown Metal GPU";
        NRI_LOG_INFO("Metal 4 device initialized: {} (Metal4=1, RayQuery={}, HwRT={}, Mesh={}, UnifiedMem={})",
                     gpuName,
                     m_features.rayQuery ? 1 : 0,
                     m_features.hardwareRayTracing ? 1 : 0,
                     m_features.meshShaders ? 1 : 0,
                     m_features.unifiedMemory ? 1 : 0);
    }

    DeviceMTL::~DeviceMTL()
    {
        shutdown();
    }

    void DeviceMTL::addResidentAllocation(const MTL::Allocation* allocation)
    {
        if (!allocation || !m_residencySet)
            return;
        std::lock_guard lock(m_residencyMutex);
        m_residencySet->addAllocation(allocation);
        m_residencyDirty = true;
    }

    void DeviceMTL::removeResidentAllocation(const MTL::Allocation* allocation)
    {
        if (!allocation || !m_residencySet)
            return;
        std::lock_guard lock(m_residencyMutex);
        m_residencySet->removeAllocation(allocation);
        m_residencyDirty = true;
    }

    void DeviceMTL::commitResidencySetIfNeeded()
    {
        if (!m_residencySet)
            return;
        std::lock_guard lock(m_residencyMutex);
        if (m_residencyDirty)
        {
            m_residencySet->commit();
            m_residencyDirty = false;
        }
    }

    void DeviceMTL::registerBufferRange(MTL::Buffer* buffer, uint64_t baseAddress, uint64_t size)
    {
        if (!buffer || baseAddress == 0 || size == 0)
            return;
        std::lock_guard lock(m_bufferRangeMutex);
        m_bufferRanges[baseAddress] = BufferRangeEntry{ buffer, size };
    }

    void DeviceMTL::unregisterBufferRange(uint64_t baseAddress)
    {
        if (baseAddress == 0)
            return;
        std::lock_guard lock(m_bufferRangeMutex);
        m_bufferRanges.erase(baseAddress);
    }

    MTL::Buffer* DeviceMTL::lookupBuffer(uint64_t address, uint64_t& outOffset, uint64_t& outRemaining) const
    {
        outOffset = 0;
        outRemaining = 0;
        if (address == 0)
            return nullptr;
        std::lock_guard lock(m_bufferRangeMutex);
        if (auto it = m_bufferRanges.find(address); it != m_bufferRanges.end())
        {
            outOffset = 0;
            outRemaining = it->second.size;
            return it->second.buffer;
        }
        for (const auto& [base, entry] : m_bufferRanges)
        {
            if (address >= base && address < base + entry.size)
            {
                outOffset = address - base;
                outRemaining = (base + entry.size) - address;
                return entry.buffer;
            }
        }
        return nullptr;
    }

    uint64_t DeviceMTL::lookupRemainingBufferSize(uint64_t address) const
    {
        uint64_t offset = 0, remaining = 0;
        lookupBuffer(address, offset, remaining);
        return remaining;
    }

    MTL::DepthStencilState* DeviceMTL::getDepthStencilState(bool depthTest, bool depthWrite, CompareOp compareOp)
    {
        const uint32_t key = (depthTest ? 1u : 0u) | (depthWrite ? 2u : 0u) | (static_cast<uint32_t>(compareOp) << 2);
        std::lock_guard lock(m_dssMutex);
        if (auto it = m_depthStencilStates.find(key); it != m_depthStencilStates.end())
            return it->second.get();

        ScopedAutoreleasePool pool;
        auto desc = NS::TransferPtr(MTL::DepthStencilDescriptor::alloc()->init());
        desc->setDepthCompareFunction(depthTest ? ToMetalCompareFunction(compareOp) : MTL::CompareFunctionAlways);
        desc->setDepthWriteEnabled(depthWrite);
        auto state = NS::TransferPtr(m_device->newDepthStencilState(desc.get()));
        MTL::DepthStencilState* raw = state.get();
        m_depthStencilStates.emplace(key, std::move(state));
        return raw;
    }

    MTL::ComputePipelineState* DeviceMTL::getFillBufferU32Pipeline()
    {
        std::lock_guard lock(m_fillPsoMutex);
        if (m_fillBufferU32Pso)
            return m_fillBufferU32Pso.get();

        ScopedAutoreleasePool pool;
        static constexpr const char* kFillMsl = R"(
            #include <metal_stdlib>
            using namespace metal;
            struct FillParams { ulong dstAddress; uint wordCount; uint value; };
            [[kernel]] void noxFillBufferU32(constant FillParams& p [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
                if (tid < p.wordCount) {
                    ((device uint*)p.dstAddress)[tid] = p.value;
                }
            }
        )";

        NS::Error* error = nullptr;
        auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        libDesc->setSource(NS::String::string(kFillMsl, NS::UTF8StringEncoding));
        auto lib = NS::TransferPtr(m_compiler->newLibrary(libDesc.get(), &error));
        if (!lib)
            return nullptr;

        auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        fnDesc->setLibrary(lib.get());
        fnDesc->setName(NS::String::string("noxFillBufferU32", NS::UTF8StringEncoding));

        auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
        pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

        m_fillBufferU32Pso = NS::TransferPtr(m_compiler->newComputePipelineState(pipeDesc.get(), nullptr, &error));
        return m_fillBufferU32Pso.get();
    }

    MTL::ComputePipelineState* DeviceMTL::getConvertInstancesPipeline()
    {
        std::lock_guard lock(m_fillPsoMutex);
        if (m_convertInstancesPso)
            return m_convertInstancesPso.get();

        ScopedAutoreleasePool pool;
        static constexpr const char* kConvertMsl = R"(
            #include <metal_stdlib>
            using namespace metal;
            struct NriInstance {
                float m[12];
                uint customAndMask;
                uint sbtAndFlags;
                ulong blasAddress;
            };
            struct MtlIndirectInstance {
                packed_float3 col0;
                packed_float3 col1;
                packed_float3 col2;
                packed_float3 col3;
                uint options;
                uint mask;
                uint intersectionFunctionTableOffset;
                uint userID;
                ulong accelerationStructureID;
            };
            struct ConvertParams {
                ulong srcAddress;
                ulong dstAddress;
                uint count;
                uint _pad;
            };
            [[kernel]] void noxConvertInstancesToMetal(constant ConvertParams& p [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
                if (tid >= p.count)
                    return;
                const device NriInstance& src = ((const device NriInstance*)p.srcAddress)[tid];
                device MtlIndirectInstance& dst = ((device MtlIndirectInstance*)p.dstAddress)[tid];
                dst.col0 = packed_float3(src.m[0], src.m[4], src.m[8]);
                dst.col1 = packed_float3(src.m[1], src.m[5], src.m[9]);
                dst.col2 = packed_float3(src.m[2], src.m[6], src.m[10]);
                dst.col3 = packed_float3(src.m[3], src.m[7], src.m[11]);
                dst.options = (src.sbtAndFlags >> 24) & 0xFFu;
                dst.mask = (src.customAndMask >> 24) & 0xFFu;
                dst.intersectionFunctionTableOffset = src.sbtAndFlags & 0xFFFFFFu;
                dst.userID = src.customAndMask & 0xFFFFFFu;
                dst.accelerationStructureID = src.blasAddress;
            }
        )";

        NS::Error* error = nullptr;
        auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        libDesc->setSource(NS::String::string(kConvertMsl, NS::UTF8StringEncoding));
        auto lib = NS::TransferPtr(m_compiler->newLibrary(libDesc.get(), &error));
        if (!lib)
            return nullptr;

        auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        fnDesc->setLibrary(lib.get());
        fnDesc->setName(NS::String::string("noxConvertInstancesToMetal", NS::UTF8StringEncoding));

        auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
        pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

        m_convertInstancesPso = NS::TransferPtr(m_compiler->newComputePipelineState(pipeDesc.get(), nullptr, &error));
        return m_convertInstancesPso.get();
    }

    MTL::ComputePipelineState* DeviceMTL::getEncodeIndirectMeshDrawsPipeline()
    {
        std::lock_guard lock(m_fillPsoMutex);
        if (m_encodeIndirectMeshPso)
            return m_encodeIndirectMeshPso.get();

        ScopedAutoreleasePool pool;
        static constexpr const char* kEncodeIndirectMeshMsl = R"(
            #include <metal_stdlib>
            using namespace metal;
            struct IndirectMeshParams {
                command_buffer icb;
                ulong indirectAddr;
                ulong countAddr;
                ulong rangeAddr;
                uint maxDrawCount;
                uint stride;
                uint argByteOffset;
                uint objTgX;
                uint objTgY;
                uint objTgZ;
                uint meshTgX;
                uint meshTgY;
                uint meshTgZ;
                uint _pad;
            };
            [[kernel]] void noxEncodeIndirectMeshDraws(constant IndirectMeshParams& p [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
                uint rawCount = *(const device uint*)p.countAddr;
                uint drawCount = min(rawCount, p.maxDrawCount);
                if (tid == 0) {
                    device uint* range = (device uint*)p.rangeAddr;
                    range[0] = 0u;
                    range[1] = drawCount;
                }
                if (tid >= drawCount)
                    return;
                const device uint* args = (const device uint*)(p.indirectAddr + ulong(tid) * ulong(p.stride) + ulong(p.argByteOffset));
                render_command cmd(p.icb, tid);
                cmd.draw_mesh_threadgroups(
                    uint3(args[0], args[1], args[2]),
                    uint3(p.objTgX, p.objTgY, p.objTgZ),
                    uint3(p.meshTgX, p.meshTgY, p.meshTgZ));
            }
        )";

        NS::Error* error = nullptr;
        auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        libDesc->setSource(NS::String::string(kEncodeIndirectMeshMsl, NS::UTF8StringEncoding));
        auto lib = NS::TransferPtr(m_compiler->newLibrary(libDesc.get(), &error));
        if (!lib)
        {
            NRI_LOG_ERROR("Metal 4: failed to compile noxEncodeIndirectMeshDraws library: {}", MetalErrorString(error));
            return nullptr;
        }

        auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        fnDesc->setLibrary(lib.get());
        fnDesc->setName(NS::String::string("noxEncodeIndirectMeshDraws", NS::UTF8StringEncoding));

        auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
        pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

        m_encodeIndirectMeshPso = NS::TransferPtr(m_compiler->newComputePipelineState(pipeDesc.get(), nullptr, &error));
        if (!m_encodeIndirectMeshPso)
            NRI_LOG_ERROR("Metal 4: failed to create noxEncodeIndirectMeshDraws pipeline: {}", MetalErrorString(error));
        return m_encodeIndirectMeshPso.get();
    }

    MTL::ComputePipelineState* DeviceMTL::getSanitizeIndirectMeshDrawsPipeline()
    {
        std::lock_guard lock(m_fillPsoMutex);
        if (m_sanitizeIndirectMeshPso)
            return m_sanitizeIndirectMeshPso.get();

        ScopedAutoreleasePool pool;
        static constexpr const char* kSanitizeIndirectMeshMsl = R"(
            #include <metal_stdlib>
            using namespace metal;
            struct SanitizeMeshParams {
                ulong indirectAddr;
                ulong countAddr;
                ulong dstAddr;
                ulong baseTlabAddr;
                ulong dstTlabAddr;
                uint maxDrawCount;
                uint stride;
                uint argByteOffset;
                uint _pad;
            };
            [[kernel]] void noxSanitizeIndirectMeshDraws(constant SanitizeMeshParams& p [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
                if (tid >= p.maxDrawCount)
                    return;
                uint rawCount = *(const device uint*)p.countAddr;
                uint drawCount = min(rawCount, p.maxDrawCount);
                device uint* dst = (device uint*)(p.dstAddr + ulong(tid) * 12ul);
                const device uint* rec = (const device uint*)(p.indirectAddr + ulong(tid) * ulong(p.stride));
                if (tid < drawCount) {
                    const device uint* src = (const device uint*)(p.indirectAddr + ulong(tid) * ulong(p.stride) + ulong(p.argByteOffset));
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                } else {
                    dst[0] = 0u;
                    dst[1] = 0u;
                    dst[2] = 0u;
                }
                if (p.dstTlabAddr != 0ul) {
                    const device uint* baseTlab = (const device uint*)p.baseTlabAddr;
                    device uint* dstTlab = (device uint*)(p.dstTlabAddr + ulong(tid) * 256ul);
                    for (uint w = 0u; w < 63u; ++w)
                        dstTlab[w] = baseTlab ? baseTlab[w] : 0u;
                    dstTlab[63u] = (tid < drawCount) ? rec[0] : 0u;
                }
            }
        )";

        NS::Error* error = nullptr;
        auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        libDesc->setSource(NS::String::string(kSanitizeIndirectMeshMsl, NS::UTF8StringEncoding));
        auto lib = NS::TransferPtr(m_compiler->newLibrary(libDesc.get(), &error));
        if (!lib)
        {
            NRI_LOG_ERROR("Metal 4: failed to compile noxSanitizeIndirectMeshDraws library: {}", MetalErrorString(error));
            return nullptr;
        }

        auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        fnDesc->setLibrary(lib.get());
        fnDesc->setName(NS::String::string("noxSanitizeIndirectMeshDraws", NS::UTF8StringEncoding));

        auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
        pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

        m_sanitizeIndirectMeshPso = NS::TransferPtr(m_compiler->newComputePipelineState(pipeDesc.get(), nullptr, &error));
        if (!m_sanitizeIndirectMeshPso)
            NRI_LOG_ERROR("Metal 4: failed to create noxSanitizeIndirectMeshDraws pipeline: {}", MetalErrorString(error));
        return m_sanitizeIndirectMeshPso.get();
    }

    MTL::RenderPipelineState* DeviceMTL::getClearRectPipeline(MTL::PixelFormat colorFormat, uint32_t sampleCount)
    {
        const uint64_t key = (static_cast<uint64_t>(colorFormat) << 8) | static_cast<uint64_t>(std::max(sampleCount, 1u));
        std::lock_guard lock(m_fillPsoMutex);
        if (auto it = m_clearRectPsos.find(key); it != m_clearRectPsos.end())
            return it->second.get();

        ScopedAutoreleasePool pool;
        NS::Error* error = nullptr;
        if (!m_clearRectLibrary)
        {
            static constexpr const char* kClearMsl = R"(
                #include <metal_stdlib>
                using namespace metal;
                struct ClearParams { float4 color; };
                struct VSOut { float4 pos [[position]]; };
                [[vertex]] VSOut noxClearVS(uint vid [[vertex_id]]) {
                    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
                    VSOut o;
                    o.pos = float4(p[vid], 0.0, 1.0);
                    return o;
                }
                [[fragment]] float4 noxClearFS(constant ClearParams& p [[buffer(0)]]) {
                    return p.color;
                }
            )";
            auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
            libDesc->setSource(NS::String::string(kClearMsl, NS::UTF8StringEncoding));
            m_clearRectLibrary = NS::TransferPtr(m_compiler->newLibrary(libDesc.get(), &error));
            if (!m_clearRectLibrary)
                return nullptr;
        }

        auto vsFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        vsFn->setLibrary(m_clearRectLibrary.get());
        vsFn->setName(NS::String::string("noxClearVS", NS::UTF8StringEncoding));

        auto fsFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        fsFn->setLibrary(m_clearRectLibrary.get());
        fsFn->setName(NS::String::string("noxClearFS", NS::UTF8StringEncoding));

        auto pipeDesc = NS::TransferPtr(MTL4::RenderPipelineDescriptor::alloc()->init());
        pipeDesc->setVertexFunctionDescriptor(vsFn.get());
        pipeDesc->setFragmentFunctionDescriptor(fsFn.get());
        pipeDesc->setRasterSampleCount(std::max(sampleCount, 1u));
        pipeDesc->colorAttachments()->object(0)->setPixelFormat(colorFormat);
        pipeDesc->colorAttachments()->object(0)->setBlendingState(MTL4::BlendStateDisabled);
        pipeDesc->colorAttachments()->object(0)->setWriteMask(MTL::ColorWriteMaskAll);

        auto pso = NS::TransferPtr(m_compiler->newRenderPipelineState(pipeDesc.get(), nullptr, &error));
        if (!pso)
            return nullptr;
        MTL::RenderPipelineState* raw = pso.get();
        m_clearRectPsos.emplace(key, std::move(pso));
        return raw;
    }

    void DeviceMTL::beginFrame(uint32_t /*frameNumber*/)
    {
        collectDeferredDeletions();
    }

    QueueTimelineValues DeviceMTL::getSubmittedTimelineValues() const
    {
        QueueTimelineValues v{};
        v.graphics = m_submittedValue.load(std::memory_order_relaxed);
        return v;
    }

    QueueTimelineValues DeviceMTL::getCompletedTimelineValues() const
    {
        QueueTimelineValues v{};
        v.graphics = m_retirementEvent ? m_retirementEvent->signaledValue() : 0;
        return v;
    }

    void DeviceMTL::getMemoryStats(std::vector<MemoryHeapStats>& outHeaps) const
    {
        outHeaps.clear();
        if (!m_device)
            return;
        MemoryHeapStats heap{};
        heap.deviceLocal = true;
        heap.usage = static_cast<uint64_t>(m_device->currentAllocatedSize());
        heap.budget = static_cast<uint64_t>(m_device->recommendedMaxWorkingSetSize());
        heap.blockBytes = heap.usage;
        heap.allocationBytes = heap.usage;
        outHeaps.push_back(heap);
    }

    void DeviceMTL::shutdown()
    {
        if (m_shuttingDown)
            return;
        m_shuttingDown = true;
        PipelineMTL::FinishPendingBuilds();
        waitIdle();
        drainDeferredDeletions();
        PipelineMTL::ClearDeviceLibraryCache(m_device.get());
        m_clearRectPsos.clear();
        m_clearRectLibrary.reset();
        m_sanitizeIndirectMeshPso.reset();
        m_encodeIndirectMeshPso.reset();
        m_convertInstancesPso.reset();
        m_fillBufferU32Pso.reset();
        m_depthStencilStates.clear();
        if (m_legacyRtQueue && m_residencySet)
            m_legacyRtQueue->removeResidencySet(m_residencySet.get());
        if (m_commandQueue && m_residencySet)
            m_commandQueue->removeResidencySet(m_residencySet.get());
        m_commitOptions.reset();
        m_cmdBufferOptions.reset();
        m_logState.reset();
        m_bridgeEvent.reset();
        m_retirementEvent.reset();
        m_residencySet.reset();
        if (m_globalRootSignature)
        {
            IRRootSignatureDestroy(m_globalRootSignature);
            m_globalRootSignature = nullptr;
        }
        m_compiler.reset();
        m_legacyRtQueue.reset();
        m_commandQueue.reset();
        m_device.reset();
    }

    void DeviceMTL::waitIdle()
    {
        if (!m_commandQueue || !m_retirementEvent)
            return;
        uint64_t target = 0;
        {
            std::lock_guard lock(m_queueMutex);
            target = m_submittedValue.fetch_add(1, std::memory_order_relaxed) + 1;
            m_commandQueue->signalEvent(m_retirementEvent.get(), target);
        }
        m_retirementEvent->waitUntilSignaledValue(target, UINT64_MAX);
    }

    std::unique_ptr<Swapchain> DeviceMTL::createSwapchain(const SwapchainDesc& desc)
    {
        return std::make_unique<SwapchainMTL>(*this, desc);
    }

    std::unique_ptr<Pipeline> DeviceMTL::createPipeline(const PipelineDesc& desc, ShaderCompiler& compiler)
    {
        auto pipeline = std::make_unique<PipelineMTL>(*this, desc, compiler);
        if (ShaderProgress* progress = GetShaderProgress(); progress && progress->OnPipelineCreated && !pipeline->isBuiltOnPool())
            progress->OnPipelineCreated();
        return pipeline;
    }

    void DeviceMTL::precompileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler)
    {
        PipelineMTL::PrecompileModules(sources, compiler, m_shaderCacheDir);
    }

    bool DeviceMTL::compileShaderModules(const std::vector<std::string>& sources, ShaderCompiler& compiler)
    {
        return PipelineMTL::CompileModulesNow(sources, compiler, m_shaderCacheDir);
    }

    void DeviceMTL::finishPipelineBuilds()
    {
        const auto started = std::chrono::steady_clock::now();
        const PipelineMTL::BuildStats stats = PipelineMTL::FinishPendingBuilds();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (stats.Parallel + stats.Compiled + stats.Failed > 0)
            NRI_LOG_INFO("Pipelines (Metal): {} built in parallel from the cache, {} compiled in parallel, {} failed (waited {:.0f} ms for them)",
                         stats.Parallel, stats.Compiled, stats.Failed, ms);
    }

    std::unique_ptr<CommandAllocator> DeviceMTL::createCommandAllocator(CommandBufferReset resetMode, QueueType queue)
    {
        return std::make_unique<CommandAllocatorMTL>(*this, resetMode, queue);
    }

    std::unique_ptr<TimelineSemaphore> DeviceMTL::createTimelineSemaphore(uint64_t initialValue)
    {
        return std::make_unique<TimelineSemaphoreMTL>(*this, initialValue);
    }

    std::unique_ptr<Texture2D> DeviceMTL::createTexture(const TextureDesc& desc)
    {
        return std::make_unique<TextureMTL>(*this, desc);
    }

    std::unique_ptr<Buffer> DeviceMTL::createBuffer(const BufferDesc& desc)
    {
        return std::make_unique<BufferMTL>(*this, desc);
    }

    std::unique_ptr<DescriptorHeap> DeviceMTL::createDescriptorHeap(const DescriptorHeapDesc& desc)
    {
        return std::make_unique<DescriptorHeapMTL>(*this, desc);
    }

    AccelerationStructureBuildSizes DeviceMTL::getAccelerationStructureBuildSizes(const AccelerationStructureBuildDesc& desc)
    {
        if (!m_features.rayQuery)
            return {};
        ScopedAutoreleasePool pool;
        MTL::AccelerationStructureSizes sizes{};
        if (m_supportsMetal4RayTracing)
        {
            auto mtl4Desc = AccelerationStructureMTL::buildMTL4Descriptor(*this, desc, 0, 0);
            sizes = m_device->accelerationStructureSizes(mtl4Desc.get());
        }
        else
        {
            auto mtl3Desc = AccelerationStructureMTL::buildMTL3Descriptor(*this, desc, 0);
            sizes = m_device->accelerationStructureSizes(mtl3Desc.get());
        }
        AccelerationStructureBuildSizes out{};
        out.accelerationStructureSize = static_cast<uint64_t>(sizes.accelerationStructureSize);
        out.buildScratchSize = static_cast<uint64_t>(sizes.buildScratchBufferSize);
        out.updateScratchSize = static_cast<uint64_t>(sizes.refitScratchBufferSize);
        return out;
    }

    std::unique_ptr<AccelerationStructure> DeviceMTL::createAccelerationStructure(const AccelerationStructureDesc& desc)
    {
        return std::make_unique<AccelerationStructureMTL>(*this, desc);
    }

    std::unique_ptr<QueryPool> DeviceMTL::createQueryPool(const QueryPoolDesc& desc)
    {
        return std::make_unique<QueryPoolMTL>(*this, desc);
    }

    std::unique_ptr<GpuProfiler> DeviceMTL::createGpuProfiler(uint32_t framesInFlight)
    {
        return std::make_unique<GpuProfilerMTL>(*this, framesInFlight);
    }

    void DeviceMTL::submitAndWait(CommandBuffer& cmdBuffer, uint32_t slotIndex)
    {
        ScopedAutoreleasePool pool;
        uint64_t target = 0;
        {
            std::lock_guard lock(m_queueMutex);
            commitResidencySetIfNeeded();
            auto& cmdMtl = static_cast<CommandBufferMTL&>(cmdBuffer);
            cmdMtl.submitToQueue(slotIndex);
            target = m_submittedValue.fetch_add(1, std::memory_order_relaxed) + 1;
            m_commandQueue->signalEvent(m_retirementEvent.get(), target);
        }
        m_retirementEvent->waitUntilSignaledValue(target, UINT64_MAX);
        collectDeferredDeletions();
    }

    void DeviceMTL::submitCommandBuffers(std::span<CommandBuffer* const> cmdBuffers, Swapchain& swapchain, uint32_t frameIndex,
                                         uint32_t imageIndex, std::span<const TimelinePoint> timelineWaits)
    {
        ScopedAutoreleasePool pool;
        {
            std::lock_guard lock(m_queueMutex);
            commitResidencySetIfNeeded();

            auto& scMtl = static_cast<SwapchainMTL&>(swapchain);
            CA::MetalDrawable* drawable = scMtl.getDrawable(imageIndex);

            for (const TimelinePoint& w : timelineWaits)
            {
                if (w.semaphore)
                {
                    auto* sem = static_cast<TimelineSemaphoreMTL*>(w.semaphore);
                    m_commandQueue->wait(sem->getNativeEvent(), w.value);
                }
            }

            if (drawable)
                m_commandQueue->wait(drawable);

            for (CommandBuffer* cb : cmdBuffers)
            {
                if (cb)
                    static_cast<CommandBufferMTL*>(cb)->submitToQueue(frameIndex);
            }

            if (drawable)
                m_commandQueue->signalDrawable(drawable);

            scMtl.signalSlotCompletion(frameIndex);
            const uint64_t target = m_submittedValue.fetch_add(1, std::memory_order_relaxed) + 1;
            m_commandQueue->signalEvent(m_retirementEvent.get(), target);
        }
        stampPendingDeletions();
    }

    void DeviceMTL::submit(QueueType /*queue*/, std::span<CommandBuffer* const> cmdBuffers, std::span<const TimelinePoint> waits,
                           std::span<const TimelinePoint> signals)
    {
        ScopedAutoreleasePool pool;
        {
            std::lock_guard lock(m_queueMutex);
            commitResidencySetIfNeeded();

            for (const TimelinePoint& w : waits)
            {
                if (w.semaphore)
                {
                    auto* sem = static_cast<TimelineSemaphoreMTL*>(w.semaphore);
                    m_commandQueue->wait(sem->getNativeEvent(), w.value);
                }
            }

            for (CommandBuffer* cb : cmdBuffers)
            {
                if (cb)
                {
                    auto* cmdMtl = static_cast<CommandBufferMTL*>(cb);
                    cmdMtl->submitToQueue(cmdMtl->getActiveSlot());
                }
            }

            for (const TimelinePoint& s : signals)
            {
                if (s.semaphore)
                {
                    auto* sem = static_cast<TimelineSemaphoreMTL*>(s.semaphore);
                    m_commandQueue->signalEvent(sem->getNativeEvent(), s.value);
                }
            }

            const uint64_t target = m_submittedValue.fetch_add(1, std::memory_order_relaxed) + 1;
            m_commandQueue->signalEvent(m_retirementEvent.get(), target);
        }
        stampPendingDeletions();
    }
}
