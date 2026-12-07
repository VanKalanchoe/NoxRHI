#include "PipelineMTL.h"
#include "DeviceMTL.h"
#include "../Hash.h"
#include "../Log.h"
#include "../../Extensions/ShaderCompiler/ShaderCompiler.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace NRI
{
    namespace
    {
        MTL::Size parseNumThreadsHeader(const std::string& msl)
        {
            unsigned long x = 1, y = 1, z = 1;
            if (msl.rfind("// NOX_NUMTHREADS ", 0) == 0)
            {
                if (std::sscanf(msl.c_str(), "// NOX_NUMTHREADS %lu %lu %lu", &x, &y, &z) == 3)
                    return MTL::Size::Make(std::max<NS::UInteger>(x, 1), std::max<NS::UInteger>(y, 1), std::max<NS::UInteger>(z, 1));
            }
            return MTL::Size::Make(1, 1, 1);
        }

        uint32_t detectPushBufferIndex(const std::string& msl)
        {
            // Slang emits: EntryPointParams_0 constant* entryPointParams_1 [[buffer(N)]]
            // Note: KernelContext_0 may declare a struct member `entryPointParams_0;` earlier without [[buffer(N)]],
            // so scan all occurrences to find the entry-point parameter attribute.
            size_t searchFrom = 0;
            while (true)
            {
                const size_t pos = msl.find("entryPointParams_", searchFrom);
                if (pos == std::string::npos)
                    break;
                const size_t lineEnd = msl.find('\n', pos);
                const size_t bufPos = msl.find("[[buffer(", pos);
                if (bufPos != std::string::npos && (lineEnd == std::string::npos || bufPos < lineEnd) && bufPos - pos < 64)
                {
                    unsigned idx = 0;
                    if (std::sscanf(msl.c_str() + bufPos, "[[buffer(%u)]]", &idx) == 1)
                        return idx;
                }
                searchFrom = pos + 17;
            }
            return ~0u;
        }
    }

    PipelineMTL::PipelineMTL(DeviceMTL& device, const PipelineDesc& desc, ShaderCompiler& compiler)
        : m_device(device), m_type(desc.type)
    {
        ScopedAutoreleasePool pool;

        if (desc.type == PipelineType::RayTracing)
            throw std::runtime_error("Metal 4: RayTracing pipelines (TraceRays/SBT) are not supported on Metal; use inline RayQuery.");

        if (desc.type == PipelineType::Compute)
        {
            if (desc.shaders.empty())
                throw std::runtime_error("Metal 4: Compute pipeline requires a compute shader stage.");
            CompiledStage stage = compileStage(desc.shaders[0], compiler, desc.forceCompile);
            m_computeThreadgroupSize = stage.threadgroupSize;
            m_computePushIndex = stage.pushBufferIndex;

            auto fnDesc = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            fnDesc->setLibrary(stage.library.get());
            fnDesc->setName(NS::String::string(stage.entryPoint.c_str(), NS::UTF8StringEncoding));

            auto pipeDesc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
            pipeDesc->setComputeFunctionDescriptor(fnDesc.get());

            NS::Error* error = nullptr;
            m_computePipeline = NS::TransferPtr(m_device.getNativeCompiler()->newComputePipelineState(pipeDesc.get(), nullptr, &error));
            if (!m_computePipeline)
                throw std::runtime_error("Metal 4: failed to create compute pipeline '" + stage.entryPoint + "': " + MetalErrorString(error));
            return;
        }

        // Graphics pipeline (Vertex+Fragment or Object+Mesh+Fragment)
        for (const ShaderStageDesc& s : desc.shaders)
        {
            CompiledStage compiled = compileStage(s, compiler, desc.forceCompile);
            switch (s.stage)
            {
            case ShaderStage::Vertex:
                m_vertexStage = std::move(compiled);
                break;
            case ShaderStage::Fragment:
                m_fragmentStage = std::move(compiled);
                break;
            case ShaderStage::Task:
                m_objectStage = std::move(compiled);
                m_objectThreadgroupSize = m_objectStage.threadgroupSize;
                m_hasMeshShaders = true;
                break;
            case ShaderStage::Mesh:
                m_meshStage = std::move(compiled);
                m_meshThreadgroupSize = m_meshStage.threadgroupSize;
                m_hasMeshShaders = true;
                break;
            default:
                break;
            }
        }

        if (desc.buildNow && !desc.colorFormats.empty())
        {
            std::vector<MTL::PixelFormat> fmts;
            fmts.reserve(desc.colorFormats.size());
            for (ImageFormat f : desc.colorFormats)
                fmts.push_back(ToMetalPixelFormat(f));
            const std::array<bool, 8> noBlend{};
            const std::array<ColorBlendEquation, 8> defaultEq{};
            const std::array<uint32_t, 8> allMask{
                ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All,
                ColorComponent::All, ColorComponent::All, ColorComponent::All, ColorComponent::All
            };
            resolveGraphicsPipeline(fmts, 1, noBlend, defaultEq, allMask, false, false, true);
        }
    }

    PipelineMTL::CompiledStage PipelineMTL::compileStage(const ShaderStageDesc& stageDesc, ShaderCompiler& compiler, bool /*forceCompile*/)
    {
        const GraphicsAPI prevApi = compiler.getTargetAPI();
        if (prevApi != GraphicsAPI::Metal)
            compiler.setTargetAPI(GraphicsAPI::Metal);

        std::vector<char> bytes = compiler.compile(stageDesc.sourcePath, stageDesc.entryPoint);

        if (prevApi != GraphicsAPI::Metal)
            compiler.setTargetAPI(prevApi);

        std::string msl(bytes.begin(), bytes.end());
        CompiledStage out;
        out.entryPoint = stageDesc.entryPoint;
        out.threadgroupSize = parseNumThreadsHeader(msl);
        out.pushBufferIndex = detectPushBufferIndex(msl);

        auto compileOpts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        compileOpts->setMathMode(MTL::MathModeSafe);

        auto libDesc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        libDesc->setName(NS::String::string(stageDesc.entryPoint.c_str(), NS::UTF8StringEncoding));
        libDesc->setSource(NS::String::string(msl.c_str(), NS::UTF8StringEncoding));
        libDesc->setOptions(compileOpts.get());

        NS::Error* error = nullptr;
        out.library = NS::TransferPtr(m_device.getNativeCompiler()->newLibrary(libDesc.get(), &error));
        if (!out.library)
        {
            NRI_LOG_ERROR("Metal 4: MSL compilation failed for '{}' ({}): {}", stageDesc.entryPoint, stageDesc.sourcePath, MetalErrorString(error));
            throw std::runtime_error("Metal 4: failed to compile MSL library for '" + stageDesc.entryPoint + "': " + MetalErrorString(error));
        }
        return out;
    }

    MTL::RenderPipelineState* PipelineMTL::resolveGraphicsPipeline(const std::vector<MTL::PixelFormat>& colorFormats,
                                                                   uint32_t sampleCount,
                                                                   const std::array<bool, 8>& colorBlendEnable,
                                                                   const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                                   const std::array<uint32_t, 8>& colorWriteMask,
                                                                   bool alphaToCoverage,
                                                                   bool alphaToOne,
                                                                   bool rasterizationEnabled)
    {
        uint64_t key = Hash::compute(&sampleCount, sizeof(sampleCount));
        key = Hash::compute(&alphaToCoverage, sizeof(alphaToCoverage), key);
        key = Hash::compute(&alphaToOne, sizeof(alphaToOne), key);
        key = Hash::compute(&rasterizationEnabled, sizeof(rasterizationEnabled), key);
        const size_t count = colorFormats.size();
        key = Hash::compute(&count, sizeof(count), key);
        if (!colorFormats.empty())
            key = Hash::compute(colorFormats.data(), colorFormats.size() * sizeof(MTL::PixelFormat), key);
        for (size_t i = 0; i < std::min<size_t>(count, 8); ++i)
        {
            key = Hash::compute(&colorBlendEnable[i], sizeof(bool), key);
            if (colorBlendEnable[i])
                key = Hash::compute(&colorBlendEquation[i], sizeof(ColorBlendEquation), key);
            key = Hash::compute(&colorWriteMask[i], sizeof(uint32_t), key);
        }

        std::lock_guard lock(m_variantMutex);
        if (auto it = m_graphicsVariants.find(key); it != m_graphicsVariants.end())
            return it->second.get();

        auto pso = buildGraphicsVariant(colorFormats, sampleCount, colorBlendEnable, colorBlendEquation, colorWriteMask,
                                        alphaToCoverage, alphaToOne, rasterizationEnabled);
        MTL::RenderPipelineState* raw = pso.get();
        m_graphicsVariants.emplace(key, std::move(pso));
        return raw;
    }

    NS::SharedPtr<MTL::RenderPipelineState> PipelineMTL::buildGraphicsVariant(const std::vector<MTL::PixelFormat>& colorFormats,
                                                                              uint32_t sampleCount,
                                                                              const std::array<bool, 8>& colorBlendEnable,
                                                                              const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                                              const std::array<uint32_t, 8>& colorWriteMask,
                                                                              bool alphaToCoverage,
                                                                              bool alphaToOne,
                                                                              bool rasterizationEnabled)
    {
        ScopedAutoreleasePool pool;
        NS::Error* error = nullptr;

        auto configureAttachments = [&](MTL4::RenderPipelineColorAttachmentDescriptorArray* attachments)
        {
            for (size_t i = 0; i < std::min<size_t>(colorFormats.size(), 8); ++i)
            {
                MTL4::RenderPipelineColorAttachmentDescriptor* att = attachments->object(i);
                att->setPixelFormat(colorFormats[i]);
                att->setWriteMask(ToMetalColorWriteMask(colorWriteMask[i]));
                if (colorBlendEnable[i])
                {
                    att->setBlendingState(MTL4::BlendStateEnabled);
                    att->setSourceRGBBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].srcColorBlendFactor));
                    att->setDestinationRGBBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].dstColorBlendFactor));
                    att->setRgbBlendOperation(MTL::BlendOperationAdd);
                    att->setSourceAlphaBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].srcAlphaBlendFactor));
                    att->setDestinationAlphaBlendFactor(ToMetalBlendFactor(colorBlendEquation[i].dstAlphaBlendFactor));
                    att->setAlphaBlendOperation(MTL::BlendOperationAdd);
                }
                else
                {
                    att->setBlendingState(MTL4::BlendStateDisabled);
                }
            }
        };

        if (m_hasMeshShaders)
        {
            auto pipeDesc = NS::TransferPtr(MTL4::MeshRenderPipelineDescriptor::alloc()->init());
            if (m_objectStage.library)
            {
                auto objFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                objFn->setLibrary(m_objectStage.library.get());
                objFn->setName(NS::String::string(m_objectStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setObjectFunctionDescriptor(objFn.get());
            }
            if (m_meshStage.library)
            {
                auto meshFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                meshFn->setLibrary(m_meshStage.library.get());
                meshFn->setName(NS::String::string(m_meshStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setMeshFunctionDescriptor(meshFn.get());
            }
            if (m_fragmentStage.library)
            {
                auto fragFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
                fragFn->setLibrary(m_fragmentStage.library.get());
                fragFn->setName(NS::String::string(m_fragmentStage.entryPoint.c_str(), NS::UTF8StringEncoding));
                pipeDesc->setFragmentFunctionDescriptor(fragFn.get());
            }
            pipeDesc->setRasterSampleCount(std::max(sampleCount, 1u));
            pipeDesc->setAlphaToCoverageState(alphaToCoverage ? MTL4::AlphaToCoverageStateEnabled : MTL4::AlphaToCoverageStateDisabled);
            pipeDesc->setAlphaToOneState(alphaToOne ? MTL4::AlphaToOneStateEnabled : MTL4::AlphaToOneStateDisabled);
            pipeDesc->setRasterizationEnabled(rasterizationEnabled);
            if (m_device.supportsMeshIndirectCommandBuffers())
                pipeDesc->setSupportIndirectCommandBuffers(MTL4::IndirectCommandBufferSupportStateEnabled);
            configureAttachments(pipeDesc->colorAttachments());

            auto pso = NS::TransferPtr(m_device.getNativeCompiler()->newRenderPipelineState(pipeDesc.get(), nullptr, &error));
            if (!pso)
                throw std::runtime_error("Metal 4: failed to build mesh render pipeline: " + MetalErrorString(error));
            return pso;
        }

        auto pipeDesc = NS::TransferPtr(MTL4::RenderPipelineDescriptor::alloc()->init());
        if (m_vertexStage.library)
        {
            auto vertFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            vertFn->setLibrary(m_vertexStage.library.get());
            vertFn->setName(NS::String::string(m_vertexStage.entryPoint.c_str(), NS::UTF8StringEncoding));
            pipeDesc->setVertexFunctionDescriptor(vertFn.get());
        }
        if (m_fragmentStage.library)
        {
            auto fragFn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            fragFn->setLibrary(m_fragmentStage.library.get());
            fragFn->setName(NS::String::string(m_fragmentStage.entryPoint.c_str(), NS::UTF8StringEncoding));
            pipeDesc->setFragmentFunctionDescriptor(fragFn.get());
        }
        pipeDesc->setRasterSampleCount(std::max(sampleCount, 1u));
        pipeDesc->setAlphaToCoverageState(alphaToCoverage ? MTL4::AlphaToCoverageStateEnabled : MTL4::AlphaToCoverageStateDisabled);
        pipeDesc->setAlphaToOneState(alphaToOne ? MTL4::AlphaToOneStateEnabled : MTL4::AlphaToOneStateDisabled);
        pipeDesc->setRasterizationEnabled(rasterizationEnabled);
        configureAttachments(pipeDesc->colorAttachments());

        auto pso = NS::TransferPtr(m_device.getNativeCompiler()->newRenderPipelineState(pipeDesc.get(), nullptr, &error));
        if (!pso)
            throw std::runtime_error("Metal 4: failed to build render pipeline: " + MetalErrorString(error));
        return pso;
    }
}
