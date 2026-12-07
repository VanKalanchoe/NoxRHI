#pragma once

#include "../CommandBuffer.h"
#include "../Pipeline.h"
#include "MetalCommon.h"

#include <array>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace NRI
{
    class DeviceMTL;
    class ShaderCompiler;

    class PipelineMTL final : public Pipeline
    {
    public:
        PipelineMTL(DeviceMTL& device, const PipelineDesc& desc, ShaderCompiler& compiler);
        ~PipelineMTL() override = default;

        PipelineType getType() const { return m_type; }
        bool hasMeshShaders() const { return m_hasMeshShaders; }

        MTL::ComputePipelineState* getComputePipeline() const { return m_computePipeline.get(); }
        MTL::Size getComputeThreadgroupSize() const { return m_computeThreadgroupSize; }
        MTL::Size getObjectThreadgroupSize() const { return m_objectThreadgroupSize; }
        MTL::Size getMeshThreadgroupSize() const { return m_meshThreadgroupSize; }
        uint32_t getComputePushBufferIndex() const { return m_computePushIndex; }
        uint32_t getVertexPushBufferIndex() const { return m_vertexStage.pushBufferIndex; }
        uint32_t getFragmentPushBufferIndex() const { return m_fragmentStage.pushBufferIndex; }
        uint32_t getObjectPushBufferIndex() const { return m_objectStage.pushBufferIndex; }
        uint32_t getMeshPushBufferIndex() const { return m_meshStage.pushBufferIndex; }

        MTL::RenderPipelineState* resolveGraphicsPipeline(const std::vector<MTL::PixelFormat>& colorFormats,
                                                          uint32_t sampleCount,
                                                          const std::array<bool, 8>& colorBlendEnable,
                                                          const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                          const std::array<uint32_t, 8>& colorWriteMask,
                                                          bool alphaToCoverage,
                                                          bool alphaToOne,
                                                          bool rasterizationEnabled);

    private:
        struct CompiledStage
        {
            NS::SharedPtr<MTL::Library> library;
            std::string entryPoint;
            MTL::Size threadgroupSize{ 1, 1, 1 };
            uint32_t pushBufferIndex = ~0u;
        };

        CompiledStage compileStage(const ShaderStageDesc& stageDesc, ShaderCompiler& compiler, bool forceCompile);
        NS::SharedPtr<MTL::RenderPipelineState> buildGraphicsVariant(const std::vector<MTL::PixelFormat>& colorFormats,
                                                                     uint32_t sampleCount,
                                                                     const std::array<bool, 8>& colorBlendEnable,
                                                                     const std::array<ColorBlendEquation, 8>& colorBlendEquation,
                                                                     const std::array<uint32_t, 8>& colorWriteMask,
                                                                     bool alphaToCoverage,
                                                                     bool alphaToOne,
                                                                     bool rasterizationEnabled);

        DeviceMTL& m_device;
        PipelineType m_type = PipelineType::Graphics;
        bool m_hasMeshShaders = false;
        uint32_t m_computePushIndex = ~0u;

        NS::SharedPtr<MTL::ComputePipelineState> m_computePipeline;
        MTL::Size m_computeThreadgroupSize{ 1, 1, 1 };

        CompiledStage m_vertexStage;
        CompiledStage m_fragmentStage;
        CompiledStage m_objectStage;
        CompiledStage m_meshStage;
        MTL::Size m_objectThreadgroupSize{ 1, 1, 1 };
        MTL::Size m_meshThreadgroupSize{ 1, 1, 1 };

        std::mutex m_variantMutex;
        std::unordered_map<uint64_t, NS::SharedPtr<MTL::RenderPipelineState>> m_graphicsVariants;
    };
}
