#pragma once

#include "../CommandBuffer.h"
#include "../Pipeline.h"
#include "MetalCommon.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <memory>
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
        struct BuildStats
        {
            size_t Parallel = 0;
            size_t Compiled = 0;
            size_t Failed = 0;
        };

        PipelineMTL(DeviceMTL& device, const PipelineDesc& desc, ShaderCompiler& compiler);
        ~PipelineMTL() override;

        static void PrecompileModules(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir);
        static bool CompileModulesNow(const std::vector<std::string>& sources, ShaderCompiler& compiler, const std::string& shaderCacheDir);
        static BuildStats FinishPendingBuilds();
        static void ClearDeviceLibraryCache(MTL::Device* device);

        bool isBuiltOnPool() const { return static_cast<bool>(m_async); }
        void ensureBuilt() const;
        std::string buildError() const override;
        bool buildFailed() const override;

        PipelineType getType() const { return m_type; }
        bool hasMeshShaders() const { ensureBuilt(); return m_hasMeshShaders; }
        bool vertexNeedsDrawParams() const { ensureBuilt(); return m_vertexStage.needsDrawParams; }

        MTL::ComputePipelineState* getComputePipeline() const { ensureBuilt(); return m_computePipeline.get(); }
        MTL::Size getComputeThreadgroupSize() const { ensureBuilt(); return m_computeThreadgroupSize; }
        MTL::Size getObjectThreadgroupSize() const { ensureBuilt(); return m_objectThreadgroupSize; }
        MTL::Size getMeshThreadgroupSize() const { ensureBuilt(); return m_meshThreadgroupSize; }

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
            bool needsDrawParams = false;
        };

        struct AsyncBuild
        {
            std::mutex Mutex;
            std::condition_variable Finished;
            bool Done = false;
            bool Compiled = false;
            std::exception_ptr Error;
            PipelineDesc Desc;
            ShaderCompiler* Compiler = nullptr;
        };

        void build(const PipelineDesc& desc, ShaderCompiler& compiler);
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
        std::string m_debugName;
        bool m_hasMeshShaders = false;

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

        std::shared_ptr<AsyncBuild> m_async;
        mutable std::atomic<bool> m_ready{ false };
    };
}
