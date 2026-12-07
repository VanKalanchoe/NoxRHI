#pragma once

#include <memory>

#include "../../Core/Device.h"
#include "StreamlineContext.h"
#include "NRI/Extensions/NRIUpscaler.h"

namespace NRI
{
    bool isMetalFXType(NriUpscalerType type);
    bool isMetalFXUpscalerSupported(Device& device, NriUpscalerType type);

    class MetalFXUpscaler
    {
    public:
        MetalFXUpscaler(std::shared_ptr<Device> device, NriUpscalerType type);
        ~MetalFXUpscaler();

        NriResult getOptimalSettings(NriUpscalerMode mode, Extent2D outputSize, NriUpscalerOptimalSettings& outSettings) const;
        void reset();
        bool evaluate(CommandBuffer& cmd, const UpscalerTextures& textures, const NriUpscalerEvaluateDesc& desc);

    private:
        struct Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
