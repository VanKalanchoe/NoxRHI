#include "UpscalerExtension.h"
#include "StreamlineContext.h"

namespace NRI
{
    UpscalerExtension::UpscalerExtension(std::shared_ptr<Device> device, NriUpscalerType type)
        : m_device(std::move(device)), m_type(type)
    {
        if (m_device && isMetalFXType(type))
            m_metalFX = std::make_unique<MetalFXUpscaler>(m_device, type);
    }

    UpscalerExtension::~UpscalerExtension()
    {
        // Streamline's slFreeResources frees GPU allocations synchronously; wait for idle first.
        if (!m_metalFX && m_device && !m_device->isShuttingDown())
            m_device->waitIdle();
        reset();
    }

    NriResult UpscalerExtension::getOptimalSettings(NriUpscalerMode mode, Extent2D outputSize, NriUpscalerOptimalSettings& outSettings) const
    {
        if (m_metalFX)
            return m_metalFX->getOptimalSettings(mode, outputSize, outSettings);

        auto* slCtx = m_device ? m_device->getStreamlineContext() : nullptr;
        if (!slCtx)
        {
            outSettings.renderSize = { outputSize.width, outputSize.height };
            outSettings.minRenderSize = { outputSize.width, outputSize.height };
            outSettings.maxRenderSize = { outputSize.width, outputSize.height };
            outSettings.optimalSharpness = 0.0f;
            return NRI_SUCCESS;
        }
        return slCtx->getOptimalSettings(m_type, mode, outputSize, outSettings);
    }

    void UpscalerExtension::reset()
    {
        if (m_metalFX)
        {
            m_metalFX->reset();
            return;
        }
        if (auto* slCtx = m_device ? m_device->getStreamlineContext() : nullptr)
            slCtx->resetViewport();
    }

    bool UpscalerExtension::evaluate(CommandBuffer& cmd, const UpscalerTextures& textures, const NriUpscalerEvaluateDesc& desc)
    {
        if (m_metalFX)
            return m_metalFX->evaluate(cmd, textures, desc);

        auto* slCtx = m_device ? m_device->getStreamlineContext() : nullptr;
        return slCtx ? slCtx->evaluate(*m_device, cmd, m_type, textures, desc) : false;
    }
}
