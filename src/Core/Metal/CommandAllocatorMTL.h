#pragma once

#include "../CommandAllocator.h"
#include "../TimelineSemaphore.h"
#include "MetalCommon.h"

namespace NRI
{
    class DeviceMTL;

    class CommandAllocatorMTL final : public CommandAllocator
    {
    public:
        CommandAllocatorMTL(DeviceMTL& device, CommandBufferReset resetMode, QueueType queue);
        ~CommandAllocatorMTL() override = default;

        std::unique_ptr<CommandBuffer> allocateCommandBuffer(uint32_t framesInFlight) override;
        void reset() override;

        MTL4::CommandAllocator* getNativeAllocator() const { return m_allocator.get(); }
        CommandBufferReset getResetMode() const { return m_resetMode; }

    private:
        DeviceMTL& m_device;
        CommandBufferReset m_resetMode = CommandBufferReset::PerCommandBuffer;
        QueueType m_queue = QueueType::Graphics;
        NS::SharedPtr<MTL4::CommandAllocator> m_allocator;
    };
}
