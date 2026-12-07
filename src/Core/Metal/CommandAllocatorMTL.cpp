#include "CommandAllocatorMTL.h"
#include "CommandBufferMTL.h"
#include "DeviceMTL.h"

#include <stdexcept>

namespace NRI
{
    CommandAllocatorMTL::CommandAllocatorMTL(DeviceMTL& device, CommandBufferReset resetMode, QueueType queue)
        : m_device(device), m_resetMode(resetMode), m_queue(queue)
    {
        ScopedAutoreleasePool pool;
        m_allocator = NS::TransferPtr(m_device.getNativeDevice()->newCommandAllocator());
        if (!m_allocator)
            throw std::runtime_error("Metal 4: failed to create MTL4::CommandAllocator.");
    }

    std::unique_ptr<CommandBuffer> CommandAllocatorMTL::allocateCommandBuffer(uint32_t framesInFlight)
    {
        return std::make_unique<CommandBufferMTL>(m_device, *this, framesInFlight, m_resetMode);
    }

    void CommandAllocatorMTL::reset()
    {
        if (m_allocator)
            m_allocator->reset();
    }
}
