#include "TimelineSemaphoreMTL.h"
#include "DeviceMTL.h"

#include <stdexcept>

namespace NRI
{
    TimelineSemaphoreMTL::TimelineSemaphoreMTL(DeviceMTL& device, uint64_t initialValue)
    {
        ScopedAutoreleasePool pool;
        m_event = NS::TransferPtr(device.getNativeDevice()->newSharedEvent());
        if (!m_event)
            throw std::runtime_error("Metal 4: failed to create MTL::SharedEvent.");
        m_event->setSignaledValue(initialValue);
    }

    uint64_t TimelineSemaphoreMTL::getValue() const
    {
        return m_event ? m_event->signaledValue() : 0;
    }

    void TimelineSemaphoreMTL::wait(uint64_t value) const
    {
        if (!m_event)
            return;
        if (m_event->signaledValue() >= value)
            return;
        m_event->waitUntilSignaledValue(value, UINT64_MAX);
    }
}
