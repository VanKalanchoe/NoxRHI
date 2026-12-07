#pragma once

#include "../TimelineSemaphore.h"
#include "MetalCommon.h"

namespace NRI
{
    class DeviceMTL;

    class TimelineSemaphoreMTL final : public TimelineSemaphore
    {
    public:
        TimelineSemaphoreMTL(DeviceMTL& device, uint64_t initialValue);
        ~TimelineSemaphoreMTL() override = default;

        uint64_t getValue() const override;
        void wait(uint64_t value) const override;

        MTL::SharedEvent* getNativeEvent() const { return m_event.get(); }

    private:
        NS::SharedPtr<MTL::SharedEvent> m_event;
    };
}
