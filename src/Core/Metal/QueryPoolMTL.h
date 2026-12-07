#pragma once

#include "../QueryPool.h"
#include "MetalCommon.h"

namespace NRI
{
    class DeviceMTL;

    class QueryPoolMTL final : public QueryPool
    {
    public:
        QueryPoolMTL(DeviceMTL& device, const QueryPoolDesc& desc);
        ~QueryPoolMTL() override;

        uint32_t getCapacity() const override { return m_capacity; }
        bool getResults(uint32_t first, std::span<uint64_t> out) const override;

        MTL::Buffer* getNativeBuffer() const { return m_buffer.get(); }
        uint64_t getGPUAddress() const { return m_buffer ? static_cast<uint64_t>(m_buffer->gpuAddress()) : 0; }

    private:
        DeviceMTL& m_device;
        uint32_t m_capacity = 0;
        NS::SharedPtr<MTL::Buffer> m_buffer;
    };
}
