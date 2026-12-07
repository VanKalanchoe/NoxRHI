#include "QueryPoolMTL.h"
#include "DeviceMTL.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace NRI
{
    QueryPoolMTL::QueryPoolMTL(DeviceMTL& device, const QueryPoolDesc& desc)
        : m_device(device), m_capacity(std::max(desc.capacity, 1u))
    {
        ScopedAutoreleasePool pool;

        const NS::UInteger byteSize = static_cast<NS::UInteger>(m_capacity) * sizeof(uint64_t);
        m_buffer = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(byteSize, MTL::ResourceStorageModeShared));
        if (!m_buffer)
            throw std::runtime_error("Metal 4: failed to allocate QueryPool buffer.");

        std::memset(m_buffer->contents(), 0xFF, byteSize);
        m_device.addResidentAllocation(m_buffer.get());
    }

    QueryPoolMTL::~QueryPoolMTL()
    {
        if (!m_buffer)
            return;
        auto buf = std::move(m_buffer);
        DeviceMTL* dev = &m_device;
        dev->enqueueDeferredDeletion([dev, buf = std::move(buf)]() mutable
        {
            dev->removeResidentAllocation(buf.get());
            buf.reset();
        });
    }

    bool QueryPoolMTL::getResults(uint32_t first, std::span<uint64_t> out) const
    {
        if (!m_buffer || first + out.size() > m_capacity)
            return false;
        const auto* values = static_cast<const uint64_t*>(m_buffer->contents());
        for (size_t i = 0; i < out.size(); ++i)
        {
            const uint64_t v = values[first + i];
            if (v == UINT64_MAX)
                return false;
            out[i] = v;
        }
        return true;
    }
}
