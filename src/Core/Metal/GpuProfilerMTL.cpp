#include "GpuProfilerMTL.h"
#include "CommandBufferMTL.h"
#include "DeviceMTL.h"
#include "../Log.h"

#include <algorithm>
#include <chrono>
#include <mach/mach_time.h>

namespace NRI
{
    GpuProfilerMTL::GpuProfilerMTL(DeviceMTL& device, uint32_t framesInFlight)
        : m_device(device)
        , m_framesInFlight(std::max(framesInFlight, 1u))
        , m_slotWrittenCounts(m_framesInFlight, 0u)
    {
        mach_timebase_info_data_t tb{};
        if (mach_timebase_info(&tb) == KERN_SUCCESS && tb.numer > 0 && tb.denom > 0)
        {
            m_timebaseNumer = tb.numer;
            m_timebaseDenom = tb.denom;
            m_timestampPeriod = static_cast<float>(static_cast<double>(tb.numer) / static_cast<double>(tb.denom));
        }

        ScopedAutoreleasePool pool;
        NS::Error* error = nullptr;
        auto desc = NS::TransferPtr(MTL4::CounterHeapDescriptor::alloc()->init());
        desc->setType(MTL4::CounterHeapTypeTimestamp);
        desc->setCount(kMaxQueriesPerSlot);

        m_counterHeaps.reserve(m_framesInFlight);
        for (uint32_t i = 0; i < m_framesInFlight; ++i)
        {
            auto heap = NS::TransferPtr(m_device.getNativeDevice()->newCounterHeap(desc.get(), &error));
            if (!heap)
            {
                NRI_LOG_WARN("Metal 4: MTL4::CounterHeap creation failed (GPU profiling disabled): {}", MetalErrorString(error));
                m_counterHeaps.clear();
                break;
            }
            m_counterHeaps.push_back(std::move(heap));
        }
    }

    bool GpuProfilerMTL::calibrate(uint64_t& outGpuTicks, int64_t& outHostNanoseconds)
    {
        MTL::Device* dev = m_device.getNativeDevice();
        if (!dev)
            return false;
        MTL::Timestamp cpuTs = 0;
        MTL::Timestamp gpuTs = 0;
        const auto hostBefore = std::chrono::steady_clock::now().time_since_epoch();
        dev->sampleTimestamps(&cpuTs, &gpuTs);
        const auto hostAfter = std::chrono::steady_clock::now().time_since_epoch();
        const int64_t nsBefore = std::chrono::duration_cast<std::chrono::nanoseconds>(hostBefore).count();
        const int64_t nsAfter = std::chrono::duration_cast<std::chrono::nanoseconds>(hostAfter).count();
        // MTL::Device::sampleTimestamps reports nanoseconds, whereas MTL4::CounterHeap timestamps are in Mach ticks.
        outGpuTicks = static_cast<uint64_t>(
            (static_cast<unsigned __int128>(gpuTs) * m_timebaseDenom) / m_timebaseNumer);
        outHostNanoseconds = nsBefore + (nsAfter - nsBefore) / 2;
        return gpuTs != 0;
    }

    void GpuProfilerMTL::beginFrame(uint32_t frameSlot)
    {
        ScopedAutoreleasePool pool;
        m_readbackTimestamps.clear();
        if (m_counterHeaps.empty())
            return;

        // Commit the previous active slot's written count before switching.
        if (m_activeSlot < m_slotWrittenCounts.size())
        {
            const uint32_t prevCursor = m_activeCursor.load(std::memory_order_relaxed);
            if (prevCursor > m_slotWrittenCounts[m_activeSlot])
                m_slotWrittenCounts[m_activeSlot] = prevCursor;
        }

        m_activeSlot = frameSlot % m_framesInFlight;
        const uint32_t written = m_slotWrittenCounts[m_activeSlot];
        MTL4::CounterHeap* heap = m_counterHeaps[m_activeSlot].get();

        if (written > 0 && heap)
        {
            if (NS::Data* data = heap->resolveCounterRange(NS::Range::Make(0, written)))
            {
                const auto* entries = static_cast<const MTL4::TimestampHeapEntry*>(data->bytes());
                const size_t entryCount = std::min<size_t>(written, static_cast<size_t>(data->length()) / sizeof(MTL4::TimestampHeapEntry));
                m_readbackTimestamps.reserve(entryCount);
                for (size_t i = 0; i < entryCount; ++i)
                {
                    if (entries[i].timestamp != 0)
                        m_readbackTimestamps.push_back({ static_cast<uint32_t>(i), entries[i].timestamp });
                }
            }
            heap->invalidateCounterRange(NS::Range::Make(0, written));
        }

        m_slotWrittenCounts[m_activeSlot] = 0;
        m_activeCursor.store(0, std::memory_order_relaxed);
    }

    void GpuProfilerMTL::resetQueries(CommandBuffer& /*cmd*/)
    {
        // Metal 4 invalidates each slot's dedicated counter heap on the host in beginFrame().
    }

    uint32_t GpuProfilerMTL::allocateQueryPair()
    {
        if (m_counterHeaps.empty())
            return InvalidQueryId;
        const uint32_t local = m_activeCursor.fetch_add(2u, std::memory_order_relaxed);
        if (local + 2u > kMaxQueriesPerSlot)
            return InvalidQueryId;
        return local;
    }

    void GpuProfilerMTL::writeTimestamp(CommandBuffer& cmd, uint32_t queryId)
    {
        if (m_counterHeaps.empty() || queryId >= kMaxQueriesPerSlot)
            return;
        auto& cmdMtl = static_cast<CommandBufferMTL&>(cmd);
        cmdMtl.writeTimestamp(m_counterHeaps[m_activeSlot].get(), queryId);
    }
}
