#pragma once

#include "../GpuProfiler.h"
#include "MetalCommon.h"

#include <atomic>
#include <vector>

namespace NRI
{
    class DeviceMTL;

    class GpuProfilerMTL final : public GpuProfiler
    {
    public:
        static constexpr uint32_t kMaxQueriesPerSlot = 512;

        GpuProfilerMTL(DeviceMTL& device, uint32_t framesInFlight);
        ~GpuProfilerMTL() override = default;

        bool isSupported() const override { return !m_counterHeaps.empty(); }
        float getTimestampPeriod() const override { return m_timestampPeriod; }
        uint32_t getTimestampValidBits() const override { return 64u; }
        bool calibrate(uint64_t& outGpuTicks, int64_t& outHostNanoseconds) override;

        void beginFrame(uint32_t frameSlot) override;
        std::span<const GpuTimestamp> getReadbackTimestamps() const override { return m_readbackTimestamps; }
        void resetQueries(CommandBuffer& cmd) override;

        uint32_t allocateQueryPair() override;
        void writeTimestamp(CommandBuffer& cmd, uint32_t queryId) override;

        bool isPipelineStatisticsSupported() const override { return false; }
        uint32_t allocateStatisticsQuery() override { return InvalidQueryId; }
        void beginStatistics(CommandBuffer&, uint32_t) override {}
        void endStatistics(CommandBuffer&, uint32_t) override {}
        std::span<const GpuPipelineStatistics> getReadbackStatistics() const override { return {}; }

    private:
        DeviceMTL& m_device;
        uint32_t m_framesInFlight = 1;
        float m_timestampPeriod = 1.0f;
        uint32_t m_timebaseNumer = 1;
        uint32_t m_timebaseDenom = 1;
        uint32_t m_activeSlot = 0;
        std::vector<NS::SharedPtr<MTL4::CounterHeap>> m_counterHeaps;
        std::vector<uint32_t> m_slotWrittenCounts;
        std::atomic<uint32_t> m_activeCursor{ 0 };
        std::vector<GpuTimestamp> m_readbackTimestamps;
    };
}
