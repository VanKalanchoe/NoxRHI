#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <utility>

namespace NRI
{
    struct QueueTimelineValues
    {
        uint64_t graphics = 0;
        uint64_t transfer = 0;
        uint64_t compute = 0;
    };

    // Thread-safe deferred deletion queue keyed by GPU queue timeline values.
    // Every destroyed GPU resource is held in a pending staging list until the next
    // frame/queue submission stamps it with that submission's timeline values, and is
    // then released once all queues have reached or passed those timeline values.
    class DeferredDeletionQueue
    {
    public:
        static bool isCollectingOnCurrentThread() noexcept { return t_collecting; }

        template <typename Fn>
        void enqueue(Fn&& destroyer)
        {
            std::lock_guard lock(m_mutex);
            m_pending.push_back(std::function<void()>(std::forward<Fn>(destroyer)));
        }

        template <typename Fn>
        void enqueue(const QueueTimelineValues& fenceValues, Fn&& destroyer)
        {
            std::lock_guard lock(m_mutex);
            m_entries.push_back(Entry{ fenceValues, std::function<void()>(std::forward<Fn>(destroyer)) });
        }

        void stampPending(const QueueTimelineValues& submitted)
        {
            std::lock_guard lock(m_mutex);
            while (!m_pending.empty())
            {
                m_entries.push_back(Entry{ submitted, std::move(m_pending.front()) });
                m_pending.pop_front();
            }
        }

        void collect(const QueueTimelineValues& completed)
        {
            std::deque<Entry> ready;
            {
                std::lock_guard lock(m_mutex);
                auto it = m_entries.begin();
                while (it != m_entries.end())
                {
                    if (it->values.graphics <= completed.graphics &&
                        it->values.transfer <= completed.transfer &&
                        it->values.compute <= completed.compute)
                    {
                        ready.push_back(std::move(*it));
                        it = m_entries.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
            }
            const bool prev = t_collecting;
            t_collecting = true;
            try
            {
                for (Entry& entry : ready)
                {
                    if (entry.destroy)
                        entry.destroy();
                }
            }
            catch (...)
            {
                t_collecting = prev;
                throw;
            }
            t_collecting = prev;
        }

        void drain()
        {
            const bool prev = t_collecting;
            t_collecting = true;
            try
            {
                for (;;)
                {
                    std::deque<Entry> batch;
                    std::deque<std::function<void()>> pendingBatch;
                    {
                        std::lock_guard lock(m_mutex);
                        if (m_entries.empty() && m_pending.empty())
                            break;
                        batch.swap(m_entries);
                        pendingBatch.swap(m_pending);
                    }
                    for (Entry& entry : batch)
                    {
                        if (entry.destroy)
                            entry.destroy();
                    }
                    for (auto& fn : pendingBatch)
                    {
                        if (fn)
                            fn();
                    }
                }
            }
            catch (...)
            {
                t_collecting = prev;
                throw;
            }
            t_collecting = prev;
        }

        bool empty() const
        {
            std::lock_guard lock(m_mutex);
            return m_entries.empty() && m_pending.empty();
        }

    private:
        struct Entry
        {
            QueueTimelineValues values;
            std::function<void()> destroy;
        };

        static inline thread_local bool t_collecting = false;
        mutable std::mutex m_mutex;
        std::deque<std::function<void()>> m_pending;
        std::deque<Entry> m_entries;
    };
}
