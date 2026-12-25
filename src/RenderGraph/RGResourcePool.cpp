#include "NRIRenderGraph/RGResourcePool.h"

#include <algorithm>
#include <cstring>

namespace nri
{
    RGResourcePool::~RGResourcePool()
    {
        ReleaseAll();
    }

    void RGResourcePool::Initialize(Device& device, DescriptorHeap& resourceHeap)
    {
        m_Device = &device;
        m_ResourceHeap = &resourceHeap;
    }

    void RGResourcePool::BeginFrame(uint64_t frameNumber)
    {
        m_Frame = frameNumber;

        auto released = std::remove_if(m_PendingReleases.begin(), m_PendingReleases.end(), [this](PendingRelease& release)
        {
            if (release.ReleaseFrame > m_Frame)
                return false;
            DestroyTexture(release.TextureResource);
            DestroyBuffer(release.BufferResource);
            return true;
        });
        m_PendingReleases.erase(released, m_PendingReleases.end());
    }

    void RGResourcePool::EndFrame()
    {
        const auto unused = [this](uint64_t lastUsedFrame) { return lastUsedFrame + UnusedKeepFrames < m_Frame; };

        ReleaseIdle();

        for (auto it = m_TextureHistories.begin(); it != m_TextureHistories.end();)
        {
            if (!unused(it->second.LastUsedFrame))
            {
                ++it;
                continue;
            }
            for (std::unique_ptr<TextureEntry>& texture : it->second.Textures)
                ScheduleRelease(std::move(texture));
            it = m_TextureHistories.erase(it);
        }

        for (auto it = m_BufferHistories.begin(); it != m_BufferHistories.end();)
        {
            if (!unused(it->second.LastUsedFrame))
            {
                ++it;
                continue;
            }
            for (std::unique_ptr<BufferEntry>& buffer : it->second.Buffers)
                ScheduleRelease(std::move(buffer));
            it = m_BufferHistories.erase(it);
        }
    }

    void RGResourcePool::ReleaseIdle()
    {
        const auto idle = [this](uint64_t lastUsedFrame) { return lastUsedFrame + UnusedKeepFrames < m_Frame; };
        uint64_t bytes = 0;
        for (const std::unique_ptr<TextureEntry>& texture : m_Textures)
            bytes += idle(texture->LastUsedFrame) ? EstimateTextureBytes(texture->Key) : 0;
        for (const std::unique_ptr<BufferEntry>& buffer : m_Buffers)
            bytes += idle(buffer->LastUsedFrame) ? buffer->Key.Size : 0;

        while (bytes > IdleBudgetBytes)
        {
            const auto older = [](const auto& a, const auto& b) { return a->LastUsedFrame < b->LastUsedFrame; };
            const auto texture = std::min_element(m_Textures.begin(), m_Textures.end(), older);
            const auto buffer = std::min_element(m_Buffers.begin(), m_Buffers.end(), older);
            if (texture != m_Textures.end() && (buffer == m_Buffers.end() || (*texture)->LastUsedFrame <= (*buffer)->LastUsedFrame))
            {
                bytes -= std::min(bytes, EstimateTextureBytes((*texture)->Key));
                ScheduleRelease(std::move(*texture));
                *texture = std::move(m_Textures.back());
                m_Textures.pop_back();
            }
            else if (buffer != m_Buffers.end())
            {
                bytes -= std::min(bytes, (*buffer)->Key.Size);
                ScheduleRelease(std::move(*buffer));
                *buffer = std::move(m_Buffers.back());
                m_Buffers.pop_back();
            }
            else
                break;
        }
    }

    RGResourcePool::TextureEntry& RGResourcePool::AcquireTransientTexture(const RGTextureKey& key, uint32_t firstPass, uint32_t lastPass)
    {
        for (std::unique_ptr<TextureEntry>& texture : m_Textures)
        {
            if (texture->Key != key)
                continue;
            if (texture->BusyFrame == m_Frame && texture->BusyUntilPass >= firstPass)
                continue;

            texture->BusyFrame = m_Frame;
            texture->BusyUntilPass = lastPass;
            texture->LastUsedFrame = m_Frame;
            return *texture;
        }

        TextureEntry& texture = *m_Textures.emplace_back(CreateTexture(key));
        texture.BusyFrame = m_Frame;
        texture.BusyUntilPass = lastPass;
        texture.LastUsedFrame = m_Frame;
        return texture;
    }

    RGResourcePool::BufferEntry& RGResourcePool::AcquireTransientBuffer(const RGBufferKey& key, uint32_t firstPass, uint32_t lastPass)
    {
        for (std::unique_ptr<BufferEntry>& buffer : m_Buffers)
        {
            if (buffer->Key != key)
                continue;
            if (buffer->BusyFrame == m_Frame && buffer->BusyUntilPass >= firstPass)
                continue;

            buffer->BusyFrame = m_Frame;
            buffer->BusyUntilPass = lastPass;
            buffer->LastUsedFrame = m_Frame;
            return *buffer;
        }

        BufferEntry& buffer = *m_Buffers.emplace_back(CreateBuffer(key));
        buffer.BusyFrame = m_Frame;
        buffer.BusyUntilPass = lastPass;
        buffer.LastUsedFrame = m_Frame;
        return buffer;
    }

    RGResourcePool::TextureHistory& RGResourcePool::AcquireTextureHistory(const std::string& name, const RGTextureKey& key, uint32_t count, bool& outCreated)
    {
        TextureHistory& history = m_TextureHistories[name];
        outCreated = history.Key != key || history.Textures.size() != count;
        if (outCreated)
        {
            for (std::unique_ptr<TextureEntry>& texture : history.Textures)
                ScheduleRelease(std::move(texture));
            history.Textures.clear();

            history.Key = key;
            for (uint32_t i = 0; i < count; ++i)
                history.Textures.push_back(CreateTexture(key));
        }
        history.LastUsedFrame = m_Frame;
        return history;
    }

    RGResourcePool::BufferHistory& RGResourcePool::AcquireBufferHistory(const std::string& name, const RGBufferKey& key, uint32_t count, bool& outCreated)
    {
        BufferHistory& history = m_BufferHistories[name];
        outCreated = history.Key != key || history.Buffers.size() != count;
        if (outCreated)
        {
            for (std::unique_ptr<BufferEntry>& buffer : history.Buffers)
                ScheduleRelease(std::move(buffer));
            history.Buffers.clear();

            history.Key = key;
            for (uint32_t i = 0; i < count; ++i)
                history.Buffers.push_back(CreateBuffer(key));
        }
        history.LastUsedFrame = m_Frame;
        return history;
    }

    void RGResourcePool::ReleaseAll()
    {
        for (PendingRelease& release : m_PendingReleases)
        {
            DestroyTexture(release.TextureResource);
            DestroyBuffer(release.BufferResource);
        }
        m_PendingReleases.clear();

        for (std::unique_ptr<TextureEntry>& texture : m_Textures)
            DestroyTexture(texture);
        m_Textures.clear();

        for (std::unique_ptr<BufferEntry>& buffer : m_Buffers)
            DestroyBuffer(buffer);
        m_Buffers.clear();

        for (auto& [name, history] : m_TextureHistories)
        {
            for (std::unique_ptr<TextureEntry>& texture : history.Textures)
                DestroyTexture(texture);
        }
        m_TextureHistories.clear();

        for (auto& [name, history] : m_BufferHistories)
        {
            for (std::unique_ptr<BufferEntry>& buffer : history.Buffers)
                DestroyBuffer(buffer);
        }
        m_BufferHistories.clear();
    }

    std::unique_ptr<RGResourcePool::TextureEntry> RGResourcePool::CreateTexture(const RGTextureKey& key)
    {
        auto texture = std::make_unique<TextureEntry>();
        texture->Key = key;

        TextureDesc desc{};
        desc.width = key.Width;
        desc.height = key.Height;
        desc.mipLevels = key.MipLevels;
        desc.sampleCount = 1;
        desc.usage = key.Usage;
        desc.format = key.Format;
        desc.directFormat = UINT32_MAX;
        texture->Handle = m_Device->createTexture(desc);

        if (m_ResourceHeap)
        {
            if (key.Usage == NRI_TEXTURE_USAGE_STORAGE || key.ShaderWrite)
            {
                m_ResourceHeap->registerTexture(texture->Handle, NRI_TEXTURE_USAGE_SHADER_RESOURCE);
                for (uint32_t mip = 0; mip < key.MipLevels; ++mip)
                    texture->StorageSlots.push_back(m_ResourceHeap->registerStorageTextureMip(texture->Handle, mip));
            }
            else
            {
                m_ResourceHeap->registerTexture(texture->Handle);
            }
        }

        m_TextureMemory += EstimateTextureBytes(key);
        return texture;
    }

    std::unique_ptr<RGResourcePool::BufferEntry> RGResourcePool::CreateBuffer(const RGBufferKey& key)
    {
        auto buffer = std::make_unique<BufferEntry>();
        buffer->Key = key;
        buffer->Handle = m_Device->createBuffer(BufferDesc{ .size = key.Size, .usage = key.Usage });

        const bool isD3D12 = m_Device->getAPI() == NRI_GRAPHICS_API_D3D12;
        const bool usesDescriptorBuffers = isD3D12 || m_Device->getAPI() == NRI_GRAPHICS_API_METAL;
        if (key.Usage == NRI_BUFFER_USAGE_STORAGE && !isD3D12)
        {
            void* mapped = buffer->Handle.map(0, key.Size);
            if (mapped)
            {
                std::memset(mapped, 0, key.Size);
                buffer->Handle.unmap();
            }
        }

        if (usesDescriptorBuffers && m_ResourceHeap && key.Size > 0)
        {
            const bool canSrv = key.Usage != NRI_BUFFER_USAGE_READBACK &&
                                key.Usage != NRI_BUFFER_USAGE_ACCELERATION_STRUCTURE &&
                                key.Usage != NRI_BUFFER_USAGE_DESCRIPTOR_HEAP;
            const bool canUav = key.Usage == NRI_BUFFER_USAGE_STORAGE ||
                                key.Usage == NRI_BUFFER_USAGE_STORAGE_STATIC ||
                                key.Usage == NRI_BUFFER_USAGE_INDIRECT ||
                                key.Usage == NRI_BUFFER_USAGE_INDIRECT_STATIC ||
                                key.Usage == NRI_BUFFER_USAGE_ACCELERATION_STRUCTURE_SCRATCH;
            if (canSrv)
                buffer->ReadSlot = m_ResourceHeap->registerBuffer(buffer->Handle, key.Size);
            if (canUav)
                buffer->WriteSlot = m_ResourceHeap->registerStorageBuffer(buffer->Handle, key.Size);
        }

        m_BufferMemory += key.Size;
        return buffer;
    }

    void RGResourcePool::DestroyTexture(std::unique_ptr<TextureEntry>& texture)
    {
        if (!texture)
            return;

        if (m_ResourceHeap)
        {
            const uint32_t primarySlot = texture->Handle.getDescriptorSlot();
            if (primarySlot != ~0u)
                m_ResourceHeap->unregisterTexture(primarySlot);
            for (uint32_t slot : texture->StorageSlots)
                m_ResourceHeap->unregisterTexture(slot);
        }

        m_TextureMemory -= EstimateTextureBytes(texture->Key);
        texture.reset();
    }

    void RGResourcePool::DestroyBuffer(std::unique_ptr<BufferEntry>& buffer)
    {
        if (!buffer)
            return;

        if (m_ResourceHeap)
        {
            if (buffer->ReadSlot != ~0u)
                m_ResourceHeap->unregisterBuffer(buffer->ReadSlot);
            if (buffer->WriteSlot != ~0u)
                m_ResourceHeap->unregisterBuffer(buffer->WriteSlot);
        }

        m_BufferMemory -= buffer->Key.Size;
        buffer.reset();
    }

    void RGResourcePool::ScheduleRelease(std::unique_ptr<TextureEntry> texture)
    {
        if (texture)
            m_PendingReleases.push_back({ m_Frame + ReleaseDelayFrames, std::move(texture), nullptr });
    }

    void RGResourcePool::ScheduleRelease(std::unique_ptr<BufferEntry> buffer)
    {
        if (buffer)
            m_PendingReleases.push_back({ m_Frame + ReleaseDelayFrames, nullptr, std::move(buffer) });
    }

    uint64_t RGResourcePool::EstimateTextureBytes(const RGTextureKey& key)
    {
        return estimateTextureBytes(TextureDesc{
            .width = key.Width,
            .height = key.Height,
            .mipLevels = key.MipLevels,
            .usage = key.Usage,
            .format = key.Format
        });
    }
}
