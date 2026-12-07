#pragma once

#include "../Buffer.h"
#include "MetalCommon.h"

namespace NRI
{
    class DeviceMTL;

    class BufferMTL final : public Buffer
    {
    public:
        BufferMTL(DeviceMTL& device, const BufferDesc& desc);
        ~BufferMTL() override;

        void* map(uint64_t offset, uint64_t size) override;
        void unmap() override;

        uint64_t getDeviceAddress() const override;
        uint64_t getSize() const override { return m_size; }
        void setDebugName(const char* name) override;

        MTL::Buffer* getNativeBuffer() const { return m_buffer.get(); }
        BufferUsage getUsage() const { return m_usage; }
        bool isHostVisible() const { return m_hostVisible; }

    private:
        DeviceMTL& m_device;
        NS::SharedPtr<MTL::Buffer> m_buffer;
        uint64_t m_size = 0;
        BufferUsage m_usage = BufferUsage::Storage;
        bool m_hostVisible = false;
    };
}
