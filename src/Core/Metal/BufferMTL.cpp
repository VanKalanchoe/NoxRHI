#include "BufferMTL.h"
#include "DeviceMTL.h"

#include <algorithm>
#include <stdexcept>

namespace NRI
{
    BufferMTL::BufferMTL(DeviceMTL& device, const BufferDesc& desc)
        : m_device(device), m_size(desc.size), m_usage(desc.usage)
    {
        ScopedAutoreleasePool pool;

        if (desc.sparse)
            throw std::runtime_error("Metal 4: sparse buffers are not enabled yet.");

        const uint64_t allocSize = std::max<uint64_t>(desc.size, 16ull);

        MTL::ResourceOptions options = MTL::ResourceStorageModePrivate;
        switch (desc.usage)
        {
        case BufferUsage::Staging:
        case BufferUsage::Uniform:
        case BufferUsage::Storage:
        case BufferUsage::DescriptorHeap:
        case BufferUsage::Indirect:
        case BufferUsage::AccelerationStructureInstance:
        case BufferUsage::ShaderBindingTable:
        case BufferUsage::Readback:
            options = MTL::ResourceStorageModeShared;
            m_hostVisible = true;
            break;
        case BufferUsage::Vertex:
        case BufferUsage::Index:
        case BufferUsage::StorageStatic:
        case BufferUsage::IndirectStatic:
        case BufferUsage::AccelerationStructure:
        case BufferUsage::AccelerationStructureScratch:
            options = MTL::ResourceStorageModePrivate;
            m_hostVisible = false;
            break;
        }

        m_buffer = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(static_cast<NS::UInteger>(allocSize), options));
        if (!m_buffer)
            throw std::runtime_error("Metal 4: failed to allocate MTL::Buffer.");

        m_device.addResidentAllocation(m_buffer.get());
        m_device.registerBufferRange(m_buffer.get(), getDeviceAddress(), allocSize);
    }

    BufferMTL::~BufferMTL()
    {
        if (!m_buffer)
            return;
        const uint64_t gpuAddr = getDeviceAddress();
        auto buf = std::move(m_buffer);
        DeviceMTL* dev = &m_device;
        dev->enqueueDeferredDeletion([dev, gpuAddr, buf = std::move(buf)]() mutable
        {
            dev->unregisterBufferRange(gpuAddr);
            dev->removeResidentAllocation(buf.get());
            buf.reset();
        });
    }

    void* BufferMTL::map(uint64_t offset, uint64_t /*size*/)
    {
        if (!m_hostVisible || !m_buffer)
            return nullptr;
        auto* base = static_cast<uint8_t*>(m_buffer->contents());
        return base ? base + offset : nullptr;
    }

    void BufferMTL::unmap()
    {
        // Unified/shared memory on Apple Silicon is coherent once committed; no flush needed.
    }

    uint64_t BufferMTL::getDeviceAddress() const
    {
        return m_buffer ? static_cast<uint64_t>(m_buffer->gpuAddress()) : 0;
    }

    void BufferMTL::setDebugName(const char* name)
    {
        if (!m_buffer || !name || !name[0])
            return;
        ScopedAutoreleasePool pool;
        m_buffer->setLabel(NS::String::string(name, NS::UTF8StringEncoding));
    }
}
