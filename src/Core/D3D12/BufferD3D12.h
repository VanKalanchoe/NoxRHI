#pragma once
#include "D3D12Common.h"
#include "../Buffer.h"
#include "MemoryAllocatorD3D12.h"

#include <string>

namespace NRI
{
    class DeviceD3D12;

    class BufferD3D12 final : public Buffer
    {
    public:
        BufferD3D12(DeviceD3D12& device, const BufferDesc& desc);
        ~BufferD3D12() override;

        void* map(uint64_t offset, uint64_t size) override;
        void unmap() override;

        uint64_t getDeviceAddress() const override { return m_gpuAddress; }
        uint64_t getSize() const override { return m_size; }
        uint64_t getSparsePageSize() const override { return 0; }
        // With DRED on: ID3D12Object::SetName (the debug layer's messages and DRED's page fault report name the buffer).
        void setDebugName(const char* name) override;

        ID3D12Resource* getNativeBuffer() const { return m_buffer.resource.Get(); }
        D3D12_RESOURCE_STATES getInitialState() const { return m_initialState; }
        D3D12_RESOURCE_STATES getCurrentState() const { return m_currentState; }
        void setCurrentState(D3D12_RESOURCE_STATES state) { m_currentState = state; }
        bool isUploadHeap() const { return m_isUploadHeap; }
        bool isReadbackHeap() const { return m_isReadbackHeap; }

    private:
        DeviceD3D12& m_deviceD3D12;
        AllocatedBufferD3D12 m_buffer;
        uint64_t m_size = 0;
        uint64_t m_gpuAddress = 0;
        void* m_mappedPtr = nullptr;
        bool m_isMapped = false;
        bool m_isUploadHeap = false;
        bool m_isReadbackHeap = false;
        D3D12_RESOURCE_STATES m_initialState = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_currentState = D3D12_RESOURCE_STATE_COMMON;
        std::string m_debugName;
    };
}
