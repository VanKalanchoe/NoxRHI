#pragma once

#include "../AccelerationStructure.h"
#include "MetalCommon.h"

namespace NRI
{
    class DeviceMTL;

    class AccelerationStructureMTL final : public AccelerationStructure
    {
    public:
        AccelerationStructureMTL(DeviceMTL& device, const AccelerationStructureDesc& desc);
        ~AccelerationStructureMTL() override;

        uint64_t getDeviceAddress() const override;
        uint64_t getSize() const override { return m_size; }
        AccelerationStructureType getType() const override { return m_type; }
        Buffer* getBuffer() const override { return m_storageBuffer; }

        MTL::AccelerationStructure* getNativeAS() const { return m_as.get(); }
        uint64_t getIRHeaderGpuAddress() const;

        static NS::SharedPtr<MTL4::AccelerationStructureDescriptor> buildMTL4Descriptor(
            DeviceMTL& device,
            const AccelerationStructureBuildDesc& desc,
            uint64_t convertedInstancesAddr,
            uint64_t convertedInstancesSize);

        // Classic Metal 3 descriptor for Apple7/Apple8 GPUs (M1/M2) where MTL4 RT descriptors require Apple9+.
        static NS::SharedPtr<MTL::AccelerationStructureDescriptor> buildMTL3Descriptor(
            DeviceMTL& device,
            const AccelerationStructureBuildDesc& desc,
            uint64_t convertedInstancesAddr);

    private:
        DeviceMTL& m_device;
        AccelerationStructureType m_type = AccelerationStructureType::BottomLevel;
        Buffer* m_storageBuffer = nullptr;
        uint64_t m_size = 0;
        NS::SharedPtr<MTL::AccelerationStructure> m_as;
        NS::SharedPtr<MTL::Buffer> m_irHeaderBuffer;
    };
}
