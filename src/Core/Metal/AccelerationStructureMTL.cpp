#include "AccelerationStructureMTL.h"
#include "DeviceMTL.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace NRI
{
    static_assert(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor) == 72,
                  "MTL::IndirectAccelerationStructureInstanceDescriptor must be 72 bytes");

    AccelerationStructureMTL::AccelerationStructureMTL(DeviceMTL& device, const AccelerationStructureDesc& desc)
        : m_device(device), m_type(desc.type), m_storageBuffer(desc.storageBuffer), m_size(desc.size)
    {
        ScopedAutoreleasePool pool;

        const NS::UInteger allocSize = std::max<NS::UInteger>(static_cast<NS::UInteger>(desc.size), 256);
        m_as = NS::TransferPtr(m_device.getNativeDevice()->newAccelerationStructure(allocSize));
        if (!m_as)
            throw std::runtime_error("Metal 4: failed to allocate MTL::AccelerationStructure.");

        m_device.addResidentAllocation(m_as.get());

        if (m_type == AccelerationStructureType::TopLevel)
        {
            m_irHeaderBuffer = NS::TransferPtr(m_device.getNativeDevice()->newBuffer(
                sizeof(IRRaytracingAccelerationStructureGPUHeader), MTL::ResourceStorageModeShared));
            if (!m_irHeaderBuffer)
                throw std::runtime_error("Metal 4: failed to allocate IRRaytracingAccelerationStructureGPUHeader buffer.");
            std::memset(m_irHeaderBuffer->contents(), 0, sizeof(IRRaytracingAccelerationStructureGPUHeader));
            auto* header = static_cast<IRRaytracingAccelerationStructureGPUHeader*>(m_irHeaderBuffer->contents());
            header->accelerationStructureID = m_as->gpuResourceID()._impl;
            header->addressOfInstanceContributions = 0;
            m_device.addResidentAllocation(m_irHeaderBuffer.get());
        }
    }

    AccelerationStructureMTL::~AccelerationStructureMTL()
    {
        if (!m_as && !m_irHeaderBuffer)
            return;
        auto as = std::move(m_as);
        auto hdr = std::move(m_irHeaderBuffer);
        DeviceMTL* dev = &m_device;
        dev->enqueueDeferredDeletion([dev, as = std::move(as), hdr = std::move(hdr)]() mutable
        {
            if (hdr)
                dev->removeResidentAllocation(hdr.get());
            if (as)
                dev->removeResidentAllocation(as.get());
            hdr.reset();
            as.reset();
        });
    }

    uint64_t AccelerationStructureMTL::getDeviceAddress() const
    {
        return m_as ? static_cast<uint64_t>(m_as->gpuResourceID()._impl) : 0;
    }

    uint64_t AccelerationStructureMTL::getIRHeaderGpuAddress() const
    {
        return m_irHeaderBuffer ? static_cast<uint64_t>(m_irHeaderBuffer->gpuAddress()) : 0;
    }

    NS::SharedPtr<MTL4::AccelerationStructureDescriptor> AccelerationStructureMTL::buildMTL4Descriptor(
        DeviceMTL& device,
        const AccelerationStructureBuildDesc& desc,
        uint64_t convertedInstancesAddr,
        uint64_t convertedInstancesSize)
    {
        MTL::AccelerationStructureUsage usage = MTL::AccelerationStructureUsageNone;
        if (desc.flags & AccelerationStructureBuildFlags::AllowUpdate)
            usage |= MTL::AccelerationStructureUsageRefit;
        if (desc.flags & AccelerationStructureBuildFlags::PreferFastBuild)
            usage |= MTL::AccelerationStructureUsagePreferFastBuild;
        if (desc.flags & AccelerationStructureBuildFlags::PreferFastTrace)
            usage |= MTL::AccelerationStructureUsagePreferFastIntersection;
        if (desc.flags & AccelerationStructureBuildFlags::LowMemory)
            usage |= MTL::AccelerationStructureUsageMinimizeMemory;

        if (desc.type == AccelerationStructureType::BottomLevel)
        {
            auto primDesc = NS::TransferPtr(MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init());
            primDesc->setUsage(usage);

            std::vector<NS::SharedPtr<MTL4::AccelerationStructureTriangleGeometryDescriptor>> ownedGeoms;
            std::vector<const NS::Object*> geomPtrs;
            ownedGeoms.reserve(desc.triangles.size());
            geomPtrs.reserve(desc.triangles.size());

            for (const AccelerationStructureTrianglesDesc& tri : desc.triangles)
            {
                auto gd = NS::TransferPtr(MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
                gd->setOpaque(tri.isOpaque);
                gd->setTriangleCount(tri.primitiveCount);
                gd->setVertexFormat(MTL::AttributeFormatFloat3);
                const uint32_t stride = tri.vertexStride != 0 ? tri.vertexStride : 12u;
                gd->setVertexStride(stride);

                if (tri.vertexBufferAddress != 0)
                {
                    const uint64_t vertAddr = tri.vertexBufferAddress + static_cast<uint64_t>(tri.firstVertex) * stride;
                    const uint64_t remaining = device.lookupRemainingBufferSize(vertAddr);
                    const uint64_t minLen = static_cast<uint64_t>(std::max(tri.maxVertex + 1u, tri.primitiveCount * 3u)) * stride;
                    gd->setVertexBuffer(MTL4::BufferRange::Make(vertAddr, remaining != 0 ? remaining : minLen));
                }

                if (tri.indexBufferAddress != 0)
                {
                    const uint64_t idxAddr = tri.indexBufferAddress + tri.primitiveOffset;
                    const uint64_t remaining = device.lookupRemainingBufferSize(idxAddr);
                    const uint64_t minLen = static_cast<uint64_t>(tri.primitiveCount) * 3ull * sizeof(uint32_t);
                    gd->setIndexType(MTL::IndexTypeUInt32);
                    gd->setIndexBuffer(MTL4::BufferRange::Make(idxAddr, remaining != 0 ? remaining : minLen));
                }

                geomPtrs.push_back(gd.get());
                ownedGeoms.push_back(std::move(gd));
            }
            // Boxes (procedural primitives): Metal reads the same six floats (MTLAxisAlignedBoundingBox).
            std::vector<NS::SharedPtr<MTL4::AccelerationStructureBoundingBoxGeometryDescriptor>> ownedBoxes;
            for (const AccelerationStructureAabbsDesc& boxes : desc.aabbs)
            {
                auto gd = NS::TransferPtr(MTL4::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init());
                gd->setOpaque(boxes.isOpaque);
                gd->setBoundingBoxCount(boxes.primitiveCount);
                gd->setBoundingBoxStride(boxes.stride);
                if (boxes.aabbBufferAddress != 0)
                {
                    const uint64_t remaining = device.lookupRemainingBufferSize(boxes.aabbBufferAddress);
                    gd->setBoundingBoxBuffer(MTL4::BufferRange::Make(boxes.aabbBufferAddress, remaining != 0 ? remaining : uint64_t(boxes.primitiveCount) * boxes.stride));
                }
                geomPtrs.push_back(gd.get());
                ownedBoxes.push_back(std::move(gd));
            }

            if (!geomPtrs.empty())
            {
                auto arr = NS::TransferPtr(NS::Array::alloc()->init(geomPtrs.data(), geomPtrs.size()));
                primDesc->setGeometryDescriptors(arr.get());
            }

            return NS::RetainPtr(static_cast<MTL4::AccelerationStructureDescriptor*>(primDesc.get()));
        }

        // Top-Level Acceleration Structure (TLAS) using Metal 4 Indirect Instance Descriptors (64-bit MTL::ResourceID per BLAS).
        auto instDesc = NS::TransferPtr(MTL4::InstanceAccelerationStructureDescriptor::alloc()->init());
        instDesc->setUsage(usage);
        instDesc->setInstanceCount(desc.instances.instanceCount);
        instDesc->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
        instDesc->setInstanceDescriptorStride(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));
        instDesc->setInstanceTransformationMatrixLayout(MTL::MatrixLayoutColumnMajor);
        if (convertedInstancesAddr != 0 && convertedInstancesSize > 0)
            instDesc->setInstanceDescriptorBuffer(MTL4::BufferRange::Make(convertedInstancesAddr, convertedInstancesSize));

        return NS::RetainPtr(static_cast<MTL4::AccelerationStructureDescriptor*>(instDesc.get()));
    }

    NS::SharedPtr<MTL::AccelerationStructureDescriptor> AccelerationStructureMTL::buildMTL3Descriptor(
        DeviceMTL& device,
        const AccelerationStructureBuildDesc& desc,
        uint64_t convertedInstancesAddr)
    {
        MTL::AccelerationStructureUsage usage = MTL::AccelerationStructureUsageNone;
        if (desc.flags & AccelerationStructureBuildFlags::AllowUpdate)
            usage |= MTL::AccelerationStructureUsageRefit;
        if (desc.flags & AccelerationStructureBuildFlags::PreferFastBuild)
            usage |= MTL::AccelerationStructureUsagePreferFastBuild;
        if (desc.flags & AccelerationStructureBuildFlags::PreferFastTrace)
            usage |= MTL::AccelerationStructureUsagePreferFastIntersection;
        if (desc.flags & AccelerationStructureBuildFlags::LowMemory)
            usage |= MTL::AccelerationStructureUsageMinimizeMemory;

        if (desc.type == AccelerationStructureType::BottomLevel)
        {
            auto primDesc = NS::TransferPtr(MTL::PrimitiveAccelerationStructureDescriptor::alloc()->init());
            primDesc->setUsage(usage);

            std::vector<NS::SharedPtr<MTL::AccelerationStructureTriangleGeometryDescriptor>> ownedGeoms;
            std::vector<const NS::Object*> geomPtrs;
            ownedGeoms.reserve(desc.triangles.size());
            geomPtrs.reserve(desc.triangles.size());

            for (const AccelerationStructureTrianglesDesc& tri : desc.triangles)
            {
                auto gd = NS::TransferPtr(MTL::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
                gd->setOpaque(tri.isOpaque);
                gd->setTriangleCount(tri.primitiveCount);
                gd->setVertexFormat(MTL::AttributeFormatFloat3);
                const uint32_t stride = tri.vertexStride != 0 ? tri.vertexStride : 12u;
                gd->setVertexStride(stride);

                if (tri.vertexBufferAddress != 0)
                {
                    uint64_t offset = 0, remaining = 0;
                    const uint64_t vertAddr = tri.vertexBufferAddress + static_cast<uint64_t>(tri.firstVertex) * stride;
                    if (MTL::Buffer* vb = device.lookupBuffer(vertAddr, offset, remaining))
                    {
                        gd->setVertexBuffer(vb);
                        gd->setVertexBufferOffset(static_cast<NS::UInteger>(offset));
                    }
                }

                if (tri.indexBufferAddress != 0)
                {
                    uint64_t offset = 0, remaining = 0;
                    const uint64_t idxAddr = tri.indexBufferAddress + tri.primitiveOffset;
                    if (MTL::Buffer* ib = device.lookupBuffer(idxAddr, offset, remaining))
                    {
                        gd->setIndexType(MTL::IndexTypeUInt32);
                        gd->setIndexBuffer(ib);
                        gd->setIndexBufferOffset(static_cast<NS::UInteger>(offset));
                    }
                }

                geomPtrs.push_back(gd.get());
                ownedGeoms.push_back(std::move(gd));
            }
            // Boxes (procedural primitives): Metal reads the same six floats (MTLAxisAlignedBoundingBox).
            std::vector<NS::SharedPtr<MTL::AccelerationStructureBoundingBoxGeometryDescriptor>> ownedBoxes;
            for (const AccelerationStructureAabbsDesc& boxes : desc.aabbs)
            {
                auto gd = NS::TransferPtr(MTL::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init());
                gd->setOpaque(boxes.isOpaque);
                gd->setBoundingBoxCount(boxes.primitiveCount);
                gd->setBoundingBoxStride(boxes.stride);
                uint64_t offset = 0, remaining = 0;
                if (MTL::Buffer* bb = boxes.aabbBufferAddress != 0 ? device.lookupBuffer(boxes.aabbBufferAddress, offset, remaining) : nullptr)
                {
                    gd->setBoundingBoxBuffer(bb);
                    gd->setBoundingBoxBufferOffset(static_cast<NS::UInteger>(offset));
                }
                geomPtrs.push_back(gd.get());
                ownedBoxes.push_back(std::move(gd));
            }

            if (!geomPtrs.empty())
            {
                auto arr = NS::TransferPtr(NS::Array::alloc()->init(geomPtrs.data(), geomPtrs.size()));
                primDesc->setGeometryDescriptors(arr.get());
            }

            return NS::RetainPtr(static_cast<MTL::AccelerationStructureDescriptor*>(primDesc.get()));
        }

        auto instDesc = NS::TransferPtr(MTL::InstanceAccelerationStructureDescriptor::alloc()->init());
        instDesc->setUsage(usage);
        instDesc->setInstanceCount(desc.instances.instanceCount);
        instDesc->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
        instDesc->setInstanceDescriptorStride(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));
        instDesc->setInstanceTransformationMatrixLayout(MTL::MatrixLayoutColumnMajor);
        if (convertedInstancesAddr != 0)
        {
            uint64_t offset = 0, remaining = 0;
            if (MTL::Buffer* ib = device.lookupBuffer(convertedInstancesAddr, offset, remaining))
            {
                instDesc->setInstanceDescriptorBuffer(ib);
                instDesc->setInstanceDescriptorBufferOffset(static_cast<NS::UInteger>(offset));
            }
        }
        return NS::RetainPtr(static_cast<MTL::AccelerationStructureDescriptor*>(instDesc.get()));
    }
}
