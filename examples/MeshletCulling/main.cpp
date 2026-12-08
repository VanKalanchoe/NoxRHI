// MeshletCulling -- task + mesh shaders from one Slang source (meshlet_culling.slang) on Vulkan and Direct3D 12.
//
//   MeshletCulling.exe --vk      MeshletCulling.exe --dx12
//
// 576 spheres split into meshlets (<= 64 vertices, <= 64 triangles, the Nox engine's limits, with a bounding sphere and a normal cone). A task shader culls each
// meshlet against the frustum and its cone and launches mesh shaders for the visible ones; the window title shows how many were drawn
// (read back from the GPU). The meshlet triangle stream is packed bytes, as in the Nox engine -- read with LoadByte, since DXIL has no
// 8-bit types.
//   F: freeze the culling camera (fly away and look at what was culled)     C: meshlet / instance colours     Space: pause
//   --no-cull: every meshlet drawn     --indirect: the draw's group count read by the GPU from an argument buffer (drawMeshTasksIndirect,
//   as the Nox engine draws) instead of a direct drawMeshTasks     --shader-checks (every example): the mesh shader's NoxIndex / NOX_CHECK
//   report an out-of-range index instead of faulting the GPU

#include "../Common/ExampleApp.h"

#include <unordered_map>

namespace
{
    struct Meshlet
    {
        uint32_t vertexOffset, triangleOffset, vertexCount, triangleCount;
        float sphere[4];
        float cone[4];
    };

    struct Vertex
    {
        float position[4];
        float normal[4];
    };

    struct Instance
    {
        float positionScale[4];
        float color[4];
    };

    struct View
    {
        nox::Mat4 viewProj;
        nox::Float4 cullPlanes[5];
        nox::Float4 cullPosition;
        uint32_t meshletCount, instanceCount, colorMode, flags;
        uint32_t vertexTotal, meshletVertexTotal, triangleByteTotal, padding; // (the bounds the shader checks test)
    };

    struct Push
    {
        uint64_t view, meshlets, meshletVertices, meshletTriangles, vertices, instances, stats;
    };

    constexpr uint32_t kMaxVertices = 64, kMaxTriangles = 64, kTaskGroupSize = 32; // (the Nox engine's meshlet limits)
    constexpr uint32_t kGrid = 24;

    struct Mesh
    {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
    };

    Mesh MakeSphere(uint32_t segments, uint32_t rings)
    {
        Mesh mesh;
        for (uint32_t r = 0; r <= rings; ++r)
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const float theta = float(r) / rings * 3.14159265f, phi = float(s) / segments * 6.2831853f;
                const float x = std::sin(theta) * std::cos(phi), y = std::cos(theta), z = std::sin(theta) * std::sin(phi);
                mesh.vertices.push_back({ { x, y, z, 1 }, { x, y, z, 0 } });
            }
        // Emit triangles in compact 2D surface patches (6 segments x 4 rings = <=35 verts, <=48 tris) rather than
        // 360-degree latitude strips so each meshlet gets a tight bounding sphere and an effective back-face normal cone.
        constexpr uint32_t kPatchRings = 4, kPatchSegs = 6;
        for (uint32_t r0 = 0; r0 < rings; r0 += kPatchRings)
            for (uint32_t s0 = 0; s0 < segments; s0 += kPatchSegs)
                for (uint32_t r = r0; r < std::min(r0 + kPatchRings, rings); ++r)
                    for (uint32_t s = s0; s < std::min(s0 + kPatchSegs, segments); ++s)
                    {
                        const uint32_t a = r * (segments + 1) + s, b = a + segments + 1;
                        // counter-clockwise seen from outside
                        if (r != 0)
                            mesh.indices.insert(mesh.indices.end(), { a, a + 1, b });
                        if (r != rings - 1)
                            mesh.indices.insert(mesh.indices.end(), { a + 1, b + 1, b });
                    }
        return mesh;
    }

    // Greedy meshlets in index order, with meshoptimizer-style bounds: a sphere around the vertices and a cone of the triangle normals.
    void BuildMeshlets(const Mesh& mesh, std::vector<Meshlet>& meshlets, std::vector<uint32_t>& meshletVertices, std::vector<uint8_t>& meshletTriangles)
    {
        std::unordered_map<uint32_t, uint8_t> local;
        std::vector<uint32_t> triangles; // indices of the current meshlet's triangles
        const auto flush = [&]() {
            if (triangles.empty())
                return;
            Meshlet m{};
            m.vertexOffset = uint32_t(meshletVertices.size());
            m.triangleOffset = uint32_t(meshletTriangles.size());
            m.triangleCount = uint32_t(triangles.size());
            std::vector<uint32_t> order(local.size());
            for (const auto& [global, l] : local)
                order[l] = global;
            m.vertexCount = uint32_t(order.size());
            meshletVertices.insert(meshletVertices.end(), order.begin(), order.end());
            nox::Float3 lo{ 1e9f, 1e9f, 1e9f }, hi{ -1e9f, -1e9f, -1e9f };
            for (uint32_t v : order)
            {
                const float* p = mesh.vertices[v].position;
                lo = { std::min(lo.x, p[0]), std::min(lo.y, p[1]), std::min(lo.z, p[2]) };
                hi = { std::max(hi.x, p[0]), std::max(hi.y, p[1]), std::max(hi.z, p[2]) };
            }
            const nox::Float3 center = (lo + hi) * 0.5f;
            float radius = 0.0f;
            for (uint32_t v : order)
            {
                const float* p = mesh.vertices[v].position;
                const nox::Float3 d = nox::Float3{ p[0], p[1], p[2] } - center;
                radius = std::max(radius, std::sqrt(nox::Dot(d, d)));
            }
            nox::Float3 axis{};
            std::vector<nox::Float3> normals;
            for (uint32_t t : triangles)
            {
                const float* a = mesh.vertices[mesh.indices[t * 3 + 0]].position;
                const float* b = mesh.vertices[mesh.indices[t * 3 + 1]].position;
                const float* c = mesh.vertices[mesh.indices[t * 3 + 2]].position;
                const nox::Float3 n = nox::Normalize(nox::Cross(nox::Float3{ b[0] - a[0], b[1] - a[1], b[2] - a[2] }, nox::Float3{ c[0] - a[0], c[1] - a[1], c[2] - a[2] }));
                normals.push_back(n);
                axis = axis + n;
                for (int k = 0; k < 3; ++k)
                    meshletTriangles.push_back(local[mesh.indices[t * 3 + k]]);
            }
            axis = nox::Normalize(axis);
            float minDot = 1.0f;
            for (const nox::Float3& n : normals)
                minDot = std::min(minDot, nox::Dot(axis, n));
            m.sphere[0] = center.x; m.sphere[1] = center.y; m.sphere[2] = center.z; m.sphere[3] = radius;
            m.cone[0] = axis.x; m.cone[1] = axis.y; m.cone[2] = axis.z;
            m.cone[3] = minDot <= 0.1f ? 2.0f : std::sqrt(1.0f - minDot * minDot); // (> 1: the cone is too wide to ever cull)
            meshlets.push_back(m);
            local.clear();
            triangles.clear();
        };

        for (uint32_t t = 0; t < mesh.indices.size() / 3; ++t)
        {
            uint32_t added = 0;
            for (int k = 0; k < 3; ++k)
                added += local.count(mesh.indices[t * 3 + k]) ? 0 : 1;
            if (local.size() + added > kMaxVertices || triangles.size() + 1 > kMaxTriangles)
                flush();
            for (int k = 0; k < 3; ++k)
                local.try_emplace(mesh.indices[t * 3 + k], uint8_t(local.size()));
            triangles.push_back(t);
        }
        flush();
        while (meshletTriangles.size() % 4)
            meshletTriangles.push_back(0); // (whole 32-bit words: the shader reads words)
    }
}

class MeshletCulling final : public nox::Example
{
public:
    const char* Name() const override { return "MeshletCulling"; }

    void Init(nox::Host& host) override
    {
        if (!host.device.supportsMeshShaders())
            throw std::runtime_error("this device has no mesh shaders");

        const Mesh sphere = MakeSphere(48, 24);
        std::vector<Meshlet> meshlets;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint8_t> meshletTriangles;
        BuildMeshlets(sphere, meshlets, meshletVertices, meshletTriangles);
        m_MeshletCount = uint32_t(meshlets.size());

        std::vector<Instance> instances;
        for (uint32_t z = 0; z < kGrid; ++z)
            for (uint32_t x = 0; x < kGrid; ++x)
            {
                const float hue = float(x + z * kGrid) * 0.37f;
                instances.push_back({ { (float(x) - (kGrid - 1) * 0.5f) * 2.6f, std::sin(x * 0.5f + z * 0.3f) * 0.6f, (float(z) - (kGrid - 1) * 0.5f) * 2.6f,
                                        0.7f + 0.3f * float((x * 3 + z * 5) % 7) / 6.0f },
                                      { 0.6f + 0.4f * std::cos(hue), 0.6f + 0.4f * std::cos(hue + 2.1f), 0.6f + 0.4f * std::cos(hue + 4.2f), 1 } });
            }
        m_InstanceCount = uint32_t(instances.size());

        const auto upload = [&](const void* data, uint64_t bytes, nri::Buffer& buffer) {
            buffer = host.CreateBuffer(bytes, NRI_BUFFER_USAGE_STORAGE_STATIC, data);
            return host.Refs(buffer, bytes, false).read;
        };
        m_Push.meshlets = upload(meshlets.data(), meshlets.size() * sizeof(Meshlet), m_Meshlets);
        m_Push.meshletVertices = upload(meshletVertices.data(), meshletVertices.size() * 4, m_MeshletVertices);
        m_Push.meshletTriangles = upload(meshletTriangles.data(), meshletTriangles.size(), m_MeshletTriangles);
        m_Push.vertices = upload(sphere.vertices.data(), sphere.vertices.size() * sizeof(Vertex), m_Vertices);
        m_Push.instances = upload(instances.data(), instances.size() * sizeof(Instance), m_Instances);

        // One device-local counter per frame-in-flight so consecutive frames never serialize on the same stats buffer.
        for (uint32_t i = 0; i < nox::kFramesInFlight; ++i)
        {
            m_Stats[i] = host.CreateBuffer(4, NRI_BUFFER_USAGE_STORAGE_STATIC);
            m_StatsRefs[i] = host.Refs(m_Stats[i], 4, true).write;
        }
        const uint32_t zero = 0;
        m_Zero = host.CreateBuffer(4, NRI_BUFFER_USAGE_STAGING, &zero);

        m_VertexTotal = uint32_t(sphere.vertices.size());
        m_MeshletVertexTotal = uint32_t(meshletVertices.size());
        m_TriangleByteTotal = uint32_t(meshletTriangles.size());
        for (nri::Buffer& readback : m_Readback)
            readback = host.device.createBuffer({ .size = 4, .usage = NRI_BUFFER_USAGE_READBACK });

        m_View.Create(host);
        m_Pipeline = host.Mesh("meshlet_culling.slang", "tsCull", "msMeshlet", "psMeshlet");

        // One task shader group per kTaskGroupSize meshlets of every instance. With --indirect the GPU reads the group count from an
        // argument buffer (VkDrawMeshTasksIndirectCommandEXT / D3D12_DISPATCH_MESH_ARGUMENTS: three uint32 group counts), written once here.
        m_GroupCount = (m_MeshletCount * m_InstanceCount + kTaskGroupSize - 1) / kTaskGroupSize;
        if (m_Indirect)
        {
            const uint32_t arguments[3] = { m_GroupCount, 1, 1 };
            m_IndirectArguments = host.CreateBuffer(sizeof(arguments), NRI_BUFFER_USAGE_INDIRECT_STATIC, arguments);
        }
        std::printf("[MeshletCulling] %s draw%s, %u task shader groups\n", m_Indirect ? "indirect" : "direct", m_NoCull ? ", no culling" : "", m_GroupCount);
        std::printf("[MeshletCulling] %u meshlets per sphere (%zu triangles), %u spheres\n", m_MeshletCount, sphere.indices.size() / 3, m_InstanceCount);
    }

    void Render(nox::Host& host, nri::RenderGraph& graph, const nox::FrameInfo& frame) override
    {
        // The frame that last used this slot has finished (the swapchain waited for it): its count is ready.
        if (frame.frameNumber >= nox::kFramesInFlight)
        {
            uint32_t drawn = 0;
            std::memcpy(&drawn, m_Readback[frame.frameSlot].map(0, 4), 4);
            m_Readback[frame.frameSlot].unmap();
            const uint32_t total = m_MeshletCount * m_InstanceCount;
            const uint32_t clampedDrawn = std::min(drawn, total);
            const double culledPct = total > 0 ? 100.0 * (total - clampedDrawn) / total : 0.0;
            char status[128];
            std::snprintf(status, sizeof(status), "meshlets drawn: %u / %u (%.0f%% culled)%s", drawn, total, culledPct,
                          m_Frozen ? " [culling frozen]" : "");
            host.SetStatus(status);
        }

        if (!m_Paused)
            m_AnimTime += frame.deltaTime;
        const float orbit = m_AnimTime * 0.1f;
        const nox::Float3 eye{ std::sin(orbit) * 22.0f, 9.0f + 5.0f * std::sin(m_AnimTime * 0.23f), std::cos(orbit) * 22.0f };
        const nox::Float3 target{ std::sin(orbit + 0.9f) * 8.0f, 0.0f, std::cos(orbit + 0.9f) * 8.0f };
        const nox::Mat4 viewProj = nox::PerspectiveReverseZ(0.9f, frame.Aspect(), 0.1f) * nox::LookAt(eye, target, { 0, 1, 0 });
        if (!m_Frozen || !m_HasCullCamera)
        {
            m_CullViewProj = viewProj;
            m_CullPosition = eye;
            m_HasCullCamera = true;
        }
        View view{};
        view.viewProj = viewProj;
        nox::FrustumPlanes(m_CullViewProj, view.cullPlanes);
        view.cullPosition = { m_CullPosition.x, m_CullPosition.y, m_CullPosition.z, 1 };
        view.meshletCount = m_MeshletCount;
        view.instanceCount = m_InstanceCount;
        view.colorMode = m_ColorMode;
        view.flags = m_NoCull ? 1u : 0u;
        view.vertexTotal = m_VertexTotal;
        view.meshletVertexTotal = m_MeshletVertexTotal;
        view.triangleByteTotal = m_TriangleByteTotal;
        Push push = m_Push;
        push.view = m_View.Write(frame.frameSlot, view);
        push.stats = m_StatsRefs[frame.frameSlot];

        const uint32_t slot = frame.frameSlot;
        const nri::RGBuffer stats = graph.ImportBuffer("Stats", m_Stats[slot]);
        const nri::RGTexture depth = graph.CreateTexture("Depth", { .Format = NRI_FORMAT_NONE, .Usage = NRI_TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT });

        graph.AddPass("ResetStats", nri::RGPassFlags::None,
            [&](nri::RGBuilder& b) { b.Write(stats, nri::RGBufferAccess::CopyDestination); },
            [this, slot](nri::RGPassContext& ctx) { ctx.Cmd().copyBuffer(m_Zero, m_Stats[slot], nri::BufferCopyRegion{ 0, 0, 4 }); });

        const nri::RGBuffer indirect = m_Indirect ? graph.ImportBuffer("IndirectArguments", m_IndirectArguments) : nri::RGBuffer{};
        graph.AddPass("Meshlets", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b) {
                b.Write(stats);
                if (m_Indirect)
                    b.Read(indirect, nri::RGBufferAccess::IndirectRead);
                b.SwapchainTarget(host.swapchain, frame.imageIndex, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_STORE, { 0.015f, 0.018f, 0.028f, 1.0f });
                b.DepthTarget(depth, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_DONT_CARE, { 0.0f, 0 });
                b.SetRenderArea(frame.extent);
            },
            [this, push](nri::RGPassContext& ctx) {
                nri::CommandBuffer& cmd = ctx.Cmd();
                nox::Host::SetRasterState(cmd, { .depthTest = true, .depthWrite = true, .cull = NRI_CULL_MODE_BACK });
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, m_Pipeline);
                cmd.pushData(&push, sizeof(push));
                if (m_Indirect)
                    nri::drawMeshTasksIndirect(cmd, m_IndirectArguments, 0, 1, 3 * sizeof(uint32_t));
                else
                    nri::drawMeshTasks(cmd, m_GroupCount);
            });

        // (the readback buffer is this pass's output: declared, so the render graph keeps the pass -- a pass that only reads is culled)
        const nri::RGBuffer readback = graph.ImportBuffer("StatsReadback", m_Readback[slot]);
        graph.AddPass("ReadStats", nri::RGPassFlags::None,
            [&](nri::RGBuilder& b) {
                b.Read(stats, nri::RGBufferAccess::CopySource);
                b.Write(readback, nri::RGBufferAccess::CopyDestination);
            },
            [this, slot](nri::RGPassContext& ctx) { ctx.Cmd().copyBuffer(m_Stats[slot], m_Readback[slot], nri::BufferCopyRegion{ 0, 0, 4 }); });
    }

    int OnArgument(int, char** argv, int index) override
    {
        if (!std::strcmp(argv[index], "--no-cull"))
            m_NoCull = true;
        else if (!std::strcmp(argv[index], "--indirect"))
            m_Indirect = true;
        else
            return 0;
        return 1;
    }

    void OnKey(SDL_Keycode key) override
    {
        if (key == SDLK_F)
            m_Frozen = !m_Frozen;
        else if (key == SDLK_C)
            m_ColorMode ^= 1;
        else if (key == SDLK_SPACE)
            m_Paused = !m_Paused;
    }

    void Shutdown(nox::Host&) override
    {
        m_Pipeline.reset();
        m_View.Reset();
        for (nri::Buffer* b : { &m_Meshlets, &m_MeshletVertices, &m_MeshletTriangles, &m_Vertices, &m_Instances, &m_Zero, &m_IndirectArguments })
            b->reset();
        for (uint32_t i = 0; i < nox::kFramesInFlight; ++i)
        {
            m_Stats[i].reset();
            m_Readback[i].reset();
        }
    }

private:
    nri::Buffer m_Meshlets, m_MeshletVertices, m_MeshletTriangles, m_Vertices, m_Instances, m_Zero, m_IndirectArguments;
    nri::Buffer m_Stats[nox::kFramesInFlight];
    uint64_t m_StatsRefs[nox::kFramesInFlight]{};
    nri::Buffer m_Readback[nox::kFramesInFlight];
    nox::FrameConstants<View> m_View;
    nri::Pipeline m_Pipeline;
    Push m_Push{};
    uint32_t m_MeshletCount = 0, m_InstanceCount = 0, m_ColorMode = 0;
    nox::Mat4 m_CullViewProj;
    nox::Float3 m_CullPosition;
    float m_AnimTime = 0.0f;
    bool m_Frozen = false, m_Paused = false, m_HasCullCamera = false;
    bool m_NoCull = false, m_Indirect = false;
    uint32_t m_VertexTotal = 0, m_MeshletVertexTotal = 0, m_TriangleByteTotal = 0, m_GroupCount = 0;
};

NOX_EXAMPLE_MAIN(MeshletCulling)
