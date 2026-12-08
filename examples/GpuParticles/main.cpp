// GpuParticles -- one Slang source (gpu_particles.slang) on Vulkan, Direct3D 12, and Metal 4.
//
//   GpuParticles.exe --vk      GpuParticles.exe --dx12      GpuParticles --metal      (--count N: N particles, default 131072)
//
// Each frame a compute pass simulates particles in a GPU buffer (RWBufferRef), a raster pass draws instanced additive billboards
// into an RGBA16F HDR target (pulling each particle via BufferRef), and a present pass ACES-tonemaps the HDR target onto the sRGB
// swapchain so dense additive clusters retain color saturation instead of clipping white. Space pauses the simulation.

#include "../Common/ExampleApp.h"

#include <random>

namespace
{
    struct Particle
    {
        float positionLife[4];
        float velocity[3];
        uint32_t seed;
    };

    struct Camera
    {
        nox::Mat4 viewProj;
        nox::Float4 right;
        nox::Float4 up;
    };

    struct SimulatePush
    {
        uint64_t particles; // RWBufferRef<Particle>
        uint32_t count;
        float time;
        float deltaTime;
        float pad;
    };

    struct DrawPush
    {
        uint64_t particles; // BufferRef<Particle>
        uint64_t camera;    // BufferRef<Camera>
        float size;
        uint32_t pad;
    };

    struct PresentPush
    {
        uint32_t hdrSlot;
        float exposure;
    };

    constexpr uint32_t kMaxParticles = 65535u * 256u; // fits in a 1D 256-thread dispatch across Vulkan, D3D12, and Metal
}

class GpuParticles final : public nox::Example
{
public:
    const char* Name() const override { return "GpuParticles"; }

    void Init(nox::Host& host) override
    {
        std::vector<Particle> particles(m_Count);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f), life(0.0f, 1.0f);
        for (Particle& p : particles)
        {
            p.positionLife[0] = unit(rng) * 0.8f;
            p.positionLife[1] = unit(rng) * 0.5f;
            p.positionLife[2] = unit(rng) * 0.8f;
            p.positionLife[3] = life(rng);
            p.seed = static_cast<uint32_t>(rng());
        }
        const uint64_t bytes = sizeof(Particle) * m_Count;
        m_Particles = host.CreateBuffer(bytes, NRI_BUFFER_USAGE_STORAGE_STATIC, particles.data());
        m_ParticleRefs = host.Refs(m_Particles, bytes, true);
        m_Camera.Create(host);

        m_Simulate = host.Compute("gpu_particles.slang", "csSimulate");
        m_Draw = host.Graphics("gpu_particles.slang", "vsParticle", "psParticle", { NRI_FORMAT_R16G16B16A16_SFLOAT });
        m_Present = host.Graphics("gpu_particles.slang", "vsFullscreen", "psPresent");
    }

    void Render(nox::Host& host, nri::RenderGraph& graph, const nox::FrameInfo& frame) override
    {
        if (!m_Paused)
            m_SimTime += frame.deltaTime;

        const float orbit = m_SimTime * 0.15f;
        const nox::Float3 eye{ std::sin(orbit) * 3.2f, 1.3f, std::cos(orbit) * 3.2f };
        const nox::Mat4 view = nox::LookAt(eye, { 0, 0, 0 }, { 0, 1, 0 });
        Camera camera;
        camera.viewProj = nox::PerspectiveReverseZ(0.9f, frame.Aspect(), 0.05f) * view;
        camera.right = { view.At(0, 0), view.At(0, 1), view.At(0, 2), 0 }; // (rows of the view matrix: the camera's axes)
        camera.up = { view.At(1, 0), view.At(1, 1), view.At(1, 2), 0 };
        const uint64_t cameraRef = m_Camera.Write(frame.frameSlot, camera);

        const nri::RGBuffer particles = graph.ImportBuffer("Particles", m_Particles);
        const nri::RGTexture hdr = graph.CreateTexture("HDR", { .Format = NRI_FORMAT_R16G16B16A16_SFLOAT, .Usage = NRI_TEXTURE_USAGE_COLOR_ATTACHMENT });

        if (!m_Paused && frame.deltaTime > 0.0f)
        {
            const float deltaTime = frame.deltaTime;
            graph.AddPass("Simulate", nri::RGPassFlags::None,
                [&](nri::RGBuilder& b) { b.Write(particles); },
                [this, deltaTime](nri::RGPassContext& ctx) {
                    nri::CommandBuffer& cmd = ctx.Cmd();
                    cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_COMPUTE, m_Simulate);
                    const SimulatePush push{ m_ParticleRefs.write, m_Count, m_SimTime, deltaTime, 0.0f };
                    cmd.pushData(&push, sizeof(push));
                    cmd.dispatch((m_Count + 255) / 256);
                });
        }

        graph.AddPass("Draw", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b) {
                b.Read(particles);
                b.ColorTarget(hdr, NRI_LOAD_OP_CLEAR, NRI_STORE_OP_STORE, { 0.004f, 0.005f, 0.012f, 1.0f });
                b.SetRenderArea(frame.extent);
            },
            [this, cameraRef](nri::RGPassContext& ctx) {
                nri::CommandBuffer& cmd = ctx.Cmd();
                nox::Host::SetRasterState(cmd, { .blend = nox::RasterState::Blend::Additive });
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, m_Draw);
                const DrawPush push{ m_ParticleRefs.read, cameraRef, 0.012f, 0 };
                cmd.pushData(&push, sizeof(push));
                cmd.draw(6, m_Count);
            });

        host.Probe(graph, hdr, "HDR", 8, frame);

        graph.AddPass("Present", nri::RGPassFlags::Raster,
            [&](nri::RGBuilder& b) {
                b.Read(hdr);
                b.SwapchainTarget(host.swapchain, frame.imageIndex, NRI_LOAD_OP_DONT_CARE, NRI_STORE_OP_STORE);
                b.SetRenderArea(frame.extent);
            },
            [this, &host, hdr](nri::RGPassContext& ctx) {
                nri::CommandBuffer& cmd = ctx.Cmd();
                nox::Host::SetRasterState(cmd, {});
                cmd.bindPipeline(NRI_PIPELINE_BIND_POINT_GRAPHICS, m_Present);
                const PresentPush push{ host.ImageSlot(ctx.Slot(hdr)), 1.0f };
                cmd.pushData(&push, sizeof(push));
                cmd.draw(3);
            });
    }

    int OnArgument(int argc, char** argv, int index) override
    {
        if (!std::strcmp(argv[index], "--count") && index + 1 < argc)
        {
            const unsigned long requested = std::strtoul(argv[index + 1], nullptr, 10);
            m_Count = uint32_t(std::clamp<unsigned long>(requested, 1024ul, kMaxParticles));
            return 2;
        }
        return 0;
    }

    void OnKey(SDL_Keycode key) override
    {
        if (key == SDLK_SPACE)
            m_Paused = !m_Paused;
    }

    void Shutdown(nox::Host&) override
    {
        m_Present.reset();
        m_Draw.reset();
        m_Simulate.reset();
        m_Camera.Reset();
        m_Particles.reset();
    }

private:
    nri::Buffer m_Particles;
    nox::BufferRefs m_ParticleRefs;
    nox::FrameConstants<Camera> m_Camera;
    nri::Pipeline m_Simulate, m_Draw, m_Present;
    uint32_t m_Count = 128 * 1024;
    float m_SimTime = 0.0f;
    bool m_Paused = false;
};

NOX_EXAMPLE_MAIN(GpuParticles)
