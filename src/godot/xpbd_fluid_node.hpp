#pragma once

#include "../core/pbf_fluid_solver.hpp"
#include "../gpu/rd_fluid_compute.hpp"

#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector3i.hpp>

#include <atomic>
#include <memory>
#include <mutex>

namespace xpbd {

// Hybrid Position-Based Fluids (XPBD Fluid) Node:
// - GPU Compute path (default on Vulkan / Steam Deck Forward+ & Mobile): Runs PBF entirely on GPU
//   and writes transforms + velocity colors straight into RenderingServer::multimesh_get_buffer_rd_rid
//   with ZERO CPU readback!
// - CPU Multi-Threaded fallback path: Runs PBFFluidSolver across worker pool and uploads via
//   RenderingServer::multimesh_set_buffer (works on Compatibility/GLES renderer too!).
class XPBDFluid3D : public godot::Node3D {
    GDCLASS(XPBDFluid3D, godot::Node3D)

public:
    enum BackendMode {
        BACKEND_GPU_COMPUTE = 0,
        BACKEND_CPU_MULTITHREADED = 1
    };

    XPBDFluid3D() = default;
    ~XPBDFluid3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void reset_fluid();
    godot::Dictionary get_stats() const;

    void set_backend(int mode);
    int get_backend() const { return static_cast<int>(backend_); }

    void set_grid_counts(const godot::Vector3i& c) {
        grid_counts_ = godot::Vector3i(
            std::clamp(c.x, 4, 64),
            std::clamp(c.y, 4, 64),
            std::clamp(c.z, 4, 64)
        );
    }
    godot::Vector3i get_grid_counts() const { return grid_counts_; }

    void set_particle_spacing(float s) { spacing_ = std::clamp(s, 0.03f, 0.4f); }
    float get_particle_spacing() const { return spacing_; }

    void set_particle_scale(float s) { particle_scale_ = std::clamp(s, 0.01f, 0.25f); }
    float get_particle_scale() const { return particle_scale_; }

    void set_domain_size(const godot::Vector3& sz) {
        domain_size_ = godot::Vector3(std::max(0.5f, sz.x), std::max(0.5f, sz.y), std::max(0.5f, sz.z));
    }
    godot::Vector3 get_domain_size() const { return domain_size_; }

    void set_particle_mesh(const godot::Ref<godot::Mesh>& mesh) { particle_mesh_ = mesh; }
    godot::Ref<godot::Mesh> get_particle_mesh() const { return particle_mesh_; }

protected:
    static void _bind_methods();

private:
    void setup_multimesh(uint32_t count);
    void free_rendering_resources();

    void _rt_init_gpu(uint64_t gen);
    void _rt_step_gpu(uint64_t gen, float dt);
    void _rt_cleanup_gpu();

    BackendMode backend_ = BACKEND_GPU_COMPUTE;
    bool gpu_active_ = false;
    std::atomic<uint64_t> gpu_generation_{0};

    struct GpuStepSnapshot {
        FluidConfig config;
        float particle_scale = 0.042f;
        std::vector<Collider> colliders;
    };
    struct GpuInitSnapshot {
        ParticleSystemSoA particles;
        FluidConfig config;
        godot::RID multimesh_rid;
    };
    std::mutex rt_mutex_;
    GpuStepSnapshot rt_step_snap_;
    std::shared_ptr<GpuInitSnapshot> rt_init_snap_;

    godot::Vector3i grid_counts_{16, 16, 16}; // 4,096 default; scales up to 16,384 on Steam Deck GPU
    float spacing_ = 0.075f;
    float particle_scale_ = 0.042f;
    godot::Vector3 domain_size_{3.2f, 2.8f, 2.2f};

    std::unique_ptr<PBFFluidSolver> cpu_solver_;
    RDFluidCompute gpu_compute_;

    godot::RID multimesh_rid_;
    godot::RID instance_rid_;
    godot::Ref<godot::Mesh> particle_mesh_;
    godot::PackedFloat32Array cpu_mm_buffer_;
    std::vector<Collider> local_colliders_;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDFluid3D::BackendMode);
