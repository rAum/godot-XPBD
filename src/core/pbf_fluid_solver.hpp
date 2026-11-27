#pragma once

#include "job_system.hpp"
#include "spatial_hash.hpp"
#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

struct FluidConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    Vec3 bounds_min{-2.0f, 0.0f, -2.0f};
    Vec3 bounds_max{2.0f, 4.0f, 2.0f};
    float rest_density = 1000.0f;
    float smoothing_radius = 0.14f;
    float particle_mass = 0.8f;
    float epsilon_cfm = 600.0f;
    float scorr_k = 0.0001f;
    float scorr_dq_ratio = 0.25f;
    float xsph_viscosity = 0.02f;
    float vorticity_epsilon = 0.015f;
    float boundary_restitution = 0.15f;
    float max_velocity = 25.0f;
    uint32_t substeps = 2;
    uint32_t solver_iterations = 3;
    uint32_t max_neighbors_per_cell = 48;
};

// Cache-coherent bucket-sorted Multi-Threaded CPU Position Based Fluids (Macklin & Müller 2013).
// Reorders particle positions into contiguous spatial-hash bucket order each substep for
// sequential L1/L2 neighbor scans, with full OBB/Capsule/Sphere collider & NaN protection.
class PBFFluidSolver {
public:
    explicit PBFFluidSolver(JobSystem* shared_jobs = nullptr);

    void clear();
    void init_dam_break(
        uint32_t nx, uint32_t ny, uint32_t nz,
        const Vec3& origin,
        float spacing
    );

    void set_colliders(const std::vector<Collider>& colliders) { colliders_ = colliders; }
    void step(float dt);

    FluidConfig& config() { return config_; }
    const FluidConfig& config() const { return config_; }

    const ParticleSystemSoA& particles() const { return particles_; }
    const AlignedVector<float>& densities() const { return density_; }
    const SolverStats& stats() const { return stats_; }

    void pack_multimesh_buffer(float* out_floats, float particle_scale, bool include_color = true) const;

private:
    void gather_sorted_positions();
    void scatter_sorted_positions();
    void compute_lambda_sorted();
    void compute_delta_pos_sorted();
    void apply_xsph_sorted();
    void enforce_boundaries_sorted(float substep_alpha);

    JobSystem* jobs_ = nullptr;
    std::unique_ptr<JobSystem> owned_jobs_;

    ParticleSystemSoA particles_;
    FluidConfig config_;
    SpatialHashGrid grid_;
    std::vector<Collider> colliders_;
    std::vector<Collider> interp_colliders_;

    // Bucket-sorted contiguous SoA arrays for cache-coherent neighbor loops
    AlignedVector<float> spx_, spy_, spz_;
    AlignedVector<float> s_dx_, s_dy_, s_dz_;
    AlignedVector<float> svx_, svy_, svz_;
    AlignedVector<float> s_out_vx_, s_out_vy_, s_out_vz_;
    AlignedVector<float> density_;
    AlignedVector<float> lambda_;

    SolverStats stats_{};
};

} // namespace xpbd
