#pragma once

#include "graph_coloring.hpp"
#include "job_system.hpp"
#include "spatial_hash.hpp"
#include "xpbd_types.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace xpbd {

struct SolverConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    Vec3 wind_velocity{0.0f, 0.0f, 0.0f};
    float wind_drag = 0.02f;
    float wind_lift = 0.01f;
    float linear_damping = 0.015f;     // Global velocity drag (0..1)
    float constraint_damping = 0.05f;  // XPBD Rayleigh damping beta (eliminates stiff ringing!)
    uint32_t substeps = 6;
    uint32_t iterations = 1;
    float particle_radius = 0.02f;
    bool enable_self_collision = false;
    bool enable_tearing = false;
    bool use_dihedral_bending = false; // false = fast opposite-edge bending (Steam Deck default)
    bool interpolate_colliders = true; // Substep collider interpolation (prevents fast-motion tunneling!)
    float max_velocity = 35.0f;        // Stability velocity clamp (m/s)
    float max_correction = 0.35f;      // Per-constraint position correction cap (prevents impulse blowups)
    float sleep_velocity = 0.002f;     // Micro-jitter settling threshold (m/s)

    // Standing-safe garment collider relief: smoothly shrinks stationary non-plane colliders
    // so hip/thigh capsules stay out of the way when standing idle, restoring full radius on motion.
    float standing_collider_scale = 1.0f;    // [0..1] radius multiplier when collider speed == 0 (1.0 = disabled)
    float standing_speed_threshold = 0.25f;  // Collider speed (m/s) at which full radius is restored

    // Dynamic pin strength (0 = pinned points simulate freely, 1 = rigidly pinned, (0..1) = smooth pull after collisions)
    float pin_strength = 1.0f;

    // Closed-mesh overpressure soft-body parameters (balloons, tires, slimes, cushions)
    bool enable_pressure = false;
    float pressure_factor = 1.05f;     // Target volume multiplier relative to rest volume V0
    float pressure_compliance = 0.0001f;
    bool deflate_on_puncture = true;   // Drop pressure when tearing breaks any surface edge
    float deflate_rate = 1.8f;         // Pressure decay rate (1/s) after puncture
};

// Multi-threaded, SIMD-accelerated, Graph-Colored XPBD Solver with:
// - Explicit NEON (ARM64) & AVX2+FMA (Steam Deck Zen 2) predict/integrate kernels
// - XPBD Rayleigh constraint damping & NaN/Inf sanitization
// - Oriented Bounding Box (OBB), Capsule, Sphere & Plane colliders with substep interpolation
// - Two-way RigidBody3D impulse feedback accumulation
// - Tetrahedral inversion clamping & strain-based tearing/fracture
class XPBDSolver {
public:
    explicit XPBDSolver(JobSystem* shared_jobs = nullptr);

    void clear();

    ParticleSystemSoA& particles() { return particles_; }
    const ParticleSystemSoA& particles() const { return particles_; }

    void add_distance_constraint(uint32_t i0, uint32_t i1, float compliance = 0.0f, float break_strain = 0.0f, float rest_len_override = -1.0f);
    void add_bending_constraint(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, float compliance = 0.02f);
    void add_volume_constraint(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, float compliance = 0.0005f);
    void add_neohookean_constraint(
        uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
        float youngs_modulus = 25000.0f, float poisson_ratio = 0.38f,
        float plastic_yield = 0.0f, float plastic_rate = 0.0f
    );
    void recompute_rest_enclosed_volume();
    float rest_enclosed_volume() const { return rest_enclosed_volume_; }
    float current_enclosed_volume() const;
    float effective_pressure_factor() const { return effective_pressure_factor_; }
    void reset_pressure() { effective_pressure_factor_ = config_.pressure_factor; }
    void add_pin_constraint(uint32_t particle, const Vec3& target, float compliance = 0.0f);
    void update_pin_target(uint32_t pin_index, const Vec3& target);
    void clear_pins() { pins_.clear(); }

    // Dynamic pin strength without rebuilding cloth (0 = free, 1 = fully pinned, <0 per-particle = inherit global)
    void set_pin_strength(float strength);
    float get_pin_strength() const { return config_.pin_strength; }
    void set_particle_pin_strength(uint32_t particle, float strength);
    float get_particle_pin_strength(uint32_t particle) const;
    void ensure_pin_state_synced();
    const std::vector<uint8_t>& particle_pinned_mask() const { return particle_originally_pinned_; }
    const std::vector<float>& particle_pin_strengths() const { return particle_pin_strength_; }

    // Skinned cloth tether, backstop, hem max-rise cap & standing rest-pose collider clearance
    void set_skinned_tethers(std::vector<SkinnedTetherConstraint> tethers);
    void update_skinned_target(uint32_t tether_idx, const Vec3& target_pos, const Vec3& target_normal);
    const std::vector<SkinnedTetherConstraint>& skinned_tethers() const { return skinned_tethers_; }
    void clear_skinned_tethers() { skinned_tethers_.clear(); }

    // Measure rest-pose collider overlap per particle so standing colliders never puff garments outward
    void capture_rest_collider_clearance(const std::vector<Collider>& rest_colliders, float extra_margin = 0.0f);
    void clear_rest_collider_clearance() { particle_rest_clearance_.clear(); }
    const std::vector<float>& particle_rest_clearance() const { return particle_rest_clearance_; }

    // Apply standing velocity radius scaling (shared between CPU solver and GPU compute upload)
    static void apply_standing_collider_scaling(
        const std::vector<Collider>& src,
        float standing_scale,
        float speed_threshold,
        std::vector<Collider>& out
    );

    // Teleport, motion carry & reset helpers
    void teleport_offset(const Vec3& delta);
    void apply_motion_carry(const Vec3& pivot, const Vec3& delta_pos, const Quat& delta_rot);
    void snap_to_skinned_targets();

    void set_triangles(std::vector<uint32_t> indices);
    const std::vector<uint32_t>& triangles() const { return triangles_; }
    const std::vector<uint8_t>& triangle_active() const { return triangle_active_; }

    void build_color_batches();

    void set_colliders(const std::vector<Collider>& colliders);
    const std::vector<Collider>& colliders() const { return colliders_; }

    // Two-way impulse feedback emitted during last step() for synced dynamic RigidBody3D colliders
    const std::vector<ColliderImpulseFeedback>& collider_feedback() const { return collider_feedback_; }

    void apply_radial_impulse(const Vec3& center, float radius, float strength);
    uint32_t tear_constraints_in_sphere(const Vec3& center, float radius);
    uint32_t tear_constraints_along_segment(const Vec3& seg_a, const Vec3& seg_b, float radius);

    void step(float dt);

    SolverConfig& config() { return config_; }
    const SolverConfig& config() const { return config_; }

    const std::vector<DistanceConstraint>& distance_constraints() const { return dist_constraints_; }
    const std::vector<BendingConstraint>& bending_constraints() const { return bend_constraints_; }
    const std::vector<VolumeConstraint>& volume_constraints() const { return vol_constraints_; }
    const std::vector<NeoHookeanConstraint>& neohookean_constraints() const { return neohookean_constraints_; }
    const std::vector<ColorBatch>& distance_batches() const { return dist_batches_; }
    const std::vector<ColorBatch>& bending_batches() const { return bend_batches_; }
    const std::vector<ColorBatch>& neohookean_batches() const { return neohookean_batches_; }

    bool consume_topology_dirty();
    AABB compute_aabb() const;
    const SolverStats& stats() const { return stats_; }

private:
    void substep_predict(float h);
    void substep_apply_aerodynamics(float h);
    void substep_solve_constraints(float h);
    void substep_solve_distance_batch(const ColorBatch& batch, float h, float inv_h2);
    void substep_solve_bending_batch(const ColorBatch& batch, float h, float inv_h2);
    void substep_solve_volume_batch(const ColorBatch& batch, float inv_h2);
    void substep_solve_neohookean_batch(const ColorBatch& batch, float h, float inv_h2);
    void substep_solve_pressure(float inv_h2);
    void substep_solve_pins(float inv_h2);
    void substep_solve_skinned_pins(float substep_alpha);
    void substep_solve_skinned_tethers(float substep_alpha);
    void substep_apply_soft_pins(float substep_alpha, uint32_t substeps);
    void substep_solve_collisions(float substep_alpha, float h);
    void substep_solve_self_collisions();
    void substep_integrate(float h);
    void prune_broken_triangles();

    JobSystem* jobs_ = nullptr;
    std::unique_ptr<JobSystem> owned_jobs_;

    ParticleSystemSoA particles_;
    SolverConfig config_;

    std::vector<DistanceConstraint> dist_constraints_;
    std::vector<BendingConstraint> bend_constraints_;
    std::vector<VolumeConstraint> vol_constraints_;
    std::vector<NeoHookeanConstraint> neohookean_constraints_;
    std::vector<PinConstraint> pins_;
    std::vector<SkinnedTetherConstraint> skinned_tethers_;

    std::vector<ColorBatch> dist_batches_;
    std::vector<ColorBatch> bend_batches_;
    std::vector<ColorBatch> vol_batches_;
    std::vector<ColorBatch> neohookean_batches_;

    // Overpressure closed-mesh state & reusable scratch gradients (zero per-frame alloc!)
    float rest_enclosed_volume_ = 0.0f;
    float pressure_volume_sign_ = 1.0f;
    float effective_pressure_factor_ = 1.05f;
    float pressure_lambda_ = 0.0f;
    AlignedVector<float> pressure_gx_, pressure_gy_, pressure_gz_;

    std::vector<uint32_t> triangles_;
    std::vector<uint8_t> triangle_active_;

    std::vector<Collider> colliders_;
    std::vector<Collider> interp_colliders_;
    std::vector<ColliderImpulseFeedback> collider_feedback_;
    std::vector<float> particle_rest_clearance_; // Per-particle rest-pose overlap allowance (>= 0)
    std::vector<uint8_t> particle_originally_pinned_; // 1 if particle was originally pinned (inv_mass == 0 or max_distance == 0)
    std::vector<float> particle_pin_strength_;        // Per-particle pin strength override (< 0 = inherit config_.pin_strength)
    bool pin_state_initialized_ = false;
    bool pin_state_dirty_ = true;
    SpatialHashGrid self_collision_grid_;

    bool batches_dirty_ = true;
    bool last_colored_dihedral_ = false;
    bool topology_dirty_ = false;
    std::atomic<uint32_t> broken_count_{0};
    std::atomic<uint32_t> sanitized_nan_count_{0};
    SolverStats stats_{};
};

} // namespace xpbd
