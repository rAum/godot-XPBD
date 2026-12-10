#pragma once

#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Müller et al. (2020) XPBD Rigid-Body & Biomechanical Active Ragdoll Solver
// Features:
// - Articulated capsule rigid bodies with exact principal inertia tensors
// - Ball-and-socket joints with configurable XPBD relaxation
// - Asymmetric 3-DOF swing-twist anatomical limits with TWO-STAGE soft tissue
//   cushion (soft_limit_ratio / soft_limit_compliance) + hard bone stop
// - Passive Zero-Gravity Neutral Body Posture (NASA STD-3000) tendon relaxation
// - Active Ragdoll compliant angular motor drive (0 = limp, 0.3..1.0 = Euphoria)
// - Joint-relative synovial viscous angular damping + micro-jitter sleep
// - Self capsule-capsule collision, world collider friction, and world/chain pins
// -----------------------------------------------------------------------------
struct RagdollBody {
    Vec3 pos{0, 0, 0};
    Vec3 prev_pos{0, 0, 0};
    Vec3 vel{0, 0, 0};

    Quat rot{0, 0, 0, 1};
    Quat prev_rot{0, 0, 0, 1};
    Vec3 ang_vel{0, 0, 0};

    float mass = 5.0f;
    float inv_mass = 0.2f;
    Vec3 inv_inertia_local{1.0f, 1.0f, 1.0f}; // Diagonal principal inverse inertia in local space

    // Capsule geometry aligned along local +Y axis
    float radius = 0.12f;
    float half_height = 0.22f;

    int32_t bone_idx = -1;
    int32_t parent_body = -1;

    // Optional world-space pin (e.g. hanging a ragdoll wrist from an XPBDRope3D chain!)
    bool has_world_pin = false;
    Vec3 world_pin_local{0, 0, 0};
    Vec3 world_pin_target{0, 0, 0};
    float world_pin_compliance = 0.0f;

    // Animated world-space target pose (optional root stabilization for active ragdolls)
    Vec3 target_pos{0, 0, 0};
    Quat target_rot{0, 0, 0, 1};
    bool has_target_pose = false;

    // Per-limb active motor multiplier (0 = limp/flinching/severed, 1 = full active_strength)
    float active_strength_scale = 1.0f;
    bool severed = false;

    // Wobble-settle sleep (puts resting ragdoll bodies cleanly to sleep without micro-twitching)
    bool sleeping = false;
    bool had_contact = false;
    Vec3 settle_ref_pos{0, 0, 0};
    Quat settle_ref_rot{0, 0, 0, 1};
    float settle_timer = -1.0f;
};

struct RagdollJoint {
    uint32_t body_a = 0; // Parent
    uint32_t body_b = 0; // Child

    Vec3 local_anchor_a{0, 0, 0};
    Vec3 local_anchor_b{0, 0, 0};

    // Joint reference frames in each body's local space:
    // Local +Y = axial twist axis; +X and +Z = orthogonal asymmetric swing axes
    Quat local_frame_a{0, 0, 0, 1};
    Quat local_frame_b{0, 0, 0, 1};

    float pos_compliance = 0.0f;

    // Asymmetric 3-DOF anatomical limits (radians, measured in local_frame_a)
    float swing_x_min_rad = -1.05f;
    float swing_x_max_rad =  1.05f;
    float swing_z_min_rad = -1.05f;
    float swing_z_max_rad =  1.05f;
    float twist_min_rad   = -0.60f;
    float twist_max_rad   =  0.60f;

    // Legacy symmetric helper (sets both X and Z bounds when configured manually)
    float swing_limit_rad = 0.0f; // > 0 overrides symmetric bounds if asymmetric bounds are left default

    // Two-stage anatomical limit enforcement:
    // Soft tissue/ligament cushion engages inside the outer (1 - soft_limit_ratio) band;
    // Hard bone-on-bone stop engages strictly at the [min, max] bounds!
    float soft_limit_ratio = 0.80f;        // 0.80 = soft cushion starts at 80% of range
    float soft_limit_compliance = 0.004f;  // Compliant elastic ligament resistance
    float hard_limit_compliance = 0.0f;    // 0.0 = strict bone-on-bone stop

    // Passive Zero-Gravity Neutral Body Posture (NASA STD-3000) tendon equilibrium!
    // Acts gently even when active_strength == 0 so limp/0G humans curl naturally instead of T-posing.
    bool enable_passive_relaxation = true;
    Quat neutral_rel_rot{0, 0, 0, 1};      // Desired passive rest orientation of body_b in body_a space
    float passive_relaxation_compliance = 0.06f;

    // Active Ragdoll compliant angular motor drive toward animated relative orientation
    Quat target_rel_rot{0, 0, 0, 1};
    float motor_compliance = 0.002f;       // Smaller = stiffer active muscle tracking

    // Joint-relative synovial viscous damping (damps omega_b - omega_a without slowing 1G free-fall!)
    float joint_damping = 5.5f;

    // Dismemberment / blade severing state
    bool broken = false;
    bool fatal_on_sever = false; // True on neck/chest/spine joints -> auto-knockout when severed
};

struct RagdollSeverEvent {
    uint32_t joint_idx = 0;
    uint32_t body_idx = 0;
    int32_t bone_idx = -1;
    Vec3 world_pos{0, 0, 0};
    Vec3 cut_normal{0, 1, 0};
};

struct RagdollConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    float linear_damping = 0.12f;      // Subtle air drag (joint damping handles internal settling!)
    float angular_damping = 0.35f;
    uint32_t substeps = 8;
    uint32_t iterations = 3;
    float relaxation = 0.85f;          // XPBD over-relaxation / smoothing factor (0.5..1.0)
    float active_strength = 0.0f;      // 0 = pure passive/limp ragdoll, 0.2..1.0 = active ragdoll
    float root_drive_compliance = 0.008f;
    // Standing balance controller: keeps active ragdoll upright on feet until knocked off-balance!
    bool enable_standing_balance = false;
    float balance_height = 0.98f;          // Target standing pelvis Y height
    float balance_pos_compliance = 0.002f; // Vertical leg-support spring compliance
    float balance_fall_tilt_rad = 0.95f;   // Auto-release standing support if torso tilts past ~54 deg
    // Automatic Euphoria-style hit reaction when struck by fast RigidBody3D projectiles
    float impact_stagger_speed = 3.0f;     // Collider speed (m/s) that triggers stagger dip
    float impact_knockout_speed = 11.0f;   // Collider speed (m/s) that triggers full knockout collapse
    float stagger_recovery_rate = 1.4f;    // Recovery speed (1/s) back to active_strength after stagger
    bool enable_self_collision = true;
    float max_linear_velocity = 25.0f;
    float max_angular_velocity = 30.0f;
    float contact_friction = 0.60f;
    float sleep_linear_threshold = 0.015f;
    float sleep_angular_threshold = 0.03f;
    float settle_window = 1.25f; // Seconds of negligible net movement after which resting limbs sleep
};

class XPBDRigidRagdollSolver {
public:
    void clear();

    uint32_t add_body(
        const Vec3& pos,
        const Quat& rot,
        float mass,
        float radius,
        float half_height,
        int32_t bone_idx = -1,
        int32_t parent_body = -1
    );

    uint32_t add_joint(const RagdollJoint& joint);

    void set_colliders(const std::vector<Collider>& colliders) { colliders_ = colliders; }
    void set_terrain_heightfield(const TerrainHeightfield& hf) { terrain_ = hf; }
    void clear_terrain_heightfield() { terrain_.clear(); }
    void set_body_target_pose(uint32_t body_idx, const Vec3& pos, const Quat& rot);
    void set_body_active_strength_scale(uint32_t body_idx, float scale);
    void set_joint_target_rotation(uint32_t joint_idx, const Quat& target_rel_rot);
    void set_body_world_pin(uint32_t body_idx, bool enabled, const Vec3& local_anchor, const Vec3& world_target, float compliance = 0.0f);

    // Joint severing & blade dismemberment
    bool sever_joint(uint32_t joint_idx, const Vec3& blade_impulse = {0, 0, 0}, const Vec3& cut_normal = {0, 1, 0}, bool knockout_on_fatal = true);
    uint32_t apply_blade_cut(const Vec3& from, const Vec3& to, const Vec3& depth_vec, float impulse_speed = 4.5f, bool knockout_on_fatal = true);
    void drain_sever_events(std::vector<RagdollSeverEvent>& out);
    void wake_all();

    void apply_impulse(uint32_t body_idx, const Vec3& world_impulse, const Vec3& world_point);
    void apply_hit_reaction(uint32_t body_idx, const Vec3& world_impulse, const Vec3& world_point, float stagger_amount = 0.65f, bool knockout = false);
    void apply_radial_blast(const Vec3& center, float radius, float strength);
    void reset_knockout() { knocked_out_ = false; stagger_level_ = 0.0f; }
    bool is_knocked_out() const { return knocked_out_; }
    float effective_active_strength() const;
    void teleport_offset(const Vec3& delta);

    void step(float dt);

    // Helper: extract current exact 3-DOF swing-twist angles (theta_x, theta_y_twist, theta_z) of a joint
    Vec3 measure_joint_angles(uint32_t joint_idx) const;

    RagdollConfig& config() { return config_; }
    const RagdollConfig& config() const { return config_; }
    std::vector<RagdollBody>& bodies() { return bodies_; }
    const std::vector<RagdollBody>& bodies() const { return bodies_; }
    std::vector<RagdollJoint>& joints() { return joints_; }
    const std::vector<RagdollJoint>& joints() const { return joints_; }
    double last_step_ms() const { return last_step_ms_; }

private:
    void apply_positional_correction(
        RagdollBody& a, const Vec3& r_a_world,
        RagdollBody* b, const Vec3& r_b_world,
        const Vec3& corr_vec, float compliance, float inv_h2, float relax = 1.0f
    );
    void apply_angular_correction(
        RagdollBody& a, RagdollBody* b,
        const Vec3& rot_vec, float compliance, float inv_h2, float relax = 1.0f
    );
    void solve_axis_soft_hard_limit(
        RagdollBody& a, RagdollBody& b,
        const Vec3& world_axis, float angle,
        float lo, float hi,
        float soft_ratio, float soft_comp, float hard_comp,
        float inv_h2, float relax
    );
    void solve_joint(RagdollJoint& j, float inv_h2);
    void solve_joint_damping(const RagdollJoint& j, float h);
    void solve_world_collisions(RagdollBody& body, float substep_alpha, float h, float inv_h2);
    void solve_self_collisions(float inv_h2);

    std::vector<RagdollBody> bodies_;
    std::vector<RagdollJoint> joints_;
    std::vector<Collider> colliders_;
    std::vector<Collider> interp_colliders_;
    TerrainHeightfield terrain_;
    std::vector<RagdollSeverEvent> sever_events_;
    RagdollConfig config_;
    float stagger_level_ = 0.0f; // 0 = full active_strength, 1 = fully staggered
    bool knocked_out_ = false;
    double last_step_ms_ = 0.0;
};

} // namespace xpbd
