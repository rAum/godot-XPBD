#pragma once

#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Müller et al. (2020) XPBD Rigid-Body & Active Ragdoll Core Solver
// Supports articulated capsule rigid bodies, ball-and-socket joints,
// swing-twist cone limits, compliant active-ragdoll angular motor drives,
// self capsule-capsule collision, world collider friction, and world/chain pins.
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
};

struct RagdollJoint {
    uint32_t body_a = 0; // Parent
    uint32_t body_b = 0; // Child

    Vec3 local_anchor_a{0, 0, 0};
    Vec3 local_anchor_b{0, 0, 0};

    // Joint reference frames in each body's local space (local +Y is twist axis)
    Quat local_frame_a{0, 0, 0, 1};
    Quat local_frame_b{0, 0, 0, 1};

    float pos_compliance = 0.0f;
    float swing_limit_rad = 1.05f; // Cone half-angle (rad)
    float twist_min_rad = -0.6f;
    float twist_max_rad = 0.6f;
    float limit_compliance = 0.0f;

    // Active ragdoll compliant angular drive toward animated relative orientation
    Quat target_rel_rot{0, 0, 0, 1};
    float motor_compliance = 0.002f; // Smaller = stiffer active tracking
};

struct RagdollConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    float linear_damping = 0.4f;
    float angular_damping = 1.2f;
    uint32_t substeps = 8;
    uint32_t iterations = 2;
    float active_strength = 0.0f;      // 0 = pure limp ragdoll, 0.2..1.0 = active / hit-reaction ragdoll
    float root_drive_compliance = 0.01f;
    bool enable_self_collision = true;
    float max_linear_velocity = 25.0f;
    float max_angular_velocity = 30.0f;
    float contact_friction = 0.55f;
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
    void set_body_target_pose(uint32_t body_idx, const Vec3& pos, const Quat& rot);
    void set_joint_target_rotation(uint32_t joint_idx, const Quat& target_rel_rot);
    void set_body_world_pin(uint32_t body_idx, bool enabled, const Vec3& local_anchor, const Vec3& world_target, float compliance = 0.0f);

    void apply_impulse(uint32_t body_idx, const Vec3& world_impulse, const Vec3& world_point);
    void apply_radial_blast(const Vec3& center, float radius, float strength);
    void teleport_offset(const Vec3& delta);

    void step(float dt);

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
        const Vec3& corr_vec, float compliance, float inv_h2
    );
    void apply_angular_correction(
        RagdollBody& a, RagdollBody* b,
        const Vec3& rot_vec, float compliance, float inv_h2
    );
    void solve_joint(RagdollJoint& j, float inv_h2);
    void solve_world_collisions(RagdollBody& body, float substep_alpha, float h, float inv_h2);
    void solve_self_collisions(float inv_h2);

    std::vector<RagdollBody> bodies_;
    std::vector<RagdollJoint> joints_;
    std::vector<Collider> colliders_;
    std::vector<Collider> interp_colliders_;
    RagdollConfig config_;
    double last_step_ms_ = 0.0;
};

} // namespace xpbd
