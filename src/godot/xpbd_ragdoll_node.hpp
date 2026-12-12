#pragma once

#include "../core/xpbd_rigid_ragdoll.hpp"

#include <godot_cpp/classes/capsule_mesh.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/classes/skeleton_modifier3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <unordered_map>
#include <vector>

namespace xpbd {

// Production XPBD Rigid-Body Biomechanical Active Ragdoll node (Godot 4.7+ SkeletonModifier3D).
// Implements Müller et al. (2020) XPBD-RB + NASA STD-3000 Zero-Gravity Neutral Body Posture:
// - Automatic humanoid bone classification with anthropometric mass ratios & asymmetric 3-DOF limits
// - Two-stage Soft Passive Tissue Cushion + Hard Bone-on-Bone Anatomical Stop (no knee/elbow hyperextension)
// - Passive Zero-Gravity Neutral Body Posture tendon relaxation (realistic limp/0G curl instead of T-pose)
// - Joint-relative synovial viscous damping + XPBD relaxation + micro-jitter sleep
// - Active ragdoll muscular drive (active_strength 0.0 = limp/0G, 0.3..0.8 = Euphoria hit reaction)
class XPBDRagdoll3D : public godot::SkeletonModifier3D {
    GDCLASS(XPBDRagdoll3D, godot::SkeletonModifier3D)

public:
    XPBDRagdoll3D() = default;
    ~XPBDRagdoll3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _process_modification_with_delta(double p_delta) override;
    void _skeleton_changed(godot::Skeleton3D* p_old_skeleton, godot::Skeleton3D* p_new_skeleton) override;

    void rebuild_ragdoll();
    void reset_pose();
    void apply_impulse_at_bone(const godot::String& bone_name, const godot::Vector3& world_impulse);
    void apply_hit_reaction(const godot::String& bone_name, const godot::Vector3& world_impulse, float stagger_amount = 0.65f, bool knockout = false);
    void apply_blast(const godot::Vector3& world_center, float radius, float strength);
    void set_limb_active_strength(const godot::String& bone_name, float scale);
    bool sever_limb(const godot::String& bone_name, const godot::Vector3& world_impulse = godot::Vector3());
    int apply_cut(
        const godot::Vector3& world_from,
        const godot::Vector3& world_to,
        const godot::Vector3& world_depth = godot::Vector3(),
        float impulse_speed = 4.5f,
        bool knockout_on_fatal = true
    );
    bool is_limb_severed(const godot::String& bone_name) const;
    // Watertight planar slice of a posed/skinned MeshInstance3D with triplanar procedural cross-section caps
    godot::Dictionary slice_mesh_at_cut(
        godot::MeshInstance3D* mesh_instance,
        const godot::Vector3& world_from,
        const godot::Vector3& world_to,
        const godot::Vector3& world_depth,
        const godot::Ref<godot::Material>& cap_material = godot::Ref<godot::Material>(),
        int cap_mode = 0
    );
    void recover_balance() { solver_.reset_knockout(); }
    bool is_knocked_out() const { return solver_.is_knocked_out(); }
    void pin_bone_to_world(const godot::String& bone_name, const godot::Vector3& world_target, float compliance = 0.0f);
    void unpin_bone(const godot::String& bone_name);
    void configure_joint_limits(
        const godot::String& bone_name,
        float swing_x_min_deg, float swing_x_max_deg,
        float swing_z_min_deg, float swing_z_max_deg,
        float twist_min_deg, float twist_max_deg
    );
    void set_joint_neutral_euler(const godot::String& bone_name, const godot::Vector3& euler_deg);
    godot::Vector3 get_bone_body_world_position(const godot::String& bone_name) const;
    godot::Dictionary get_stats() const;

    void set_use_anatomical_humanoid_preset(bool e) { use_anatomical_preset_ = e; needs_rebuild_ = true; }
    bool get_use_anatomical_humanoid_preset() const { return use_anatomical_preset_; }

    void set_total_body_mass(float m) { total_body_mass_ = std::clamp(m, 5.0f, 300.0f); }
    float get_total_body_mass() const { return total_body_mass_; }

    void set_zero_gravity(bool z) { zero_gravity_ = z; }
    bool is_zero_gravity() const { return zero_gravity_; }

    void set_active_strength(float s) { active_strength_ = std::clamp(s, 0.0f, 1.0f); }
    float get_active_strength() const { return active_strength_; }

    void set_enable_standing_balance(bool e) { enable_standing_balance_ = e; }
    bool is_standing_balance_enabled() const { return enable_standing_balance_; }

    void set_balance_height(float h) { balance_height_ = std::clamp(h, 0.1f, 3.0f); }
    float get_balance_height() const { return balance_height_; }

    void set_passive_relaxation_enabled(bool e) { passive_relaxation_enabled_ = e; }
    bool is_passive_relaxation_enabled() const { return passive_relaxation_enabled_; }

    void set_passive_relaxation_compliance(float c) { passive_relaxation_compliance_ = std::max(0.0001f, c); }
    float get_passive_relaxation_compliance() const { return passive_relaxation_compliance_; }

    void set_soft_limit_ratio(float r) { soft_limit_ratio_ = std::clamp(r, 0.3f, 1.0f); }
    float get_soft_limit_ratio() const { return soft_limit_ratio_; }

    void set_soft_limit_compliance(float c) { soft_limit_compliance_ = std::max(0.0f, c); }
    float get_soft_limit_compliance() const { return soft_limit_compliance_; }

    void set_hard_limit_compliance(float c) { hard_limit_compliance_ = std::max(0.0f, c); }
    float get_hard_limit_compliance() const { return hard_limit_compliance_; }

    void set_joint_damping(float d) { joint_damping_ = std::clamp(d, 0.0f, 40.0f); }
    float get_joint_damping() const { return joint_damping_; }

    void set_relaxation(float r) { relaxation_ = std::clamp(r, 0.4f, 1.0f); }
    float get_relaxation() const { return relaxation_; }

    void set_swing_limit_deg(float d) { swing_limit_deg_ = std::clamp(d, 5.0f, 175.0f); }
    float get_swing_limit_deg() const { return swing_limit_deg_; }

    void set_twist_limit_deg(float d) { twist_limit_deg_ = std::clamp(d, 0.0f, 180.0f); }
    float get_twist_limit_deg() const { return twist_limit_deg_; }

    void set_motor_compliance(float c) { motor_compliance_ = std::max(0.00001f, c); }
    float get_motor_compliance() const { return motor_compliance_; }

    void set_capsule_radius(float r) { capsule_radius_ = std::clamp(r, 0.02f, 0.6f); }
    float get_capsule_radius() const { return capsule_radius_; }

    void set_limb_mass(float m) { limb_mass_ = std::max(0.1f, m); }
    float get_limb_mass() const { return limb_mass_; }

    void set_tip_length(float l) { tip_length_ = std::max(0.05f, l); }
    float get_tip_length() const { return tip_length_; }

    void set_enable_self_collision(bool e) { enable_self_collision_ = e; }
    bool is_self_collision_enabled() const { return enable_self_collision_; }

    void set_render_capsules(bool r);
    bool get_render_capsules() const { return render_capsules_; }

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    struct BoneBodyBinding {
        int32_t bone_idx = -1;
        uint32_t body_idx = 0;
        godot::Transform3D bone_to_body;
        godot::Transform3D body_to_bone;
        float radius = 0.09f;
        float half_height = 0.16f;
    };

    int32_t find_body_for_bone_name(const godot::String& bone_name) const;
    int32_t find_joint_for_bone_name(const godot::String& bone_name) const;
    void create_capsule_visuals();
    void update_capsule_visuals();
    void free_capsule_visuals();

    bool use_anatomical_preset_ = true;
    float total_body_mass_ = 75.0f;
    bool zero_gravity_ = false;
    float active_strength_ = 0.0f;
    bool enable_standing_balance_ = false;
    float balance_height_ = 0.98f;
    bool passive_relaxation_enabled_ = true;
    float passive_relaxation_compliance_ = 0.05f;
    float soft_limit_ratio_ = 0.80f;
    float soft_limit_compliance_ = 0.004f;
    float hard_limit_compliance_ = 0.0f;
    float joint_damping_ = 6.0f;
    float relaxation_ = 0.85f;

    float swing_limit_deg_ = 65.0f;
    float twist_limit_deg_ = 40.0f;
    float motor_compliance_ = 0.002f;
    float capsule_radius_ = 0.085f;
    float limb_mass_ = 5.0f;
    float tip_length_ = 0.24f;
    bool enable_self_collision_ = true;
    bool render_capsules_ = true;

    XPBDRigidRagdollSolver solver_;
    std::vector<BoneBodyBinding> bindings_;
    std::unordered_map<int32_t, uint32_t> bone_to_body_idx_;
    std::unordered_map<int32_t, uint32_t> bone_to_joint_idx_;
    bool needs_rebuild_ = true;
    uint64_t last_terrain_version_ = 0;

    godot::Ref<godot::CapsuleMesh> capsule_mesh_;
    godot::Ref<godot::Material> material_;
    godot::RID multimesh_rid_;
    godot::RID instance_rid_;
    godot::PackedFloat32Array mm_buffer_;
};

} // namespace xpbd
