#pragma once

#include "../core/xpbd_solver.hpp"

#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/classes/skeleton_modifier3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <memory>
#include <vector>

namespace xpbd {

// Production XPBD Jiggle / Secondary Bone Dynamics node (Godot 4.7+ SkeletonModifier3D).
// Layers directly on top of AnimationPlayer / AnimationTree inside _process_modification_with_delta(),
// driving hair, ponytails, tails, ears, belts, pouches, and soft-tissue bones with:
// - Pose-matching stiffness + length preservation + cone angle limits
// - Shared XPBDWorld3D colliders, global wind gusts, and teleport-spike immunity
class XPBDSkeletonJiggle3D : public godot::SkeletonModifier3D {
    GDCLASS(XPBDSkeletonJiggle3D, godot::SkeletonModifier3D)

public:
    XPBDSkeletonJiggle3D() = default;
    ~XPBDSkeletonJiggle3D() override = default;

    void _ready() override;
    void _process_modification_with_delta(double p_delta) override;
    void _skeleton_changed(godot::Skeleton3D* p_old_skeleton, godot::Skeleton3D* p_new_skeleton) override;

    void rebuild_chains();
    void reset_chains();
    void apply_impulse(const godot::Vector3& world_pos, float radius, float strength);
    godot::Dictionary get_stats() const;

    void set_root_bones(const godot::PackedStringArray& names) { root_bones_ = names; needs_rebuild_ = true; }
    godot::PackedStringArray get_root_bones() const { return root_bones_; }

    void set_stiffness(float s) { stiffness_ = std::clamp(s, 0.0f, 1.0f); }
    float get_stiffness() const { return stiffness_; }

    void set_damping(float d) { damping_ = std::clamp(d, 0.0f, 20.0f); }
    float get_damping() const { return damping_; }

    void set_gravity_scale(float g) { gravity_scale_ = std::clamp(g, 0.0f, 5.0f); }
    float get_gravity_scale() const { return gravity_scale_; }

    void set_wind_scale(float w) { wind_scale_ = std::clamp(w, 0.0f, 5.0f); }
    float get_wind_scale() const { return wind_scale_; }

    void set_max_angle_deg(float deg) { max_angle_deg_ = std::clamp(deg, 0.0f, 180.0f); }
    float get_max_angle_deg() const { return max_angle_deg_; }

    void set_stretch_compliance(float c) { stretch_compliance_ = std::max(0.0f, c); }
    float get_stretch_compliance() const { return stretch_compliance_; }

    void set_collision_radius(float r) { collision_radius_ = std::max(0.005f, r); }
    float get_collision_radius() const { return collision_radius_; }

    void set_tip_length(float l) { tip_length_ = std::max(0.02f, l); }
    float get_tip_length() const { return tip_length_; }

    void set_teleport_threshold(float t) { teleport_threshold_ = std::max(0.0f, t); }
    float get_teleport_threshold() const { return teleport_threshold_; }

protected:
    static void _bind_methods();

private:
    struct ChainNode {
        int32_t bone_idx = -1;       // -1 for virtual leaf tip
        int32_t parent_node = -1;    // Index in nodes_
        uint32_t particle_idx = 0;
        float rest_length = 0.2f;
        godot::Vector3 local_offset_from_parent{0, 0.2f, 0}; // Rest offset in parent bone's local space
        godot::Vector3 rest_dir_in_parent{0, 1, 0};
    };

    void discover_chain_recursive(godot::Skeleton3D* skel, int32_t bone_idx, int32_t parent_node_idx);

    godot::PackedStringArray root_bones_;
    float stiffness_ = 0.35f;
    float damping_ = 0.45f;
    float gravity_scale_ = 1.0f;
    float wind_scale_ = 0.8f;
    float max_angle_deg_ = 55.0f;
    float stretch_compliance_ = 0.0f;
    float collision_radius_ = 0.05f;
    float tip_length_ = 0.25f;
    float teleport_threshold_ = 2.0f;

    std::unique_ptr<XPBDSolver> solver_;
    std::vector<ChainNode> nodes_;
    bool needs_rebuild_ = true;
    bool has_last_skel_origin_ = false;
    godot::Vector3 last_skel_origin_{0, 0, 0};
    double last_step_ms_ = 0.0;
};

} // namespace xpbd
