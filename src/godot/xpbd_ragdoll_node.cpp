#include "xpbd_ragdoll_node.hpp"
#include "xpbd_world.hpp"
#include "../core/mesh_slicer.hpp"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/skin.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/quaternion.hpp>

#include <algorithm>
#include <cmath>

using namespace godot;

namespace xpbd {

namespace {

constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

inline Vec3 to_vec3(const Vector3& v) { return {v.x, v.y, v.z}; }
inline Vector3 to_godot(const Vec3& v) { return Vector3(v.x, v.y, v.z); }
inline Quat to_quat(const Quaternion& q) { return Quat{q.x, q.y, q.z, q.w}.normalized(); }
inline Quaternion to_godot(const Quat& q) { return Quaternion(q.x, q.y, q.z, q.w).normalized(); }

struct AnatomicalJointSpec {
    float mass_fraction = 0.05f;
    float radius_scale = 1.0f;
    float sx_min_deg = -60.0f, sx_max_deg = 60.0f;
    float sz_min_deg = -60.0f, sz_max_deg = 60.0f;
    float tw_min_deg = -40.0f, tw_max_deg = 40.0f;
    // NASA STD-3000 Zero-Gravity Neutral Body Posture target angles in anatomical joint frame (deg)
    float neutral_x_deg = 0.0f;
    float neutral_y_deg = 0.0f;
    float neutral_z_deg = 0.0f;
    bool is_arm_horizontal = false;
};

// Classify standard humanoid bone names into realistic NASA Neutral Body Posture & anatomical limits
AnatomicalJointSpec classify_humanoid_bone(const String& raw_name, float fallback_swing, float fallback_twist) {
    String n = raw_name.to_lower();
    bool is_left = n.contains("left") || n.ends_with("_l") || n.ends_with(".l") || n.ends_with("l");
    bool is_right = !is_left && (n.contains("right") || n.ends_with("_r") || n.ends_with(".r") || n.ends_with("r"));

    AnatomicalJointSpec s;
    s.sx_min_deg = -fallback_swing; s.sx_max_deg = fallback_swing;
    s.sz_min_deg = -fallback_swing; s.sz_max_deg = fallback_swing;
    s.tw_min_deg = -fallback_twist; s.tw_max_deg = fallback_twist;

    if (n.contains("pelvis") || n.contains("hips") || n == "root") {
        s.mass_fraction = 0.16f;
        s.radius_scale = 1.45f;
    } else if (n.contains("chest") || n.contains("torso")) {
        s.mass_fraction = 0.22f;
        s.radius_scale = 1.55f;
        s.sx_min_deg = -35.0f; s.sx_max_deg = 22.0f;
        s.sz_min_deg = -25.0f; s.sz_max_deg = 25.0f;
        s.tw_min_deg = -32.0f; s.tw_max_deg = 32.0f;
        s.neutral_x_deg = -12.0f;
    } else if (n.contains("spine")) {
        s.mass_fraction = 0.16f;
        s.radius_scale = 1.40f;
        // Spine curls forward (-X) in NASA zero-G posture (~14 deg)
        s.sx_min_deg = -38.0f; s.sx_max_deg = 22.0f;
        s.sz_min_deg = -25.0f; s.sz_max_deg = 25.0f;
        s.tw_min_deg = -32.0f; s.tw_max_deg = 32.0f;
        s.neutral_x_deg = -14.0f;
    } else if (n.contains("neck")) {
        s.mass_fraction = 0.025f;
        s.radius_scale = 0.85f;
        s.sx_min_deg = -40.0f; s.sx_max_deg = 30.0f;
        s.sz_min_deg = -30.0f; s.sz_max_deg = 30.0f;
        s.tw_min_deg = -55.0f; s.tw_max_deg = 55.0f;
        s.neutral_x_deg = -12.0f;
    } else if (n.contains("head")) {
        s.mass_fraction = 0.07f;
        s.radius_scale = 1.25f;
        // Head pitches forward ~22 deg in NASA Neutral Body Posture
        s.sx_min_deg = -48.0f; s.sx_max_deg = 35.0f;
        s.sz_min_deg = -35.0f; s.sz_max_deg = 35.0f;
        s.tw_min_deg = -65.0f; s.tw_max_deg = 65.0f;
        s.neutral_x_deg = -22.0f;
    } else if (n.contains("upperarm") || n.contains("shoulder") || (n.contains("arm") && !n.contains("fore") && !n.contains("lower"))) {
        s.mass_fraction = 0.035f;
        s.radius_scale = 0.85f;
        s.is_arm_horizontal = true;
        if (is_left) {
            // Left arm (+Y along -X, +X up, +Z back): -X swings forward, +Z drops arm downward from T-pose!
            s.sx_min_deg = -120.0f; s.sx_max_deg = 45.0f;
            s.sz_min_deg = -60.0f;  s.sz_max_deg = 82.0f;
            s.tw_min_deg = -65.0f;  s.tw_max_deg = 65.0f;
            s.neutral_x_deg = -36.0f;
            s.neutral_z_deg = 52.0f;
        } else {
            // Right arm (+Y along +X, +X up, +Z forward): +X swings forward, +Z drops arm downward!
            s.sx_min_deg = -45.0f;  s.sx_max_deg = 120.0f;
            s.sz_min_deg = -60.0f;  s.sz_max_deg = 82.0f;
            s.tw_min_deg = -65.0f;  s.tw_max_deg = 65.0f;
            s.neutral_x_deg = 36.0f;
            s.neutral_z_deg = 52.0f;
        }
    } else if (n.contains("forearm") || n.contains("lowerarm") || n.contains("elbow") || n.contains("hand")) {
        s.mass_fraction = 0.025f;
        s.radius_scale = 0.72f;
        s.is_arm_horizontal = true;
        // Strict elbow hinge: 0 deg hard hyperextension stop, ~142 deg forward flexion, ~52 deg NASA curl!
        if (is_left) {
            s.sx_min_deg = -142.0f; s.sx_max_deg = 0.0f;
            s.sz_min_deg = -5.0f;   s.sz_max_deg = 5.0f;
            s.tw_min_deg = -75.0f;  s.tw_max_deg = 75.0f;
            s.neutral_x_deg = -52.0f;
        } else {
            s.sx_min_deg = 0.0f;    s.sx_max_deg = 142.0f;
            s.sz_min_deg = -5.0f;   s.sz_max_deg = 5.0f;
            s.tw_min_deg = -75.0f;  s.tw_max_deg = 75.0f;
            s.neutral_x_deg = 52.0f;
        }
    } else if (n.contains("thigh") || n.contains("upleg") || n.contains("upperleg") || n.contains("hip")) {
        s.mass_fraction = 0.105f;
        s.radius_scale = 1.05f;
        // Thigh (+Y down, +X right): +X flexes thigh forward toward chest! NASA neutral = +46 deg flexion!
        s.sx_min_deg = -20.0f; s.sx_max_deg = 115.0f;
        s.tw_min_deg = -35.0f; s.tw_max_deg = 35.0f;
        s.neutral_x_deg = 46.0f;
        if (is_left) {
            s.sz_min_deg = -45.0f; s.sz_max_deg = 16.0f;
            s.neutral_z_deg = -10.0f; // Slight outward abduction
        } else if (is_right) {
            s.sz_min_deg = -16.0f; s.sz_max_deg = 45.0f;
            s.neutral_z_deg = 10.0f;
        }
    } else if (n.contains("shin") || n.contains("calf") || n.contains("lowerleg") || n.contains("knee") || n.contains("foot")) {
        s.mass_fraction = 0.055f;
        s.radius_scale = 0.85f;
        // Strict knee hinge: 0 deg hard hyperextension stop, -135 deg backward flexion, -48 deg NASA bend!
        s.sx_min_deg = -135.0f; s.sx_max_deg = 0.0f;
        s.sz_min_deg = -4.0f;   s.sz_max_deg = 4.0f;
        s.tw_min_deg = -8.0f;   s.tw_max_deg = 8.0f;
        s.neutral_x_deg = -48.0f;
    }

    return s;
}

Quat build_basis_quat(const Vec3& axis_x, const Vec3& axis_y, const Vec3& axis_z) {
    Basis b(
        Vector3(axis_x.x, axis_x.y, axis_x.z),
        Vector3(axis_y.x, axis_y.y, axis_y.z),
        Vector3(axis_z.x, axis_z.y, axis_z.z)
    );
    b.orthonormalize();
    return to_quat(b.get_rotation_quaternion());
}

Quat euler_xyz_quat_deg(float rx_deg, float ry_deg, float rz_deg) {
    Quat qx = Quat::from_axis_angle({1, 0, 0}, rx_deg * kDegToRad);
    Quat qy = Quat::from_axis_angle({0, 1, 0}, ry_deg * kDegToRad);
    Quat qz = Quat::from_axis_angle({0, 0, 1}, rz_deg * kDegToRad);
    return (qz * qx * qy).normalized();
}

} // namespace

XPBDRagdoll3D::~XPBDRagdoll3D() {
    free_capsule_visuals();
}

void XPBDRagdoll3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    needs_rebuild_ = true;
}

void XPBDRagdoll3D::_exit_tree() {
    free_capsule_visuals();
}

void XPBDRagdoll3D::_skeleton_changed(Skeleton3D* /*p_old_skeleton*/, Skeleton3D* /*p_new_skeleton*/) {
    needs_rebuild_ = true;
}

void XPBDRagdoll3D::set_render_capsules(bool r) {
    render_capsules_ = r;
    if (!render_capsules_) {
        free_capsule_visuals();
    } else if (!bindings_.empty() && !multimesh_rid_.is_valid()) {
        create_capsule_visuals();
    }
}

void XPBDRagdoll3D::set_material(const Ref<Material>& mat) {
    material_ = mat;
    if (capsule_mesh_.is_valid() && material_.is_valid()) {
        capsule_mesh_->surface_set_material(0, material_);
    }
}

void XPBDRagdoll3D::rebuild_ragdoll() {
    free_capsule_visuals();
    solver_.clear();
    bindings_.clear();
    bone_to_body_idx_.clear();
    bone_to_joint_idx_.clear();

    Skeleton3D* skel = get_skeleton();
    if (!skel) return;
    const int32_t bone_count = skel->get_bone_count();
    if (bone_count <= 0) return;

    const Transform3D skel_xform = skel->get_global_transform();
    const Vec3 char_right = to_vec3(skel_xform.basis.get_column(0).normalized());
    const Vec3 char_up = to_vec3(skel_xform.basis.get_column(1).normalized());

    std::vector<AnatomicalJointSpec> specs(bone_count);
    float mass_frac_sum = 0.0f;
    for (int32_t b = 0; b < bone_count; ++b) {
        specs[b] = classify_humanoid_bone(skel->get_bone_name(b), swing_limit_deg_, twist_limit_deg_);
        mass_frac_sum += specs[b].mass_fraction;
    }
    const float mass_norm = (mass_frac_sum > 1e-4f) ? (total_body_mass_ / mass_frac_sum) : total_body_mass_;

    // 1. Create one articulated capsule rigid body per Skeleton3D bone
    for (int32_t b = 0; b < bone_count; ++b) {

        Transform3D bone_gp = skel->get_bone_global_pose(b);
        Transform3D bone_world = skel_xform * bone_gp;

        PackedInt32Array children = skel->get_bone_children(b);
        Vector3 local_seg_vec(0.0f, tip_length_, 0.0f);
        if (!children.is_empty()) {
            // For Pelvis/Spine with multiple children, aim toward the primary axial child (Spine/Head) if present
            Vector3 avg(0, 0, 0);
            bool found_axial = false;
            for (int64_t c = 0; c < children.size(); ++c) {
                String cname = skel->get_bone_name(children[c]).to_lower();
                Transform3D cgp = skel->get_bone_global_pose(children[c]);
                Vector3 off = bone_gp.affine_inverse().xform(cgp.origin);
                if (cname.contains("spine") || cname.contains("chest") || cname.contains("head") || cname.contains("neck")) {
                    local_seg_vec = off;
                    found_axial = true;
                    break;
                }
                avg += off;
            }
            if (!found_axial) {
                avg /= static_cast<float>(children.size());
                if (avg.length() > 0.04f) local_seg_vec = avg;
            }
        } else {
            int32_t pbone = skel->get_bone_parent(b);
            if (pbone >= 0) {
                Transform3D pgp = skel->get_bone_global_pose(pbone);
                Vector3 from_parent = bone_gp.affine_inverse().xform(pgp.origin);
                if (from_parent.length() > 0.03f) {
                    local_seg_vec = (-from_parent).normalized() * tip_length_;
                }
            }
        }

        float seg_len = std::max(0.08f, local_seg_vec.length());
        Vector3 local_dir = local_seg_vec / seg_len;
        Quat align_q = Quat::from_to({0, 1, 0}, to_vec3(local_dir));
        Transform3D bone_to_body(Basis(to_godot(align_q)), local_seg_vec * 0.5f);
        Transform3D body_world = bone_world * bone_to_body;

        float half_h = std::max(0.03f, seg_len * 0.40f);
        float rad = use_anatomical_preset_
            ? std::clamp(capsule_radius_ * specs[b].radius_scale, 0.03f, 0.35f)
            : std::clamp(capsule_radius_ * (children.size() > 1 ? 1.35f : 1.0f), 0.03f, 0.35f);
        float mass = use_anatomical_preset_
            ? std::max(0.5f, specs[b].mass_fraction * mass_norm)
            : (limb_mass_ * (children.size() > 1 ? 2.2f : 1.0f));

        int32_t parent_bone = skel->get_bone_parent(b);
        int32_t parent_body = -1;
        auto pit = bone_to_body_idx_.find(parent_bone);
        if (pit != bone_to_body_idx_.end()) {
            parent_body = static_cast<int32_t>(pit->second);
        }

        uint32_t body_idx = solver_.add_body(
            to_vec3(body_world.origin),
            to_quat(body_world.basis.get_rotation_quaternion()),
            mass, rad, half_h, b, parent_body
        );
        bone_to_body_idx_[b] = body_idx;

        BoneBodyBinding bind;
        bind.bone_idx = b;
        bind.body_idx = body_idx;
        bind.bone_to_body = bone_to_body;
        bind.body_to_bone = bone_to_body.affine_inverse();
        bind.radius = rad;
        bind.half_height = half_h;
        bindings_.push_back(bind);
    }

    // 2. Connect every child body to its parent with anatomical swing-twist frames, soft+hard limits, and NASA neutral pose!
    for (const auto& bind : bindings_) {
        int32_t pbone = skel->get_bone_parent(bind.bone_idx);
        auto pit = bone_to_body_idx_.find(pbone);
        if (pit == bone_to_body_idx_.end()) continue;

        uint32_t body_a = pit->second;
        uint32_t body_b = bind.body_idx;
        const auto& ba = solver_.bodies()[body_a];
        const auto& bb = solver_.bodies()[body_b];
        const AnatomicalJointSpec& spec = specs[bind.bone_idx];

        Transform3D bone_world = skel_xform * skel->get_bone_global_pose(bind.bone_idx);
        Vec3 pivot_w = to_vec3(bone_world.origin);

        // Build clean anatomical world joint frame aligned to child's longitudinal axis (+Y)
        Vec3 y_j = bb.rot.rotate({0, 1, 0}).normalized();
        Vec3 ref_x = spec.is_arm_horizontal ? char_up : char_right;
        Vec3 x_j = ref_x - y_j * ref_x.dot(y_j);
        if (x_j.length_sq() < 1e-4f) {
            x_j = char_up - y_j * char_up.dot(y_j);
        }
        x_j = x_j.normalized();
        Vec3 z_j = x_j.cross(y_j).normalized();
        Quat joint_world_rot = build_basis_quat(x_j, y_j, z_j);

        RagdollJoint j;
        j.body_a = body_a;
        j.body_b = body_b;
        j.local_anchor_a = ba.rot.inv_rotate(pivot_w - ba.pos);
        j.local_anchor_b = bb.rot.inv_rotate(pivot_w - bb.pos);
        j.local_frame_a = (ba.rot.conjugate() * joint_world_rot).normalized();
        j.local_frame_b = (bb.rot.conjugate() * joint_world_rot).normalized();
        j.pos_compliance = 0.0f;

        Quat rel_rest = (ba.rot.conjugate() * bb.rot).normalized();
        j.target_rel_rot = rel_rest;

        if (use_anatomical_preset_) {
            j.swing_limit_rad = 0.0f; // Use exact asymmetric bounds below
            j.swing_x_min_rad = spec.sx_min_deg * kDegToRad;
            j.swing_x_max_rad = spec.sx_max_deg * kDegToRad;
            j.swing_z_min_rad = spec.sz_min_deg * kDegToRad;
            j.swing_z_max_rad = spec.sz_max_deg * kDegToRad;
            j.twist_min_rad = spec.tw_min_deg * kDegToRad;
            j.twist_max_rad = spec.tw_max_deg * kDegToRad;

            // NASA Neutral Body Posture target relative rotation in body_a space
            Quat q_neutral_frame = euler_xyz_quat_deg(spec.neutral_x_deg, spec.neutral_y_deg, spec.neutral_z_deg);
            j.neutral_rel_rot = (j.local_frame_a * q_neutral_frame * j.local_frame_b.conjugate()).normalized();
        } else {
            j.swing_limit_rad = swing_limit_deg_ * kDegToRad;
            j.twist_min_rad = -twist_limit_deg_ * kDegToRad;
            j.twist_max_rad =  twist_limit_deg_ * kDegToRad;
            j.neutral_rel_rot = rel_rest;
        }

        j.soft_limit_ratio = soft_limit_ratio_;
        j.soft_limit_compliance = soft_limit_compliance_;
        j.hard_limit_compliance = hard_limit_compliance_;
        j.enable_passive_relaxation = passive_relaxation_enabled_ && zero_gravity_;
        j.passive_relaxation_compliance = passive_relaxation_compliance_;
        j.motor_compliance = motor_compliance_;
        j.joint_damping = joint_damping_;
        {
            String bname_l = skel->get_bone_name(bind.bone_idx).to_lower();
            j.fatal_on_sever = bname_l.contains("neck") || bname_l.contains("head") ||
                               bname_l.contains("chest") || bname_l.contains("spine");
        }

        uint32_t j_idx = solver_.add_joint(j);
        bone_to_joint_idx_[bind.bone_idx] = j_idx;
    }

    if (render_capsules_) {
        create_capsule_visuals();
        update_capsule_visuals();
    }
    needs_rebuild_ = false;
}

void XPBDRagdoll3D::reset_pose() {
    Skeleton3D* skel = get_skeleton();
    if (!skel) return;
    bool any_broken = false;
    for (const auto& j : solver_.joints()) {
        if (j.broken) { any_broken = true; break; }
    }
    if (bindings_.empty() || any_broken) {
        rebuild_ragdoll();
        return;
    }
    const Transform3D skel_xform = skel->get_global_transform();
    for (const auto& bind : bindings_) {
        Transform3D bone_world = skel_xform * skel->get_bone_global_pose(bind.bone_idx);
        Transform3D body_world = bone_world * bind.bone_to_body;
        auto& body = solver_.bodies()[bind.body_idx];
        body.pos = to_vec3(body_world.origin);
        body.prev_pos = body.pos;
        body.vel = {0, 0, 0};
        body.rot = to_quat(body_world.basis.get_rotation_quaternion());
        body.prev_rot = body.rot;
        body.ang_vel = {0, 0, 0};
        body.active_strength_scale = 1.0f;
        body.severed = false;
        body.sleeping = false;
        body.settle_timer = -1.0f;
    }
    solver_.reset_knockout();
    update_capsule_visuals();
}

int32_t XPBDRagdoll3D::find_body_for_bone_name(const String& bone_name) const {
    Skeleton3D* skel = get_skeleton();
    if (!skel) return -1;
    int32_t bidx = skel->find_bone(bone_name);
    if (bidx < 0) return -1;
    auto it = bone_to_body_idx_.find(bidx);
    return (it != bone_to_body_idx_.end()) ? static_cast<int32_t>(it->second) : -1;
}

int32_t XPBDRagdoll3D::find_joint_for_bone_name(const String& bone_name) const {
    Skeleton3D* skel = get_skeleton();
    if (!skel) return -1;
    int32_t bidx = skel->find_bone(bone_name);
    if (bidx < 0) return -1;
    auto it = bone_to_joint_idx_.find(bidx);
    return (it != bone_to_joint_idx_.end()) ? static_cast<int32_t>(it->second) : -1;
}

void XPBDRagdoll3D::configure_joint_limits(
    const String& bone_name,
    float swing_x_min_deg, float swing_x_max_deg,
    float swing_z_min_deg, float swing_z_max_deg,
    float twist_min_deg, float twist_max_deg
) {
    int32_t j_idx = find_joint_for_bone_name(bone_name);
    if (j_idx < 0) return;
    auto& j = solver_.joints()[j_idx];
    j.swing_x_min_rad = swing_x_min_deg * kDegToRad;
    j.swing_x_max_rad = swing_x_max_deg * kDegToRad;
    j.swing_z_min_rad = swing_z_min_deg * kDegToRad;
    j.swing_z_max_rad = swing_z_max_deg * kDegToRad;
    j.twist_min_rad = twist_min_deg * kDegToRad;
    j.twist_max_rad = twist_max_deg * kDegToRad;
}

void XPBDRagdoll3D::set_joint_neutral_euler(const String& bone_name, const Vector3& euler_deg) {
    int32_t j_idx = find_joint_for_bone_name(bone_name);
    if (j_idx < 0) return;
    auto& j = solver_.joints()[j_idx];
    Quat q_nf = euler_xyz_quat_deg(euler_deg.x, euler_deg.y, euler_deg.z);
    j.neutral_rel_rot = (j.local_frame_a * q_nf * j.local_frame_b.conjugate()).normalized();
}

void XPBDRagdoll3D::apply_impulse_at_bone(const String& bone_name, const Vector3& world_impulse) {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return;
    const auto& b = solver_.bodies()[idx];
    solver_.apply_impulse(static_cast<uint32_t>(idx), to_vec3(world_impulse), b.pos);
}

void XPBDRagdoll3D::apply_hit_reaction(
    const String& bone_name, const Vector3& world_impulse, float stagger_amount, bool knockout
) {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return;
    const auto& b = solver_.bodies()[idx];
    solver_.apply_hit_reaction(static_cast<uint32_t>(idx), to_vec3(world_impulse), b.pos, stagger_amount, knockout);
}

void XPBDRagdoll3D::apply_blast(const Vector3& world_center, float radius, float strength) {
    solver_.apply_radial_blast(to_vec3(world_center), radius, strength);
}

void XPBDRagdoll3D::set_limb_active_strength(const String& bone_name, float scale) {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return;
    solver_.set_body_active_strength_scale(static_cast<uint32_t>(idx), scale);
}

bool XPBDRagdoll3D::sever_limb(const String& bone_name, const Vector3& world_impulse) {
    int32_t j_idx = find_joint_for_bone_name(bone_name);
    if (j_idx < 0) return false;
    bool ok = solver_.sever_joint(static_cast<uint32_t>(j_idx), to_vec3(world_impulse), {0, 1, 0}, true);
    if (ok) {
        Skeleton3D* skel = get_skeleton();
        std::vector<RagdollSeverEvent> evs;
        solver_.drain_sever_events(evs);
        for (const auto& ev : evs) {
            String bn = (skel && ev.bone_idx >= 0) ? skel->get_bone_name(ev.bone_idx) : bone_name;
            emit_signal("limb_severed", bn, to_godot(ev.world_pos), to_godot(ev.cut_normal));
        }
    }
    return ok;
}

int XPBDRagdoll3D::apply_cut(
    const Vector3& world_from,
    const Vector3& world_to,
    const Vector3& world_depth,
    float impulse_speed,
    bool knockout_on_fatal
) {
    uint32_t cnt = solver_.apply_blade_cut(
        to_vec3(world_from), to_vec3(world_to), to_vec3(world_depth), impulse_speed, knockout_on_fatal
    );
    if (cnt > 0) {
        Skeleton3D* skel = get_skeleton();
        std::vector<RagdollSeverEvent> evs;
        solver_.drain_sever_events(evs);
        for (const auto& ev : evs) {
            String bn = (skel && ev.bone_idx >= 0) ? skel->get_bone_name(ev.bone_idx) : String();
            emit_signal("limb_severed", bn, to_godot(ev.world_pos), to_godot(ev.cut_normal));
        }
    }
    return static_cast<int>(cnt);
}

bool XPBDRagdoll3D::is_limb_severed(const String& bone_name) const {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return false;
    return solver_.bodies()[idx].severed;
}

Dictionary XPBDRagdoll3D::slice_mesh_at_cut(
    MeshInstance3D* mesh_instance,
    const Vector3& world_from,
    const Vector3& world_to,
    const Vector3& world_depth,
    const Ref<Material>& cap_material,
    int cap_mode
) {
    Dictionary result;
    result["did_slice"] = false;
    if (!mesh_instance) return result;
    Ref<Mesh> src_mesh = mesh_instance->get_mesh();
    if (src_mesh.is_null() || src_mesh->get_surface_count() <= 0) return result;

    Vector3 blade_u = world_to - world_from;
    Vector3 cut_n_world = blade_u.cross(world_depth);
    if (cut_n_world.length_squared() < 1e-10f) return result;
    cut_n_world.normalize();

    const Transform3D mesh_gx = mesh_instance->get_global_transform();
    const Transform3D mesh_inv = mesh_gx.affine_inverse();
    const Vector3 local_plane_pt = mesh_inv.xform(world_from);
    const Vector3 local_plane_n = mesh_gx.basis.transposed().xform(cut_n_world).normalized();

    // Precompute live Skeleton3D skinning palette once (shared across all surfaces of multi-material .glb meshes!)
    Skeleton3D* skel = get_skeleton();
    std::vector<Transform3D> bone_xforms;
    if (skel != nullptr) {
        Ref<Skin> skin = mesh_instance->get_skin();
        const int bcount = skel->get_bone_count();
        const Transform3D skel_to_mesh = mesh_inv * skel->get_global_transform();
        bone_xforms.resize(static_cast<size_t>(bcount), Transform3D());
        for (int b = 0; b < bcount; ++b) {
            Transform3D inv_bind = (skin.is_valid() && b < skin->get_bind_count())
                ? skin->get_bind_pose(b)
                : skel->get_bone_global_rest(b).affine_inverse();
            bone_xforms[static_cast<size_t>(b)] = skel_to_mesh * skel->get_bone_global_pose(b) * inv_bind;
        }
    }

    const int32_t surf_count = src_mesh->get_surface_count();
    struct SlicedSurf {
        SliceMeshResult res;
        Ref<Material> ext_mat;
    };
    std::vector<SlicedSurf> sliced_surfs;
    sliced_surfs.reserve(static_cast<size_t>(surf_count));

    bool any_sliced = false;
    Vec3 cap_centroid_accum{0, 0, 0};
    float cap_area_accum = 0.0f;
    float pos_vol_total = 0.0f;
    float neg_vol_total = 0.0f;

    for (int32_t si = 0; si < surf_count; ++si) {
        Array arrays = src_mesh->surface_get_arrays(si);
        if (arrays.size() <= Mesh::ARRAY_VERTEX) continue;
        PackedVector3Array src_verts = arrays[Mesh::ARRAY_VERTEX];
        if (src_verts.size() < 3) continue;
        PackedVector3Array src_norms = arrays[Mesh::ARRAY_NORMAL];
        PackedVector2Array src_uvs = arrays[Mesh::ARRAY_TEX_UV];
        PackedInt32Array src_indices = arrays[Mesh::ARRAY_INDEX];
        PackedInt32Array src_bones = arrays[Mesh::ARRAY_BONES];
        PackedFloat32Array src_weights = arrays[Mesh::ARRAY_WEIGHTS];

        const bool do_skin = !bone_xforms.empty() && !src_bones.is_empty() && !src_weights.is_empty();
        const int bstride = do_skin ? static_cast<int>(src_bones.size() / src_verts.size()) : 0;

        std::vector<SliceVertex> in_verts(static_cast<size_t>(src_verts.size()));
        for (int64_t i = 0; i < src_verts.size(); ++i) {
            Vector3 p = src_verts[i];
            Vector3 n = (i < src_norms.size()) ? src_norms[i] : Vector3(0, 1, 0);
            if (do_skin && (bstride == 4 || bstride == 8)) {
                Vector3 sp(0, 0, 0), sn(0, 0, 0);
                float wsum = 0.0f;
                const int64_t base = i * bstride;
                for (int k = 0; k < bstride; ++k) {
                    float w = src_weights[base + k];
                    int bi = src_bones[base + k];
                    if (w <= 1e-5f || bi < 0 || static_cast<size_t>(bi) >= bone_xforms.size()) continue;
                    sp += bone_xforms[static_cast<size_t>(bi)].xform(p) * w;
                    sn += bone_xforms[static_cast<size_t>(bi)].basis.xform(n) * w;
                    wsum += w;
                }
                if (wsum > 1e-4f) {
                    p = sp / wsum;
                    n = (sn.length_squared() > 1e-8f) ? sn.normalized() : n;
                }
            }
            Vector2 uv = (i < src_uvs.size()) ? src_uvs[i] : Vector2();
            in_verts[static_cast<size_t>(i)] = {to_vec3(p), to_vec3(n), static_cast<float>(uv.x), static_cast<float>(uv.y)};
        }

        std::vector<uint32_t> in_indices;
        if (!src_indices.is_empty()) {
            in_indices.resize(static_cast<size_t>(src_indices.size()));
            for (int64_t i = 0; i < src_indices.size(); ++i) {
                in_indices[static_cast<size_t>(i)] = static_cast<uint32_t>(src_indices[i]);
            }
        } else {
            in_indices.resize(in_verts.size());
            for (size_t i = 0; i < in_verts.size(); ++i) in_indices[i] = static_cast<uint32_t>(i);
        }

        SlicedSurf ss;
        ss.ext_mat = mesh_instance->get_active_material(si);
        if (slice_triangle_mesh(in_verts, in_indices, to_vec3(local_plane_pt), to_vec3(local_plane_n), ss.res, true)) {
            any_sliced = true;
            cap_centroid_accum += ss.res.neg_half.cap_centroid * ss.res.neg_half.cap_area;
            cap_area_accum += ss.res.neg_half.cap_area;
            pos_vol_total += ss.res.pos_half.signed_volume;
            neg_vol_total += ss.res.neg_half.signed_volume;
            sliced_surfs.push_back(std::move(ss));
        } else if (!ss.res.pos_half.empty() || !ss.res.neg_half.empty()) {
            pos_vol_total += ss.res.pos_half.signed_volume;
            neg_vol_total += ss.res.neg_half.signed_volume;
            sliced_surfs.push_back(std::move(ss));
        }
    }

    if (!any_sliced) return result;
    const Vec3 cap_centroid = (cap_area_accum > 1e-7f) ? (cap_centroid_accum / cap_area_accum) : to_vec3(local_plane_pt);

    Ref<Material> use_cap_mat = cap_material;
    if (use_cap_mat.is_null()) {
        String sh_path = "res://addons/xpbd_physics/shaders/xpbd_cut_cap_triplanar.gdshader";
        if (FileAccess::file_exists(sh_path)) {
            Ref<Shader> sh = ResourceLoader::get_singleton()->load(sh_path);
            if (sh.is_valid()) {
                Ref<ShaderMaterial> sm;
                sm.instantiate();
                sm->set_shader(sh);
                const int m = std::clamp(cap_mode, 0, 3);
                sm->set_shader_parameter("cap_mode", m);
                sm->set_shader_parameter("cap_center_local", to_godot(cap_centroid));
                if (m == 1) { // Wood
                    sm->set_shader_parameter("primary_color", Color(0.56f, 0.38f, 0.20f, 1.0f));
                    sm->set_shader_parameter("secondary_color", Color(0.78f, 0.60f, 0.36f, 1.0f));
                    sm->set_shader_parameter("rim_color", Color(0.24f, 0.14f, 0.07f, 1.0f));
                } else if (m == 2) { // Stone
                    sm->set_shader_parameter("primary_color", Color(0.52f, 0.53f, 0.55f, 1.0f));
                    sm->set_shader_parameter("secondary_color", Color(0.72f, 0.72f, 0.70f, 1.0f));
                    sm->set_shader_parameter("rim_color", Color(0.28f, 0.29f, 0.31f, 1.0f));
                } else if (m == 3) { // Sheared Metal
                    sm->set_shader_parameter("primary_color", Color(0.58f, 0.62f, 0.67f, 1.0f));
                    sm->set_shader_parameter("secondary_color", Color(0.84f, 0.87f, 0.90f, 1.0f));
                    sm->set_shader_parameter("rim_color", Color(0.28f, 0.31f, 0.36f, 1.0f));
                }
                use_cap_mat = sm;
            }
        }
    }

    auto build_half_mesh = [&](bool is_pos) -> Ref<ArrayMesh> {
        Ref<ArrayMesh> am;
        am.instantiate();
        auto add_surf = [&](const std::vector<SliceVertex>& sv, const std::vector<uint32_t>& si, const Ref<Material>& mat) {
            if (sv.empty() || si.empty()) return;
            PackedVector3Array vp, vn;
            PackedVector2Array vuv;
            PackedInt32Array vi;
            vp.resize(static_cast<int64_t>(sv.size()));
            vn.resize(static_cast<int64_t>(sv.size()));
            vuv.resize(static_cast<int64_t>(sv.size()));
            vi.resize(static_cast<int64_t>(si.size()));
            for (size_t i = 0; i < sv.size(); ++i) {
                vp[static_cast<int64_t>(i)] = to_godot(sv[i].pos);
                vn[static_cast<int64_t>(i)] = to_godot(sv[i].normal);
                vuv[static_cast<int64_t>(i)] = Vector2(sv[i].u, sv[i].v);
            }
            for (size_t i = 0; i < si.size(); ++i) vi[static_cast<int64_t>(i)] = static_cast<int32_t>(si[i]);
            Array surf;
            surf.resize(Mesh::ARRAY_MAX);
            surf[Mesh::ARRAY_VERTEX] = vp;
            surf[Mesh::ARRAY_NORMAL] = vn;
            surf[Mesh::ARRAY_TEX_UV] = vuv;
            surf[Mesh::ARRAY_INDEX] = vi;
            int32_t sidx = am->get_surface_count();
            am->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, surf);
            if (mat.is_valid()) am->surface_set_material(sidx, mat);
        };
        std::vector<SliceVertex> merged_cap_v;
        std::vector<uint32_t> merged_cap_i;
        for (const auto& ss : sliced_surfs) {
            const SliceMeshHalf& half = is_pos ? ss.res.pos_half : ss.res.neg_half;
            add_surf(half.exterior_verts, half.exterior_indices, ss.ext_mat);
            const uint32_t base = static_cast<uint32_t>(merged_cap_v.size());
            merged_cap_v.insert(merged_cap_v.end(), half.cap_verts.begin(), half.cap_verts.end());
            for (uint32_t idx : half.cap_indices) merged_cap_i.push_back(base + idx);
        }
        add_surf(merged_cap_v, merged_cap_i, use_cap_mat);
        return am;
    };

    result["did_slice"] = true;
    result["positive_mesh"] = build_half_mesh(true);
    result["negative_mesh"] = build_half_mesh(false);
    result["cut_point"] = mesh_gx.xform(to_godot(cap_centroid));
    result["cut_normal"] = cut_n_world;
    result["pos_volume"] = pos_vol_total;
    result["neg_volume"] = neg_vol_total;
    return result;
}

void XPBDRagdoll3D::pin_bone_to_world(const String& bone_name, const Vector3& world_target, float compliance) {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return;
    const auto& b = solver_.bodies()[idx];
    solver_.set_body_world_pin(static_cast<uint32_t>(idx), true, {0.0f, b.half_height, 0.0f}, to_vec3(world_target), compliance);
}

void XPBDRagdoll3D::unpin_bone(const String& bone_name) {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return;
    solver_.set_body_world_pin(static_cast<uint32_t>(idx), false, {0, 0, 0}, {0, 0, 0}, 0.0f);
}

Vector3 XPBDRagdoll3D::get_bone_body_world_position(const String& bone_name) const {
    int32_t idx = find_body_for_bone_name(bone_name);
    if (idx < 0) return Vector3();
    return to_godot(solver_.bodies()[idx].pos);
}

void XPBDRagdoll3D::_process_modification_with_delta(double p_delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    Skeleton3D* skel = get_skeleton();
    if (!skel) return;

    if (needs_rebuild_ || bindings_.empty()) {
        rebuild_ragdoll();
    }
    if (bindings_.empty() || p_delta <= 1e-6) return;

    const Transform3D skel_xform = skel->get_global_transform();
    const Transform3D inv_skel = skel_xform.affine_inverse();

    std::vector<Quat> anim_body_rot(bindings_.size());
    for (size_t i = 0; i < bindings_.size(); ++i) {
        const auto& bind = bindings_[i];
        Transform3D bone_world = skel_xform * skel->get_bone_global_pose(bind.bone_idx);
        Transform3D body_world = bone_world * bind.bone_to_body;
        anim_body_rot[i] = to_quat(body_world.basis.get_rotation_quaternion());
        solver_.set_body_target_pose(bind.body_idx, to_vec3(body_world.origin), anim_body_rot[i]);
    }
    for (uint32_t j = 0; j < solver_.joints().size(); ++j) {
        auto& jnt = solver_.joints()[j];
        Quat rel = (anim_body_rot[jnt.body_a].conjugate() * anim_body_rot[jnt.body_b]).normalized();
        jnt.target_rel_rot = rel;
        jnt.motor_compliance = motor_compliance_;
        jnt.soft_limit_ratio = soft_limit_ratio_;
        jnt.soft_limit_compliance = soft_limit_compliance_;
        jnt.hard_limit_compliance = hard_limit_compliance_;
        jnt.enable_passive_relaxation = passive_relaxation_enabled_;
        jnt.passive_relaxation_compliance = passive_relaxation_compliance_;
        jnt.joint_damping = joint_damping_;
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    if (zero_gravity_) {
        solver_.config().gravity = {0.0f, 0.0f, 0.0f};
    } else if (world) {
        solver_.config().gravity = to_vec3(world->get_gravity());
    } else {
        solver_.config().gravity = {0.0f, -9.81f, 0.0f};
    }
    if (world) {
        solver_.set_colliders(world->colliders());
        if (world->terrain_version() != last_terrain_version_) {
            last_terrain_version_ = world->terrain_version();
            if (world->has_terrain_heightfield()) {
                solver_.set_terrain_heightfield(world->terrain_heightfield());
            } else {
                solver_.clear_terrain_heightfield();
            }
        }
    }
    solver_.config().active_strength = active_strength_;
    solver_.config().enable_standing_balance = enable_standing_balance_;
    solver_.config().balance_height = balance_height_;
    solver_.config().relaxation = relaxation_;
    solver_.config().enable_self_collision = enable_self_collision_;

    solver_.step(static_cast<float>(p_delta));
    if (world) {
        world->report_node_step_ms(solver_.last_step_ms());
    }

    const float influence = std::clamp(get_influence(), 0.0f, 1.0f);
    for (const auto& bind : bindings_) {
        const auto& body = solver_.bodies()[bind.body_idx];
        Transform3D body_world(Basis(to_godot(body.rot)), to_godot(body.pos));
        Transform3D sim_bone_skel = inv_skel * (body_world * bind.body_to_bone);

        if (influence >= 0.999f) {
            skel->set_bone_global_pose(bind.bone_idx, sim_bone_skel);
        } else {
            Transform3D anim_gp = skel->get_bone_global_pose(bind.bone_idx);
            Quaternion q_blend = anim_gp.basis.get_rotation_quaternion().slerp(
                sim_bone_skel.basis.get_rotation_quaternion(), influence
            );
            Vector3 p_blend = anim_gp.origin.lerp(sim_bone_skel.origin, influence);
            skel->set_bone_global_pose(bind.bone_idx, Transform3D(Basis(q_blend), p_blend));
        }
    }

    if (render_capsules_) {
        update_capsule_visuals();
    }
}

void XPBDRagdoll3D::create_capsule_visuals() {
    free_capsule_visuals();
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || bindings_.empty()) return;

    capsule_mesh_.instantiate();
    capsule_mesh_->set_radius(1.0f);
    capsule_mesh_->set_height(2.0f);
    capsule_mesh_->set_radial_segments(14);
    capsule_mesh_->set_rings(4);

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.92f, 0.72f, 0.24f, 1.0f));
        mat->set_roughness(0.38f);
        mat->set_metallic(0.25f);
        material_ = mat;
    }
    capsule_mesh_->surface_set_material(0, material_);

    multimesh_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(
        multimesh_rid_,
        static_cast<int32_t>(bindings_.size()),
        RenderingServer::MULTIMESH_TRANSFORM_3D,
        false, false
    );
    rs->multimesh_set_mesh(multimesh_rid_, capsule_mesh_->get_rid());
    mm_buffer_.resize(static_cast<int64_t>(bindings_.size() * 12));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, multimesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, Transform3D());
}

void XPBDRagdoll3D::update_capsule_visuals() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !multimesh_rid_.is_valid() || bindings_.empty()) return;

    float* dst = mm_buffer_.ptrw();
    for (size_t i = 0; i < bindings_.size(); ++i) {
        const auto& bind = bindings_[i];
        const auto& body = solver_.bodies()[bind.body_idx];
        float sx = bind.radius;
        float sy = bind.half_height + bind.radius;
        float sz = bind.radius;

        Vec3 cx = body.rot.rotate({sx, 0, 0});
        Vec3 cy = body.rot.rotate({0, sy, 0});
        Vec3 cz = body.rot.rotate({0, 0, sz});

        float* o = dst + i * 12;
        o[0] = cx.x; o[1] = cy.x; o[2]  = cz.x; o[3]  = body.pos.x;
        o[4] = cx.y; o[5] = cy.y; o[6]  = cz.y; o[7]  = body.pos.y;
        o[8] = cx.z; o[9] = cy.z; o[10] = cz.z; o[11] = body.pos.z;
    }
    rs->multimesh_set_buffer(multimesh_rid_, mm_buffer_);
}

void XPBDRagdoll3D::free_capsule_visuals() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
    if (multimesh_rid_.is_valid()) { rs->free_rid(multimesh_rid_); multimesh_rid_ = RID(); }
}

Dictionary XPBDRagdoll3D::get_stats() const {
    Dictionary d;
    d["bodies"] = static_cast<int>(solver_.bodies().size());
    d["joints"] = static_cast<int>(solver_.joints().size());
    d["anatomical_preset"] = use_anatomical_preset_;
    d["zero_gravity"] = zero_gravity_;
    d["active_strength"] = active_strength_;
    d["effective_active"] = solver_.effective_active_strength();
    d["knocked_out"] = solver_.is_knocked_out();
    d["total_ms"] = solver_.last_step_ms();
    return d;
}

void XPBDRagdoll3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("rebuild_ragdoll"), &XPBDRagdoll3D::rebuild_ragdoll);
    ClassDB::bind_method(D_METHOD("reset_pose"), &XPBDRagdoll3D::reset_pose);
    ClassDB::bind_method(D_METHOD("apply_impulse_at_bone", "bone_name", "world_impulse"), &XPBDRagdoll3D::apply_impulse_at_bone);
    ClassDB::bind_method(D_METHOD("apply_hit_reaction", "bone_name", "world_impulse", "stagger_amount", "knockout"), &XPBDRagdoll3D::apply_hit_reaction, DEFVAL(0.65f), DEFVAL(false));
    ClassDB::bind_method(D_METHOD("apply_blast", "world_center", "radius", "strength"), &XPBDRagdoll3D::apply_blast);
    ClassDB::bind_method(D_METHOD("set_limb_active_strength", "bone_name", "scale"), &XPBDRagdoll3D::set_limb_active_strength);
    ClassDB::bind_method(D_METHOD("sever_limb", "bone_name", "world_impulse"), &XPBDRagdoll3D::sever_limb, DEFVAL(Vector3()));
    ClassDB::bind_method(
        D_METHOD("apply_cut", "world_from", "world_to", "world_depth", "impulse_speed", "knockout_on_fatal"),
        &XPBDRagdoll3D::apply_cut, DEFVAL(Vector3()), DEFVAL(4.5f), DEFVAL(true)
    );
    ClassDB::bind_method(D_METHOD("is_limb_severed", "bone_name"), &XPBDRagdoll3D::is_limb_severed);
    ClassDB::bind_method(
        D_METHOD("slice_mesh_at_cut", "mesh_instance", "world_from", "world_to", "world_depth", "cap_material", "cap_mode"),
        &XPBDRagdoll3D::slice_mesh_at_cut, DEFVAL(Ref<Material>()), DEFVAL(0)
    );
    ClassDB::bind_method(D_METHOD("recover_balance"), &XPBDRagdoll3D::recover_balance);
    ClassDB::bind_method(D_METHOD("is_knocked_out"), &XPBDRagdoll3D::is_knocked_out);
    ClassDB::bind_method(D_METHOD("pin_bone_to_world", "bone_name", "world_target", "compliance"), &XPBDRagdoll3D::pin_bone_to_world, DEFVAL(0.0f));
    ClassDB::bind_method(D_METHOD("unpin_bone", "bone_name"), &XPBDRagdoll3D::unpin_bone);
    ClassDB::bind_method(
        D_METHOD("configure_joint_limits", "bone_name", "swing_x_min_deg", "swing_x_max_deg", "swing_z_min_deg", "swing_z_max_deg", "twist_min_deg", "twist_max_deg"),
        &XPBDRagdoll3D::configure_joint_limits
    );
    ClassDB::bind_method(D_METHOD("set_joint_neutral_euler", "bone_name", "euler_deg"), &XPBDRagdoll3D::set_joint_neutral_euler);
    ClassDB::bind_method(D_METHOD("get_bone_body_world_position", "bone_name"), &XPBDRagdoll3D::get_bone_body_world_position);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDRagdoll3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_use_anatomical_humanoid_preset", "val"), &XPBDRagdoll3D::set_use_anatomical_humanoid_preset);
    ClassDB::bind_method(D_METHOD("get_use_anatomical_humanoid_preset"), &XPBDRagdoll3D::get_use_anatomical_humanoid_preset);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_anatomical_humanoid_preset"), "set_use_anatomical_humanoid_preset", "get_use_anatomical_humanoid_preset");

    ClassDB::bind_method(D_METHOD("set_total_body_mass", "val"), &XPBDRagdoll3D::set_total_body_mass);
    ClassDB::bind_method(D_METHOD("get_total_body_mass"), &XPBDRagdoll3D::get_total_body_mass);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "total_body_mass", PROPERTY_HINT_RANGE, "5.0,300.0,1.0"), "set_total_body_mass", "get_total_body_mass");

    ClassDB::bind_method(D_METHOD("set_zero_gravity", "val"), &XPBDRagdoll3D::set_zero_gravity);
    ClassDB::bind_method(D_METHOD("is_zero_gravity"), &XPBDRagdoll3D::is_zero_gravity);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "zero_gravity"), "set_zero_gravity", "is_zero_gravity");

    ClassDB::bind_method(D_METHOD("set_active_strength", "val"), &XPBDRagdoll3D::set_active_strength);
    ClassDB::bind_method(D_METHOD("get_active_strength"), &XPBDRagdoll3D::get_active_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "active_strength", PROPERTY_HINT_RANGE, "0.0,1.0,0.02"), "set_active_strength", "get_active_strength");

    ClassDB::bind_method(D_METHOD("set_enable_standing_balance", "val"), &XPBDRagdoll3D::set_enable_standing_balance);
    ClassDB::bind_method(D_METHOD("is_standing_balance_enabled"), &XPBDRagdoll3D::is_standing_balance_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_standing_balance"), "set_enable_standing_balance", "is_standing_balance_enabled");

    ClassDB::bind_method(D_METHOD("set_balance_height", "val"), &XPBDRagdoll3D::set_balance_height);
    ClassDB::bind_method(D_METHOD("get_balance_height"), &XPBDRagdoll3D::get_balance_height);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "balance_height", PROPERTY_HINT_RANGE, "0.1,3.0,0.02"), "set_balance_height", "get_balance_height");

    ClassDB::bind_method(D_METHOD("set_passive_relaxation_enabled", "val"), &XPBDRagdoll3D::set_passive_relaxation_enabled);
    ClassDB::bind_method(D_METHOD("is_passive_relaxation_enabled"), &XPBDRagdoll3D::is_passive_relaxation_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "passive_relaxation_enabled"), "set_passive_relaxation_enabled", "is_passive_relaxation_enabled");

    ClassDB::bind_method(D_METHOD("set_passive_relaxation_compliance", "val"), &XPBDRagdoll3D::set_passive_relaxation_compliance);
    ClassDB::bind_method(D_METHOD("get_passive_relaxation_compliance"), &XPBDRagdoll3D::get_passive_relaxation_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "passive_relaxation_compliance", PROPERTY_HINT_RANGE, "0.0005,1.0,0.001"), "set_passive_relaxation_compliance", "get_passive_relaxation_compliance");

    ClassDB::bind_method(D_METHOD("set_soft_limit_ratio", "val"), &XPBDRagdoll3D::set_soft_limit_ratio);
    ClassDB::bind_method(D_METHOD("get_soft_limit_ratio"), &XPBDRagdoll3D::get_soft_limit_ratio);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "soft_limit_ratio", PROPERTY_HINT_RANGE, "0.3,1.0,0.02"), "set_soft_limit_ratio", "get_soft_limit_ratio");

    ClassDB::bind_method(D_METHOD("set_soft_limit_compliance", "val"), &XPBDRagdoll3D::set_soft_limit_compliance);
    ClassDB::bind_method(D_METHOD("get_soft_limit_compliance"), &XPBDRagdoll3D::get_soft_limit_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "soft_limit_compliance", PROPERTY_HINT_RANGE, "0.0,0.1,0.0005"), "set_soft_limit_compliance", "get_soft_limit_compliance");

    ClassDB::bind_method(D_METHOD("set_hard_limit_compliance", "val"), &XPBDRagdoll3D::set_hard_limit_compliance);
    ClassDB::bind_method(D_METHOD("get_hard_limit_compliance"), &XPBDRagdoll3D::get_hard_limit_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "hard_limit_compliance", PROPERTY_HINT_RANGE, "0.0,0.05,0.0001"), "set_hard_limit_compliance", "get_hard_limit_compliance");

    ClassDB::bind_method(D_METHOD("set_joint_damping", "val"), &XPBDRagdoll3D::set_joint_damping);
    ClassDB::bind_method(D_METHOD("get_joint_damping"), &XPBDRagdoll3D::get_joint_damping);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "joint_damping", PROPERTY_HINT_RANGE, "0.0,40.0,0.25"), "set_joint_damping", "get_joint_damping");

    ClassDB::bind_method(D_METHOD("set_relaxation", "val"), &XPBDRagdoll3D::set_relaxation);
    ClassDB::bind_method(D_METHOD("get_relaxation"), &XPBDRagdoll3D::get_relaxation);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "relaxation", PROPERTY_HINT_RANGE, "0.4,1.0,0.02"), "set_relaxation", "get_relaxation");

    ClassDB::bind_method(D_METHOD("set_swing_limit_deg", "val"), &XPBDRagdoll3D::set_swing_limit_deg);
    ClassDB::bind_method(D_METHOD("get_swing_limit_deg"), &XPBDRagdoll3D::get_swing_limit_deg);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "swing_limit_deg", PROPERTY_HINT_RANGE, "5.0,175.0,1.0"), "set_swing_limit_deg", "get_swing_limit_deg");

    ClassDB::bind_method(D_METHOD("set_twist_limit_deg", "val"), &XPBDRagdoll3D::set_twist_limit_deg);
    ClassDB::bind_method(D_METHOD("get_twist_limit_deg"), &XPBDRagdoll3D::get_twist_limit_deg);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "twist_limit_deg", PROPERTY_HINT_RANGE, "0.0,180.0,1.0"), "set_twist_limit_deg", "get_twist_limit_deg");

    ClassDB::bind_method(D_METHOD("set_motor_compliance", "val"), &XPBDRagdoll3D::set_motor_compliance);
    ClassDB::bind_method(D_METHOD("get_motor_compliance"), &XPBDRagdoll3D::get_motor_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "motor_compliance", PROPERTY_HINT_RANGE, "0.00001,0.1,0.0001"), "set_motor_compliance", "get_motor_compliance");

    ClassDB::bind_method(D_METHOD("set_capsule_radius", "val"), &XPBDRagdoll3D::set_capsule_radius);
    ClassDB::bind_method(D_METHOD("get_capsule_radius"), &XPBDRagdoll3D::get_capsule_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "capsule_radius", PROPERTY_HINT_RANGE, "0.02,0.5,0.005"), "set_capsule_radius", "get_capsule_radius");

    ClassDB::bind_method(D_METHOD("set_limb_mass", "val"), &XPBDRagdoll3D::set_limb_mass);
    ClassDB::bind_method(D_METHOD("get_limb_mass"), &XPBDRagdoll3D::get_limb_mass);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "limb_mass", PROPERTY_HINT_RANGE, "0.1,50.0,0.5"), "set_limb_mass", "get_limb_mass");

    ClassDB::bind_method(D_METHOD("set_tip_length", "val"), &XPBDRagdoll3D::set_tip_length);
    ClassDB::bind_method(D_METHOD("get_tip_length"), &XPBDRagdoll3D::get_tip_length);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "tip_length", PROPERTY_HINT_RANGE, "0.05,1.0,0.01"), "set_tip_length", "get_tip_length");

    ClassDB::bind_method(D_METHOD("set_enable_self_collision", "val"), &XPBDRagdoll3D::set_enable_self_collision);
    ClassDB::bind_method(D_METHOD("is_self_collision_enabled"), &XPBDRagdoll3D::is_self_collision_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_self_collision"), "set_enable_self_collision", "is_self_collision_enabled");

    ClassDB::bind_method(D_METHOD("set_render_capsules", "val"), &XPBDRagdoll3D::set_render_capsules);
    ClassDB::bind_method(D_METHOD("get_render_capsules"), &XPBDRagdoll3D::get_render_capsules);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "render_capsules"), "set_render_capsules", "get_render_capsules");

    ClassDB::bind_method(D_METHOD("set_material", "mat"), &XPBDRagdoll3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDRagdoll3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material", "get_material");

    ADD_SIGNAL(MethodInfo("limb_severed",
                          PropertyInfo(Variant::STRING, "bone_name"),
                          PropertyInfo(Variant::VECTOR3, "world_pos"),
                          PropertyInfo(Variant::VECTOR3, "world_normal")));
}

} // namespace xpbd
