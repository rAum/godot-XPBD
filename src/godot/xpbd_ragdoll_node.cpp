#include "xpbd_ragdoll_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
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
    } else if (n.contains("spine") || n.contains("chest") || n.contains("torso")) {
        s.mass_fraction = 0.36f;
        s.radius_scale = 1.50f;
        // Spine curls forward (-X) in NASA zero-G posture (~14 deg)
        s.sx_min_deg = -38.0f; s.sx_max_deg = 22.0f;
        s.sz_min_deg = -25.0f; s.sz_max_deg = 25.0f;
        s.tw_min_deg = -32.0f; s.tw_max_deg = 32.0f;
        s.neutral_x_deg = -14.0f;
    } else if (n.contains("neck") || n.contains("head")) {
        s.mass_fraction = 0.08f;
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
    } else if (n.contains("thigh") || n.contains("upleg") || n.contains("hip")) {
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

    // 1. Create one articulated capsule rigid body per Skeleton3D bone
    for (int32_t b = 0; b < bone_count; ++b) {
        String bname = skel->get_bone_name(b);
        specs[b] = classify_humanoid_bone(bname, swing_limit_deg_, twist_limit_deg_);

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
            ? std::max(0.5f, total_body_mass_ * specs[b].mass_fraction)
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
        j.enable_passive_relaxation = passive_relaxation_enabled_;
        j.passive_relaxation_compliance = passive_relaxation_compliance_;
        j.motor_compliance = motor_compliance_;
        j.joint_damping = joint_damping_;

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
    if (bindings_.empty()) {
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
}

} // namespace xpbd
