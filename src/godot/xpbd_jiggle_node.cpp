#include "xpbd_jiggle_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include <algorithm>
#include <cmath>

using namespace godot;

namespace xpbd {

namespace {

constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

inline Vec3 to_vec3(const Vector3& v) { return {v.x, v.y, v.z}; }
inline Vector3 to_godot(const Vec3& v) { return Vector3(v.x, v.y, v.z); }

// Clamp unit vector `dir` inside a cone of half-angle `max_rad` around unit vector `axis`
Vec3 clamp_to_cone(const Vec3& dir, const Vec3& axis, float max_rad) {
    float c = std::clamp(dir.dot(axis), -1.0f, 1.0f);
    float angle = std::acos(c);
    if (angle <= max_rad) return dir;
    Vec3 perp = dir - axis * c;
    float pl = perp.length();
    if (pl < 1e-6f) {
        Vec3 ref = (std::abs(axis.x) < 0.9f) ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        perp = axis.cross(ref).normalized();
    } else {
        perp = perp / pl;
    }
    return (axis * std::cos(max_rad) + perp * std::sin(max_rad)).normalized();
}

} // namespace

void XPBDSkeletonJiggle3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    needs_rebuild_ = true;
}

void XPBDSkeletonJiggle3D::_skeleton_changed(Skeleton3D* /*p_old_skeleton*/, Skeleton3D* /*p_new_skeleton*/) {
    needs_rebuild_ = true;
}

void XPBDSkeletonJiggle3D::discover_chain_recursive(Skeleton3D* skel, int32_t bone_idx, int32_t parent_node_idx) {
    const Transform3D skel_xform = skel->get_global_transform();
    const Transform3D bone_gp = skel->get_bone_global_pose(bone_idx);
    const Vector3 world_p = skel_xform.xform(bone_gp.origin);

    const bool is_root = (parent_node_idx < 0);
    uint32_t pid = solver_->particles().add_particle(to_vec3(world_p), is_root ? 0.0f : 1.0f);

    ChainNode node;
    node.bone_idx = bone_idx;
    node.parent_node = parent_node_idx;
    node.particle_idx = pid;

    if (!is_root) {
        int32_t pbone = nodes_[parent_node_idx].bone_idx;
        Transform3D parent_gp = skel->get_bone_global_pose(pbone);
        Vector3 local_off = parent_gp.affine_inverse().xform(bone_gp.origin);
        float len = local_off.length();
        if (len < 1e-4f) {
            local_off = Vector3(0.0f, tip_length_, 0.0f);
            len = tip_length_;
        }
        node.rest_length = len;
        node.local_offset_from_parent = local_off;
        node.rest_dir_in_parent = local_off / len;
        solver_->add_distance_constraint(nodes_[parent_node_idx].particle_idx, pid, stretch_compliance_, 0.0f, len);
    }

    int32_t my_idx = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(node);

    PackedInt32Array children = skel->get_bone_children(bone_idx);
    if (children.is_empty()) {
        // Add a virtual tip particle along local +Y so leaf bones rotate & jiggle cleanly!
        Vector3 tip_local(0.0f, tip_length_, 0.0f);
        Vector3 tip_skel = bone_gp.xform(tip_local);
        Vector3 tip_world = skel_xform.xform(tip_skel);
        uint32_t tip_pid = solver_->particles().add_particle(to_vec3(tip_world), 1.0f);

        ChainNode tip;
        tip.bone_idx = -1;
        tip.parent_node = my_idx;
        tip.particle_idx = tip_pid;
        tip.rest_length = tip_length_;
        tip.local_offset_from_parent = tip_local;
        tip.rest_dir_in_parent = Vector3(0.0f, 1.0f, 0.0f);
        solver_->add_distance_constraint(pid, tip_pid, stretch_compliance_, 0.0f, tip_length_);
        nodes_.push_back(tip);
    } else {
        for (int64_t i = 0; i < children.size(); ++i) {
            discover_chain_recursive(skel, children[i], my_idx);
        }
    }
}

void XPBDSkeletonJiggle3D::rebuild_chains() {
    nodes_.clear();
    Skeleton3D* skel = get_skeleton();
    if (!skel) return;
    skel->force_update_all_bone_transforms();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<XPBDSolver>(world ? world->job_system() : nullptr);
    solver_->config().substeps = 4;
    solver_->config().iterations = 2;
    solver_->config().linear_damping = damping_;
    solver_->config().particle_radius = collision_radius_;
    solver_->config().enable_tearing = false;

    for (int64_t i = 0; i < root_bones_.size(); ++i) {
        int32_t bidx = skel->find_bone(root_bones_[i]);
        if (bidx >= 0) {
            discover_chain_recursive(skel, bidx, -1);
        }
    }

    // Build pin slots: root nodes get compliance=0, child nodes get soft pose-matching pin compliance
    solver_->clear_pins();
    for (const auto& n : nodes_) {
        Vec3 p = solver_->particles().get_pos(n.particle_idx);
        float pin_comp = (n.parent_node < 0) ? 0.0f : 0.01f;
        solver_->add_pin_constraint(n.particle_idx, p, pin_comp);
    }
    solver_->build_color_batches();

    last_skel_origin_ = skel->get_global_transform().origin;
    has_last_skel_origin_ = true;
    needs_rebuild_ = false;
}

void XPBDSkeletonJiggle3D::reset_chains() {
    Skeleton3D* skel = get_skeleton();
    if (!skel || !solver_) return;
    const Transform3D skel_xform = skel->get_global_transform();
    for (const auto& n : nodes_) {
        Vector3 wp;
        if (n.bone_idx >= 0) {
            wp = skel_xform.xform(skel->get_bone_global_pose(n.bone_idx).origin);
        } else {
            int32_t pbone = nodes_[n.parent_node].bone_idx;
            wp = skel_xform.xform(skel->get_bone_global_pose(pbone).xform(n.local_offset_from_parent));
        }
        solver_->particles().set_pos(n.particle_idx, to_vec3(wp));
        solver_->particles().set_prev(n.particle_idx, to_vec3(wp));
        solver_->particles().set_vel(n.particle_idx, {0, 0, 0});
    }
}

void XPBDSkeletonJiggle3D::apply_impulse(const Vector3& world_pos, float radius, float strength) {
    if (solver_) {
        solver_->apply_radial_impulse(to_vec3(world_pos), radius, strength);
    }
}

void XPBDSkeletonJiggle3D::_process_modification_with_delta(double p_delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    Skeleton3D* skel = get_skeleton();
    if (!skel) return;

    if (needs_rebuild_ || !solver_) {
        rebuild_chains();
    }
    if (!solver_ || nodes_.empty() || p_delta <= 1e-6) return;

    const Transform3D skel_xform = skel->get_global_transform();
    const Transform3D inv_skel = skel_xform.affine_inverse();

    // Teleport spike protection: shift all particles cleanly when character teleports
    if (has_last_skel_origin_ && teleport_threshold_ > 0.0f) {
        Vector3 jump = skel_xform.origin - last_skel_origin_;
        if (jump.length() > teleport_threshold_) {
            solver_->teleport_offset(to_vec3(jump));
        }
    }
    last_skel_origin_ = skel_xform.origin;
    has_last_skel_origin_ = true;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    if (world) {
        Vector3 g = world->get_gravity() * gravity_scale_;
        Vector3 w = world->get_wind() * wind_scale_;
        solver_->config().gravity = to_vec3(g + w * 0.6f);
        solver_->set_colliders(world->colliders());
    } else {
        solver_->config().gravity = {0.0f, -9.81f * gravity_scale_, 0.0f};
    }
    solver_->config().linear_damping = damping_;
    solver_->config().particle_radius = collision_radius_;

    // Compute animated world-space target positions for every node (before physics modification)
    std::vector<Vector3> anim_world_pos(nodes_.size());
    std::vector<Transform3D> anim_bone_gp(nodes_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const auto& n = nodes_[i];
        if (n.bone_idx >= 0) {
            anim_bone_gp[i] = skel->get_bone_global_pose(n.bone_idx);
            anim_world_pos[i] = skel_xform.xform(anim_bone_gp[i].origin);
        } else {
            const Transform3D& parent_gp = anim_bone_gp[n.parent_node];
            anim_world_pos[i] = skel_xform.xform(parent_gp.xform(n.local_offset_from_parent));
        }
    }

    // Update pin constraints: root = hard pin (0), children = tapered pose-matching compliance (stiffer near root, whippy toward tip!)
    solver_->clear_pins();
    const float base_comp = (stiffness_ > 1e-4f)
        ? (0.00025f / std::max(stiffness_ * stiffness_, 1e-4f))
        : 1e6f;
    std::vector<int> node_depth(nodes_.size(), 0);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const auto& n = nodes_[i];
        if (n.parent_node < 0) {
            node_depth[i] = 0;
            solver_->add_pin_constraint(n.particle_idx, to_vec3(anim_world_pos[i]), 0.0f);
        } else {
            node_depth[i] = node_depth[n.parent_node] + 1;
            if (stiffness_ > 1e-4f) {
                // Smoothly loosen stiffness toward chain tips for natural S-curve follow-through!
                float depth_scale = 1.0f + 0.65f * static_cast<float>(node_depth[i] - 1);
                solver_->add_pin_constraint(n.particle_idx, to_vec3(anim_world_pos[i]), base_comp * depth_scale);
            }
        }
    }

    solver_->step(static_cast<float>(p_delta));
    last_step_ms_ = solver_->stats().total_ms;
    if (world) {
        world->report_node_step_ms(last_step_ms_);
    }

    // Enforce per-bone cone angle limit relative to parent's simulated frame & exact rest length top-down,
    // then aim each parent bone toward its simulated child particle!
    const float max_rad = max_angle_deg_ * kDegToRad;
    const float influence = std::clamp(get_influence(), 0.0f, 1.0f);

    std::vector<Transform3D> sim_bone_gp = anim_bone_gp;

    for (size_t i = 0; i < nodes_.size(); ++i) {
        const auto& child = nodes_[i];
        if (child.parent_node < 0) continue;

        int32_t pi = child.parent_node;
        int32_t pbone = nodes_[pi].bone_idx;
        if (pbone < 0) continue;

        // 1. Clamp child particle into cone around parent's CURRENT simulated rest direction (enables smooth multi-bone S-curves!)
        Transform3D parent_gp = sim_bone_gp[pi];
        Vec3 p_parent = to_vec3(skel_xform.xform(parent_gp.origin));
        Vec3 p_cur = solver_->particles().get_pos(child.particle_idx);
        Vec3 diff = p_cur - p_parent;
        float dist = diff.length();
        if (dist < 1e-5f) continue;

        Vector3 parent_rest_dir_skel = parent_gp.basis.xform(child.rest_dir_in_parent).normalized();
        Vec3 cone_axis_w = to_vec3(skel_xform.basis.xform(parent_rest_dir_skel)).normalized();
        Vec3 clamped_dir_w = clamp_to_cone(diff / dist, cone_axis_w, max_rad);
        float target_len = (stretch_compliance_ <= 1e-6f) ? child.rest_length : dist;
        Vec3 fixed_p = p_parent + clamped_dir_w * target_len;
        solver_->particles().set_pos(child.particle_idx, fixed_p);

        // 2. Aim parent bone toward simulated child particle using shortest-arc quaternion rotation
        Vector3 parent_pos_skel = parent_gp.origin;
        Vector3 child_pos_skel = inv_skel.xform(to_godot(fixed_p));
        Vector3 sim_dir_skel = (child_pos_skel - parent_pos_skel).normalized();
        if (parent_rest_dir_skel.length_squared() < 1e-6f || sim_dir_skel.length_squared() < 1e-6f) continue;

        Quat q_delta = Quat::from_to(to_vec3(parent_rest_dir_skel), to_vec3(sim_dir_skel));
        Quaternion g_delta(q_delta.x, q_delta.y, q_delta.z, q_delta.w);
        Quaternion orig_q = parent_gp.basis.get_rotation_quaternion();
        Quaternion new_q = (g_delta * orig_q).normalized();
        Quaternion blended_q = orig_q.slerp(new_q, influence);

        Transform3D final_gp(Basis(blended_q), parent_pos_skel);
        sim_bone_gp[pi] = final_gp;
        skel->set_bone_global_pose(pbone, final_gp);

        // 3. Propagate attached origin & rotation down to child bone so the whole chain flows continuously
        if (child.bone_idx >= 0) {
            Vector3 attached_child_origin = final_gp.xform(child.local_offset_from_parent);
            Quaternion child_orig_q = anim_bone_gp[i].basis.get_rotation_quaternion();
            Quaternion child_rot = (g_delta * child_orig_q).normalized();
            sim_bone_gp[i] = Transform3D(Basis(child_orig_q.slerp(child_rot, influence)), attached_child_origin);
            skel->set_bone_global_pose(child.bone_idx, sim_bone_gp[i]);
        }
    }
}

Dictionary XPBDSkeletonJiggle3D::get_stats() const {
    Dictionary d;
    d["nodes"] = static_cast<int>(nodes_.size());
    d["total_ms"] = last_step_ms_;
    return d;
}

void XPBDSkeletonJiggle3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("rebuild_chains"), &XPBDSkeletonJiggle3D::rebuild_chains);
    ClassDB::bind_method(D_METHOD("reset_chains"), &XPBDSkeletonJiggle3D::reset_chains);
    ClassDB::bind_method(D_METHOD("apply_impulse", "world_pos", "radius", "strength"), &XPBDSkeletonJiggle3D::apply_impulse);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDSkeletonJiggle3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_root_bones", "names"), &XPBDSkeletonJiggle3D::set_root_bones);
    ClassDB::bind_method(D_METHOD("get_root_bones"), &XPBDSkeletonJiggle3D::get_root_bones);
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_STRING_ARRAY, "root_bones"), "set_root_bones", "get_root_bones");

    ClassDB::bind_method(D_METHOD("set_stiffness", "val"), &XPBDSkeletonJiggle3D::set_stiffness);
    ClassDB::bind_method(D_METHOD("get_stiffness"), &XPBDSkeletonJiggle3D::get_stiffness);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stiffness", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"), "set_stiffness", "get_stiffness");

    ClassDB::bind_method(D_METHOD("set_damping", "val"), &XPBDSkeletonJiggle3D::set_damping);
    ClassDB::bind_method(D_METHOD("get_damping"), &XPBDSkeletonJiggle3D::get_damping);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "damping", PROPERTY_HINT_RANGE, "0.0,10.0,0.05"), "set_damping", "get_damping");

    ClassDB::bind_method(D_METHOD("set_gravity_scale", "val"), &XPBDSkeletonJiggle3D::set_gravity_scale);
    ClassDB::bind_method(D_METHOD("get_gravity_scale"), &XPBDSkeletonJiggle3D::get_gravity_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gravity_scale", PROPERTY_HINT_RANGE, "0.0,3.0,0.05"), "set_gravity_scale", "get_gravity_scale");

    ClassDB::bind_method(D_METHOD("set_wind_scale", "val"), &XPBDSkeletonJiggle3D::set_wind_scale);
    ClassDB::bind_method(D_METHOD("get_wind_scale"), &XPBDSkeletonJiggle3D::get_wind_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "wind_scale", PROPERTY_HINT_RANGE, "0.0,3.0,0.05"), "set_wind_scale", "get_wind_scale");

    ClassDB::bind_method(D_METHOD("set_max_angle_deg", "val"), &XPBDSkeletonJiggle3D::set_max_angle_deg);
    ClassDB::bind_method(D_METHOD("get_max_angle_deg"), &XPBDSkeletonJiggle3D::get_max_angle_deg);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "max_angle_deg", PROPERTY_HINT_RANGE, "0.0,180.0,1.0"), "set_max_angle_deg", "get_max_angle_deg");

    ClassDB::bind_method(D_METHOD("set_stretch_compliance", "val"), &XPBDSkeletonJiggle3D::set_stretch_compliance);
    ClassDB::bind_method(D_METHOD("get_stretch_compliance"), &XPBDSkeletonJiggle3D::get_stretch_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stretch_compliance", PROPERTY_HINT_RANGE, "0.0,0.05,0.0001"), "set_stretch_compliance", "get_stretch_compliance");

    ClassDB::bind_method(D_METHOD("set_collision_radius", "val"), &XPBDSkeletonJiggle3D::set_collision_radius);
    ClassDB::bind_method(D_METHOD("get_collision_radius"), &XPBDSkeletonJiggle3D::get_collision_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collision_radius", PROPERTY_HINT_RANGE, "0.01,0.5,0.005"), "set_collision_radius", "get_collision_radius");

    ClassDB::bind_method(D_METHOD("set_tip_length", "val"), &XPBDSkeletonJiggle3D::set_tip_length);
    ClassDB::bind_method(D_METHOD("get_tip_length"), &XPBDSkeletonJiggle3D::get_tip_length);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "tip_length", PROPERTY_HINT_RANGE, "0.02,2.0,0.01"), "set_tip_length", "get_tip_length");

    ClassDB::bind_method(D_METHOD("set_teleport_threshold", "val"), &XPBDSkeletonJiggle3D::set_teleport_threshold);
    ClassDB::bind_method(D_METHOD("get_teleport_threshold"), &XPBDSkeletonJiggle3D::get_teleport_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "teleport_threshold", PROPERTY_HINT_RANGE, "0.0,50.0,0.1"), "set_teleport_threshold", "get_teleport_threshold");
}

} // namespace xpbd
