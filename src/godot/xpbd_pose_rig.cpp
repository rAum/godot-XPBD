#include "xpbd_pose_rig.hpp"

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include <algorithm>
#include <cmath>

namespace xpbd {

namespace {

inline Vec3 to_vec3(const godot::Vector3& v) { return {v.x, v.y, v.z}; }
inline godot::Vector3 to_godot_vec3(const Vec3& v) { return godot::Vector3(v.x, v.y, v.z); }
inline Quat to_quat(const godot::Quaternion& q) { return {q.x, q.y, q.z, q.w}; }
inline godot::Quaternion to_godot_quat(const Quat& q) { return godot::Quaternion(q.x, q.y, q.z, q.w); }

} // namespace

godot::Skeleton3D* XPBDPoseRig::resolve_skeleton() const {
    if (skeleton_id_ == 0) return nullptr;
    godot::Object* obj = godot::ObjectDB::get_instance(skeleton_id_);
    if (!obj) return nullptr;
    return godot::Object::cast_to<godot::Skeleton3D>(obj);
}

void XPBDPoseRig::capture(godot::Skeleton3D* skeleton) {
    init_from_skeleton(skeleton);
}

void XPBDPoseRig::init_from_skeleton(godot::Skeleton3D* skeleton) {
    if (!skeleton) {
        skeleton_id_ = 0;
        core_.init_from_rest({}, {}, {}, {});
        last_written_local_.clear();
        last_written_pos_.clear();
        has_written_.clear();
        return;
    }

    skeleton_id_ = skeleton->get_instance_id();
    const int32_t count = skeleton->get_bone_count();
    std::vector<int32_t> parents(static_cast<size_t>(count));
    std::vector<Vec3> rest_origins(static_cast<size_t>(count));
    std::vector<Quat> rest_rotations(static_cast<size_t>(count));
    std::vector<std::string> bone_names(static_cast<size_t>(count));

    for (int32_t i = 0; i < count; ++i) {
        parents[i] = skeleton->get_bone_parent(i);
        const godot::Transform3D grest = skeleton->get_bone_global_rest(i);
        rest_origins[i] = to_vec3(grest.origin);
        rest_rotations[i] = to_quat(grest.basis.get_rotation_quaternion());
        const godot::CharString cs = skeleton->get_bone_name(i).utf8();
        bone_names[i].assign(cs.get_data(), static_cast<size_t>(cs.length()));
    }

    core_.init_from_rest(parents, rest_origins, rest_rotations, bone_names);
    last_written_local_.assign(static_cast<size_t>(count), Quat{});
    last_written_pos_.assign(static_cast<size_t>(count), Vec3{0.0f, 0.0f, 0.0f});
    has_written_.assign(static_cast<size_t>(count), 0);
}

void XPBDPoseRig::set_rest_dir(int32_t bone, const godot::Vector3& dir) {
    core_.set_rest_dir(bone, to_vec3(dir));
}

godot::Vector3 XPBDPoseRig::get_rest_dir(int32_t bone) const {
    return to_godot_vec3(core_.get_rest_dir(bone));
}

void XPBDPoseRig::set_rest_across(int32_t bone, const godot::Vector3& across) {
    core_.set_rest_across(bone, to_vec3(across));
}

void XPBDPoseRig::set_group(int32_t bone, int32_t group_id) {
    core_.set_group(bone, group_id);
}

int32_t XPBDPoseRig::add_leg(int32_t hip, int32_t knee, int32_t foot, int32_t style, const godot::Vector3& pole) {
    return core_.add_leg(hip, knee, foot, style, to_vec3(pole));
}

void XPBDPoseRig::bind_clip(const godot::Ref<XPBDPoseClip>& clip) {
    if (clip.is_valid()) {
        core_.bind_clip(clip->core());
    }
}

void XPBDPoseRig::begin_frame() {
    core_.begin_frame();
}

void XPBDPoseRig::set_root_offset(const godot::Vector3& offset) {
    core_.set_root_offset(to_vec3(offset));
}

godot::Vector3 XPBDPoseRig::get_root_offset() const {
    return to_godot_vec3(core_.get_root_offset());
}

void XPBDPoseRig::set_own(int32_t bone, const godot::Quaternion& q) {
    core_.set_own(bone, to_quat(q));
}

godot::Quaternion XPBDPoseRig::get_own(int32_t bone) const {
    return to_godot_quat(core_.get_own(bone));
}

void XPBDPoseRig::turn(int32_t bone, const godot::Quaternion& q) {
    core_.turn(bone, to_quat(q));
}

void XPBDPoseRig::turn_axis(int32_t bone, const godot::Vector3& axis, float angle) {
    core_.turn_axis(bone, to_vec3(axis), angle);
}

void XPBDPoseRig::set_abs(int32_t bone, const godot::Quaternion& q) {
    core_.set_abs(bone, to_quat(q));
}

void XPBDPoseRig::clear_abs(int32_t bone) {
    core_.clear_abs(bone);
}

bool XPBDPoseRig::has_abs(int32_t bone) const {
    return core_.has_abs(bone);
}

void XPBDPoseRig::set_own_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats) {
    const int64_t n = std::min(bones.size(), quats.size());
    const int32_t* bptr = bones.ptr();
    for (int64_t i = 0; i < n; ++i) {
        core_.set_own(bptr[i], to_quat(godot::Quaternion(quats[i])));
    }
}

void XPBDPoseRig::set_abs_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats) {
    const int64_t n = std::min(bones.size(), quats.size());
    const int32_t* bptr = bones.ptr();
    for (int64_t i = 0; i < n; ++i) {
        core_.set_abs(bptr[i], to_quat(godot::Quaternion(quats[i])));
    }
}

void XPBDPoseRig::set_leg_target(int32_t leg, const godot::Vector3& target) {
    core_.set_leg_target(leg, to_vec3(target));
}

void XPBDPoseRig::clear_leg_target(int32_t leg) {
    core_.clear_leg_target(leg);
}

void XPBDPoseRig::set_leg_foot_abs(int32_t leg, const godot::Quaternion& q) {
    core_.set_leg_foot_abs(leg, to_quat(q));
}

void XPBDPoseRig::leg_handover(int32_t leg) {
    core_.leg_handover(leg);
}

void XPBDPoseRig::body_handover() {
    core_.body_handover();
}

void XPBDPoseRig::set_severed(int32_t bone, bool severed) {
    core_.set_severed(bone, severed);
}

void XPBDPoseRig::sample_clip_layer(const godot::Ref<XPBDPoseClip>& clip,
                                    float frame,
                                    bool loop,
                                    float yaw,
                                    int32_t yaw_groups,
                                    const godot::Ref<XPBDPoseClip>& prev_clip,
                                    float prev_mix,
                                    float prev_yaw) {
    if (!clip.is_valid()) return;
    const PoseClipData* prev_ptr = prev_clip.is_valid() ? &prev_clip->core() : nullptr;
    core_.sample_clip_layer(clip->core(),
                            frame,
                            loop,
                            yaw,
                            static_cast<uint32_t>(yaw_groups),
                            prev_ptr,
                            prev_mix,
                            prev_yaw);
}

void XPBDPoseRig::sample_clip_layer_time(const godot::Ref<XPBDPoseClip>& clip,
                                         float time_sec,
                                         bool loop,
                                         float yaw,
                                         int32_t yaw_groups,
                                         const godot::Ref<XPBDPoseClip>& prev_clip,
                                         float prev_mix,
                                         float prev_yaw) {
    if (!clip.is_valid()) return;
    const PoseClipData* prev_ptr = prev_clip.is_valid() ? &prev_clip->core() : nullptr;
    core_.sample_clip_layer_time(clip->core(),
                                 time_sec,
                                 loop,
                                 yaw,
                                 static_cast<uint32_t>(yaw_groups),
                                 prev_ptr,
                                 prev_mix,
                                 prev_yaw);
}

godot::Vector3 XPBDPoseRig::get_clip_dir(int32_t bone) const {
    return to_godot_vec3(core_.get_clip_dir(bone));
}

void XPBDPoseRig::set_clip_dir(int32_t bone, const godot::Vector3& dir) {
    core_.set_clip_dir(bone, to_vec3(dir));
}

void XPBDPoseRig::set_clip_dirs_bulk(const godot::PackedInt32Array& bones, const godot::PackedVector3Array& dirs) {
    const int64_t n = std::min(bones.size(), dirs.size());
    const int32_t* bptr = bones.ptr();
    const godot::Vector3* dptr = dirs.ptr();
    for (int64_t i = 0; i < n; ++i) {
        core_.set_clip_dir(bptr[i], to_vec3(dptr[i]));
    }
}

void XPBDPoseRig::clear_clip_dir(int32_t bone) {
    core_.clear_clip_dir(bone);
}

void XPBDPoseRig::clear_clip_layer() {
    core_.clear_clip_layer();
}

void XPBDPoseRig::set_clip_weight(int32_t group_id, float weight) {
    core_.set_clip_weight(group_id, weight);
}

void XPBDPoseRig::set_clip_weights_bulk(const godot::PackedFloat32Array& weights) {
    core_.set_clip_weights_bulk(weights.ptr(), static_cast<size_t>(weights.size()));
}

float XPBDPoseRig::get_clip_weight(int32_t group_id) const {
    return core_.get_clip_weight(group_id);
}

void XPBDPoseRig::set_action_untwist(int32_t bone, float amount) {
    core_.set_action_untwist(bone, amount);
}

void XPBDPoseRig::sample_action_layer(const godot::Ref<XPBDPoseClip>& clip, float frame, float yaw) {
    if (!clip.is_valid()) return;
    core_.sample_action_layer(clip->core(), frame, yaw);
}

void XPBDPoseRig::sample_action_layer_time(const godot::Ref<XPBDPoseClip>& clip, float time_sec, float yaw) {
    if (!clip.is_valid()) return;
    core_.sample_action_layer_time(clip->core(), time_sec, yaw);
}

void XPBDPoseRig::set_action(int32_t bone, const godot::Quaternion& q) {
    core_.set_action(bone, to_quat(q));
}

void XPBDPoseRig::set_actions_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats) {
    const int64_t n = std::min(bones.size(), quats.size());
    const int32_t* bptr = bones.ptr();
    for (int64_t i = 0; i < n; ++i) {
        core_.set_action(bptr[i], to_quat(godot::Quaternion(quats[i])));
    }
}

void XPBDPoseRig::set_action_prev(int32_t bone, const godot::Quaternion& q) {
    core_.set_action_prev(bone, to_quat(q));
}

void XPBDPoseRig::set_action_prev_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats) {
    const int64_t n = std::min(bones.size(), quats.size());
    const int32_t* bptr = bones.ptr();
    for (int64_t i = 0; i < n; ++i) {
        core_.set_action_prev(bptr[i], to_quat(godot::Quaternion(quats[i])));
    }
}

void XPBDPoseRig::clear_action(int32_t bone) {
    core_.clear_action(bone);
}

void XPBDPoseRig::push_action_prev() {
    core_.push_action_prev();
}

void XPBDPoseRig::clear_action_layer(bool clear_prev) {
    core_.clear_action_layer(clear_prev);
}

void XPBDPoseRig::clear_action_prev() {
    core_.clear_action_prev();
}

void XPBDPoseRig::set_action_group(int32_t group_id, bool enabled) {
    core_.set_action_group(group_id, enabled);
}

bool XPBDPoseRig::get_action_group(int32_t group_id) const {
    return core_.get_action_group(group_id);
}

void XPBDPoseRig::compute(float dt) {
    core_.compute(dt);
}

void XPBDPoseRig::write_skeleton() {
    godot::Skeleton3D* skel = resolve_skeleton();
    if (!skel) return;

    const int32_t count = core_.bone_count();
    const auto& parents = core_.parents();
    const auto& locals = core_.locals();
    const auto& positions = core_.positions();

    const bool use_eps = (write_epsilon_ > 0.0f);
    // Component-wise chord threshold (~half-angle for small eps), avoiding float32 cos(eps/2) == 1.0 rounding.
    const float quat_chord_sq = (write_epsilon_ * 0.5f) * (write_epsilon_ * 0.5f);
    const float pos_eps_sq = write_epsilon_ * write_epsilon_;

    for (int32_t i = 0; i < count; ++i) {
        const Quat& q = locals[i];
        const bool first = (has_written_[i] == 0);
        bool write_rot = first || !use_eps;
        if (!write_rot) {
            const Quat& prev = last_written_local_[i];
            const float dot = q.x * prev.x + q.y * prev.y + q.z * prev.z + q.w * prev.w;
            const float s = (dot < 0.0f) ? -1.0f : 1.0f;
            const float dx = q.x - s * prev.x;
            const float dy = q.y - s * prev.y;
            const float dz = q.z - s * prev.z;
            const float dw = q.w - s * prev.w;
            write_rot = (dx * dx + dy * dy + dz * dz + dw * dw) > quat_chord_sq;
        }
        if (write_rot) {
            skel->set_bone_pose_rotation(i, to_godot_quat(q));
            last_written_local_[i] = q;
        }

        if (parents[i] < 0) {
            const Vec3& p = positions[i];
            bool write_pos = first || !use_eps;
            if (!write_pos) {
                const Vec3 diff = p - last_written_pos_[i];
                write_pos = (diff.length_sq() > pos_eps_sq);
            }
            if (write_pos) {
                skel->set_bone_pose_position(i, to_godot_vec3(p));
                last_written_pos_[i] = p;
            }
        }
        has_written_[i] = 1;
    }
}

void XPBDPoseRig::write_bone(int32_t bone) {
    if (bone < 0 || bone >= core_.bone_count()) return;
    core_.recompute_bone_local(bone);
    godot::Skeleton3D* skel = resolve_skeleton();
    if (!skel) return;
    const Quat loc = core_.get_local(bone);
    skel->set_bone_pose_rotation(bone, to_godot_quat(loc));
    last_written_local_[bone] = loc;
    if (core_.get_parent(bone) < 0) {
        const Vec3 p = core_.get_pos(bone);
        skel->set_bone_pose_position(bone, to_godot_vec3(p));
        last_written_pos_[bone] = p;
    }
    has_written_[bone] = 1;
}

void XPBDPoseRig::solve(float dt) {
    core_.compute(dt);
    write_skeleton();
}

void XPBDPoseRig::write_grounded_bones(godot::Skeleton3D* skel, size_t leg_count) {
    if (!skel) return;
    const auto& parents = core_.parents();
    const auto& locals = core_.locals();
    const auto& positions = core_.positions();
    const int32_t count = core_.bone_count();

    for (int32_t i = 0; i < count; ++i) {
        if (parents[i] < 0) {
            skel->set_bone_pose_position(i, to_godot_vec3(positions[i]));
            last_written_pos_[i] = positions[i];
            has_written_[i] = 1;
        }
    }

    const auto& legs = core_.legs();
    const size_t n = std::min(leg_count, legs.size());
    for (size_t k = 0; k < n; ++k) {
        const int32_t bones[3] = {legs[k].hip, legs[k].knee, legs[k].foot};
        for (int32_t b : bones) {
            if (b >= 0 && b < count) {
                skel->set_bone_pose_rotation(b, to_godot_quat(locals[b]));
                last_written_local_[b] = locals[b];
                has_written_[b] = 1;
            }
        }
    }
}

void XPBDPoseRig::ground_legs_to(float body_shift,
                                 const godot::PackedVector3Array& goals,
                                 const godot::PackedVector3Array& normals,
                                 const godot::PackedFloat32Array& tilts) {
    constexpr size_t kStackMax = 16;
    const size_t n = static_cast<size_t>(std::min<int64_t>(goals.size(), core_.leg_count()));
    const size_t nn = static_cast<size_t>(normals.size());
    const size_t nt = static_cast<size_t>(tilts.size());

    Vec3 stack_goals[kStackMax];
    Vec3 stack_normals[kStackMax];
    Vec3* gptr = stack_goals;
    Vec3* nptr = (nn >= n && nt >= n) ? stack_normals : nullptr;

    if (n > kStackMax) {
        scratch_goals_.resize(n);
        gptr = scratch_goals_.data();
        if (nptr) {
            scratch_normals_.resize(n);
            nptr = scratch_normals_.data();
        }
    }

    const godot::Vector3* src_g = goals.ptr();
    for (size_t i = 0; i < n; ++i) {
        gptr[i] = to_vec3(src_g[i]);
    }
    if (nptr) {
        const godot::Vector3* src_n = normals.ptr();
        for (size_t i = 0; i < n; ++i) {
            nptr[i] = to_vec3(src_n[i]);
        }
    }

    const float* tptr = (nt >= n) ? tilts.ptr() : nullptr;
    core_.ground_legs_to(body_shift, gptr, nptr, tptr, n);
    write_grounded_bones(resolve_skeleton(), n);
}

void XPBDPoseRig::ground_legs(float body_shift,
                              const godot::PackedFloat32Array& foot_shifts,
                              const godot::PackedVector3Array& normals,
                              const godot::PackedFloat32Array& tilts) {
    constexpr size_t kStackMax = 16;
    const size_t n = static_cast<size_t>(std::min<int64_t>(foot_shifts.size(), core_.leg_count()));
    const size_t nn = static_cast<size_t>(normals.size());
    const size_t nt = static_cast<size_t>(tilts.size());

    Vec3 stack_normals[kStackMax];
    Vec3* nptr = (nn >= n && nt >= n) ? stack_normals : nullptr;
    if (n > kStackMax && nptr) {
        scratch_normals_.resize(n);
        nptr = scratch_normals_.data();
    }
    if (nptr) {
        const godot::Vector3* src_n = normals.ptr();
        for (size_t i = 0; i < n; ++i) {
            nptr[i] = to_vec3(src_n[i]);
        }
    }

    const float* tptr = (nt >= n) ? tilts.ptr() : nullptr;
    core_.ground_legs(body_shift, foot_shifts.ptr(), nptr, tptr, n);
    write_grounded_bones(resolve_skeleton(), n);
}

godot::Vector3 XPBDPoseRig::get_pos(int32_t bone) const {
    return to_godot_vec3(core_.get_pos(bone));
}

godot::Quaternion XPBDPoseRig::get_rot(int32_t bone) const {
    return to_godot_quat(core_.get_tot(bone));
}

godot::Quaternion XPBDPoseRig::get_tot(int32_t bone) const {
    return to_godot_quat(core_.get_tot(bone));
}

godot::Quaternion XPBDPoseRig::get_local(int32_t bone) const {
    return to_godot_quat(core_.get_local(bone));
}

void XPBDPoseRig::set_pos(int32_t bone, const godot::Vector3& pos) {
    core_.set_pos(bone, to_vec3(pos));
}

void XPBDPoseRig::set_rot(int32_t bone, const godot::Quaternion& q) {
    core_.set_rot(bone, to_quat(q));
}

godot::PackedVector3Array XPBDPoseRig::get_positions() const {
    const auto& src = core_.positions();
    godot::PackedVector3Array out;
    out.resize(static_cast<int64_t>(src.size()));
    godot::Vector3* dst = out.ptrw();
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = godot::Vector3(src[i].x, src[i].y, src[i].z);
    }
    return out;
}

godot::PackedFloat32Array XPBDPoseRig::get_rotations() const {
    const auto& src = core_.totals();
    godot::PackedFloat32Array out;
    out.resize(static_cast<int64_t>(src.size() * 4u));
    float* dst = out.ptrw();
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i * 4u + 0u] = src[i].x;
        dst[i * 4u + 1u] = src[i].y;
        dst[i * 4u + 2u] = src[i].z;
        dst[i * 4u + 3u] = src[i].w;
    }
    return out;
}

void XPBDPoseRig::_bind_methods() {
    using namespace godot;

    BIND_CONSTANT(LEG_FRAME);
    BIND_CONSTANT(LEG_ARC);

    // Setup
    ClassDB::bind_method(D_METHOD("capture", "skeleton"), &XPBDPoseRig::capture);
    ClassDB::bind_method(D_METHOD("init_from_skeleton", "skeleton"), &XPBDPoseRig::init_from_skeleton);
    ClassDB::bind_method(D_METHOD("set_rest_dir", "bone", "dir"), &XPBDPoseRig::set_rest_dir);
    ClassDB::bind_method(D_METHOD("get_rest_dir", "bone"), &XPBDPoseRig::get_rest_dir);
    ClassDB::bind_method(D_METHOD("set_rest_across", "bone", "across"), &XPBDPoseRig::set_rest_across);
    ClassDB::bind_method(D_METHOD("set_group", "bone", "group_id"), &XPBDPoseRig::set_group);
    ClassDB::bind_method(D_METHOD("add_leg", "hip", "knee", "foot", "style", "pole"), &XPBDPoseRig::add_leg);
    ClassDB::bind_method(D_METHOD("bind_clip", "clip"), &XPBDPoseRig::bind_clip);

    // Per-frame inputs
    ClassDB::bind_method(D_METHOD("begin_frame"), &XPBDPoseRig::begin_frame);
    ClassDB::bind_method(D_METHOD("set_root_offset", "offset"), &XPBDPoseRig::set_root_offset);
    ClassDB::bind_method(D_METHOD("get_root_offset"), &XPBDPoseRig::get_root_offset);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "root_offset"), "set_root_offset", "get_root_offset");
    ClassDB::bind_method(D_METHOD("set_own", "bone", "q"), &XPBDPoseRig::set_own);
    ClassDB::bind_method(D_METHOD("get_own", "bone"), &XPBDPoseRig::get_own);
    ClassDB::bind_method(D_METHOD("turn", "bone", "q"), &XPBDPoseRig::turn);
    ClassDB::bind_method(D_METHOD("turn_axis", "bone", "axis", "angle"), &XPBDPoseRig::turn_axis);
    ClassDB::bind_method(D_METHOD("set_abs", "bone", "q"), &XPBDPoseRig::set_abs);
    ClassDB::bind_method(D_METHOD("clear_abs", "bone"), &XPBDPoseRig::clear_abs);
    ClassDB::bind_method(D_METHOD("has_abs", "bone"), &XPBDPoseRig::has_abs);
    ClassDB::bind_method(D_METHOD("set_own_bulk", "bones", "quats"), &XPBDPoseRig::set_own_bulk);
    ClassDB::bind_method(D_METHOD("set_abs_bulk", "bones", "quats"), &XPBDPoseRig::set_abs_bulk);
    ClassDB::bind_method(D_METHOD("set_leg_target", "leg", "target"), &XPBDPoseRig::set_leg_target);
    ClassDB::bind_method(D_METHOD("clear_leg_target", "leg"), &XPBDPoseRig::clear_leg_target);
    ClassDB::bind_method(D_METHOD("set_leg_foot_abs", "leg", "q"), &XPBDPoseRig::set_leg_foot_abs);
    ClassDB::bind_method(D_METHOD("leg_handover", "leg"), &XPBDPoseRig::leg_handover);
    ClassDB::bind_method(D_METHOD("body_handover"), &XPBDPoseRig::body_handover);
    ClassDB::bind_method(D_METHOD("set_severed", "bone", "severed"), &XPBDPoseRig::set_severed);

    // Properties
    ClassDB::bind_method(D_METHOD("set_ik_weight", "value"), &XPBDPoseRig::set_ik_weight);
    ClassDB::bind_method(D_METHOD("get_ik_weight"), &XPBDPoseRig::get_ik_weight);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "ik_weight"), "set_ik_weight", "get_ik_weight");

    ClassDB::bind_method(D_METHOD("set_leg_twist", "value"), &XPBDPoseRig::set_leg_twist);
    ClassDB::bind_method(D_METHOD("get_leg_twist"), &XPBDPoseRig::get_leg_twist);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "leg_twist"), "set_leg_twist", "get_leg_twist");

    ClassDB::bind_method(D_METHOD("set_action_weight", "value"), &XPBDPoseRig::set_action_weight);
    ClassDB::bind_method(D_METHOD("get_action_weight"), &XPBDPoseRig::get_action_weight);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "action_weight"), "set_action_weight", "get_action_weight");

    ClassDB::bind_method(D_METHOD("set_action_fade", "value"), &XPBDPoseRig::set_action_fade);
    ClassDB::bind_method(D_METHOD("get_action_fade"), &XPBDPoseRig::get_action_fade);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "action_fade"), "set_action_fade", "get_action_fade");

    ClassDB::bind_method(D_METHOD("set_leg_carry_rate", "value"), &XPBDPoseRig::set_leg_carry_rate);
    ClassDB::bind_method(D_METHOD("get_leg_carry_rate"), &XPBDPoseRig::get_leg_carry_rate);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "leg_carry_rate"), "set_leg_carry_rate", "get_leg_carry_rate");

    ClassDB::bind_method(D_METHOD("set_body_carry_rate", "value"), &XPBDPoseRig::set_body_carry_rate);
    ClassDB::bind_method(D_METHOD("get_body_carry_rate"), &XPBDPoseRig::get_body_carry_rate);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "body_carry_rate"), "set_body_carry_rate", "get_body_carry_rate");

    ClassDB::bind_method(D_METHOD("set_write_epsilon", "value"), &XPBDPoseRig::set_write_epsilon);
    ClassDB::bind_method(D_METHOD("get_write_epsilon"), &XPBDPoseRig::get_write_epsilon);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "write_epsilon"), "set_write_epsilon", "get_write_epsilon");

    // Clip layer
    ClassDB::bind_method(
        D_METHOD("sample_clip_layer", "clip", "frame", "loop", "yaw", "yaw_groups", "prev_clip", "prev_mix", "prev_yaw"),
        &XPBDPoseRig::sample_clip_layer,
        DEFVAL(Ref<XPBDPoseClip>()),
        DEFVAL(0.0f),
        DEFVAL(0.0f)
    );
    ClassDB::bind_method(
        D_METHOD("sample_clip_layer_time", "clip", "time_sec", "loop", "yaw", "yaw_groups", "prev_clip", "prev_mix", "prev_yaw"),
        &XPBDPoseRig::sample_clip_layer_time,
        DEFVAL(Ref<XPBDPoseClip>()),
        DEFVAL(0.0f),
        DEFVAL(0.0f)
    );
    ClassDB::bind_method(D_METHOD("get_clip_dir", "bone"), &XPBDPoseRig::get_clip_dir);
    ClassDB::bind_method(D_METHOD("set_clip_dir", "bone", "dir"), &XPBDPoseRig::set_clip_dir);
    ClassDB::bind_method(D_METHOD("set_clip_dirs_bulk", "bones", "dirs"), &XPBDPoseRig::set_clip_dirs_bulk);
    ClassDB::bind_method(D_METHOD("clear_clip_dir", "bone"), &XPBDPoseRig::clear_clip_dir);
    ClassDB::bind_method(D_METHOD("clear_clip_layer"), &XPBDPoseRig::clear_clip_layer);
    ClassDB::bind_method(D_METHOD("set_clip_weight", "group_id", "weight"), &XPBDPoseRig::set_clip_weight);
    ClassDB::bind_method(D_METHOD("set_clip_weights_bulk", "weights"), &XPBDPoseRig::set_clip_weights_bulk);
    ClassDB::bind_method(D_METHOD("get_clip_weight", "group_id"), &XPBDPoseRig::get_clip_weight);

    // Action layer
    ClassDB::bind_method(D_METHOD("set_action_untwist", "bone", "amount"), &XPBDPoseRig::set_action_untwist);
    ClassDB::bind_method(D_METHOD("sample_action_layer", "clip", "frame", "yaw"), &XPBDPoseRig::sample_action_layer);
    ClassDB::bind_method(D_METHOD("sample_action_layer_time", "clip", "time_sec", "yaw"), &XPBDPoseRig::sample_action_layer_time);
    ClassDB::bind_method(D_METHOD("set_action", "bone", "q"), &XPBDPoseRig::set_action);
    ClassDB::bind_method(D_METHOD("set_actions_bulk", "bones", "quats"), &XPBDPoseRig::set_actions_bulk);
    ClassDB::bind_method(D_METHOD("set_action_prev", "bone", "q"), &XPBDPoseRig::set_action_prev);
    ClassDB::bind_method(D_METHOD("set_action_prev_bulk", "bones", "quats"), &XPBDPoseRig::set_action_prev_bulk);
    ClassDB::bind_method(D_METHOD("clear_action", "bone"), &XPBDPoseRig::clear_action);
    ClassDB::bind_method(D_METHOD("push_action_prev"), &XPBDPoseRig::push_action_prev);
    ClassDB::bind_method(D_METHOD("clear_action_layer", "clear_prev"), &XPBDPoseRig::clear_action_layer, DEFVAL(false));
    ClassDB::bind_method(D_METHOD("clear_action_prev"), &XPBDPoseRig::clear_action_prev);
    ClassDB::bind_method(D_METHOD("set_action_group", "group_id", "enabled"), &XPBDPoseRig::set_action_group);
    ClassDB::bind_method(D_METHOD("get_action_group", "group_id"), &XPBDPoseRig::get_action_group);

    // Solve & write
    ClassDB::bind_method(D_METHOD("compute", "dt"), &XPBDPoseRig::compute);
    ClassDB::bind_method(D_METHOD("write_skeleton"), &XPBDPoseRig::write_skeleton);
    ClassDB::bind_method(D_METHOD("write_bone", "bone"), &XPBDPoseRig::write_bone);
    ClassDB::bind_method(D_METHOD("solve", "dt"), &XPBDPoseRig::solve);

    // Ground correction
    ClassDB::bind_method(D_METHOD("ground_legs_to", "body_shift", "goals", "normals", "tilts"), &XPBDPoseRig::ground_legs_to);
    ClassDB::bind_method(D_METHOD("ground_legs", "body_shift", "foot_shifts", "normals", "tilts"), &XPBDPoseRig::ground_legs);

    // Outputs & post-solve overrides
    ClassDB::bind_method(D_METHOD("get_pos", "bone"), &XPBDPoseRig::get_pos);
    ClassDB::bind_method(D_METHOD("get_rot", "bone"), &XPBDPoseRig::get_rot);
    ClassDB::bind_method(D_METHOD("get_tot", "bone"), &XPBDPoseRig::get_tot);
    ClassDB::bind_method(D_METHOD("get_local", "bone"), &XPBDPoseRig::get_local);
    ClassDB::bind_method(D_METHOD("set_pos", "bone", "pos"), &XPBDPoseRig::set_pos);
    ClassDB::bind_method(D_METHOD("set_rot", "bone", "q"), &XPBDPoseRig::set_rot);
    ClassDB::bind_method(D_METHOD("get_positions"), &XPBDPoseRig::get_positions);
    ClassDB::bind_method(D_METHOD("get_rotations"), &XPBDPoseRig::get_rotations);
    ClassDB::bind_method(D_METHOD("get_bone_count"), &XPBDPoseRig::get_bone_count);
    ClassDB::bind_method(D_METHOD("get_leg_count"), &XPBDPoseRig::get_leg_count);
}

} // namespace xpbd
