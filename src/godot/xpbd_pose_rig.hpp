#pragma once

#include "../core/pose_rig.hpp"
#include "xpbd_pose_clip.hpp"

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <cstdint>
#include <vector>

namespace xpbd {

class XPBDPoseRig : public godot::RefCounted {
    GDCLASS(XPBDPoseRig, godot::RefCounted)

public:
    static constexpr int32_t LEG_FRAME = PoseRigCore::LEG_FRAME;
    static constexpr int32_t LEG_ARC = PoseRigCore::LEG_ARC;

    XPBDPoseRig() = default;
    ~XPBDPoseRig() override = default;

    // --- Setup ---
    void capture(godot::Skeleton3D* skeleton);
    void init_from_skeleton(godot::Skeleton3D* skeleton);
    void set_rest_dir(int32_t bone, const godot::Vector3& dir);
    godot::Vector3 get_rest_dir(int32_t bone) const;
    void set_rest_across(int32_t bone, const godot::Vector3& across);
    void set_group(int32_t bone, int32_t group_id);
    int32_t add_leg(int32_t hip, int32_t knee, int32_t foot, int32_t style, const godot::Vector3& pole);
    void bind_clip(const godot::Ref<XPBDPoseClip>& clip);

    // --- Per-frame inputs ---
    void begin_frame();
    void set_root_offset(const godot::Vector3& offset);
    godot::Vector3 get_root_offset() const;

    void set_own(int32_t bone, const godot::Quaternion& q);
    godot::Quaternion get_own(int32_t bone) const;
    void turn(int32_t bone, const godot::Quaternion& q);
    void turn_axis(int32_t bone, const godot::Vector3& axis, float angle);

    void set_abs(int32_t bone, const godot::Quaternion& q);
    void clear_abs(int32_t bone);
    bool has_abs(int32_t bone) const;

    void set_own_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats);
    void set_abs_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats);

    void set_leg_target(int32_t leg, const godot::Vector3& target);
    void clear_leg_target(int32_t leg);
    void set_leg_foot_abs(int32_t leg, const godot::Quaternion& q);
    void leg_handover(int32_t leg);
    void body_handover();

    void set_severed(int32_t bone, bool severed);

    // --- Properties ---
    void set_ik_weight(float v) { core_.ik_weight = v; }
    float get_ik_weight() const { return core_.ik_weight; }

    void set_leg_twist(float v) { core_.leg_twist = v; }
    float get_leg_twist() const { return core_.leg_twist; }

    void set_action_weight(float v) { core_.action_weight = v; }
    float get_action_weight() const { return core_.action_weight; }

    void set_action_fade(float v) { core_.action_fade = v; }
    float get_action_fade() const { return core_.action_fade; }

    void set_leg_carry_rate(float v) { core_.leg_carry_rate = v; }
    float get_leg_carry_rate() const { return core_.leg_carry_rate; }

    void set_body_carry_rate(float v) { core_.body_carry_rate = v; }
    float get_body_carry_rate() const { return core_.body_carry_rate; }

    void set_write_epsilon(float v) { write_epsilon_ = (v > 0.0f) ? v : 0.0f; }
    float get_write_epsilon() const { return write_epsilon_; }

    // --- Clip layer ---
    void sample_clip_layer(const godot::Ref<XPBDPoseClip>& clip,
                           float frame,
                           bool loop,
                           float yaw,
                           int32_t yaw_groups,
                           const godot::Ref<XPBDPoseClip>& prev_clip = godot::Ref<XPBDPoseClip>(),
                           float prev_mix = 0.0f,
                           float prev_yaw = 0.0f);
    void sample_clip_layer_time(const godot::Ref<XPBDPoseClip>& clip,
                                float time_sec,
                                bool loop,
                                float yaw,
                                int32_t yaw_groups,
                                const godot::Ref<XPBDPoseClip>& prev_clip = godot::Ref<XPBDPoseClip>(),
                                float prev_mix = 0.0f,
                                float prev_yaw = 0.0f);
    godot::Vector3 get_clip_dir(int32_t bone) const;
    void set_clip_dir(int32_t bone, const godot::Vector3& dir);
    void set_clip_dirs_bulk(const godot::PackedInt32Array& bones, const godot::PackedVector3Array& dirs);
    void clear_clip_dir(int32_t bone);
    void clear_clip_layer();
    void set_clip_weight(int32_t group_id, float weight);
    void set_clip_weights_bulk(const godot::PackedFloat32Array& weights);
    float get_clip_weight(int32_t group_id) const;

    // --- Action layer ---
    void set_action_untwist(int32_t bone, float amount);
    void sample_action_layer(const godot::Ref<XPBDPoseClip>& clip, float frame, float yaw);
    void sample_action_layer_time(const godot::Ref<XPBDPoseClip>& clip, float time_sec, float yaw);
    void set_action(int32_t bone, const godot::Quaternion& q);
    void set_actions_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats);
    void set_action_prev(int32_t bone, const godot::Quaternion& q);
    void set_action_prev_bulk(const godot::PackedInt32Array& bones, const godot::Array& quats);
    void clear_action(int32_t bone);
    void push_action_prev();
    void clear_action_layer(bool clear_prev = false);
    void clear_action_prev();
    void set_action_group(int32_t group_id, bool enabled);
    bool get_action_group(int32_t group_id) const;

    // --- Solve & write ---
    void compute(float dt);
    void write_skeleton();
    void write_bone(int32_t bone);
    void solve(float dt);

    // --- Phase 2: Ground correction ---
    void ground_legs_to(float body_shift,
                        const godot::PackedVector3Array& goals,
                        const godot::PackedVector3Array& normals,
                        const godot::PackedFloat32Array& tilts);
    void ground_legs(float body_shift,
                     const godot::PackedFloat32Array& foot_shifts,
                     const godot::PackedVector3Array& normals,
                     const godot::PackedFloat32Array& tilts);

    // --- Outputs & post-solve overrides ---
    godot::Vector3 get_pos(int32_t bone) const;
    godot::Quaternion get_rot(int32_t bone) const;
    godot::Quaternion get_tot(int32_t bone) const;
    godot::Quaternion get_local(int32_t bone) const;
    void set_pos(int32_t bone, const godot::Vector3& pos);
    void set_rot(int32_t bone, const godot::Quaternion& q);
    godot::PackedVector3Array get_positions() const;
    godot::PackedFloat32Array get_rotations() const;
    int32_t get_bone_count() const { return core_.bone_count(); }
    int32_t get_leg_count() const { return core_.leg_count(); }

    PoseRigCore& core() { return core_; }
    const PoseRigCore& core() const { return core_; }

protected:
    static void _bind_methods();

private:
    godot::Skeleton3D* resolve_skeleton() const;
    void write_grounded_bones(godot::Skeleton3D* skel, size_t leg_count);

    PoseRigCore core_;
    uint64_t skeleton_id_ = 0;

    // Dirty-bone write skip cache (default 0.0 = always write every bone, avoiding stale poses
    // if external code modifies a bone between solves; opt-in by setting > 0.0).
    float write_epsilon_ = 0.0f;
    std::vector<Quat> last_written_local_;
    std::vector<Vec3> last_written_pos_;
    std::vector<uint8_t> has_written_;

    // Reusable scratch buffers for >16-leg creatures in ground_legs*
    std::vector<Vec3> scratch_goals_;
    std::vector<Vec3> scratch_normals_;
};

} // namespace xpbd
