#pragma once

#include "pose_clip.hpp"
#include "pose_math.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Pure C++20 procedural + layered animation pose kernel (zero Godot dependency).
//
// Designed for:
//   - Zero heap allocations in begin_frame, sampling, compute, and ground_legs*.
//   - Thread-safe compute(dt) for parallel batch solving across many rigs.
//   - Generality across arbitrary skeletons (bipeds, quadrupeds, multi-limbed)
//     with specialized fast paths when optional layers/carries are inactive.
// -----------------------------------------------------------------------------
class PoseRigCore {
public:
    static constexpr int32_t LEG_FRAME = 0;
    static constexpr int32_t LEG_ARC = 1;
    static constexpr uint32_t MAX_GROUPS = 32;

    struct LegConfig {
        int32_t hip = -1;
        int32_t knee = -1;
        int32_t foot = -1;
        int32_t style = LEG_FRAME;
        Vec3 pole{0.0f, 0.0f, 1.0f};

        // Precomputed rest geometry
        float l1 = 0.0f;
        float l2 = 0.0f;
        Vec3 dir_a{0.0f, -1.0f, 0.0f};
        Vec3 dir_b{0.0f, -1.0f, 0.0f};
        Mat3 inv_a = Mat3::identity();
        Mat3 inv_b = Mat3::identity();

        // Per-frame target state
        bool has_target = false;
        Vec3 target{0.0f, 0.0f, 0.0f};
        bool has_foot_abs = false;
        Quat foot_abs{};

        // Handover carry state (slots: 0 = hip, 1 = knee, 2 = foot)
        Quat prev_q[3] = {{}, {}, {}};
        Quat carry[3] = {{}, {}, {}};
        float carry_w = 0.0f;
        bool carry_new = false;
        bool has_solved = false;
    };

    // --- Setup (called once at rig creation) ---
    void init_from_rest(const std::vector<int32_t>& parents,
                        const std::vector<Vec3>& rest_origins,
                        const std::vector<Quat>& rest_rotations,
                        const std::vector<std::string>& bone_names);

    int32_t bone_count() const { return static_cast<int32_t>(bone_count_); }
    int32_t leg_count() const { return static_cast<int32_t>(legs_.size()); }
    int32_t find_bone(const std::string& name) const;

    void set_rest_dir(int32_t bone, const Vec3& dir);
    void set_rest_across(int32_t bone, const Vec3& across);
    void set_group(int32_t bone, int32_t group_id);
    int32_t add_leg(int32_t hip, int32_t knee, int32_t foot, int32_t style, const Vec3& pole);

    // Pre-bind a clip to this rig so per-frame sampling does zero hash lookups or allocations.
    void bind_clip(const PoseClipData& clip);

    // --- Per-frame inputs ---
    void begin_frame();
    void set_root_offset(const Vec3& offset) { root_offset_ = offset; }
    Vec3 get_root_offset() const { return root_offset_; }

    void set_own(int32_t bone, const Quat& q);
    Quat get_own(int32_t bone) const;
    void turn(int32_t bone, const Quat& q);
    void turn_axis(int32_t bone, const Vec3& axis, float angle);

    void set_abs(int32_t bone, const Quat& q);
    void clear_abs(int32_t bone);
    bool has_abs(int32_t bone) const;

    // Bulk setters to minimize binding call overhead from scripting languages.
    void set_own_bulk(const int32_t* bones, const Quat* quats, size_t count);
    void set_abs_bulk(const int32_t* bones, const Quat* quats, size_t count);

    void set_leg_target(int32_t leg, const Vec3& target);
    void clear_leg_target(int32_t leg);
    void set_leg_foot_abs(int32_t leg, const Quat& q);
    void leg_handover(int32_t leg);
    void body_handover();

    void set_severed(int32_t bone, bool severed);

    // --- Layer properties ---
    float ik_weight = 1.0f;
    float leg_twist = 0.0f;
    float action_weight = 0.0f;
    float action_fade = 0.0f;
    float leg_carry_rate = 14.0f;
    float body_carry_rate = 12.0f;

    // --- Clip layer ---
    void sample_clip_layer(const PoseClipData& clip,
                           float frame,
                           bool loop,
                           float yaw,
                           uint32_t yaw_groups,
                           const PoseClipData* prev_clip = nullptr,
                           float prev_mix = 0.0f,
                           float prev_yaw = 0.0f);
    void sample_clip_layer_time(const PoseClipData& clip,
                                float time_sec,
                                bool loop,
                                float yaw,
                                uint32_t yaw_groups,
                                const PoseClipData* prev_clip = nullptr,
                                float prev_mix = 0.0f,
                                float prev_yaw = 0.0f) {
        sample_clip_layer(clip, time_sec * clip.fps(), loop, yaw, yaw_groups, prev_clip, prev_mix, prev_yaw);
    }
    Vec3 get_clip_dir(int32_t bone) const;
    void set_clip_dir(int32_t bone, const Vec3& dir);
    void set_clip_dirs_bulk(const int32_t* bones, const Vec3* dirs, size_t count);
    void clear_clip_dir(int32_t bone);
    void clear_clip_layer();
    void set_clip_weight(int32_t group_id, float weight);
    void set_clip_weights_bulk(const float* weights, size_t count);
    float get_clip_weight(int32_t group_id) const;

    // --- Action layer ---
    void set_action_untwist(int32_t bone, float amount);
    void sample_action_layer(const PoseClipData& clip, float frame, float yaw);
    void sample_action_layer_time(const PoseClipData& clip, float time_sec, float yaw) {
        sample_action_layer(clip, time_sec * clip.fps(), yaw);
    }
    void set_action(int32_t bone, const Quat& q);
    void set_actions_bulk(const int32_t* bones, const Quat* quats, size_t count);
    void set_action_prev(int32_t bone, const Quat& q);
    void set_action_prev_bulk(const int32_t* bones, const Quat* quats, size_t count);
    void clear_action(int32_t bone);
    void push_action_prev();
    void clear_action_layer(bool clear_prev = false);
    void clear_action_prev();
    void set_action_group(int32_t group_id, bool enabled);
    bool get_action_group(int32_t group_id) const;

    // --- Solve (thread-safe, zero heap allocations) ---
    void compute(float dt);

    // --- Phase 2: Ground correction (runs after compute) ---
    void ground_legs_to(float body_shift,
                        const Vec3* goals,
                        const Vec3* normals,
                        const float* tilts,
                        size_t count);
    void ground_legs(float body_shift,
                     const float* foot_shifts,
                     const Vec3* normals,
                     const float* tilts,
                     size_t count);

    // --- Outputs & post-solve overrides ---
    Vec3 get_pos(int32_t bone) const;
    Quat get_tot(int32_t bone) const;
    Quat get_local(int32_t bone) const;
    Vec3 get_rest_dir(int32_t bone) const;
    int32_t get_parent(int32_t bone) const;

    void set_pos(int32_t bone, const Vec3& pos);
    void set_rot(int32_t bone, const Quat& q);
    void recompute_bone_local(int32_t bone);

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Quat>& totals() const { return tot_; }
    const std::vector<Quat>& locals() const { return local_; }
    const std::vector<int32_t>& parents() const { return parent_; }
    const std::vector<LegConfig>& legs() const { return legs_; }

private:
    struct ClipBoneMap {
        uint16_t clip_bone;
        uint16_t rig_bone;
        int16_t clip_across;
    };

    struct ClipBinding {
        std::vector<ClipBoneMap> mapped_bones;
        std::vector<int16_t> rig_to_clip_bone; // [rig_bone] -> clip_bone or -1
    };

    const ClipBinding& get_or_bind_clip(const PoseClipData& clip);
    void solve_leg_ik(LegConfig& leg, const Vec3& hip_pos, const Quat& parent_q);
    Quat apply_leg_carry(LegConfig& leg, int32_t slot, Quat q);
    Vec3 apply_root_carry(const Vec3& at);
    Quat apply_body_carry(uint32_t bone, Quat q, float dt);

    uint32_t bone_count_ = 0;

    // Rest hierarchy
    std::vector<int32_t> parent_;
    std::vector<Vec3> rest_o_;
    std::vector<Vec3> rest_rel_o_; // rest_o_[i] - rest_o_[parent_[i]] (or rest_o_[i] for root)
    std::vector<Quat> rest_q_;
    std::vector<Quat> rest_q_inv_;
    std::vector<Vec3> rest_dir_;
    std::vector<Vec3> rest_across_;
    std::vector<uint8_t> has_rest_across_;
    std::vector<Mat3> inv_rest_frame_;
    std::vector<uint8_t> group_;
    std::vector<float> untwist_;
    std::vector<uint8_t> severed_;
    std::unordered_map<std::string, int32_t> name_to_bone_;

    // Fast O(1) bone -> leg membership tables
    std::vector<int8_t> bone_leg_idx_;
    std::vector<int8_t> bone_leg_slot_;
    std::vector<LegConfig> legs_;

    // Per-frame inputs
    Vec3 root_offset_{0.0f, 0.0f, 0.0f};
    std::vector<Quat> own_;
    std::vector<Quat> abs_;
    std::vector<uint8_t> has_abs_;

    // Clip layer state
    float clip_weight_[MAX_GROUPS] = {};
    std::vector<Vec3> clip_dir_;
    std::vector<uint8_t> has_clip_dir_;
    bool has_any_clip_ = false;

    // Action layer state
    uint32_t action_group_mask_ = 0xFFFFFFFFu;
    std::vector<Quat> action_;
    std::vector<uint8_t> has_action_;
    std::vector<Quat> action_prev_;
    std::vector<uint8_t> has_action_prev_;
    bool has_any_action_ = false;
    bool has_any_severed_ = false;

    // Body / root carry state
    bool has_solved_once_ = false;
    bool body_new_ = false;
    bool root_prev_valid_ = false;
    Vec3 root_prev_{0.0f, 0.0f, 0.0f};
    Vec3 root_carry_{0.0f, 0.0f, 0.0f};
    float body_carry_w_ = 0.0f;
    std::vector<Quat> body_prev_;
    std::vector<Quat> body_carry_;
    std::vector<uint8_t> has_body_carry_;

    // Solved outputs
    std::vector<Vec3> pos_;
    std::vector<Quat> tot_;
    std::vector<Quat> local_;

    // Pre-bound clip mapping cache keyed by PoseClipData::id() + 1-entry MRU fast pointer
    std::unordered_map<uint64_t, ClipBinding> clip_bindings_;
    uint64_t last_clip_id_ = 0;
    const ClipBinding* last_clip_binding_ = nullptr;
};

} // namespace xpbd
