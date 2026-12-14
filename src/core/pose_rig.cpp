#include "pose_rig.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xpbd {

namespace {

inline bool valid_bone(int32_t bone, uint32_t count) {
    return bone >= 0 && static_cast<uint32_t>(bone) < count;
}

inline bool valid_group(int32_t group_id) {
    return group_id >= 0 && static_cast<uint32_t>(group_id) < PoseRigCore::MAX_GROUPS;
}

inline Vec3 reached_point(const Vec3& hip, const Vec3& target, float l1, float l2) {
    const Vec3 to = target - hip;
    const float d = to.length();
    if (d < 1e-5f) return target;
    const float min_d = std::abs(l1 - l2) + 0.001f;
    const float max_d = l1 + l2 - 0.001f;
    return hip + to * (std::clamp(d, min_d, max_d) / d);
}

// Exact match to FootGround.knee_for (foot_ground.gd lines 230-237)
inline Vec3 knee_for_ground(const Vec3& hip,
                            const Vec3& old_knee,
                            const Vec3& goal,
                            float l1,
                            float l2,
                            const Vec3& fallback_pole) {
    const Vec3 to = goal - hip;
    const float d = std::max(to.length(), 1e-5f);
    const Vec3 dir = to * (1.0f / d);
    Vec3 bend = (old_knee - hip) + fallback_pole * 0.001f;
    bend = (bend - dir * bend.dot(dir)).normalized();
    const float a = (l1 * l1 + d * d - l2 * l2) / (2.0f * d);
    return hip + dir * a + bend * std::sqrt(std::max(l1 * l1 - a * a, 0.0f));
}

// Exact match to FootGround.tilt (foot_ground.gd lines 211-215, MAX_TILT = 32 deg)
inline Quat foot_tilt_quat(const Vec3& normal, float amount) {
    if (amount <= 0.0f || normal.length_sq() < 1e-8f) return Quat{};
    const Vec3 nn = normal.normalized();
    const float angle = std::acos(std::clamp(nn.y, -1.0f, 1.0f));
    if (angle < 0.002f) return Quat{};
    constexpr float kMaxTilt = 32.0f * (kPosePi / 180.0f);
    const float w = std::min(kMaxTilt / angle, 1.0f) * amount;
    return pose_slerp_identity(pose_arc(Vec3{0.0f, 1.0f, 0.0f}, nn), w);
}

} // namespace

// -----------------------------------------------------------------------------
// Setup
// -----------------------------------------------------------------------------

void PoseRigCore::init_from_rest(const std::vector<int32_t>& parents,
                                 const std::vector<Vec3>& rest_origins,
                                 const std::vector<Quat>& rest_rotations,
                                 const std::vector<std::string>& bone_names) {
    bone_count_ = static_cast<uint32_t>(parents.size());
    parent_ = parents;
    rest_o_ = rest_origins;
    rest_q_ = rest_rotations;
    rest_o_.resize(bone_count_, Vec3{0.0f, 0.0f, 0.0f});
    rest_q_.resize(bone_count_, Quat{});

    rest_rel_o_.resize(bone_count_);
    rest_q_inv_.resize(bone_count_);
    for (uint32_t i = 0; i < bone_count_; ++i) {
        rest_q_[i] = rest_q_[i].normalized();
        rest_q_inv_[i] = rest_q_[i].conjugate();
        const int32_t p = parent_[i];
        if (p >= 0 && static_cast<uint32_t>(p) < bone_count_) {
            rest_rel_o_[i] = rest_o_[i] - rest_o_[p];
        } else {
            rest_rel_o_[i] = rest_o_[i];
        }
    }

    name_to_bone_.clear();
    name_to_bone_.reserve(bone_names.size() * 2u + 1u);
    for (uint32_t i = 0; i < bone_count_ && i < bone_names.size(); ++i) {
        if (!bone_names[i].empty()) {
            name_to_bone_[bone_names[i]] = static_cast<int32_t>(i);
        }
    }

    // Capture rest_dir via spec 5.1 aim-child rule:
    // first child whose origin differs from parent's by > 0.001, else inherit parent, else UP.
    std::vector<int32_t> aim_child(bone_count_, -1);
    for (uint32_t i = 0; i < bone_count_; ++i) {
        const int32_t p = parent_[i];
        if (p >= 0 && static_cast<uint32_t>(p) < bone_count_ && aim_child[p] < 0) {
            if ((rest_o_[i] - rest_o_[p]).length_sq() > 1e-6f) {
                aim_child[p] = static_cast<int32_t>(i);
            }
        }
    }
    rest_dir_.assign(bone_count_, Vec3{0.0f, 1.0f, 0.0f});
    for (uint32_t i = 0; i < bone_count_; ++i) {
        if (aim_child[i] >= 0) {
            rest_dir_[i] = (rest_o_[aim_child[i]] - rest_o_[i]).normalized();
        } else if (parent_[i] >= 0 && static_cast<uint32_t>(parent_[i]) < bone_count_) {
            rest_dir_[i] = rest_dir_[parent_[i]];
        } else {
            rest_dir_[i] = Vec3{0.0f, 1.0f, 0.0f};
        }
    }
    rest_across_.assign(bone_count_, Vec3{1.0f, 0.0f, 0.0f});
    has_rest_across_.assign(bone_count_, 0);
    inv_rest_frame_.assign(bone_count_, Mat3::identity());
    group_.assign(bone_count_, 0);
    untwist_.assign(bone_count_, 0.0f);
    severed_.assign(bone_count_, 0);

    bone_leg_idx_.assign(bone_count_, -1);
    bone_leg_slot_.assign(bone_count_, -1);
    legs_.clear();

    own_.assign(bone_count_, Quat{});
    abs_.assign(bone_count_, Quat{});
    has_abs_.assign(bone_count_, 0);

    std::memset(clip_weight_, 0, sizeof(clip_weight_));
    clip_dir_.assign(bone_count_, Vec3{0.0f, 1.0f, 0.0f});
    has_clip_dir_.assign(bone_count_, 0);
    has_any_clip_ = false;

    action_group_mask_ = 0xFFFFFFFFu;
    action_.assign(bone_count_, Quat{});
    has_action_.assign(bone_count_, 0);
    action_prev_.assign(bone_count_, Quat{});
    has_action_prev_.assign(bone_count_, 0);
    has_any_action_ = false;
    has_any_severed_ = false;

    has_solved_once_ = false;
    body_new_ = false;
    root_prev_valid_ = false;
    root_prev_ = {0.0f, 0.0f, 0.0f};
    root_carry_ = {0.0f, 0.0f, 0.0f};
    body_carry_w_ = 0.0f;
    body_prev_.assign(bone_count_, Quat{});
    body_carry_.assign(bone_count_, Quat{});
    has_body_carry_.assign(bone_count_, 0);

    pos_.assign(bone_count_, Vec3{0.0f, 0.0f, 0.0f});
    tot_.assign(bone_count_, Quat{});
    local_.assign(bone_count_, Quat{});

    clip_bindings_.clear();
    last_clip_id_ = 0;
    last_clip_binding_ = nullptr;
}

int32_t PoseRigCore::find_bone(const std::string& name) const {
    auto it = name_to_bone_.find(name);
    return (it == name_to_bone_.end()) ? -1 : it->second;
}

void PoseRigCore::set_rest_dir(int32_t bone, const Vec3& dir) {
    if (!valid_bone(bone, bone_count_)) return;
    rest_dir_[bone] = dir.normalized();
    if (has_rest_across_[bone]) {
        inv_rest_frame_[bone] = pose_make_frame(rest_dir_[bone], rest_across_[bone]).transposed();
    }
}

void PoseRigCore::set_rest_across(int32_t bone, const Vec3& across) {
    if (!valid_bone(bone, bone_count_)) return;
    rest_across_[bone] = across.normalized();
    has_rest_across_[bone] = 1;
    inv_rest_frame_[bone] = pose_make_frame(rest_dir_[bone], rest_across_[bone]).transposed();
}

void PoseRigCore::set_group(int32_t bone, int32_t group_id) {
    if (!valid_bone(bone, bone_count_) || !valid_group(group_id)) return;
    group_[bone] = static_cast<uint8_t>(group_id);
}

int32_t PoseRigCore::add_leg(int32_t hip, int32_t knee, int32_t foot, int32_t style, const Vec3& pole) {
    if (!valid_bone(hip, bone_count_) || !valid_bone(knee, bone_count_) || !valid_bone(foot, bone_count_)) {
        return -1;
    }
    const int32_t leg_idx = static_cast<int32_t>(legs_.size());
    LegConfig leg;
    leg.hip = hip;
    leg.knee = knee;
    leg.foot = foot;
    leg.style = (style == LEG_ARC) ? LEG_ARC : LEG_FRAME;
    leg.pole = (pole.length_sq() > 1e-8f) ? pole.normalized() : Vec3{0.0f, 0.0f, 1.0f};

    const Vec3 a = rest_o_[knee] - rest_o_[hip];
    const Vec3 b = rest_o_[foot] - rest_o_[knee];
    leg.l1 = a.length();
    leg.l2 = b.length();
    leg.dir_a = (leg.l1 > 1e-6f) ? (a * (1.0f / leg.l1)) : Vec3{0.0f, -1.0f, 0.0f};
    leg.dir_b = (leg.l2 > 1e-6f) ? (b * (1.0f / leg.l2)) : Vec3{0.0f, -1.0f, 0.0f};
    if (leg.style == LEG_FRAME) {
        leg.inv_a = pose_make_frame(leg.dir_a, leg.pole).transposed();
        leg.inv_b = pose_make_frame(leg.dir_b, leg.pole).transposed();
    }

    legs_.push_back(leg);
    bone_leg_idx_[hip] = static_cast<int8_t>(leg_idx);
    bone_leg_slot_[hip] = 0;
    bone_leg_idx_[knee] = static_cast<int8_t>(leg_idx);
    bone_leg_slot_[knee] = 1;
    bone_leg_idx_[foot] = static_cast<int8_t>(leg_idx);
    bone_leg_slot_[foot] = 2;
    return leg_idx;
}

void PoseRigCore::bind_clip(const PoseClipData& clip) {
    (void)get_or_bind_clip(clip);
}

const PoseRigCore::ClipBinding& PoseRigCore::get_or_bind_clip(const PoseClipData& clip) {
    const uint64_t cid = clip.id();
    if (cid == last_clip_id_ && last_clip_binding_ != nullptr) {
        return *last_clip_binding_;
    }
    auto it = clip_bindings_.find(cid);
    if (it != clip_bindings_.end()) {
        last_clip_id_ = cid;
        last_clip_binding_ = &it->second;
        return it->second;
    }

    ClipBinding binding;
    binding.rig_to_clip_bone.assign(bone_count_, -1);
    const auto& cnames = clip.bone_names();
    const auto& b2a = clip.bone_to_across();
    binding.mapped_bones.reserve(cnames.size());

    for (uint32_t cb = 0; cb < cnames.size(); ++cb) {
        auto bit = name_to_bone_.find(cnames[cb]);
        if (bit == name_to_bone_.end()) continue;
        const int32_t rb = bit->second;
        binding.rig_to_clip_bone[rb] = static_cast<int16_t>(cb);
        binding.mapped_bones.push_back({
            static_cast<uint16_t>(cb),
            static_cast<uint16_t>(rb),
            static_cast<int16_t>(b2a[cb])
        });
    }

    auto [inserted, _] = clip_bindings_.emplace(cid, std::move(binding));
    last_clip_id_ = cid;
    last_clip_binding_ = &inserted->second;
    return inserted->second;
}

// -----------------------------------------------------------------------------
// Per-frame inputs
// -----------------------------------------------------------------------------

void PoseRigCore::begin_frame() {
    root_offset_ = {0.0f, 0.0f, 0.0f};
    if (bone_count_ > 0) {
        for (uint32_t i = 0; i < bone_count_; ++i) {
            own_[i] = Quat{};
        }
        std::memset(has_abs_.data(), 0, bone_count_);
    }
    for (auto& leg : legs_) {
        leg.has_target = false;
        leg.has_foot_abs = false;
    }
}

void PoseRigCore::set_own(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    own_[bone] = q;
}

Quat PoseRigCore::get_own(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return Quat{};
    return own_[bone];
}

void PoseRigCore::turn(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    own_[bone] = q * own_[bone];
}

void PoseRigCore::turn_axis(int32_t bone, const Vec3& axis, float angle) {
    if (!valid_bone(bone, bone_count_)) return;
    own_[bone] = pose_quat_from_axis_angle(axis.normalized(), angle) * own_[bone];
}

void PoseRigCore::set_abs(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    abs_[bone] = q;
    has_abs_[bone] = 1;
}

void PoseRigCore::clear_abs(int32_t bone) {
    if (!valid_bone(bone, bone_count_)) return;
    has_abs_[bone] = 0;
}

bool PoseRigCore::has_abs(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return false;
    return has_abs_[bone] != 0;
}

void PoseRigCore::set_own_bulk(const int32_t* bones, const Quat* quats, size_t count) {
    if (!bones || !quats) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = bones[i];
        if (valid_bone(b, bone_count_)) {
            own_[b] = quats[i];
        }
    }
}

void PoseRigCore::set_abs_bulk(const int32_t* bones, const Quat* quats, size_t count) {
    if (!bones || !quats) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = bones[i];
        if (valid_bone(b, bone_count_)) {
            abs_[b] = quats[i];
            has_abs_[b] = 1;
        }
    }
}

void PoseRigCore::set_leg_target(int32_t leg, const Vec3& target) {
    if (leg < 0 || static_cast<size_t>(leg) >= legs_.size()) return;
    legs_[leg].target = target;
    legs_[leg].has_target = true;
}

void PoseRigCore::clear_leg_target(int32_t leg) {
    if (leg < 0 || static_cast<size_t>(leg) >= legs_.size()) return;
    legs_[leg].has_target = false;
}

void PoseRigCore::set_leg_foot_abs(int32_t leg, const Quat& q) {
    if (leg < 0 || static_cast<size_t>(leg) >= legs_.size()) return;
    legs_[leg].foot_abs = q;
    legs_[leg].has_foot_abs = true;
}

void PoseRigCore::leg_handover(int32_t leg) {
    if (leg < 0 || static_cast<size_t>(leg) >= legs_.size()) return;
    if (legs_[leg].has_solved) {
        legs_[leg].carry_new = true;
    }
}

void PoseRigCore::body_handover() {
    if (has_solved_once_) {
        body_new_ = true;
    }
}

void PoseRigCore::set_severed(int32_t bone, bool severed) {
    if (!valid_bone(bone, bone_count_)) return;
    severed_[bone] = severed ? 1 : 0;
    if (severed) {
        has_any_severed_ = true;
    } else {
        has_any_severed_ = false;
        for (uint32_t i = 0; i < bone_count_; ++i) {
            if (severed_[i]) {
                has_any_severed_ = true;
                break;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Clip layer
// -----------------------------------------------------------------------------

void PoseRigCore::sample_clip_layer(const PoseClipData& clip,
                                    float frame,
                                    bool loop,
                                    float yaw,
                                    uint32_t yaw_groups,
                                    const PoseClipData* prev_clip,
                                    float prev_mix,
                                    float prev_yaw) {
    if (clip.frame_count() == 0 || bone_count_ == 0) return;

    const ClipBinding& binding = get_or_bind_clip(clip);
    if (binding.mapped_bones.empty()) return;

    uint32_t i0 = 0, i1 = 0;
    float frac = 0.0f;
    clip.compute_frame_indices(frame, loop, i0, i1, frac);

    const Vec3* row0 = clip.bone_frame_ptr(i0);
    const Vec3* row1 = clip.bone_frame_ptr(i1);

    const bool do_yaw = (yaw != 0.0f && yaw_groups != 0u);
    const float sin_y = do_yaw ? std::sin(yaw) : 0.0f;
    const float cos_y = do_yaw ? std::cos(yaw) : 1.0f;

    const bool use_prev = (prev_clip != nullptr && prev_mix > 0.0f && prev_clip->frame_count() > 0);
    if (!use_prev) {
        for (const auto& m : binding.mapped_bones) {
            const Vec3& a = row0[m.clip_bone];
            const Vec3& b = row1[m.clip_bone];
            Vec3 d = a + (b - a) * frac;
            if (do_yaw && ((yaw_groups >> group_[m.rig_bone]) & 1u)) {
                d = rotate_y_sc(d, sin_y, cos_y);
            }
            clip_dir_[m.rig_bone] = d.normalized();
            has_clip_dir_[m.rig_bone] = 1;
        }
        has_any_clip_ = true;
        return;
    }

    const ClipBinding& prev_binding = get_or_bind_clip(*prev_clip);
    uint32_t p0 = i0, p1 = i1;
    float pfrac = frac;
    if (prev_clip->frame_count() != clip.frame_count()) {
        const float denom = loop
            ? static_cast<float>(clip.frame_count())
            : static_cast<float>(std::max<uint32_t>(1u, clip.frame_count() - 1u));
        const float phase = (static_cast<float>(i0) + frac) / denom;
        prev_clip->compute_phase_indices(phase, loop, p0, p1, pfrac);
    }

    const Vec3* prow0 = prev_clip->bone_frame_ptr(p0);
    const Vec3* prow1 = prev_clip->bone_frame_ptr(p1);
    const bool do_prev_yaw = (prev_yaw != 0.0f && yaw_groups != 0u);
    const float sin_py = do_prev_yaw ? std::sin(prev_yaw) : 0.0f;
    const float cos_py = do_prev_yaw ? std::cos(prev_yaw) : 1.0f;

    for (const auto& m : binding.mapped_bones) {
        const Vec3& a = row0[m.clip_bone];
        const Vec3& b = row1[m.clip_bone];
        Vec3 d = a + (b - a) * frac;
        const bool in_yaw_group = ((yaw_groups >> group_[m.rig_bone]) & 1u) != 0u;
        if (do_yaw && in_yaw_group) {
            d = rotate_y_sc(d, sin_y, cos_y);
        }
        const int16_t prev_cb = prev_binding.rig_to_clip_bone[m.rig_bone];
        if (prev_cb >= 0) {
            const Vec3& pa = prow0[prev_cb];
            const Vec3& pb = prow1[prev_cb];
            Vec3 e = pa + (pb - pa) * pfrac;
            if (do_prev_yaw && in_yaw_group) {
                e = rotate_y_sc(e, sin_py, cos_py);
            }
            d = d + (e - d) * prev_mix;
        }
        clip_dir_[m.rig_bone] = d.normalized();
        has_clip_dir_[m.rig_bone] = 1;
    }
    has_any_clip_ = true;
}

Vec3 PoseRigCore::get_clip_dir(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return {0.0f, 1.0f, 0.0f};
    return clip_dir_[bone];
}

void PoseRigCore::set_clip_dir(int32_t bone, const Vec3& dir) {
    if (!valid_bone(bone, bone_count_)) return;
    clip_dir_[bone] = dir.normalized();
    has_clip_dir_[bone] = 1;
    has_any_clip_ = true;
}

void PoseRigCore::set_clip_dirs_bulk(const int32_t* bones, const Vec3* dirs, size_t count) {
    if (!bones || !dirs) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = bones[i];
        if (valid_bone(b, bone_count_)) {
            clip_dir_[b] = dirs[i].normalized();
            has_clip_dir_[b] = 1;
            has_any_clip_ = true;
        }
    }
}

void PoseRigCore::clear_clip_dir(int32_t bone) {
    if (!valid_bone(bone, bone_count_)) return;
    has_clip_dir_[bone] = 0;
}

void PoseRigCore::clear_clip_layer() {
    if (bone_count_ > 0) {
        std::memset(has_clip_dir_.data(), 0, bone_count_);
    }
    has_any_clip_ = false;
}

void PoseRigCore::set_clip_weight(int32_t group_id, float weight) {
    if (!valid_group(group_id)) return;
    clip_weight_[group_id] = weight;
}

void PoseRigCore::set_clip_weights_bulk(const float* weights, size_t count) {
    if (!weights) return;
    const size_t n = std::min<size_t>(count, MAX_GROUPS);
    for (size_t i = 0; i < n; ++i) {
        clip_weight_[i] = weights[i];
    }
}

float PoseRigCore::get_clip_weight(int32_t group_id) const {
    if (!valid_group(group_id)) return 0.0f;
    return clip_weight_[group_id];
}

// -----------------------------------------------------------------------------
// Action layer
// -----------------------------------------------------------------------------

void PoseRigCore::set_action_untwist(int32_t bone, float amount) {
    if (!valid_bone(bone, bone_count_)) return;
    untwist_[bone] = amount;
}

void PoseRigCore::sample_action_layer(const PoseClipData& clip, float frame, float yaw) {
    if (clip.frame_count() == 0 || bone_count_ == 0) return;

    const ClipBinding& binding = get_or_bind_clip(clip);
    if (binding.mapped_bones.empty()) return;

    uint32_t i0 = 0, i1 = 0;
    float frac = 0.0f;
    clip.compute_frame_indices(frame, /*loop=*/false, i0, i1, frac);

    const Vec3* dir0 = clip.bone_frame_ptr(i0);
    const Vec3* dir1 = clip.bone_frame_ptr(i1);
    const bool has_across_tracks = (clip.across_count() > 0);
    const Vec3* acr0 = has_across_tracks ? clip.across_frame_ptr(i0) : nullptr;
    const Vec3* acr1 = has_across_tracks ? clip.across_frame_ptr(i1) : nullptr;

    // Note: action layer rotates by -yaw (spec section 5.6: turn = Basis(UP, -yaw))
    const bool do_turn = (yaw != 0.0f);
    const float sin_ny = do_turn ? std::sin(-yaw) : 0.0f;
    const float cos_ny = do_turn ? std::cos(-yaw) : 1.0f;

    for (const auto& m : binding.mapped_bones) {
        const Vec3& a = dir0[m.clip_bone];
        const Vec3& b = dir1[m.clip_bone];
        Vec3 d = (a + (b - a) * frac).normalized();
        if (do_turn) {
            d = rotate_y_sc(d, sin_ny, cos_ny);
        }

        const uint16_t rb = m.rig_bone;
        if (m.clip_across >= 0 && has_rest_across_[rb]) {
            const Vec3& xa = acr0[m.clip_across];
            const Vec3& xb = acr1[m.clip_across];
            Vec3 x = (xa + (xb - xa) * frac).normalized();
            if (do_turn) {
                x = rotate_y_sc(x, sin_ny, cos_ny);
            }
            const Mat3 rot = pose_make_frame_unit(d, x) * inv_rest_frame_[rb];
            Quat q = pose_quat_from_mat3(rot);
            const float ut = untwist_[rb];
            if (ut != 0.0f) {
                const Vec3 z = q.rotate(Vec3{0.0f, 0.0f, 1.0f});
                const float angle = -std::atan2(z.x, z.z) * ut;
                q = pose_quat_from_y_angle(angle) * q;
            }
            action_[rb] = q;
        } else {
            action_[rb] = pose_arc(rest_dir_[rb], d);
        }
        has_action_[rb] = 1;
    }
    has_any_action_ = true;
}

void PoseRigCore::set_action(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    action_[bone] = q;
    has_action_[bone] = 1;
    has_any_action_ = true;
}

void PoseRigCore::set_actions_bulk(const int32_t* bones, const Quat* quats, size_t count) {
    if (!bones || !quats) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = bones[i];
        if (valid_bone(b, bone_count_)) {
            action_[b] = quats[i];
            has_action_[b] = 1;
            has_any_action_ = true;
        }
    }
}

void PoseRigCore::set_action_prev(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    action_prev_[bone] = q;
    has_action_prev_[bone] = 1;
}

void PoseRigCore::set_action_prev_bulk(const int32_t* bones, const Quat* quats, size_t count) {
    if (!bones || !quats) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = bones[i];
        if (valid_bone(b, bone_count_)) {
            action_prev_[b] = quats[i];
            has_action_prev_[b] = 1;
        }
    }
}

void PoseRigCore::clear_action(int32_t bone) {
    if (!valid_bone(bone, bone_count_)) return;
    has_action_[bone] = 0;
}

void PoseRigCore::push_action_prev() {
    if (bone_count_ == 0) return;
    std::memcpy(action_prev_.data(), action_.data(), bone_count_ * sizeof(Quat));
    std::memcpy(has_action_prev_.data(), has_action_.data(), bone_count_);
}

void PoseRigCore::clear_action_layer(bool clear_prev) {
    if (bone_count_ > 0) {
        std::memset(has_action_.data(), 0, bone_count_);
        if (clear_prev) {
            std::memset(has_action_prev_.data(), 0, bone_count_);
        }
    }
    has_any_action_ = false;
}

void PoseRigCore::clear_action_prev() {
    if (bone_count_ > 0) {
        std::memset(has_action_prev_.data(), 0, bone_count_);
    }
}

void PoseRigCore::set_action_group(int32_t group_id, bool enabled) {
    if (!valid_group(group_id)) return;
    if (enabled) {
        action_group_mask_ |= (1u << group_id);
    } else {
        action_group_mask_ &= ~(1u << group_id);
    }
}

bool PoseRigCore::get_action_group(int32_t group_id) const {
    if (!valid_group(group_id)) return false;
    return ((action_group_mask_ >> group_id) & 1u) != 0u;
}

// -----------------------------------------------------------------------------
// Leg IK & Carries (Spec Sections 5.3, 5.4, 5.5)
// -----------------------------------------------------------------------------

void PoseRigCore::solve_leg_ik(LegConfig& l, const Vec3& hip, const Quat& parent_q) {
    Vec3 target = l.target;
    const float l1 = l.l1;
    const float l2 = l.l2;

    if (l.style == LEG_FRAME) {
        const Vec3 to = target - hip;
        const float len = to.length();
        const float d = std::clamp(len, std::abs(l1 - l2) + 0.001f, l1 + l2 - 0.001f);
        const Vec3 dir = (len > 1e-6f) ? (to * (1.0f / len)) : Vec3{0.0f, -1.0f, 0.0f};
        Vec3 pole_at = (leg_twist != 0.0f) ? rotate_y(l.pole, leg_twist) : l.pole;
        Vec3 pole = pole_at - dir * pole_at.dot(dir);
        pole = (pole.length_sq() > 1e-8f) ? pole.normalized() : Vec3{0.0f, 0.0f, 1.0f};

        const float ca = std::clamp((l1 * l1 + d * d - l2 * l2) / std::max(2.0f * l1 * d, 1e-6f), -1.0f, 1.0f);
        const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        const Vec3 knee = hip + dir * (l1 * ca) + pole * (l1 * sa);
        const Vec3 foot = hip + dir * d;

        Quat qa = pose_quat_from_mat3(pose_make_frame((knee - hip), pole_at) * l.inv_a);
        Quat qb = pose_quat_from_mat3(pose_make_frame((foot - knee), pole_at) * l.inv_b);
        if (ik_weight < 1.0f) {
            qa = pose_slerp(parent_q, qa, ik_weight);
            qb = pose_slerp(parent_q, qb, ik_weight);
        }
        abs_[l.hip] = qa;
        has_abs_[l.hip] = 1;
        abs_[l.knee] = qb;
        has_abs_[l.knee] = 1;
    } else {
        // LEG_ARC (creatures): fold guard + floor knee mirror guard
        const float fold = std::abs(l1 - l2) + 0.02f;
        const float drop = hip.y - target.y;
        const Vec3 diff = target - hip;
        if (diff.length() < fold && std::abs(drop) < fold) {
            float fx = target.x - hip.x;
            float fz = target.z - hip.z;
            float flen = std::sqrt(fx * fx + fz * fz);
            if (flen < 0.001f) {
                fx = l.pole.x;
                fz = l.pole.z;
                flen = std::sqrt(fx * fx + fz * fz);
                if (flen < 0.001f) {
                    fx = 0.0f;
                    fz = 1.0f;
                    flen = 1.0f;
                }
            }
            const float radius = std::sqrt(std::max(0.0f, fold * fold - drop * drop));
            const float scale = radius / flen;
            target = {hip.x + fx * scale, target.y, hip.z + fz * scale};
        }

        const Vec3 to = target - hip;
        const float len = to.length();
        const float d = std::clamp(len, std::abs(l1 - l2) + 0.001f, l1 + l2 - 0.001f);
        const Vec3 dir = (len > 1e-6f) ? (to * (1.0f / len)) : Vec3{0.0f, -1.0f, 0.0f};
        Vec3 pole = l.pole - dir * l.pole.dot(dir);
        pole = (pole.length_sq() > 1e-8f) ? pole.normalized() : Vec3{0.0f, 0.0f, 1.0f};

        const float ca = std::clamp((l1 * l1 + d * d - l2 * l2) / std::max(2.0f * l1 * d, 1e-6f), -1.0f, 1.0f);
        const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        Vec3 knee = hip + dir * (l1 * ca) + pole * (l1 * sa);

        const float floor_y = std::min(hip.y, target.y) + 0.01f;
        if (knee.y < floor_y) {
            const Vec3 other = hip + dir * (l1 * ca) - pole * (l1 * sa);
            if (other.y > knee.y) knee = other;
        }

        const Vec3 foot = hip + dir * d;
        Quat qa = pose_arc(l.dir_a, (knee - hip).normalized());
        Quat qb = pose_arc(l.dir_b, (foot - knee).normalized());
        if (ik_weight < 1.0f) {
            qa = pose_slerp(parent_q, qa, ik_weight);
            qb = pose_slerp(parent_q, qb, ik_weight);
        }
        abs_[l.hip] = qa;
        has_abs_[l.hip] = 1;
        abs_[l.knee] = qb;
        has_abs_[l.knee] = 1;
        if (l.has_foot_abs) {
            abs_[l.foot] = l.foot_abs;
            has_abs_[l.foot] = 1;
        }
    }
}

Quat PoseRigCore::apply_leg_carry(LegConfig& l, int32_t slot, Quat q) {
    if (l.carry_new) {
        if (slot == 0) {
            l.carry[0] = Quat{};
            l.carry[1] = Quat{};
            l.carry[2] = Quat{};
            l.carry_w = 1.0f;
        }
        Quat off = l.prev_q[slot] * q.conjugate();
        if (off.w < 0.0f) {
            off.x = -off.x; off.y = -off.y; off.z = -off.z; off.w = -off.w;
        }
        l.carry[slot] = off;
        if (slot == 2) {
            l.carry_new = false;
        }
    }
    if (l.carry_w > 0.002f) {
        q = pose_slerp_identity(l.carry[slot], l.carry_w) * q;
    }
    l.prev_q[slot] = q;
    l.has_solved = true;
    return q;
}

Vec3 PoseRigCore::apply_root_carry(const Vec3& at) {
    if (body_new_ && root_prev_valid_) {
        root_carry_ = root_prev_ - at;
        body_carry_w_ = 1.0f;
    }
    const Vec3 out = (body_carry_w_ > 0.002f) ? (at + root_carry_ * body_carry_w_) : at;
    root_prev_ = out;
    root_prev_valid_ = true;
    return out;
}

Quat PoseRigCore::apply_body_carry(uint32_t bone, Quat q, float dt) {
    if (body_new_) {
        if (bone == 0) body_carry_w_ = 1.0f;
        Quat off = body_prev_[bone] * q.conjugate();
        if (off.w < 0.0f) {
            off.x = -off.x; off.y = -off.y; off.z = -off.z; off.w = -off.w;
        }
        body_carry_[bone] = off;
        has_body_carry_[bone] = 1;
    } else if (bone == 0) {
        body_carry_w_ *= std::exp(-body_carry_rate * dt);
    }
    if (body_carry_w_ > 0.002f && has_body_carry_[bone]) {
        q = pose_slerp_identity(body_carry_[bone], body_carry_w_) * q;
    }
    return q;
}

// -----------------------------------------------------------------------------
// Solve (Spec Section 5.2)
// -----------------------------------------------------------------------------

void PoseRigCore::compute(float dt) {
    if (bone_count_ == 0) return;

    if (!legs_.empty()) {
        bool any_leg_carry = false;
        for (const auto& leg : legs_) {
            if (leg.carry_w > 0.0f) { any_leg_carry = true; break; }
        }
        if (any_leg_carry) {
            const float leg_decay = std::exp(-leg_carry_rate * dt);
            for (auto& leg : legs_) {
                leg.carry_w *= leg_decay;
                if (leg.carry_w <= 0.002f) leg.carry_w = 0.0f;
            }
        }
    }

    const bool clip_active = has_any_clip_;
    const bool action_active = has_any_action_ && (action_weight > 0.0f);
    const bool action_fade_active = action_active && (action_fade > 0.0f);
    const bool severed_active = has_any_severed_;
    const bool ik_active = (ik_weight > 0.0f) && !legs_.empty();
    const bool body_carry_check = body_new_ || (body_carry_w_ > 0.002f);

    for (uint32_t i = 0; i < bone_count_; ++i) {
        const int32_t p = parent_[i];
        const Quat pq = (p < 0) ? Quat{} : tot_[p];

        if (p < 0) {
            pos_[i] = apply_root_carry(rest_o_[i] + root_offset_);
        } else {
            pos_[i] = pos_[p] + pq.rotate(rest_rel_o_[i]);
        }

        const int8_t leg_idx = bone_leg_idx_[i];
        const int8_t leg_slot = bone_leg_slot_[i];
        if (ik_active && leg_idx >= 0 && leg_slot == 0) {
            LegConfig& leg = legs_[leg_idx];
            if (leg.has_target) {
                solve_leg_ik(leg, pos_[i], pq);
            }
        }

        Quat q = has_abs_[i] ? abs_[i] : (pq * own_[i]);

        if (clip_active && has_clip_dir_[i]) {
            const float cw = clip_weight_[group_[i]];
            if (cw > 0.0f) {
                q = pose_slerp(q, pose_arc(rest_dir_[i], clip_dir_[i]), cw);
            }
        }

        if (action_active && has_action_[i] && ((action_group_mask_ >> group_[i]) & 1u)) {
            Quat aq = action_[i];
            if (action_fade_active && has_action_prev_[i]) {
                aq = pose_slerp(aq, action_prev_[i], action_fade);
            }
            q = pose_slerp(q, aq, action_weight);
        }

        if (leg_idx >= 0) {
            q = apply_leg_carry(legs_[leg_idx], leg_slot, q);
        }

        if (severed_active && severed_[i]) {
            q = pq;
        }

        if (body_carry_check) {
            q = apply_body_carry(i, q, dt);
        }
        tot_[i] = q;

        // local[i] = (pq * parent_rest).inverse() * tot[i] * rest_q[i]
        // For unit quats: (pq * parent_rest).inverse() = parent_rest.conjugate() * pq.conjugate()
        if (p < 0) {
            local_[i] = q * rest_q_[i];
        } else {
            local_[i] = (rest_q_inv_[p] * pq.conjugate()) * q * rest_q_[i];
        }
    }

    std::memcpy(body_prev_.data(), tot_.data(), bone_count_ * sizeof(Quat));
    body_new_ = false;
    has_solved_once_ = true;
}

// -----------------------------------------------------------------------------
// Phase 2: Ground correction (Spec Section 5.7)
// -----------------------------------------------------------------------------

void PoseRigCore::recompute_bone_local(int32_t bone) {
    if (!valid_bone(bone, bone_count_)) return;
    const int32_t p = parent_[bone];
    if (p < 0) {
        local_[bone] = tot_[bone] * rest_q_[bone];
    } else {
        local_[bone] = (rest_q_inv_[p] * tot_[p].conjugate()) * tot_[bone] * rest_q_[bone];
    }
}

void PoseRigCore::ground_legs_to(float body_shift,
                                 const Vec3* goals,
                                 const Vec3* normals,
                                 const float* tilts,
                                 size_t count) {
    if (bone_count_ == 0) return;

    if (body_shift != 0.0f) {
        for (uint32_t i = 0; i < bone_count_; ++i) {
            pos_[i].y += body_shift;
        }
    }

    const size_t n = std::min(count, legs_.size());
    for (size_t k = 0; k < n; ++k) {
        const LegConfig& l = legs_[k];
        const Vec3 hip = pos_[l.hip];
        const Vec3 old_knee = pos_[l.knee];
        const Vec3 old_foot = pos_[l.foot];

        const Vec3 goal = goals ? reached_point(hip, goals[k], l.l1, l.l2) : old_foot;
        const Vec3 knee = knee_for_ground(hip, old_knee, goal, l.l1, l.l2, l.pole);

        tot_[l.hip] = pose_arc((old_knee - hip).normalized(), (knee - hip).normalized()) * tot_[l.hip];
        tot_[l.knee] = pose_arc((old_foot - old_knee).normalized(), (goal - knee).normalized()) * tot_[l.knee];
        if (normals && tilts && tilts[k] > 1e-6f) {
            tot_[l.foot] = foot_tilt_quat(normals[k], tilts[k]) * tot_[l.foot];
        }

        pos_[l.knee] = knee;
        pos_[l.foot] = goal;

        recompute_bone_local(l.hip);
        recompute_bone_local(l.knee);
        recompute_bone_local(l.foot);
    }
}

void PoseRigCore::ground_legs(float body_shift,
                              const float* foot_shifts,
                              const Vec3* normals,
                              const float* tilts,
                              size_t count) {
    if (bone_count_ == 0) return;

    if (body_shift != 0.0f) {
        for (uint32_t i = 0; i < bone_count_; ++i) {
            pos_[i].y += body_shift;
        }
    }

    const size_t n = std::min(count, legs_.size());
    for (size_t k = 0; k < n; ++k) {
        const LegConfig& l = legs_[k];
        const Vec3 hip = pos_[l.hip];
        const Vec3 old_knee = pos_[l.knee];
        const Vec3 old_foot = pos_[l.foot];

        const float fs = foot_shifts ? foot_shifts[k] : 0.0f;
        const Vec3 raw_goal{old_foot.x, old_foot.y + (fs - body_shift), old_foot.z};
        const Vec3 goal = reached_point(hip, raw_goal, l.l1, l.l2);
        const Vec3 knee = knee_for_ground(hip, old_knee, goal, l.l1, l.l2, l.pole);

        tot_[l.hip] = pose_arc((old_knee - hip).normalized(), (knee - hip).normalized()) * tot_[l.hip];
        tot_[l.knee] = pose_arc((old_foot - old_knee).normalized(), (goal - knee).normalized()) * tot_[l.knee];
        if (normals && tilts && tilts[k] > 1e-6f) {
            tot_[l.foot] = foot_tilt_quat(normals[k], tilts[k]) * tot_[l.foot];
        }

        pos_[l.knee] = knee;
        pos_[l.foot] = goal;

        recompute_bone_local(l.hip);
        recompute_bone_local(l.knee);
        recompute_bone_local(l.foot);
    }
}

// -----------------------------------------------------------------------------
// Outputs
// -----------------------------------------------------------------------------

Vec3 PoseRigCore::get_pos(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return {0.0f, 0.0f, 0.0f};
    return pos_[bone];
}

Quat PoseRigCore::get_tot(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return Quat{};
    return tot_[bone];
}

Quat PoseRigCore::get_local(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return Quat{};
    return local_[bone];
}

Vec3 PoseRigCore::get_rest_dir(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return {0.0f, 1.0f, 0.0f};
    return rest_dir_[bone];
}

int32_t PoseRigCore::get_parent(int32_t bone) const {
    if (!valid_bone(bone, bone_count_)) return -1;
    return parent_[bone];
}

void PoseRigCore::set_pos(int32_t bone, const Vec3& pos) {
    if (!valid_bone(bone, bone_count_)) return;
    pos_[bone] = pos;
}

void PoseRigCore::set_rot(int32_t bone, const Quat& q) {
    if (!valid_bone(bone, bone_count_)) return;
    tot_[bone] = q;
}

} // namespace xpbd
