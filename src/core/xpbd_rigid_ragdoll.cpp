#include "xpbd_rigid_ragdoll.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline Vec3 mul_elem(const Vec3& a, const Vec3& b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}

// Compute generalized inverse mass for a world-space vector v on body: v_loc^T * I_loc^{-1} * v_loc
inline float angular_gen_inv_mass(const RagdollBody& body, const Vec3& world_vec) {
    if (body.inv_mass <= 0.0f) return 0.0f;
    Vec3 loc = body.rot.inv_rotate(world_vec);
    return loc.x * loc.x * body.inv_inertia_local.x +
           loc.y * loc.y * body.inv_inertia_local.y +
           loc.z * loc.z * body.inv_inertia_local.z;
}

// Apply world-space angular impulse p_w to body quaternion: q += 0.5 * [I_world^{-1} p_w, 0] * q
inline void apply_angular_delta(RagdollBody& body, const Vec3& world_imp) {
    if (body.inv_mass <= 0.0f) return;
    Vec3 loc = body.rot.inv_rotate(world_imp);
    Vec3 dw_loc = mul_elem(loc, body.inv_inertia_local);
    Vec3 dw = body.rot.rotate(dw_loc);
    // Clamp per-correction angular step to 0.45 rad for rock-solid numerical stability
    float len = dw.length();
    if (len > 0.45f) dw *= (0.45f / len);
    Quat dq{dw.x * 0.5f, dw.y * 0.5f, dw.z * 0.5f, 0.0f};
    Quat res = dq * body.rot;
    body.rot = Quat{
        body.rot.x + res.x,
        body.rot.y + res.y,
        body.rot.z + res.z,
        body.rot.w + res.w
    }.normalized();
}

// Exact Swing-Twist decomposition of q_rel = qa_frame^* * qb_frame around local +Y twist axis.
// Returns (theta_x, theta_y_twist, theta_z) in radians in joint frame A!
Vec3 decompose_swing_twist_angles(const Quat& qa_frame, const Quat& qb_frame) {
    Quat q_rel = (qa_frame.conjugate() * qb_frame).normalized();
    if (q_rel.w < 0.0f) {
        q_rel.x = -q_rel.x; q_rel.y = -q_rel.y; q_rel.z = -q_rel.z; q_rel.w = -q_rel.w;
    }

    // Project onto Y twist axis: q_twist = normalize(0, qy, 0, qw)
    float tw_len2 = q_rel.y * q_rel.y + q_rel.w * q_rel.w;
    Quat q_twist{0.0f, 0.0f, 0.0f, 1.0f};
    if (tw_len2 > 1e-10f) {
        float inv_tw = 1.0f / std::sqrt(tw_len2);
        q_twist = {0.0f, q_rel.y * inv_tw, 0.0f, q_rel.w * inv_tw};
    }
    float theta_y = 2.0f * std::atan2(q_twist.y, q_twist.w);

    // Pure swing in XZ plane: q_swing = q_rel * q_twist^*
    Quat q_swing = (q_rel * q_twist.conjugate()).normalized();
    if (q_swing.w < 0.0f) {
        q_swing.x = -q_swing.x; q_swing.y = -q_swing.y; q_swing.z = -q_swing.z; q_swing.w = -q_swing.w;
    }

    float s = std::sqrt(q_swing.x * q_swing.x + q_swing.z * q_swing.z);
    float theta_x = 0.0f;
    float theta_z = 0.0f;
    if (s > 1e-6f) {
        float phi = 2.0f * std::atan2(s, q_swing.w);
        theta_x = phi * (q_swing.x / s);
        theta_z = phi * (q_swing.z / s);
    }
    return {theta_x, theta_y, theta_z};
}

// Closest points between two line segments P1-Q1 and P2-Q2
void closest_points_segments(
    const Vec3& p1, const Vec3& q1,
    const Vec3& p2, const Vec3& q2,
    Vec3& c1, Vec3& c2
) {
    Vec3 d1 = q1 - p1;
    Vec3 d2 = q2 - p2;
    Vec3 r = p1 - p2;
    float a = d1.dot(d1);
    float e = d2.dot(d2);
    float f = d2.dot(r);

    float s = 0.0f, t = 0.0f;
    if (a <= 1e-8f && e <= 1e-8f) {
        c1 = p1; c2 = p2; return;
    }
    if (a <= 1e-8f) {
        t = clampf(f / e, 0.0f, 1.0f);
    } else {
        float c = d1.dot(r);
        if (e <= 1e-8f) {
            s = clampf(-c / a, 0.0f, 1.0f);
        } else {
            float b = d1.dot(d2);
            float denom = a * e - b * b;
            s = (denom > 1e-8f) ? clampf((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = clampf(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = clampf((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

} // namespace

void XPBDRigidRagdollSolver::clear() {
    bodies_.clear();
    joints_.clear();
    colliders_.clear();
    interp_colliders_.clear();
    sever_events_.clear();
    stagger_level_ = 0.0f;
    knocked_out_ = false;
    last_step_ms_ = 0.0;
}

uint32_t XPBDRigidRagdollSolver::add_body(
    const Vec3& pos,
    const Quat& rot,
    float mass,
    float radius,
    float half_height,
    int32_t bone_idx,
    int32_t parent_body
) {
    RagdollBody b;
    b.pos = pos;
    b.prev_pos = pos;
    b.rot = rot.normalized();
    b.prev_rot = b.rot;
    b.radius = std::max(0.02f, radius);
    b.half_height = std::max(0.01f, half_height);
    b.bone_idx = bone_idx;
    b.parent_body = parent_body;
    b.target_pos = pos;
    b.target_rot = b.rot;

    if (mass > 0.0f) {
        b.mass = mass;
        b.inv_mass = 1.0f / mass;
        // Solid capsule principal inertia tensor (local +Y axis)
        float r = b.radius;
        float L = 2.0f * b.half_height;
        float Iy = std::max(1e-4f, 0.5f * mass * r * r);
        float Ixz = std::max(1e-4f, mass * (L * L / 12.0f + 0.25f * r * r));
        b.inv_inertia_local = {1.0f / Ixz, 1.0f / Iy, 1.0f / Ixz};
    } else {
        b.mass = 0.0f;
        b.inv_mass = 0.0f;
        b.inv_inertia_local = {0, 0, 0};
    }

    uint32_t id = static_cast<uint32_t>(bodies_.size());
    bodies_.push_back(b);
    return id;
}

uint32_t XPBDRigidRagdollSolver::add_joint(const RagdollJoint& joint) {
    RagdollJoint j = joint;
    if (j.swing_limit_rad > 0.0f) {
        j.swing_x_min_rad = -j.swing_limit_rad;
        j.swing_x_max_rad =  j.swing_limit_rad;
        j.swing_z_min_rad = -j.swing_limit_rad;
        j.swing_z_max_rad =  j.swing_limit_rad;
    }
    uint32_t id = static_cast<uint32_t>(joints_.size());
    joints_.push_back(j);
    return id;
}

void XPBDRigidRagdollSolver::set_body_target_pose(uint32_t body_idx, const Vec3& pos, const Quat& rot) {
    if (body_idx >= bodies_.size() || !pos.is_finite() || !rot.is_finite()) return;
    bodies_[body_idx].target_pos = pos;
    bodies_[body_idx].target_rot = rot.normalized();
    bodies_[body_idx].has_target_pose = true;
}

void XPBDRigidRagdollSolver::set_joint_target_rotation(uint32_t joint_idx, const Quat& target_rel_rot) {
    if (joint_idx >= joints_.size() || !target_rel_rot.is_finite()) return;
    joints_[joint_idx].target_rel_rot = target_rel_rot.normalized();
}

void XPBDRigidRagdollSolver::set_body_world_pin(
    uint32_t body_idx, bool enabled, const Vec3& local_anchor, const Vec3& world_target, float compliance
) {
    if (body_idx >= bodies_.size()) return;
    auto& b = bodies_[body_idx];
    b.has_world_pin = enabled;
    b.world_pin_local = local_anchor;
    b.world_pin_target = world_target;
    b.world_pin_compliance = std::max(0.0f, compliance);
}

void XPBDRigidRagdollSolver::set_body_active_strength_scale(uint32_t body_idx, float scale) {
    if (body_idx >= bodies_.size()) return;
    bodies_[body_idx].active_strength_scale = clampf(scale, 0.0f, 1.0f);
    if (scale > 0.01f) bodies_[body_idx].sleeping = false;
}

void XPBDRigidRagdollSolver::wake_all() {
    for (auto& b : bodies_) {
        b.sleeping = false;
        b.settle_timer = -1.0f;
    }
}

void XPBDRigidRagdollSolver::drain_sever_events(std::vector<RagdollSeverEvent>& out) {
    out.insert(out.end(), sever_events_.begin(), sever_events_.end());
    sever_events_.clear();
}

bool XPBDRigidRagdollSolver::sever_joint(
    uint32_t joint_idx,
    const Vec3& blade_impulse,
    const Vec3& cut_normal,
    bool knockout_on_fatal
) {
    if (joint_idx >= joints_.size()) return false;
    auto& j = joints_[joint_idx];
    if (j.broken || j.body_a >= bodies_.size() || j.body_b >= bodies_.size()) return false;

    j.broken = true;
    wake_all();

    RagdollBody& a = bodies_[j.body_a];
    RagdollBody& b = bodies_[j.body_b];
    const Vec3 world_anchor = a.pos + a.rot.rotate(j.local_anchor_a);
    const Vec3 nrm = (cut_normal.length_sq() > 1e-8f) ? cut_normal.normalized() : Vec3{0, 1, 0};

    // Detach child from parent so severed limb collides physically with the surviving torso
    b.parent_body = -1;

    // Mark body_b and all its connected descendants across intact joints as severed & limp
    std::vector<uint8_t> visited(bodies_.size(), 0u);
    std::vector<uint32_t> stack;
    stack.push_back(j.body_b);
    visited[j.body_b] = 1u;
    while (!stack.empty()) {
        uint32_t u = stack.back();
        stack.pop_back();
        bodies_[u].severed = true;
        bodies_[u].active_strength_scale = 0.0f;
        bodies_[u].has_target_pose = false;
        bodies_[u].sleeping = false;
        bodies_[u].settle_timer = -1.0f;
        for (const auto& ej : joints_) {
            if (ej.broken) continue;
            if (ej.body_a == u && !visited[ej.body_b]) {
                visited[ej.body_b] = 1u;
                stack.push_back(ej.body_b);
            }
        }
    }

    if (blade_impulse.length_sq() > 1e-8f) {
        apply_impulse(j.body_b, blade_impulse, world_anchor);
        apply_impulse(j.body_a, blade_impulse * -0.2f, world_anchor);
    }

    if (knockout_on_fatal && j.fatal_on_sever) {
        knocked_out_ = true;
        stagger_level_ = 1.0f;
    }

    sever_events_.push_back({joint_idx, j.body_b, b.bone_idx, world_anchor, nrm});
    return true;
}

uint32_t XPBDRigidRagdollSolver::apply_blade_cut(
    const Vec3& from,
    const Vec3& to,
    const Vec3& depth_vec,
    float impulse_speed,
    bool knockout_on_fatal
) {
    if (joints_.empty()) return 0;
    const Vec3 u = to - from;
    const float u2 = u.length_sq();
    const bool has_depth = depth_vec.length_sq() > 1e-8f;
    if (!has_depth && u2 < 1e-10f) return 0;

    const Vec3 cut_n = has_depth ? u.cross(depth_vec) : Vec3{0, 1, 0};
    const Vec3 unit_n = (cut_n.length_sq() > 1e-10f) ? cut_n.normalized() : Vec3{0, 1, 0};
    const Vec3 blade_dir = has_depth ? depth_vec.normalized() : (u2 > 1e-10f ? u.normalized() : Vec3{1, 0, 0});

    auto crosses_blade = [&](const Vec3& p0, const Vec3& p1, float hit_r) -> bool {
        if (!has_depth) {
            Vec3 c1, c2;
            closest_points_segments(p0, p1, from, to, c1, c2);
            return (c1 - c2).length_sq() <= hit_r * hit_r;
        }
        const float d0 = (p0 - from).dot(unit_n);
        const float d1 = (p1 - from).dot(unit_n);
        Vec3 pt;
        if ((d0 > 0.0f) != (d1 > 0.0f)) {
            float t = clampf(d0 / (d0 - d1), 0.0f, 1.0f);
            pt = p0 + (p1 - p0) * t;
        } else if (std::min(std::abs(d0), std::abs(d1)) <= hit_r) {
            pt = (std::abs(d0) <= std::abs(d1)) ? p0 : p1;
        } else {
            return false;
        }
        const float uu = u.dot(u), uv = u.dot(depth_vec), vv = depth_vec.dot(depth_vec);
        const float det = uu * vv - uv * uv;
        if (std::abs(det) < 1e-10f) return false;
        const Vec3 rel = pt - from;
        const float du = rel.dot(u), dv = rel.dot(depth_vec);
        const float sc = (du * vv - dv * uv) / det;
        const float tc = (dv * uu - du * uv) / det;
        const float pad_s = hit_r / std::sqrt(std::max(1e-8f, uu));
        const float pad_t = hit_r / std::sqrt(std::max(1e-8f, vv));
        return sc >= -pad_s && sc <= 1.0f + pad_s && tc >= -pad_t && tc <= 1.0f + pad_t;
    };

    uint32_t severed_count = 0;
    for (uint32_t ji = 0; ji < joints_.size(); ++ji) {
        const auto& j = joints_[ji];
        if (j.broken || j.body_a >= bodies_.size() || j.body_b >= bodies_.size()) continue;
        const RagdollBody& a = bodies_[j.body_a];
        const RagdollBody& b = bodies_[j.body_b];
        const Vec3 anchor = a.pos + a.rot.rotate(j.local_anchor_a);
        const float hit_r = std::max(0.06f, std::min(a.radius, b.radius) * 1.15f);
        if (crosses_blade(a.pos, b.pos, hit_r) || crosses_blade(anchor, anchor, hit_r)) {
            Vec3 imp = (blade_dir * 0.7f + unit_n * 0.3f).normalized() * (impulse_speed * b.mass);
            if (sever_joint(ji, imp, unit_n, knockout_on_fatal)) {
                ++severed_count;
            }
        }
    }
    return severed_count;
}

void XPBDRigidRagdollSolver::apply_impulse(uint32_t body_idx, const Vec3& world_impulse, const Vec3& world_point) {
    if (body_idx >= bodies_.size() || !world_impulse.is_finite() || !world_point.is_finite()) return;
    wake_all();
    auto& b = bodies_[body_idx];
    if (b.inv_mass <= 0.0f) return;
    b.vel += world_impulse * b.inv_mass;
    Vec3 r = world_point - b.pos;
    Vec3 torque = r.cross(world_impulse);
    Vec3 loc_t = b.rot.inv_rotate(torque);
    b.ang_vel += b.rot.rotate(mul_elem(loc_t, b.inv_inertia_local));
}

void XPBDRigidRagdollSolver::apply_hit_reaction(
    uint32_t body_idx, const Vec3& world_impulse, const Vec3& world_point,
    float stagger_amount, bool knockout
) {
    apply_impulse(body_idx, world_impulse, world_point);
    // Distribute a subtle secondary shockwave (25%) to parent/connected torso so hits feel weighty
    if (body_idx < bodies_.size()) {
        int32_t p = bodies_[body_idx].parent_body;
        if (p >= 0 && static_cast<size_t>(p) < bodies_.size()) {
            apply_impulse(static_cast<uint32_t>(p), world_impulse * 0.25f, world_point);
        }
    }
    if (knockout) {
        knocked_out_ = true;
        stagger_level_ = 1.0f;
    } else {
        stagger_level_ = std::max(stagger_level_, clampf(stagger_amount, 0.0f, 0.95f));
    }
}

float XPBDRigidRagdollSolver::effective_active_strength() const {
    if (knocked_out_) return 0.0f;
    return config_.active_strength * std::max(0.0f, 1.0f - stagger_level_);
}

void XPBDRigidRagdollSolver::apply_radial_blast(const Vec3& center, float radius, float strength) {
    if (radius <= 1e-4f || !center.is_finite()) return;
    for (uint32_t i = 0; i < bodies_.size(); ++i) {
        auto& b = bodies_[i];
        if (b.inv_mass <= 0.0f) continue;
        Vec3 diff = b.pos - center;
        float dist = diff.length();
        if (dist < radius) {
            Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
            float falloff = 1.0f - dist / radius;
            Vec3 imp = (dir + Vec3{0, 0.35f, 0}).normalized() * (strength * falloff * b.mass);
            apply_impulse(i, imp, b.pos + Vec3{0, b.half_height * 0.3f, 0});
        }
    }
}

void XPBDRigidRagdollSolver::teleport_offset(const Vec3& delta) {
    if (!delta.is_finite()) return;
    for (auto& b : bodies_) {
        b.pos += delta;
        b.prev_pos = b.pos;
        b.vel = {0, 0, 0};
        b.ang_vel = {0, 0, 0};
        b.target_pos += delta;
        if (b.has_world_pin) b.world_pin_target += delta;
    }
}

Vec3 XPBDRigidRagdollSolver::measure_joint_angles(uint32_t joint_idx) const {
    if (joint_idx >= joints_.size()) return {0, 0, 0};
    const auto& j = joints_[joint_idx];
    if (j.body_a >= bodies_.size() || j.body_b >= bodies_.size()) return {0, 0, 0};
    Quat qa_frame = (bodies_[j.body_a].rot * j.local_frame_a).normalized();
    Quat qb_frame = (bodies_[j.body_b].rot * j.local_frame_b).normalized();
    return decompose_swing_twist_angles(qa_frame, qb_frame);
}

void XPBDRigidRagdollSolver::apply_positional_correction(
    RagdollBody& a, const Vec3& r_a_world,
    RagdollBody* b, const Vec3& r_b_world,
    const Vec3& corr_vec, float compliance, float inv_h2, float relax
) {
    float c = corr_vec.length();
    if (c < 1e-7f) return;
    Vec3 n = corr_vec / c;

    float w_a = a.inv_mass + angular_gen_inv_mass(a, r_a_world.cross(n));
    float w_b = b ? (b->inv_mass + angular_gen_inv_mass(*b, r_b_world.cross(n))) : 0.0f;
    float alpha_tilde = compliance * inv_h2;
    float denom = w_a + w_b + alpha_tilde;
    if (denom < 1e-10f) return;

    float dlambda = (c * relax) / denom;
    Vec3 p = n * dlambda;

    if (a.inv_mass > 0.0f) {
        a.pos += p * a.inv_mass;
        apply_angular_delta(a, r_a_world.cross(p));
    }
    if (b && b->inv_mass > 0.0f) {
        b->pos -= p * b->inv_mass;
        apply_angular_delta(*b, -(r_b_world.cross(p)));
    }
}

void XPBDRigidRagdollSolver::apply_angular_correction(
    RagdollBody& a, RagdollBody* b,
    const Vec3& rot_vec, float compliance, float inv_h2, float relax
) {
    float theta = rot_vec.length();
    if (theta < 1e-6f) return;
    Vec3 n = rot_vec / theta;

    float w_a = angular_gen_inv_mass(a, n);
    float w_b = b ? angular_gen_inv_mass(*b, n) : 0.0f;
    float alpha_tilde = compliance * inv_h2;
    float denom = w_a + w_b + alpha_tilde;
    if (denom < 1e-10f) return;

    float dlambda = (theta * relax) / denom;
    Vec3 p = n * dlambda;

    if (a.inv_mass > 0.0f) apply_angular_delta(a, p);
    if (b && b->inv_mass > 0.0f) apply_angular_delta(*b, -p);
}

void XPBDRigidRagdollSolver::solve_axis_soft_hard_limit(
    RagdollBody& a, RagdollBody& b,
    const Vec3& world_axis, float angle,
    float lo, float hi,
    float soft_ratio, float soft_comp, float hard_comp,
    float inv_h2, float relax
) {
    if (hi < lo) std::swap(lo, hi);
    const float span = hi - lo;

    // 1. Soft passive tissue / ligament cushion inside the outer (1 - soft_ratio) margin
    if (soft_ratio < 0.999f && span > 0.05f && soft_comp >= 0.0f) {
        const float margin = std::min(span * 0.5f * (1.0f - clampf(soft_ratio, 0.2f, 0.99f)), 0.26f);
        const float soft_lo = lo + margin;
        const float soft_hi = hi - margin;
        if (angle < soft_lo) {
            float excess = soft_lo - angle;
            apply_angular_correction(a, &b, -world_axis * excess, soft_comp, inv_h2, relax);
        } else if (angle > soft_hi) {
            float excess = angle - soft_hi;
            apply_angular_correction(a, &b, world_axis * excess, soft_comp, inv_h2, relax);
        }
    }

    // 2. Hard bone-on-bone anatomical stop strictly at [lo, hi]
    if (angle < lo) {
        float excess = lo - angle;
        apply_angular_correction(a, &b, -world_axis * excess, hard_comp, inv_h2, 1.0f);
    } else if (angle > hi) {
        float excess = angle - hi;
        apply_angular_correction(a, &b, world_axis * excess, hard_comp, inv_h2, 1.0f);
    }
}

void XPBDRigidRagdollSolver::solve_joint(RagdollJoint& j, float inv_h2) {
    if (j.broken || j.body_a >= bodies_.size() || j.body_b >= bodies_.size()) return;
    RagdollBody& a = bodies_[j.body_a];
    RagdollBody& b = bodies_[j.body_b];
    if (a.sleeping && b.sleeping) return;
    const float relax = clampf(config_.relaxation, 0.4f, 1.0f);

    // 1. Ball-and-socket positional constraint (zero separation!)
    Vec3 r_a = a.rot.rotate(j.local_anchor_a);
    Vec3 r_b = b.rot.rotate(j.local_anchor_b);
    Vec3 p_a = a.pos + r_a;
    Vec3 p_b = b.pos + r_b;
    apply_positional_correction(a, r_a, &b, r_b, p_b - p_a, j.pos_compliance, inv_h2, 1.0f);

    // 2. Passive Zero-Gravity Neutral Body Posture tendon equilibrium (NASA STD-3000)
    // Softly curls unconscious / 0G limbs into realistic neutral human flexion instead of T-pose!
    if (j.enable_passive_relaxation && j.passive_relaxation_compliance > 0.0f) {
        Quat desired_b = (a.rot * j.neutral_rel_rot).normalized();
        Quat q_err = desired_b * b.rot.conjugate();
        if (q_err.w < 0.0f) { q_err.x = -q_err.x; q_err.y = -q_err.y; q_err.z = -q_err.z; q_err.w = -q_err.w; }
        Vec3 v{q_err.x, q_err.y, q_err.z};
        float vl = v.length();
        if (vl > 1e-5f) {
            float angle = 2.0f * std::atan2(vl, q_err.w);
            Vec3 rot_b = (v / vl) * angle;
            apply_angular_correction(a, &b, -rot_b, j.passive_relaxation_compliance, inv_h2, relax);
        }
    }

    // 3. Active Ragdoll compliant angular motor drive toward animated pose (modulated by stagger/knockout + per-limb scale!)
    const float eff_active = effective_active_strength() * std::min(a.active_strength_scale, b.active_strength_scale);
    if (eff_active > 1e-4f) {
        Quat desired_b = (a.rot * j.target_rel_rot).normalized();
        Quat q_err = desired_b * b.rot.conjugate();
        if (q_err.w < 0.0f) { q_err.x = -q_err.x; q_err.y = -q_err.y; q_err.z = -q_err.z; q_err.w = -q_err.w; }
        Vec3 v{q_err.x, q_err.y, q_err.z};
        float vl = v.length();
        if (vl > 1e-5f) {
            float angle = 2.0f * std::atan2(vl, q_err.w);
            Vec3 rot_b = (v / vl) * angle;
            float s2 = eff_active * eff_active;
            float eff_comp = j.motor_compliance / std::max(s2, 1e-4f);
            apply_angular_correction(a, &b, -rot_b, eff_comp, inv_h2, relax);
        }
    }

    // 4. Asymmetric 3-DOF Swing-Twist Two-Stage Limits (Soft Tissue Cushion + Hard Bone Stop)
    {
        Quat qa_frame = (a.rot * j.local_frame_a).normalized();
        Quat qb_frame = (b.rot * j.local_frame_b).normalized();
        Vec3 angles = decompose_swing_twist_angles(qa_frame, qb_frame);
        Vec3 axis_x = qa_frame.rotate({1, 0, 0});
        Vec3 axis_z = qa_frame.rotate({0, 0, 1});

        solve_axis_soft_hard_limit(
            a, b, axis_x, angles.x,
            j.swing_x_min_rad, j.swing_x_max_rad,
            j.soft_limit_ratio, j.soft_limit_compliance, j.hard_limit_compliance,
            inv_h2, relax
        );
        solve_axis_soft_hard_limit(
            a, b, axis_z, angles.z,
            j.swing_z_min_rad, j.swing_z_max_rad,
            j.soft_limit_ratio, j.soft_limit_compliance, j.hard_limit_compliance,
            inv_h2, relax
        );
    }

    // Re-evaluate twist after swing projection so twist stays exact
    {
        Quat qa_frame = (a.rot * j.local_frame_a).normalized();
        Quat qb_frame = (b.rot * j.local_frame_b).normalized();
        Vec3 angles = decompose_swing_twist_angles(qa_frame, qb_frame);
        Vec3 axis_y = qb_frame.rotate({0, 1, 0});

        solve_axis_soft_hard_limit(
            a, b, axis_y, angles.y,
            j.twist_min_rad, j.twist_max_rad,
            j.soft_limit_ratio, j.soft_limit_compliance, j.hard_limit_compliance,
            inv_h2, relax
        );
    }
}

void XPBDRigidRagdollSolver::solve_joint_damping(const RagdollJoint& j, float h) {
    if (j.broken || j.joint_damping <= 1e-5f || j.body_a >= bodies_.size() || j.body_b >= bodies_.size()) return;
    RagdollBody& a = bodies_[j.body_a];
    RagdollBody& b = bodies_[j.body_b];
    if ((a.inv_mass <= 0.0f && b.inv_mass <= 0.0f) || (a.sleeping && b.sleeping)) return;

    // Viscous relative angular velocity damping: dissipates joint buzzing while keeping 1G free-fall crisp!
    Vec3 w_rel = b.ang_vel - a.ang_vel;
    float wl = w_rel.length();
    if (wl < 1e-6f) return;
    Vec3 n = w_rel / wl;

    float wa = angular_gen_inv_mass(a, n);
    float wb = angular_gen_inv_mass(b, n);
    float w_sum = wa + wb;
    if (w_sum < 1e-10f) return;

    float frac = clampf(j.joint_damping * h, 0.0f, 0.85f);
    Vec3 imp = n * ((wl * frac) / w_sum);

    if (a.inv_mass > 0.0f) {
        Vec3 loc = a.rot.inv_rotate(imp);
        a.ang_vel += a.rot.rotate(mul_elem(loc, a.inv_inertia_local));
    }
    if (b.inv_mass > 0.0f) {
        Vec3 loc = b.rot.inv_rotate(-imp);
        b.ang_vel += b.rot.rotate(mul_elem(loc, b.inv_inertia_local));
    }
}

void XPBDRigidRagdollSolver::solve_world_collisions(
    RagdollBody& body, float /*substep_alpha*/, float h, float inv_h2
) {
    if (body.inv_mass <= 0.0f || body.sleeping) return;
    if (interp_colliders_.empty() && !terrain_.valid()) return;

    const float offsets[3] = {-body.half_height, 0.0f, body.half_height};

    // Sloped terrain heightfield contact (matches XPBDWorld3D terrain!)
    if (terrain_.valid()) {
        for (int k = 0; k < 3; ++k) {
            Vec3 r_loc{0.0f, offsets[k], 0.0f};
            Vec3 r_w = body.rot.rotate(r_loc);
            Vec3 p = body.pos + r_w;
            float gy = 0.0f;
            Vec3 gn{0, 1, 0};
            if (terrain_.sample(p.x, p.z, gy, gn)) {
                float d = (p.y - gy) * gn.y;
                if (d < body.radius) {
                    float pen = body.radius - d;
                    Vec3 contact_r = r_w - gn * body.radius;
                    apply_positional_correction(body, contact_r, nullptr, {0, 0, 0}, gn * pen, 0.0f, inv_h2, 1.0f);
                    body.had_contact = true;
                    if (config_.contact_friction > 0.0f) {
                        Vec3 p_now = body.pos + body.rot.rotate(r_loc) - gn * body.radius;
                        Vec3 p_prev = body.prev_pos + body.prev_rot.rotate(r_loc) - gn * body.radius;
                        Vec3 dp = p_now - p_prev;
                        Vec3 tang = dp - gn * dp.dot(gn);
                        float tl = tang.length();
                        if (tl > 1e-7f) {
                            float max_t = config_.contact_friction * pen;
                            Vec3 f_corr = (tl <= max_t) ? (-tang) : (-tang * (max_t / tl));
                            apply_positional_correction(body, contact_r, nullptr, {0, 0, 0}, f_corr, 0.0f, inv_h2, 1.0f);
                        }
                    }
                }
            }
        }
    }

    for (const auto& col : interp_colliders_) {
        for (int k = 0; k < 3; ++k) {
            Vec3 r_loc{0.0f, offsets[k], 0.0f};
            Vec3 r_w = body.rot.rotate(r_loc);
            Vec3 p = body.pos + r_w;

            Vec3 normal{0, 1, 0};
            float pen = 0.0f;

            switch (col.type) {
                case ColliderType::PLANE: {
                    float d = p.dot(col.pos_a) - col.radius;
                    if (d < body.radius) {
                        normal = col.pos_a;
                        pen = body.radius - d;
                    }
                    break;
                }
                case ColliderType::SPHERE: {
                    Vec3 diff = p - col.pos_a;
                    float dist_sq = diff.length_sq();
                    float min_d = col.radius + body.radius;
                    if (dist_sq < min_d * min_d) {
                        float dist = std::sqrt(std::max(dist_sq, 1e-12f));
                        normal = (dist > 1e-5f) ? (diff / dist) : Vec3{0, 1, 0};
                        pen = min_d - dist;
                    }
                    break;
                }
                case ColliderType::CAPSULE: {
                    Vec3 ab = col.pos_b - col.pos_a;
                    float ab2 = ab.length_sq();
                    float t = (ab2 > 1e-10f) ? clampf((p - col.pos_a).dot(ab) / ab2, 0.0f, 1.0f) : 0.0f;
                    Vec3 closest = col.pos_a + ab * t;
                    Vec3 diff = p - closest;
                    float dist_sq = diff.length_sq();
                    float min_d = col.radius + body.radius;
                    if (dist_sq < min_d * min_d) {
                        float dist = std::sqrt(std::max(dist_sq, 1e-12f));
                        normal = (dist > 1e-5f) ? (diff / dist) : Vec3{0, 1, 0};
                        pen = min_d - dist;
                    }
                    break;
                }
                case ColliderType::BOX: {
                    Vec3 loc = col.rot.inv_rotate(p - col.pos_a);
                    Vec3 he = col.pos_b + Vec3{body.radius, body.radius, body.radius};
                    if (std::abs(loc.x) < he.x && std::abs(loc.y) < he.y && std::abs(loc.z) < he.z) {
                        float dx = he.x - std::abs(loc.x);
                        float dy = he.y - std::abs(loc.y);
                        float dz = he.z - std::abs(loc.z);
                        Vec3 ln{0, 1, 0};
                        if (dx <= dy && dx <= dz) { ln = {(loc.x >= 0.0f) ? 1.0f : -1.0f, 0, 0}; pen = dx; }
                        else if (dy <= dx && dy <= dz) { ln = {0, (loc.y >= 0.0f) ? 1.0f : -1.0f, 0}; pen = dy; }
                        else { ln = {0, 0, (loc.z >= 0.0f) ? 1.0f : -1.0f}; pen = dz; }
                        normal = col.rot.rotate(ln);
                    }
                    break;
                }
                case ColliderType::ELLIPSOID: {
                    Vec3 loc = col.rot.inv_rotate(p - col.pos_a);
                    Vec3 R{
                        std::max(1e-4f, col.pos_b.x + body.radius),
                        std::max(1e-4f, col.pos_b.y + body.radius),
                        std::max(1e-4f, col.pos_b.z + body.radius)
                    };
                    Vec3 q{loc.x / R.x, loc.y / R.y, loc.z / R.z};
                    float q2 = q.length_sq();
                    if (q2 < 1.0f) {
                        float ql = std::sqrt(std::max(q2, 1e-12f));
                        Vec3 ln = (ql > 1e-4f) ? Vec3{q.x / R.x, q.y / R.y, q.z / R.z}.normalized() : Vec3{0, 1, 0};
                        Vec3 p_surf = (ql > 1e-4f) ? (loc * (1.0f / ql)) : Vec3{0, R.y, 0};
                        pen = std::max(0.0f, (p_surf - loc).dot(ln));
                        normal = col.rot.rotate(ln);
                    }
                    break;
                }
            }

            if (pen > 1e-6f) {
                Vec3 contact_r = r_w - normal * body.radius;
                apply_positional_correction(body, contact_r, nullptr, {0, 0, 0}, normal * pen, 0.0f, inv_h2, 1.0f);
                body.had_contact = true;

                // Automatic Euphoria-style stagger/knockout when struck by fast-moving projectile colliders!
                float col_spd = col.velocity.length();
                if (col_spd > config_.impact_stagger_speed) {
                    if (col_spd >= config_.impact_knockout_speed) {
                        knocked_out_ = true;
                        stagger_level_ = 1.0f;
                    } else {
                        float t_stag = clampf(
                            (col_spd - config_.impact_stagger_speed) /
                            std::max(1.0f, config_.impact_knockout_speed - config_.impact_stagger_speed),
                            0.25f, 0.85f
                        );
                        stagger_level_ = std::max(stagger_level_, t_stag);
                    }
                }

                float frict = std::max(config_.contact_friction, col.friction);
                if (frict > 0.0f) {
                    Vec3 p_now = body.pos + body.rot.rotate(r_loc) - normal * body.radius;
                    Vec3 p_prev = body.prev_pos + body.prev_rot.rotate(r_loc) - normal * body.radius;
                    Vec3 dp = (p_now - p_prev) - col.velocity * h;
                    Vec3 tang = dp - normal * dp.dot(normal);
                    float tl = tang.length();
                    if (tl > 1e-7f) {
                        float max_t = frict * pen;
                        Vec3 f_corr = (tl <= max_t) ? (-tang) : (-tang * (max_t / tl));
                        apply_positional_correction(body, contact_r, nullptr, {0, 0, 0}, f_corr, 0.0f, inv_h2, 1.0f);
                    }
                }
            }
        }
    }
}

void XPBDRigidRagdollSolver::solve_self_collisions(float inv_h2) {
    const uint32_t n = static_cast<uint32_t>(bodies_.size());
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (bodies_[i].parent_body == static_cast<int32_t>(j) ||
                bodies_[j].parent_body == static_cast<int32_t>(i)) {
                continue;
            }
            RagdollBody& a = bodies_[i];
            RagdollBody& b = bodies_[j];
            if (a.inv_mass <= 0.0f && b.inv_mass <= 0.0f) continue;

            Vec3 a_up = a.rot.rotate({0, a.half_height, 0});
            Vec3 b_up = b.rot.rotate({0, b.half_height, 0});
            Vec3 c1, c2;
            closest_points_segments(a.pos - a_up, a.pos + a_up, b.pos - b_up, b.pos + b_up, c1, c2);

            Vec3 diff = c1 - c2;
            float dist_sq = diff.length_sq();
            float min_d = a.radius + b.radius;
            if (dist_sq < min_d * min_d && dist_sq > 1e-10f) {
                float dist = std::sqrt(dist_sq);
                Vec3 nrm = diff / dist;
                float pen = min_d - dist;
                apply_positional_correction(a, c1 - a.pos, &b, c2 - b.pos, nrm * pen, 0.0f, inv_h2, 0.85f);
            }
        }
    }
}

void XPBDRigidRagdollSolver::step(float dt) {
    auto t0 = Clock::now();
    if (bodies_.empty() || !std::isfinite(dt) || dt <= 1e-6f) return;

    dt = clampf(dt, 1e-5f, 1.0f / 20.0f);
    if (!knocked_out_ && stagger_level_ > 0.0f) {
        stagger_level_ = std::max(0.0f, stagger_level_ - config_.stagger_recovery_rate * dt);
    }
    const uint32_t substeps = std::max(1u, config_.substeps);
    const uint32_t iters = std::max(1u, config_.iterations);
    const float h = dt / static_cast<float>(substeps);
    const float inv_h = 1.0f / h;
    const float inv_h2 = inv_h * inv_h;

    const float lin_damp = std::max(0.0f, 1.0f - config_.linear_damping * h);
    const float ang_damp = std::max(0.0f, 1.0f - config_.angular_damping * h);

    interp_colliders_.resize(colliders_.size());

    for (uint32_t s = 0; s < substeps; ++s) {
        const float alpha = static_cast<float>(s + 1) / static_cast<float>(substeps);
        for (size_t c = 0; c < colliders_.size(); ++c) {
            interp_colliders_[c] = colliders_[c].interpolated(alpha);
        }

        // 1. Predict linear & angular poses
        for (auto& b : bodies_) {
            b.prev_pos = b.pos;
            b.prev_rot = b.rot;
            b.had_contact = false;
            if (b.inv_mass <= 0.0f || b.sleeping) continue;

            b.vel = (b.vel + config_.gravity * h) * lin_damp;
            b.pos += b.vel * h;

            b.ang_vel *= ang_damp;
            Quat wq{b.ang_vel.x * 0.5f * h, b.ang_vel.y * 0.5f * h, b.ang_vel.z * 0.5f * h, 0.0f};
            Quat dq = wq * b.rot;
            b.rot = Quat{b.rot.x + dq.x, b.rot.y + dq.y, b.rot.z + dq.z, b.rot.w + dq.w}.normalized();
        }

        // 2. Solve pins, joints (Neutral Posture + Active Motors + Soft/Hard Limits), and collisions
        for (uint32_t it = 0; it < iters; ++it) {
            for (auto& b : bodies_) {
                if (b.has_world_pin) {
                    Vec3 r_w = b.rot.rotate(b.world_pin_local);
                    Vec3 p_w = b.pos + r_w;
                    apply_positional_correction(b, r_w, nullptr, {0, 0, 0}, b.world_pin_target - p_w, b.world_pin_compliance, inv_h2, 1.0f);
                }
                const float eff_active = effective_active_strength() * b.active_strength_scale;
                if (!b.severed && b.parent_body < 0 && b.has_target_pose && eff_active > 0.15f) {
                    // Check if torso tilted past fall threshold -> natural fall transition!
                    Vec3 cur_up = b.rot.rotate({0, 1, 0});
                    float tilt = std::acos(clampf(cur_up.y, -1.0f, 1.0f));
                    if (config_.enable_standing_balance && tilt > config_.balance_fall_tilt_rad) {
                        knocked_out_ = true;
                        stagger_level_ = 1.0f;
                    } else {
                        float s2 = eff_active * eff_active;
                        float rc = config_.root_drive_compliance / std::max(s2, 1e-4f);
                        // Compliant upright orientation support on root pelvis
                        Quat q_err = b.target_rot * b.rot.conjugate();
                        if (q_err.w < 0.0f) { q_err.x = -q_err.x; q_err.y = -q_err.y; q_err.z = -q_err.z; q_err.w = -q_err.w; }
                        Vec3 v{q_err.x, q_err.y, q_err.z};
                        float vl = v.length();
                        if (vl > 1e-5f) {
                            float angle = 2.0f * std::atan2(vl, q_err.w);
                            apply_angular_correction(b, nullptr, (v / vl) * angle, rc, inv_h2, config_.relaxation);
                        }
                        // Compliant vertical leg-support height spring (allows realistic horizontal stagger & knee dip!)
                        if (config_.enable_standing_balance) {
                            float dy = config_.balance_height - b.pos.y;
                            if (std::abs(dy) > 1e-4f) {
                                float pc = config_.balance_pos_compliance / std::max(s2, 1e-4f);
                                apply_positional_correction(b, {0, 0, 0}, nullptr, {0, 0, 0}, {0.0f, dy, 0.0f}, pc, inv_h2, config_.relaxation);
                            }
                        }
                    }
                }
            }

            for (auto& j : joints_) {
                solve_joint(j, inv_h2);
            }
            for (auto& b : bodies_) {
                solve_world_collisions(b, alpha, h, inv_h2);
            }
            if (config_.enable_self_collision && bodies_.size() > 1) {
                solve_self_collisions(inv_h2);
            }
        }

        // 3. Derive velocities (Müller 2020 Eqs. 7-9) + NaN firewall
        for (auto& b : bodies_) {
            if (b.inv_mass <= 0.0f || b.sleeping) {
                b.vel = {0, 0, 0};
                b.ang_vel = {0, 0, 0};
                continue;
            }
            if (!b.pos.is_finite() || !b.rot.is_finite()) {
                b.pos = b.prev_pos;
                b.rot = b.prev_rot;
                b.vel = {0, 0, 0};
                b.ang_vel = {0, 0, 0};
                continue;
            }

            b.vel = (b.pos - b.prev_pos) * inv_h;
            float vl = b.vel.length();
            if (vl > config_.max_linear_velocity) {
                b.vel *= (config_.max_linear_velocity / vl);
            } else if (vl < config_.sleep_linear_threshold) {
                b.vel *= 0.85f;
            }

            Quat dq = b.rot * b.prev_rot.conjugate();
            float sign = (dq.w >= 0.0f) ? 2.0f : -2.0f;
            b.ang_vel = Vec3{dq.x, dq.y, dq.z} * (sign * inv_h);
            if (b.had_contact) {
                // Rolling resistance on ground contact so fallen capsule limbs come to a natural rest
                b.ang_vel *= 0.94f;
                if (vl < 0.35f) b.vel *= 0.96f;
            }
            float al = b.ang_vel.length();
            if (al > config_.max_angular_velocity) {
                b.ang_vel *= (config_.max_angular_velocity / al);
            } else if (al < config_.sleep_angular_threshold) {
                b.ang_vel *= 0.80f;
            }
        }

        // 4. Joint-relative synovial viscous angular damping (dissipates internal joint oscillation cleanly!)
        for (const auto& j : joints_) {
            solve_joint_damping(j, h);
        }
    }

    // 5. Wobble-settle sleep window: puts resting limbs cleanly to sleep once net pose drift stays tiny
    if (config_.settle_window > 0.0f && effective_active_strength() < 0.05f) {
        for (auto& b : bodies_) {
            if (b.inv_mass <= 0.0f || b.sleeping) continue;
            if (b.settle_timer < 0.0f) {
                b.settle_ref_pos = b.pos;
                b.settle_ref_rot = b.rot;
                b.settle_timer = 0.0f;
                continue;
            }
            b.settle_timer += dt;
            if (b.settle_timer >= config_.settle_window) {
                Quat net = b.rot * b.settle_ref_rot.conjugate();
                float half_sin = std::sqrt(net.x * net.x + net.y * net.y + net.z * net.z);
                float net_ang = 2.0f * std::asin(std::min(1.0f, half_sin));
                float net_mov = (b.pos - b.settle_ref_pos).length();
                if (net_mov < 0.03f && net_ang < 0.06f &&
                    b.vel.length() < config_.sleep_linear_threshold * 4.0f &&
                    b.ang_vel.length() < config_.sleep_angular_threshold * 4.0f) {
                    b.sleeping = true;
                    b.vel = {0, 0, 0};
                    b.ang_vel = {0, 0, 0};
                }
                b.settle_timer = -1.0f;
            }
        }
    }

    last_step_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

} // namespace xpbd
