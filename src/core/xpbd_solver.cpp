#include "xpbd_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_set>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint64_t edge_key(uint32_t a, uint32_t b) {
    uint32_t lo = std::min(a, b);
    uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline bool is_finite3(float x, float y, float z) {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

// Exact signed distance from point `p` to collider surface (negative inside, positive outside).
inline float compute_collider_signed_distance(const Collider& col, const Vec3& p) {
    switch (col.type) {
        case ColliderType::PLANE:
            return p.dot(col.pos_a) - col.radius;
        case ColliderType::SPHERE:
            return (p - col.pos_a).length() - col.radius;
        case ColliderType::CAPSULE: {
            Vec3 ab = col.pos_b - col.pos_a;
            float ab_len_sq = ab.length_sq();
            float t = (ab_len_sq > 1e-10f) ? clampf((p - col.pos_a).dot(ab) / ab_len_sq, 0.0f, 1.0f) : 0.0f;
            Vec3 closest = col.pos_a + ab * t;
            return (p - closest).length() - col.radius;
        }
        case ColliderType::BOX: {
            Vec3 local = col.rot.inv_rotate(p - col.pos_a);
            Vec3 q{
                std::abs(local.x) - col.pos_b.x,
                std::abs(local.y) - col.pos_b.y,
                std::abs(local.z) - col.pos_b.z
            };
            Vec3 q_out{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
            float out_d = q_out.length();
            float in_d = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
            return out_d + in_d;
        }
        case ColliderType::ELLIPSOID: {
            Vec3 local = col.rot.inv_rotate(p - col.pos_a);
            Vec3 R{
                std::max(1e-4f, col.pos_b.x),
                std::max(1e-4f, col.pos_b.y),
                std::max(1e-4f, col.pos_b.z)
            };
            Vec3 q{local.x / R.x, local.y / R.y, local.z / R.z};
            float k0 = q.length();
            if (k0 < 1e-6f) return -std::min(R.x, std::min(R.y, R.z));
            Vec3 q2{q.x / R.x, q.y / R.y, q.z / R.z};
            float k1 = q2.length();
            return (k1 > 1e-8f) ? (k0 * (k0 - 1.0f) / k1) : 0.0f;
        }
    }
    return 1e9f;
}

// Analytical collision projection supporting Plane, Sphere, Capsule, Oriented Box (OBB), and Ellipsoid.
// `radius` may be reduced by per-particle rest-pose collider clearance so standing garments don't puff out.
// `col.strength` [0..1] scales the push-out smoothly (0 = ignored, 1 = full push).
// Returns true on contact, writing position correction vector `out_corr` for two-way impulse feedback.
inline bool solve_collider_for_particle(
    const Collider& col,
    float radius,
    float h,
    float& px, float& py, float& pz,
    float prev_x, float prev_y, float prev_z,
    Vec3& out_corr
) {
    const float strength = clampf(col.strength, 0.0f, 1.0f);
    if (strength <= 1e-5f) return false;

    Vec3 p{px, py, pz};
    Vec3 corr{0, 0, 0};
    Vec3 normal{0, 1, 0};
    bool hit = false;

    switch (col.type) {
        case ColliderType::PLANE: {
            float d = p.dot(col.pos_a) - col.radius;
            if (d < radius) {
                normal = col.pos_a;
                corr = normal * (radius - d);
                hit = true;
            }
            break;
        }
        case ColliderType::SPHERE: {
            Vec3 diff = p - col.pos_a;
            float dist_sq = diff.length_sq();
            float min_dist = std::max(0.0f, col.radius + radius);
            if (min_dist > 1e-6f && dist_sq < min_dist * min_dist) {
                float dist = std::sqrt(std::max(dist_sq, 1e-12f));
                normal = (dist > 1e-5f) ? (diff / dist) : Vec3{0, 1, 0};
                corr = normal * (min_dist - dist);
                hit = true;
            }
            break;
        }
        case ColliderType::CAPSULE: {
            Vec3 ab = col.pos_b - col.pos_a;
            float ab_len_sq = ab.length_sq();
            float t = (ab_len_sq > 1e-10f) ? clampf((p - col.pos_a).dot(ab) / ab_len_sq, 0.0f, 1.0f) : 0.0f;
            Vec3 closest = col.pos_a + ab * t;
            Vec3 diff = p - closest;
            float dist_sq = diff.length_sq();
            float min_dist = std::max(0.0f, col.radius + radius);
            if (min_dist > 1e-6f && dist_sq < min_dist * min_dist) {
                float dist = std::sqrt(std::max(dist_sq, 1e-12f));
                normal = (dist > 1e-5f) ? (diff / dist) : Vec3{0, 1, 0};
                corr = normal * (min_dist - dist);
                hit = true;
            }
            break;
        }
        case ColliderType::BOX: {
            // Oriented Bounding Box (OBB): transform particle into box local frame via inverse quaternion
            Vec3 local = col.rot.inv_rotate(p - col.pos_a);
            Vec3 he{
                std::max(0.0f, col.pos_b.x + radius),
                std::max(0.0f, col.pos_b.y + radius),
                std::max(0.0f, col.pos_b.z + radius)
            };
            if (he.x > 1e-6f && he.y > 1e-6f && he.z > 1e-6f &&
                std::abs(local.x) < he.x && std::abs(local.y) < he.y && std::abs(local.z) < he.z) {
                float dx = he.x - std::abs(local.x);
                float dy = he.y - std::abs(local.y);
                float dz = he.z - std::abs(local.z);
                Vec3 local_n{0, 1, 0};
                float pen = 0.0f;
                if (dx <= dy && dx <= dz) {
                    float s = (local.x >= 0.0f) ? 1.0f : -1.0f;
                    local_n = {s, 0.0f, 0.0f};
                    pen = dx;
                } else if (dy <= dx && dy <= dz) {
                    float s = (local.y >= 0.0f) ? 1.0f : -1.0f;
                    local_n = {0.0f, s, 0.0f};
                    pen = dy;
                } else {
                    float s = (local.z >= 0.0f) ? 1.0f : -1.0f;
                    local_n = {0.0f, 0.0f, s};
                    pen = dz;
                }
                normal = col.rot.rotate(local_n);
                corr = normal * pen;
                hit = true;
            }
            break;
        }
        case ColliderType::ELLIPSOID: {
            Vec3 local = col.rot.inv_rotate(p - col.pos_a);
            Vec3 R{
                std::max(1e-4f, col.pos_b.x + radius),
                std::max(1e-4f, col.pos_b.y + radius),
                std::max(1e-4f, col.pos_b.z + radius)
            };
            Vec3 q{local.x / R.x, local.y / R.y, local.z / R.z};
            float q_len_sq = q.length_sq();
            if (q_len_sq < 1.0f) {
                float q_len = std::sqrt(std::max(q_len_sq, 1e-12f));
                Vec3 local_n{0, 1, 0};
                float pen = 0.0f;
                if (q_len > 1e-4f) {
                    Vec3 grad{q.x / R.x, q.y / R.y, q.z / R.z};
                    local_n = grad.normalized();
                    Vec3 p_surf = local * (1.0f / q_len);
                    pen = std::max(0.0f, (p_surf - local).dot(local_n));
                } else {
                    if (R.x <= R.y && R.x <= R.z) { local_n = {1.0f, 0.0f, 0.0f}; pen = R.x; }
                    else if (R.y <= R.x && R.y <= R.z) { local_n = {0.0f, 1.0f, 0.0f}; pen = R.y; }
                    else { local_n = {0.0f, 0.0f, 1.0f}; pen = R.z; }
                }
                normal = col.rot.rotate(local_n);
                corr = normal * pen;
                hit = true;
            }
            break;
        }
    }

    if (hit) {
        corr *= strength;
        p += corr;
        // Position-based Coulomb friction relative to moving collider surface velocity
        if (col.friction > 0.0f) {
            Vec3 disp = (p - Vec3{prev_x, prev_y, prev_z}) - col.velocity * h;
            float dn = disp.dot(normal);
            Vec3 tang = disp - normal * dn;
            float tang_len = tang.length();
            float pen = corr.length();
            if (tang_len > 1e-8f) {
                float max_frict = col.friction * pen;
                if (tang_len <= max_frict) {
                    p -= tang;
                } else {
                    p -= tang * (max_frict / tang_len);
                }
            }
        }
        px = p.x;
        py = p.y;
        pz = p.z;
        out_corr = corr;
        return true;
    }
    return false;
}

} // namespace

XPBDSolver::XPBDSolver(JobSystem* shared_jobs) : jobs_(shared_jobs) {
    if (!jobs_) {
        owned_jobs_ = std::make_unique<JobSystem>();
        jobs_ = owned_jobs_.get();
    }
}

void XPBDSolver::clear() {
    particles_.clear();
    dist_constraints_.clear();
    bend_constraints_.clear();
    vol_constraints_.clear();
    neohookean_constraints_.clear();
    pins_.clear();
    skinned_tethers_.clear();
    dist_batches_.clear();
    bend_batches_.clear();
    vol_batches_.clear();
    neohookean_batches_.clear();
    triangles_.clear();
    triangle_active_.clear();
    collider_feedback_.clear();
    particle_rest_clearance_.clear();
    particle_originally_pinned_.clear();
    particle_pin_strength_.clear();
    pin_state_initialized_ = false;
    pin_state_dirty_ = true;
    rest_enclosed_volume_ = 0.0f;
    pressure_volume_sign_ = 1.0f;
    effective_pressure_factor_ = config_.pressure_factor;
    pressure_lambda_ = 0.0f;
    batches_dirty_ = true;
    topology_dirty_ = false;
    broken_count_.store(0, std::memory_order_relaxed);
    sanitized_nan_count_.store(0, std::memory_order_relaxed);
}

void XPBDSolver::add_distance_constraint(
    uint32_t i0, uint32_t i1, float compliance, float break_strain, float rest_len_override
) {
    if (i0 == i1 || i0 >= particles_.count || i1 >= particles_.count) return;
    float rest = (rest_len_override >= 0.0f)
        ? rest_len_override
        : (particles_.get_pos(i0) - particles_.get_pos(i1)).length();
    if (!std::isfinite(rest) || rest < 1e-6f) return;

    DistanceConstraint c;
    c.i0 = i0;
    c.i1 = i1;
    c.rest_length = rest;
    c.compliance = std::max(0.0f, compliance);
    c.break_strain = std::max(0.0f, break_strain);
    c.active = 1;
    dist_constraints_.push_back(c);
    batches_dirty_ = true;
}

void XPBDSolver::add_bending_constraint(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, float compliance) {
    if (i0 >= particles_.count || i1 >= particles_.count ||
        i2 >= particles_.count || i3 >= particles_.count) return;
    if (i2 == i3) return;

    Vec3 p0 = particles_.get_pos(i0);
    Vec3 p1 = particles_.get_pos(i1);
    Vec3 p2 = particles_.get_pos(i2);
    Vec3 p3 = particles_.get_pos(i3);

    Vec3 n1 = (p1 - p0).cross(p2 - p0).normalized();
    Vec3 n2 = (p1 - p0).cross(p3 - p0).normalized();
    float d = clampf(n1.dot(n2), -1.0f, 1.0f);
    float rest_dist = (p2 - p3).length();
    if (!std::isfinite(rest_dist) || rest_dist < 1e-6f) return;

    BendingConstraint b;
    b.i0 = i0;
    b.i1 = i1;
    b.i2 = i2;
    b.i3 = i3;
    b.rest_angle = std::acos(d);
    b.rest_distance = rest_dist;
    b.compliance = std::max(0.0f, compliance);
    b.active = 1;
    bend_constraints_.push_back(b);
    batches_dirty_ = true;
}

void XPBDSolver::add_volume_constraint(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, float compliance) {
    if (i0 >= particles_.count || i1 >= particles_.count ||
        i2 >= particles_.count || i3 >= particles_.count) return;

    Vec3 p0 = particles_.get_pos(i0);
    Vec3 p1 = particles_.get_pos(i1);
    Vec3 p2 = particles_.get_pos(i2);
    Vec3 p3 = particles_.get_pos(i3);

    float vol = (p1 - p0).cross(p2 - p0).dot(p3 - p0) / 6.0f;
    if (!std::isfinite(vol) || std::abs(vol) < 1e-9f) return;

    VolumeConstraint v;
    v.i0 = i0;
    v.i1 = i1;
    v.i2 = i2;
    v.i3 = i3;
    v.rest_volume = vol;
    v.compliance = std::max(0.0f, compliance);
    v.active = 1;
    vol_constraints_.push_back(v);
    batches_dirty_ = true;
}

void XPBDSolver::add_neohookean_constraint(
    uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
    float youngs_modulus, float poisson_ratio,
    float plastic_yield, float plastic_rate
) {
    if (i0 >= particles_.count || i1 >= particles_.count ||
        i2 >= particles_.count || i3 >= particles_.count) return;

    Vec3 p0 = particles_.get_pos(i0);
    Vec3 p1 = particles_.get_pos(i1);
    Vec3 p2 = particles_.get_pos(i2);
    Vec3 p3 = particles_.get_pos(i3);

    Vec3 d1 = p1 - p0;
    Vec3 d2 = p2 - p0;
    Vec3 d3 = p3 - p0;
    float det = d1.cross(d2).dot(d3);
    if (!std::isfinite(det) || std::abs(det) < 1e-9f) return;
    if (det < 0.0f) {
        std::swap(i1, i2);
        std::swap(d1, d2);
        det = -det;
    }

    // Invert 3x3 column-major rest shape matrix D_m = [d1 d2 d3]
    // Rows of D_m^{-1} are (d2 x d3)/det, (d3 x d1)/det, (d1 x d2)/det
    const float inv_det = 1.0f / det;
    Vec3 r0 = d2.cross(d3) * inv_det;
    Vec3 r1 = d3.cross(d1) * inv_det;
    Vec3 r2 = d1.cross(d2) * inv_det;

    const float E = std::max(10.0f, youngs_modulus);
    const float nu = clampf(poisson_ratio, 0.01f, 0.495f);
    const float mu = E / (2.0f * (1.0f + nu));
    const float lam = (E * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
    const float v0 = det / 6.0f;

    NeoHookeanConstraint nh;
    nh.i0 = i0; nh.i1 = i1; nh.i2 = i2; nh.i3 = i3;
    // Column-major storage: col c at [c*3 + row]
    nh.inv_dm[0] = r0.x; nh.inv_dm[1] = r1.x; nh.inv_dm[2] = r2.x;
    nh.inv_dm[3] = r0.y; nh.inv_dm[4] = r1.y; nh.inv_dm[5] = r2.y;
    nh.inv_dm[6] = r0.z; nh.inv_dm[7] = r1.z; nh.inv_dm[8] = r2.z;
    nh.rest_volume = v0;
    nh.lambda_compliance = 1.0f / std::max(lam * v0, 1e-6f);
    nh.mu_compliance = 1.0f / std::max(mu * v0, 1e-6f);
    nh.gamma = 1.0f + mu / std::max(lam, 1e-6f);
    nh.plastic_yield = std::max(0.0f, plastic_yield);
    nh.plastic_rate = std::max(0.0f, plastic_rate);
    nh.active = 1;
    neohookean_constraints_.push_back(nh);
    batches_dirty_ = true;
}

float XPBDSolver::current_enclosed_volume() const {
    if (triangles_.empty() || particles_.count == 0) return 0.0f;
    // Subtract centroid for translation invariance & float32 precision
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (uint32_t i = 0; i < particles_.count; ++i) {
        cx += particles_.pos_x[i];
        cy += particles_.pos_y[i];
        cz += particles_.pos_z[i];
    }
    const float inv_n = 1.0f / static_cast<float>(particles_.count);
    Vec3 c{static_cast<float>(cx) * inv_n, static_cast<float>(cy) * inv_n, static_cast<float>(cz) * inv_n};

    const uint32_t tri_count = static_cast<uint32_t>(triangles_.size() / 3);
    const bool has_active = (triangle_active_.size() == tri_count);
    double sum6 = 0.0;
    for (uint32_t t = 0; t < tri_count; ++t) {
        if (has_active && !triangle_active_[t]) continue;
        Vec3 q0 = particles_.get_pos(triangles_[t * 3 + 0]) - c;
        Vec3 q1 = particles_.get_pos(triangles_[t * 3 + 1]) - c;
        Vec3 q2 = particles_.get_pos(triangles_[t * 3 + 2]) - c;
        // Godot CW outward winding: (q2 x q1) . q0 > 0
        sum6 += static_cast<double>(q2.cross(q1).dot(q0));
    }
    return static_cast<float>(sum6 / 6.0) * pressure_volume_sign_;
}

void XPBDSolver::recompute_rest_enclosed_volume() {
    pressure_volume_sign_ = 1.0f;
    float signed_vol = current_enclosed_volume();
    if (signed_vol < 0.0f) {
        pressure_volume_sign_ = -1.0f;
        signed_vol = -signed_vol;
    }
    rest_enclosed_volume_ = signed_vol;
    effective_pressure_factor_ = config_.pressure_factor;
}

void XPBDSolver::add_pin_constraint(uint32_t particle, const Vec3& target, float compliance) {
    if (particle >= particles_.count) return;
    pins_.push_back({particle, target, std::max(0.0f, compliance)});
}

void XPBDSolver::update_pin_target(uint32_t pin_index, const Vec3& target) {
    if (pin_index < pins_.size() && target.is_finite()) {
        pins_[pin_index].target = target;
    }
}

void XPBDSolver::set_skinned_tethers(std::vector<SkinnedTetherConstraint> tethers) {
    skinned_tethers_ = std::move(tethers);
    // Preserve any explicit per-tether rest collider clearance into particle_rest_clearance_
    bool has_any = false;
    for (const auto& t : skinned_tethers_) {
        if (t.rest_collider_clearance > 0.0f) { has_any = true; break; }
    }
    if (has_any) {
        particle_rest_clearance_.assign(particles_.count, 0.0f);
        for (const auto& t : skinned_tethers_) {
            if (t.particle < particles_.count) {
                particle_rest_clearance_[t.particle] = std::max(0.0f, t.rest_collider_clearance);
            }
        }
    }
}

void XPBDSolver::capture_rest_collider_clearance(const std::vector<Collider>& rest_colliders, float extra_margin) {
    const uint32_t pcount = particles_.count;
    particle_rest_clearance_.assign(pcount, 0.0f);
    if (pcount == 0 || rest_colliders.empty()) {
        for (auto& t : skinned_tethers_) t.rest_collider_clearance = 0.0f;
        return;
    }

    const float margin = config_.particle_radius + std::max(0.0f, extra_margin);
    for (uint32_t i = 0; i < pcount; ++i) {
        Vec3 rp = particles_.get_pos(i);
        float max_overlap = 0.0f;
        for (const auto& col : rest_colliders) {
            if (col.type == ColliderType::PLANE) continue; // Never ignore floor/ground planes!
            float sdf = compute_collider_signed_distance(col, rp);
            if (sdf < margin) {
                max_overlap = std::max(max_overlap, margin - sdf);
            }
        }
        particle_rest_clearance_[i] = max_overlap;
    }

    for (auto& t : skinned_tethers_) {
        if (t.particle < pcount) {
            t.rest_collider_clearance = particle_rest_clearance_[t.particle];
        }
    }
}

void XPBDSolver::apply_standing_collider_scaling(
    const std::vector<Collider>& src,
    float standing_scale,
    float speed_threshold,
    std::vector<Collider>& out
) {
    out = src;
    const float sc = clampf(standing_scale, 0.0f, 1.0f);
    if (sc >= 0.999f || speed_threshold <= 1e-5f) return;

    for (auto& col : out) {
        if (col.type == ColliderType::PLANE) continue;
        float speed = col.velocity.length();
        float move_t = clampf(speed / speed_threshold, 0.0f, 1.0f);
        float eff_scale = sc + (1.0f - sc) * move_t;
        if (col.type == ColliderType::BOX || col.type == ColliderType::ELLIPSOID) {
            col.pos_b *= eff_scale;
            col.prev_pos_b *= eff_scale;
        } else {
            col.radius *= eff_scale;
        }
    }
}

void XPBDSolver::update_skinned_target(uint32_t tether_idx, const Vec3& target_pos, const Vec3& target_normal) {
    if (tether_idx >= skinned_tethers_.size() || !target_pos.is_finite()) return;
    auto& t = skinned_tethers_[tether_idx];
    if (t.has_prev) {
        t.prev_target_pos = t.target_pos;
    } else {
        t.prev_target_pos = target_pos;
        t.has_prev = true;
    }
    t.target_pos = target_pos;
    if (target_normal.is_finite() && target_normal.length_sq() > 1e-8f) {
        t.target_normal = target_normal.normalized();
    }
}

void XPBDSolver::teleport_offset(const Vec3& delta) {
    if (!delta.is_finite()) return;
    for (uint32_t i = 0; i < particles_.count; ++i) {
        particles_.pos_x[i] += delta.x;
        particles_.pos_y[i] += delta.y;
        particles_.pos_z[i] += delta.z;
        particles_.prev_x[i] = particles_.pos_x[i];
        particles_.prev_y[i] = particles_.pos_y[i];
        particles_.prev_z[i] = particles_.pos_z[i];
        particles_.vel_x[i] = 0.0f;
        particles_.vel_y[i] = 0.0f;
        particles_.vel_z[i] = 0.0f;
    }
    for (auto& t : skinned_tethers_) {
        t.target_pos += delta;
        t.prev_target_pos = t.target_pos;
    }
    for (auto& p : pins_) {
        p.target += delta;
    }
}

void XPBDSolver::apply_motion_carry(const Vec3& pivot, const Vec3& delta_pos, const Quat& delta_rot) {
    if (!pivot.is_finite() || !delta_pos.is_finite() || !delta_rot.is_finite()) return;
    ensure_pin_state_synced();
    const Quat q = delta_rot.normalized();
    const uint32_t n = particles_.count;
    for (uint32_t i = 0; i < n; ++i) {
        if (particles_.inv_mass[i] <= 0.0f) continue;
        Vec3 p = particles_.get_pos(i);
        Vec3 p_new = pivot + delta_pos + q.rotate(p - pivot);
        Vec3 prev = particles_.get_prev(i);
        Vec3 prev_new = pivot + delta_pos + q.rotate(prev - pivot);
        Vec3 v = particles_.get_vel(i);
        particles_.set_pos(i, p_new);
        particles_.set_prev(i, prev_new);
        particles_.set_vel(i, q.rotate(v));
    }
}

void XPBDSolver::set_pin_strength(float strength) {
    config_.pin_strength = clampf(strength, 0.0f, 1.0f);
    pin_state_dirty_ = true;
}

void XPBDSolver::set_particle_pin_strength(uint32_t particle, float strength) {
    if (particle >= particles_.count) return;
    if (!pin_state_initialized_ || particle_pin_strength_.size() != particles_.count) {
        ensure_pin_state_synced();
    }
    particle_pin_strength_[particle] = (strength < 0.0f) ? -1.0f : clampf(strength, 0.0f, 1.0f);
    pin_state_dirty_ = true;
}

float XPBDSolver::get_particle_pin_strength(uint32_t particle) const {
    if (particle >= particles_.count) return config_.pin_strength;
    if (particle < particle_pin_strength_.size() && particle_pin_strength_[particle] >= 0.0f) {
        return particle_pin_strength_[particle];
    }
    return config_.pin_strength;
}

void XPBDSolver::ensure_pin_state_synced() {
    const uint32_t n = particles_.count;
    if (n == 0) return;

    if (!pin_state_initialized_ || particle_originally_pinned_.size() != n) {
        particle_originally_pinned_.assign(n, 0);
        particle_pin_strength_.assign(n, -1.0f);
        for (uint32_t i = 0; i < n; ++i) {
            if (particles_.inv_mass[i] <= 0.0f) {
                particle_originally_pinned_[i] = 1;
            }
        }
        for (const auto& pin : pins_) {
            if (pin.particle < n) particle_originally_pinned_[pin.particle] = 1;
        }
        for (const auto& t : skinned_tethers_) {
            if (t.particle < n && t.max_distance == 0.0f) {
                particle_originally_pinned_[t.particle] = 1;
            }
        }
        pin_state_initialized_ = true;
        pin_state_dirty_ = true;
    }

    if (!pin_state_dirty_) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (!particle_originally_pinned_[i]) continue;
        float s = (particle_pin_strength_[i] >= 0.0f) ? particle_pin_strength_[i] : config_.pin_strength;
        particles_.inv_mass[i] = (s >= 0.999f) ? 0.0f : std::max(0.05f, 1.0f - s);
    }
    pin_state_dirty_ = false;
}

void XPBDSolver::snap_to_skinned_targets() {
    for (auto& t : skinned_tethers_) {
        if (t.particle < particles_.count) {
            particles_.set_pos(t.particle, t.target_pos);
            particles_.set_prev(t.particle, t.target_pos);
            particles_.set_vel(t.particle, {0, 0, 0});
            t.prev_target_pos = t.target_pos;
        }
    }
}

void XPBDSolver::set_triangles(std::vector<uint32_t> indices) {
    triangles_ = std::move(indices);
    triangle_active_.assign(triangles_.size() / 3, 1u);
}

void XPBDSolver::build_color_batches() {
    dist_batches_ = color_distance_constraints(dist_constraints_, particles_.count);
    // 2-vertex coloring in opposite-edge mode cuts cloth bending batches ~3x!
    bend_batches_ = color_bending_constraints(bend_constraints_, particles_.count, !config_.use_dihedral_bending);
    vol_batches_ = color_volume_constraints(vol_constraints_, particles_.count);
    neohookean_batches_ = color_neohookean_constraints(neohookean_constraints_, particles_.count);
    last_colored_dihedral_ = config_.use_dihedral_bending;
    batches_dirty_ = false;
}

void XPBDSolver::set_colliders(const std::vector<Collider>& colliders) {
    colliders_ = colliders;
}

void XPBDSolver::apply_radial_impulse(const Vec3& center, float radius, float strength) {
    if (radius <= 1e-5f || particles_.count == 0 || !center.is_finite() || !std::isfinite(strength)) return;
    const float r2 = radius * radius;
    const float max_v = config_.max_velocity;
    const float max_v2 = max_v * max_v;

    jobs_->parallel_for(particles_.count, 1024, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            if (particles_.inv_mass[i] <= 0.0f) continue;
            Vec3 d = particles_.get_pos(i) - center;
            float d2 = d.length_sq();
            if (d2 < r2 && d2 > 1e-10f) {
                float dist = std::sqrt(d2);
                float falloff = 1.0f - dist / radius;
                Vec3 imp = (d / dist) * (strength * falloff * particles_.inv_mass[i]);
                float vx = particles_.vel_x[i] + imp.x;
                float vy = particles_.vel_y[i] + imp.y;
                float vz = particles_.vel_z[i] + imp.z;
                float v2 = vx * vx + vy * vy + vz * vz;
                if (v2 > max_v2) {
                    float s = max_v / std::sqrt(v2);
                    vx *= s; vy *= s; vz *= s;
                }
                particles_.vel_x[i] = vx;
                particles_.vel_y[i] = vy;
                particles_.vel_z[i] = vz;
            }
        }
    });
}

uint32_t XPBDSolver::tear_constraints_in_sphere(const Vec3& center, float radius) {
    if (radius <= 1e-5f || !center.is_finite()) return 0;
    const float r2 = radius * radius;
    uint32_t torn = 0;

    for (auto& c : dist_constraints_) {
        if (!c.active) continue;
        Vec3 mid = (particles_.get_pos(c.i0) + particles_.get_pos(c.i1)) * 0.5f;
        if ((mid - center).length_sq() <= r2) {
            c.active = 0;
            torn++;
        }
    }
    for (auto& b : bend_constraints_) {
        if (!b.active) continue;
        Vec3 mid = (particles_.get_pos(b.i0) + particles_.get_pos(b.i1)) * 0.5f;
        if ((mid - center).length_sq() <= r2) {
            b.active = 0;
        }
    }
    if (torn > 0) {
        broken_count_.fetch_add(torn, std::memory_order_relaxed);
        prune_broken_triangles();
        topology_dirty_ = true;
    }
    return torn;
}

uint32_t XPBDSolver::tear_constraints_along_segment(const Vec3& seg_a, const Vec3& seg_b, float radius) {
    if (radius <= 1e-5f || !seg_a.is_finite() || !seg_b.is_finite()) return 0;
    const float r2 = radius * radius;
    const Vec3 ab = seg_b - seg_a;
    const float ab2 = ab.length_sq();
    uint32_t torn = 0;

    auto dist_sq_to_seg = [&](const Vec3& p) -> float {
        float t = (ab2 > 1e-10f) ? clampf((p - seg_a).dot(ab) / ab2, 0.0f, 1.0f) : 0.0f;
        Vec3 closest = seg_a + ab * t;
        return (p - closest).length_sq();
    };

    for (auto& c : dist_constraints_) {
        if (!c.active) continue;
        Vec3 mid = (particles_.get_pos(c.i0) + particles_.get_pos(c.i1)) * 0.5f;
        if (dist_sq_to_seg(mid) <= r2) {
            c.active = 0;
            torn++;
        }
    }
    if (torn > 0) {
        broken_count_.fetch_add(torn, std::memory_order_relaxed);
        prune_broken_triangles();
        topology_dirty_ = true;
    }
    return torn;
}

bool XPBDSolver::consume_topology_dirty() {
    bool d = topology_dirty_;
    topology_dirty_ = false;
    return d;
}

AABB XPBDSolver::compute_aabb() const {
    AABB box;
    for (uint32_t i = 0; i < particles_.count; ++i) {
        box.expand({particles_.pos_x[i], particles_.pos_y[i], particles_.pos_z[i]});
    }
    return box;
}

void XPBDSolver::step(float dt) {
    auto t_total = Clock::now();
    stats_ = {};
    stats_.active_particles = particles_.count;
    stats_.worker_threads = jobs_->thread_count();

    if (particles_.count == 0 || !std::isfinite(dt) || dt <= 1e-6f) return;
    if (batches_dirty_ || last_colored_dihedral_ != config_.use_dihedral_bending) {
        build_color_batches();
    }

    // Clamp dt and scale substeps up if a frame hitch occurs (numeric stability under dt spikes!)
    dt = clampf(dt, 1e-5f, 1.0f / 20.0f);
    uint32_t substeps = std::max(1u, config_.substeps);
    if (dt > 1.0f / 45.0f) {
        substeps = std::min(16u, static_cast<uint32_t>(std::ceil(substeps * (dt * 60.0f))));
    }
    const float h = dt / static_cast<float>(substeps);

    // Prepare two-way impulse feedback slots for colliders with body_instance_id != 0
    collider_feedback_.clear();
    if (!colliders_.empty()) {
        collider_feedback_.resize(colliders_.size());
        for (size_t i = 0; i < colliders_.size(); ++i) {
            collider_feedback_[i].body_instance_id = colliders_[i].body_instance_id;
        }
    }

    uint32_t broken_before = broken_count_.load(std::memory_order_relaxed);
    sanitized_nan_count_.store(0, std::memory_order_relaxed);

    // Pre-step NaN/Inf firewall: quarantine any externally corrupted particles BEFORE they enter constraints!
    {
        uint32_t pre_nan = 0;
        for (uint32_t i = 0; i < particles_.count; ++i) {
            if (!is_finite3(particles_.pos_x[i], particles_.pos_y[i], particles_.pos_z[i])) {
                bool prev_ok = is_finite3(particles_.prev_x[i], particles_.prev_y[i], particles_.prev_z[i]);
                particles_.pos_x[i] = prev_ok ? particles_.prev_x[i] : particles_.rest_x[i];
                particles_.pos_y[i] = prev_ok ? particles_.prev_y[i] : particles_.rest_y[i];
                particles_.pos_z[i] = prev_ok ? particles_.prev_z[i] : particles_.rest_z[i];
                particles_.vel_x[i] = particles_.vel_y[i] = particles_.vel_z[i] = 0.0f;
                pre_nan++;
            }
            if (!is_finite3(particles_.vel_x[i], particles_.vel_y[i], particles_.vel_z[i])) {
                particles_.vel_x[i] = particles_.vel_y[i] = particles_.vel_z[i] = 0.0f;
                pre_nan++;
            }
        }
        if (pre_nan > 0) sanitized_nan_count_.fetch_add(pre_nan, std::memory_order_relaxed);
    }

    // Handle pressure decay when a closed inflatable soft body has been punctured
    if (config_.enable_pressure) {
        if (rest_enclosed_volume_ <= 1e-8f && !triangles_.empty()) {
            recompute_rest_enclosed_volume();
        }
        uint32_t broken_now = broken_count_.load(std::memory_order_relaxed);
        if (config_.deflate_on_puncture && broken_now > 0) {
            effective_pressure_factor_ = std::max(0.0f, effective_pressure_factor_ - config_.deflate_rate * dt);
        } else {
            effective_pressure_factor_ = config_.pressure_factor;
        }
    }

    ensure_pin_state_synced();

    for (uint32_t s = 0; s < substeps; ++s) {
        const float substep_alpha = static_cast<float>(s + 1) / static_cast<float>(substeps);

        auto t0 = Clock::now();
        substep_predict(h);
        if (!triangles_.empty() && (config_.wind_drag > 0.0f || config_.wind_lift > 0.0f) &&
            config_.wind_velocity.length_sq() > 1e-8f) {
            substep_apply_aerodynamics(h);
        }
        stats_.predict_ms += ms_since(t0);

        auto t1 = Clock::now();
        if (!skinned_tethers_.empty()) {
            substep_solve_skinned_pins(substep_alpha);
        }
        substep_solve_constraints(h);
        if (!skinned_tethers_.empty()) {
            substep_solve_skinned_tethers(substep_alpha);
        }
        stats_.constraints_ms += ms_since(t1);

        auto t2 = Clock::now();
        substep_solve_collisions(substep_alpha, h);
        if (config_.enable_self_collision && particles_.count > 1) {
            substep_solve_self_collisions();
        }
        substep_apply_soft_pins(substep_alpha, substeps);
        stats_.collision_ms += ms_since(t2);

        auto t3 = Clock::now();
        substep_integrate(h);
        stats_.integrate_ms += ms_since(t3);
    }

    uint32_t broken_after = broken_count_.load(std::memory_order_relaxed);
    if (broken_after > broken_before) {
        prune_broken_triangles();
        topology_dirty_ = true;
    }

    // Compact feedback array to only dynamic bodies that actually received impulses
    std::vector<ColliderImpulseFeedback> active_fb;
    for (const auto& fb : collider_feedback_) {
        if (fb.body_instance_id != 0 && fb.hit_count > 0 && fb.impulse.is_finite()) {
            ColliderImpulseFeedback out = fb;
            out.local_point = fb.local_point / static_cast<float>(fb.hit_count);
            active_fb.push_back(out);
        }
    }
    collider_feedback_.swap(active_fb);

    stats_.active_constraints = static_cast<uint32_t>(
        dist_constraints_.size() + bend_constraints_.size() + vol_constraints_.size()
    );
    stats_.broken_constraints = broken_after;
    stats_.sanitized_nan_count = sanitized_nan_count_.load(std::memory_order_relaxed);
    stats_.total_ms = ms_since(t_total);
}

void XPBDSolver::substep_predict(float h) {
    const float gx = config_.gravity.x * h;
    const float gy = config_.gravity.y * h;
    const float gz = config_.gravity.z * h;
    const float damp = clampf(1.0f - config_.linear_damping * h, 0.0f, 1.0f);

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    float* __restrict ox = particles_.prev_x.data();
    float* __restrict oy = particles_.prev_y.data();
    float* __restrict oz = particles_.prev_z.data();
    float* __restrict vx = particles_.vel_x.data();
    float* __restrict vy = particles_.vel_y.data();
    float* __restrict vz = particles_.vel_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();

    jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
        uint32_t i = begin;
#if defined(__AVX2__)
        const __m256 vgx = _mm256_set1_ps(gx);
        const __m256 vgy = _mm256_set1_ps(gy);
        const __m256 vgz = _mm256_set1_ps(gz);
        const __m256 vdamp = _mm256_set1_ps(damp);
        const __m256 vh = _mm256_set1_ps(h);
        const __m256 vzero = _mm256_setzero_ps();

        for (; i + 8 <= end; i += 8) {
            __m256 mpx = _mm256_loadu_ps(px + i);
            __m256 mpy = _mm256_loadu_ps(py + i);
            __m256 mpz = _mm256_loadu_ps(pz + i);
            _mm256_storeu_ps(ox + i, mpx);
            _mm256_storeu_ps(oy + i, mpy);
            _mm256_storeu_ps(oz + i, mpz);

            __m256 mask = _mm256_cmp_ps(_mm256_loadu_ps(inv_m + i), vzero, _CMP_GT_OQ);
            __m256 mvx = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(vx + i), vgx), vdamp);
            __m256 mvy = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(vy + i), vgy), vdamp);
            __m256 mvz = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(vz + i), vgz), vdamp);

            mvx = _mm256_and_ps(mvx, mask);
            mvy = _mm256_and_ps(mvy, mask);
            mvz = _mm256_and_ps(mvz, mask);

            _mm256_storeu_ps(vx + i, mvx);
            _mm256_storeu_ps(vy + i, mvy);
            _mm256_storeu_ps(vz + i, mvz);

            _mm256_storeu_ps(px + i, _mm256_fmadd_ps(mvx, vh, mpx));
            _mm256_storeu_ps(py + i, _mm256_fmadd_ps(mvy, vh, mpy));
            _mm256_storeu_ps(pz + i, _mm256_fmadd_ps(mvz, vh, mpz));
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vgx = vdupq_n_f32(gx);
        const float32x4_t vgy = vdupq_n_f32(gy);
        const float32x4_t vgz = vdupq_n_f32(gz);
        const float32x4_t vdamp = vdupq_n_f32(damp);
        const float32x4_t vh = vdupq_n_f32(h);
        const float32x4_t vzero = vdupq_n_f32(0.0f);

        for (; i + 4 <= end; i += 4) {
            float32x4_t mpx = vld1q_f32(px + i);
            float32x4_t mpy = vld1q_f32(py + i);
            float32x4_t mpz = vld1q_f32(pz + i);
            vst1q_f32(ox + i, mpx);
            vst1q_f32(oy + i, mpy);
            vst1q_f32(oz + i, mpz);

            uint32x4_t mask = vcgtq_f32(vld1q_f32(inv_m + i), vzero);
            float32x4_t mvx = vmulq_f32(vaddq_f32(vld1q_f32(vx + i), vgx), vdamp);
            float32x4_t mvy = vmulq_f32(vaddq_f32(vld1q_f32(vy + i), vgy), vdamp);
            float32x4_t mvz = vmulq_f32(vaddq_f32(vld1q_f32(vz + i), vgz), vdamp);

            mvx = vbslq_f32(mask, mvx, vzero);
            mvy = vbslq_f32(mask, mvy, vzero);
            mvz = vbslq_f32(mask, mvz, vzero);

            vst1q_f32(vx + i, mvx);
            vst1q_f32(vy + i, mvy);
            vst1q_f32(vz + i, mvz);

            vst1q_f32(px + i, vmlaq_f32(mpx, mvx, vh));
            vst1q_f32(py + i, vmlaq_f32(mpy, mvy, vh));
            vst1q_f32(pz + i, vmlaq_f32(mpz, mvz, vh));
        }
#endif
        for (; i < end; ++i) {
            ox[i] = px[i];
            oy[i] = py[i];
            oz[i] = pz[i];
            if (inv_m[i] <= 0.0f) continue;

            float nvx = (vx[i] + gx) * damp;
            float nvy = (vy[i] + gy) * damp;
            float nvz = (vz[i] + gz) * damp;
            vx[i] = nvx;
            vy[i] = nvy;
            vz[i] = nvz;

            px[i] += nvx * h;
            py[i] += nvy * h;
            pz[i] += nvz * h;
        }
    });
}

void XPBDSolver::substep_apply_aerodynamics(float h) {
    const uint32_t tri_count = static_cast<uint32_t>(triangles_.size() / 3);
    const Vec3 wind = config_.wind_velocity;
    const float k_drag = config_.wind_drag;
    const float k_lift = config_.wind_lift;
    const float h2 = h * h;
    const float max_aero_disp = config_.max_correction * 0.25f;

    for (uint32_t t = 0; t < tri_count; ++t) {
        if (t < triangle_active_.size() && !triangle_active_[t]) continue;
        uint32_t i0 = triangles_[t * 3 + 0];
        uint32_t i1 = triangles_[t * 3 + 1];
        uint32_t i2 = triangles_[t * 3 + 2];

        Vec3 p0 = particles_.get_pos(i0);
        Vec3 p1 = particles_.get_pos(i1);
        Vec3 p2 = particles_.get_pos(i2);

        Vec3 v_tri = (particles_.get_vel(i0) + particles_.get_vel(i1) + particles_.get_vel(i2)) * (1.0f / 3.0f);
        Vec3 v_rel = wind - v_tri;
        float speed = std::min(v_rel.length(), config_.max_velocity);
        if (speed < 1e-4f) continue;

        Vec3 cross_e = (p1 - p0).cross(p2 - p0);
        float area2 = cross_e.length();
        if (area2 < 1e-7f) continue;
        Vec3 n = cross_e / area2;
        float area = 0.5f * area2;

        float vn = v_rel.dot(n);
        Vec3 disp = (n * (vn * k_lift) + v_rel * (std::abs(vn) * k_drag)) * (area * speed * (1.0f / 3.0f) * h2);
        float dlen = disp.length();
        if (dlen > max_aero_disp) disp *= (max_aero_disp / dlen);

        auto apply_v = [&](uint32_t idx) {
            float w = particles_.inv_mass[idx];
            if (w > 0.0f) {
                particles_.pos_x[idx] += disp.x * w;
                particles_.pos_y[idx] += disp.y * w;
                particles_.pos_z[idx] += disp.z * w;
            }
        };
        apply_v(i0);
        apply_v(i1);
        apply_v(i2);
    }
}

void XPBDSolver::substep_solve_constraints(float h) {
    const float inv_h2 = 1.0f / (h * h);

    for (auto& c : dist_constraints_) c.lambda = 0.0f;
    for (auto& b : bend_constraints_) b.lambda = 0.0f;
    for (auto& v : vol_constraints_) v.lambda = 0.0f;
    for (auto& nh : neohookean_constraints_) { nh.lambda_h = 0.0f; nh.lambda_d = 0.0f; }
    pressure_lambda_ = 0.0f;

    const uint32_t iters = std::max(1u, config_.iterations);
    for (uint32_t it = 0; it < iters; ++it) {
        substep_solve_pins(inv_h2);

        for (const auto& batch : dist_batches_) {
            substep_solve_distance_batch(batch, h, inv_h2);
        }
        for (const auto& batch : bend_batches_) {
            substep_solve_bending_batch(batch, h, inv_h2);
        }
        for (const auto& batch : vol_batches_) {
            substep_solve_volume_batch(batch, inv_h2);
        }
        for (const auto& batch : neohookean_batches_) {
            substep_solve_neohookean_batch(batch, h, inv_h2);
        }
        if (config_.enable_pressure && rest_enclosed_volume_ > 1e-8f && effective_pressure_factor_ > 1e-4f) {
            substep_solve_pressure(inv_h2);
        }
    }
}

void XPBDSolver::substep_solve_pins(float inv_h2) {
    for (const auto& pin : pins_) {
        uint32_t i = pin.particle;
        if (i >= particles_.count) continue;
        float s = get_particle_pin_strength(i);
        if (s < 0.999f) continue; // Loosened pins are pulled post-collision in substep_apply_soft_pins()
        float w = particles_.inv_mass[i];
        if (w <= 0.0f || pin.compliance <= 0.0f) {
            particles_.set_pos(i, pin.target);
        } else {
            float alpha_tilde = pin.compliance * inv_h2;
            Vec3 p = particles_.get_pos(i);
            Vec3 diff = p - pin.target;
            float scale = w / (w + alpha_tilde);
            particles_.set_pos(i, p - diff * scale);
        }
    }
}

void XPBDSolver::substep_solve_skinned_pins(float substep_alpha) {
    const uint32_t count = static_cast<uint32_t>(skinned_tethers_.size());
    if (count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    const SkinnedTetherConstraint* tethers = skinned_tethers_.data();
    const uint32_t pcount = particles_.count;
    const float* __restrict pstr = (particle_pin_strength_.size() == pcount) ? particle_pin_strength_.data() : nullptr;
    const float global_s = config_.pin_strength;

    jobs_->parallel_for(count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            const SkinnedTetherConstraint& t = tethers[k];
            const uint32_t i = t.particle;
            if (i >= pcount) continue;
            if (t.max_distance == 0.0f || inv_m[i] <= 0.0f) {
                float s = (pstr && pstr[i] >= 0.0f) ? pstr[i] : global_s;
                if (s < 0.999f) continue; // Loosened pins settle after collisions in substep_apply_soft_pins()
                Vec3 target = t.has_prev
                    ? lerp_vec3(t.prev_target_pos, t.target_pos, substep_alpha)
                    : t.target_pos;
                px[i] = target.x;
                py[i] = target.y;
                pz[i] = target.z;
            }
        }
    });
}

void XPBDSolver::substep_solve_skinned_tethers(float substep_alpha) {
    const uint32_t count = static_cast<uint32_t>(skinned_tethers_.size());
    if (count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    const SkinnedTetherConstraint* tethers = skinned_tethers_.data();

    const uint32_t pcount = particles_.count;
    const float* __restrict pstr = (particle_pin_strength_.size() == pcount) ? particle_pin_strength_.data() : nullptr;
    const float global_s = config_.pin_strength;
    const Vec3 up_dir = (config_.gravity.length_sq() > 1e-6f)
        ? (-config_.gravity).normalized()
        : Vec3{0.0f, 1.0f, 0.0f};

    jobs_->parallel_for(count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            const SkinnedTetherConstraint& t = tethers[k];
            const uint32_t i = t.particle;
            if (i >= pcount) continue;

            Vec3 target = t.has_prev
                ? lerp_vec3(t.prev_target_pos, t.target_pos, substep_alpha)
                : t.target_pos;

            // 1. Hard pin (max_distance == 0) or pinned inv_mass == 0
            if (t.max_distance == 0.0f || inv_m[i] <= 0.0f) {
                float s = (pstr && pstr[i] >= 0.0f) ? pstr[i] : global_s;
                if (s >= 0.999f) {
                    px[i] = target.x;
                    py[i] = target.y;
                    pz[i] = target.z;
                }
                continue;
            }

            Vec3 p{px[i], py[i], pz[i]};

            // 2. Backstop sphere behind skinned surface (prevents limbs clipping through cloth)
            if (t.backstop_radius > 1e-4f) {
                Vec3 back_center = target - t.target_normal * (t.backstop_offset + t.backstop_radius);
                Vec3 d = p - back_center;
                float d2 = d.length_sq();
                float r2 = t.backstop_radius * t.backstop_radius;
                if (d2 < r2) {
                    if (d2 > 1e-10f) {
                        p = back_center + d * (t.backstop_radius / std::sqrt(d2));
                    } else {
                        p = target - t.target_normal * t.backstop_offset;
                    }
                }
            }

            // 3. Hem max-rise cap: prevents skirts/coats from riding up above rest pose on jumps/dashes
            if (t.max_rise_height >= 0.0f) {
                float rise = (p - target).dot(up_dir);
                if (rise > t.max_rise_height) {
                    p -= up_dir * (rise - t.max_rise_height);
                }
            }

            // 4. Max-distance tether sphere around animated skinned pose
            if (t.max_distance > 0.0f) {
                Vec3 d = p - target;
                float d2 = d.length_sq();
                float m2 = t.max_distance * t.max_distance;
                if (d2 > m2) {
                    p = target + d * (t.max_distance / std::sqrt(d2));
                }
            }

            px[i] = p.x;
            py[i] = p.y;
            pz[i] = p.z;
        }
    });
}

void XPBDSolver::substep_solve_distance_batch(const ColorBatch& batch, float h, float inv_h2) {
    if (batch.count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict ox = particles_.prev_x.data();
    const float* __restrict oy = particles_.prev_y.data();
    const float* __restrict oz = particles_.prev_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    DistanceConstraint* constraints = dist_constraints_.data() + batch.offset;
    const bool tearing = config_.enable_tearing;
    const float beta = config_.constraint_damping;
    const float max_corr = config_.max_correction;

    jobs_->parallel_for(batch.count, 1024, [&](uint32_t begin, uint32_t end) {
        uint32_t local_broken = 0;
        for (uint32_t k = begin; k < end; ++k) {
            DistanceConstraint& c = constraints[k];
            if (!c.active) continue;

            const uint32_t i0 = c.i0;
            const uint32_t i1 = c.i1;
            const float w0 = inv_m[i0];
            const float w1 = inv_m[i1];
            const float w_sum = w0 + w1;
            if (w_sum <= 0.0f) continue;

            const float dx = px[i0] - px[i1];
            const float dy = py[i0] - py[i1];
            const float dz = pz[i0] - pz[i1];
            const float len_sq = dx * dx + dy * dy + dz * dz;
            if (len_sq < 1e-12f) continue;

            const float len = std::sqrt(len_sq);
            const float C = len - c.rest_length;

            if (tearing && c.break_strain > 0.0f && c.rest_length > 1e-5f) {
                if (C > c.break_strain * c.rest_length) {
                    c.active = 0;
                    local_broken++;
                    continue;
                }
            }

            const float inv_len = 1.0f / len;
            const float nx = dx * inv_len;
            const float ny = dy * inv_len;
            const float nz = dz * inv_len;

            const float alpha_tilde = c.compliance * inv_h2;
            // XPBD Rayleigh damping (Macklin et al. 2016 Eq. 18): damps axial vibration cleanly
            const float gamma = (beta > 0.0f && c.compliance > 0.0f) ? (alpha_tilde * beta * h) : 0.0f;
            float damp_term = 0.0f;
            if (gamma > 0.0f) {
                float rx = (px[i0] - ox[i0]) - (px[i1] - ox[i1]);
                float ry = (py[i0] - oy[i0]) - (py[i1] - oy[i1]);
                float rz = (pz[i0] - oz[i0]) - (pz[i1] - oz[i1]);
                damp_term = gamma * (nx * rx + ny * ry + nz * rz);
            }

            const float denom = (1.0f + gamma) * w_sum + alpha_tilde;
            float dlambda = (-C - alpha_tilde * c.lambda - damp_term) / std::max(denom, 1e-10f);
            // Stability cap prevents extreme initial stretches from causing runaway overshoot
            float max_dl = max_corr / std::max(w_sum, 1e-4f);
            dlambda = clampf(dlambda, -max_dl, max_dl);
            c.lambda += dlambda;

            const float cx = nx * dlambda;
            const float cy = ny * dlambda;
            const float cz = nz * dlambda;

            if (w0 > 0.0f) {
                px[i0] += cx * w0;
                py[i0] += cy * w0;
                pz[i0] += cz * w0;
            }
            if (w1 > 0.0f) {
                px[i1] -= cx * w1;
                py[i1] -= cy * w1;
                pz[i1] -= cz * w1;
            }
        }
        if (local_broken > 0) {
            broken_count_.fetch_add(local_broken, std::memory_order_relaxed);
        }
    });
}

void XPBDSolver::substep_solve_bending_batch(const ColorBatch& batch, float h, float inv_h2) {
    if (batch.count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict ox = particles_.prev_x.data();
    const float* __restrict oy = particles_.prev_y.data();
    const float* __restrict oz = particles_.prev_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    BendingConstraint* constraints = bend_constraints_.data() + batch.offset;
    const bool use_dihedral = config_.use_dihedral_bending;
    const float beta = config_.constraint_damping;
    const float max_corr = config_.max_correction;

    jobs_->parallel_for(batch.count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            BendingConstraint& b = constraints[k];
            if (!b.active) continue;

            if (!use_dihedral) {
                const uint32_t i2 = b.i2;
                const uint32_t i3 = b.i3;
                const float w2 = inv_m[i2];
                const float w3 = inv_m[i3];
                const float w_sum = w2 + w3;
                if (w_sum <= 0.0f) continue;

                const float dx = px[i2] - px[i3];
                const float dy = py[i2] - py[i3];
                const float dz = pz[i2] - pz[i3];
                const float len_sq = dx * dx + dy * dy + dz * dz;
                if (len_sq < 1e-12f) continue;

                const float len = std::sqrt(len_sq);
                const float inv_len = 1.0f / len;
                const float nx = dx * inv_len;
                const float ny = dy * inv_len;
                const float nz = dz * inv_len;

                const float C = len - b.rest_distance;
                const float alpha_tilde = b.compliance * inv_h2;
                const float gamma = (beta > 0.0f && b.compliance > 0.0f) ? (alpha_tilde * beta * h) : 0.0f;
                float damp_term = 0.0f;
                if (gamma > 0.0f) {
                    float rx = (px[i2] - ox[i2]) - (px[i3] - ox[i3]);
                    float ry = (py[i2] - oy[i2]) - (py[i3] - oy[i3]);
                    float rz = (pz[i2] - oz[i2]) - (pz[i3] - oz[i3]);
                    damp_term = gamma * (nx * rx + ny * ry + nz * rz);
                }

                float dlambda = (-C - alpha_tilde * b.lambda - damp_term) / std::max((1.0f + gamma) * w_sum + alpha_tilde, 1e-10f);
                float max_dl = max_corr / std::max(w_sum, 1e-4f);
                dlambda = clampf(dlambda, -max_dl, max_dl);
                b.lambda += dlambda;

                if (w2 > 0.0f) {
                    px[i2] += nx * dlambda * w2;
                    py[i2] += ny * dlambda * w2;
                    pz[i2] += nz * dlambda * w2;
                }
                if (w3 > 0.0f) {
                    px[i3] -= nx * dlambda * w3;
                    py[i3] -= ny * dlambda * w3;
                    pz[i3] -= nz * dlambda * w3;
                }
            } else {
                const uint32_t i0 = b.i0, i1 = b.i1, i2 = b.i2, i3 = b.i3;
                const float w0 = inv_m[i0], w1 = inv_m[i1], w2 = inv_m[i2], w3 = inv_m[i3];
                if (w0 + w1 + w2 + w3 <= 0.0f) continue;

                Vec3 p0{px[i0], py[i0], pz[i0]};
                Vec3 p1{px[i1], py[i1], pz[i1]};
                Vec3 p2{px[i2], py[i2], pz[i2]};
                Vec3 p3{px[i3], py[i3], pz[i3]};

                Vec3 e = p1 - p0;
                Vec3 c2 = e.cross(p2 - p0);
                Vec3 c3 = e.cross(p3 - p0);
                float l2 = c2.length();
                float l3 = c3.length();
                if (l2 < 1e-6f || l3 < 1e-6f) continue;

                Vec3 n1 = c2 / l2;
                Vec3 n2 = c3 / l3;
                float d = clampf(n1.dot(n2), -0.9999f, 0.9999f);
                float sin_sq = std::max(1.0f - d * d, 1e-5f);
                float angle = std::acos(d);
                float C = angle - b.rest_angle;
                if (std::abs(C) < 1e-5f) continue;

                Vec3 q3 = (e.cross(n1) + n2.cross(e) * d) / l3;
                Vec3 q2 = (e.cross(n2) + n1.cross(e) * d) / l2;
                Vec3 q1 = -((p2 - p0).cross(n2) + n1.cross(p2 - p0) * d) / l2
                          - ((p3 - p0).cross(n1) + n2.cross(p3 - p0) * d) / l3;
                Vec3 q0 = -(q1 + q2 + q3);

                float denom = (w0 * q0.length_sq() + w1 * q1.length_sq() +
                               w2 * q2.length_sq() + w3 * q3.length_sq()) / sin_sq;
                float alpha_tilde = b.compliance * inv_h2;
                if (denom + alpha_tilde < 1e-8f) continue;

                float dlambda = (-C - alpha_tilde * b.lambda) / (denom + alpha_tilde);
                dlambda = clampf(dlambda, -max_corr, max_corr);
                b.lambda += dlambda;
                float scale = -std::sqrt(sin_sq) * dlambda;

                if (w0 > 0.0f) { px[i0] += q0.x * scale * w0; py[i0] += q0.y * scale * w0; pz[i0] += q0.z * scale * w0; }
                if (w1 > 0.0f) { px[i1] += q1.x * scale * w1; py[i1] += q1.y * scale * w1; pz[i1] += q1.z * scale * w1; }
                if (w2 > 0.0f) { px[i2] += q2.x * scale * w2; py[i2] += q2.y * scale * w2; pz[i2] += q2.z * scale * w2; }
                if (w3 > 0.0f) { px[i3] += q3.x * scale * w3; py[i3] += q3.y * scale * w3; pz[i3] += q3.z * scale * w3; }
            }
        }
    });
}

void XPBDSolver::substep_solve_volume_batch(const ColorBatch& batch, float inv_h2) {
    if (batch.count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    VolumeConstraint* constraints = vol_constraints_.data() + batch.offset;
    const float max_corr = config_.max_correction;

    jobs_->parallel_for(batch.count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            VolumeConstraint& v = constraints[k];
            if (!v.active) continue;

            const uint32_t i0 = v.i0, i1 = v.i1, i2 = v.i2, i3 = v.i3;
            const float w0 = inv_m[i0], w1 = inv_m[i1], w2 = inv_m[i2], w3 = inv_m[i3];
            if (w0 + w1 + w2 + w3 <= 0.0f) continue;

            Vec3 p0{px[i0], py[i0], pz[i0]};
            Vec3 p1{px[i1], py[i1], pz[i1]};
            Vec3 p2{px[i2], py[i2], pz[i2]};
            Vec3 p3{px[i3], py[i3], pz[i3]};

            Vec3 g0 = (p3 - p1).cross(p2 - p1) * (1.0f / 6.0f);
            Vec3 g1 = (p2 - p0).cross(p3 - p0) * (1.0f / 6.0f);
            Vec3 g2 = (p3 - p0).cross(p1 - p0) * (1.0f / 6.0f);
            Vec3 g3 = (p1 - p0).cross(p2 - p0) * (1.0f / 6.0f);

            float vol = (p1 - p0).cross(p2 - p0).dot(p3 - p0) / 6.0f;
            // Inversion protection: smoothly limit extreme negative volume errors so crushed tets never explode
            float min_vol = -0.5f * std::abs(v.rest_volume);
            float C = std::max(vol, min_vol) - v.rest_volume;

            float denom = w0 * g0.length_sq() + w1 * g1.length_sq() +
                          w2 * g2.length_sq() + w3 * g3.length_sq();
            float alpha_tilde = v.compliance * inv_h2;
            if (denom + alpha_tilde < 1e-10f) continue;

            float dlambda = (-C - alpha_tilde * v.lambda) / (denom + alpha_tilde);
            v.lambda += dlambda;

            auto apply_clamped = [&](uint32_t idx, const Vec3& g, float w) {
                if (w <= 0.0f) return;
                Vec3 dp = g * (dlambda * w);
                float dl = dp.length();
                if (dl > max_corr) dp *= (max_corr / dl);
                px[idx] += dp.x;
                py[idx] += dp.y;
                pz[idx] += dp.z;
            };
            apply_clamped(i0, g0, w0);
            apply_clamped(i1, g1, w1);
            apply_clamped(i2, g2, w2);
            apply_clamped(i3, g3, w3);
        }
    });
}

void XPBDSolver::substep_solve_neohookean_batch(const ColorBatch& batch, float h, float inv_h2) {
    if (batch.count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    NeoHookeanConstraint* constraints = neohookean_constraints_.data() + batch.offset;
    const float max_corr = config_.max_correction;

    jobs_->parallel_for(batch.count, 512, [=](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            NeoHookeanConstraint& nh = constraints[k];
            if (!nh.active) continue;

            const uint32_t i0 = nh.i0, i1 = nh.i1, i2 = nh.i2, i3 = nh.i3;
            const float w0 = inv_m[i0], w1 = inv_m[i1], w2 = inv_m[i2], w3 = inv_m[i3];
            if (w0 + w1 + w2 + w3 <= 0.0f) continue;

            const float* Q = nh.inv_dm; // Column-major D_m^{-1}: Q[col*3 + row]

            auto compute_F = [&](Vec3& f1, Vec3& f2, Vec3& f3) {
                Vec3 p0{px[i0], py[i0], pz[i0]};
                Vec3 d1{px[i1] - p0.x, py[i1] - p0.y, pz[i1] - p0.z};
                Vec3 d2{px[i2] - p0.x, py[i2] - p0.y, pz[i2] - p0.z};
                Vec3 d3{px[i3] - p0.x, py[i3] - p0.y, pz[i3] - p0.z};
                f1 = d1 * Q[0] + d2 * Q[1] + d3 * Q[2];
                f2 = d1 * Q[3] + d2 * Q[4] + d3 * Q[5];
                f3 = d1 * Q[6] + d2 * Q[7] + d3 * Q[8];
            };

            auto apply_clamped = [&](uint32_t idx, const Vec3& g, float dl_w) {
                if (dl_w == 0.0f) return;
                Vec3 dp = g * dl_w;
                float l2 = dp.length_sq();
                if (l2 > max_corr * max_corr) {
                    dp *= (max_corr / std::sqrt(l2));
                }
                px[idx] += dp.x;
                py[idx] += dp.y;
                pz[idx] += dp.z;
            };

            // 1. Deviatoric constraint: C_D = sqrt(||F||_F^2) (Macklin & Müller 2021)
            {
                Vec3 f1, f2, f3;
                compute_F(f1, f2, f3);
                float frob2 = f1.length_sq() + f2.length_sq() + f3.length_sq();
                float C_D = std::sqrt(std::max(frob2, 1e-10f));
                if (C_D > 1e-5f) {
                    float inv_cd = 1.0f / C_D;
                    // [g1 g2 g3] = (1/C_D) * F * (D_m^{-1})^T
                    Vec3 g1 = (f1 * Q[0] + f2 * Q[3] + f3 * Q[6]) * inv_cd;
                    Vec3 g2 = (f1 * Q[1] + f2 * Q[4] + f3 * Q[7]) * inv_cd;
                    Vec3 g3 = (f1 * Q[2] + f2 * Q[5] + f3 * Q[8]) * inv_cd;
                    Vec3 g0 = -(g1 + g2 + g3);

                    float denom = w0 * g0.length_sq() + w1 * g1.length_sq() +
                                  w2 * g2.length_sq() + w3 * g3.length_sq();
                    float alpha_d = nh.mu_compliance * inv_h2;
                    if (denom + alpha_d > 1e-10f) {
                        float dlam = (-C_D - alpha_d * nh.lambda_d) / (denom + alpha_d);
                        nh.lambda_d += dlam;
                        apply_clamped(i0, g0, dlam * w0);
                        apply_clamped(i1, g1, dlam * w1);
                        apply_clamped(i2, g2, dlam * w2);
                        apply_clamped(i3, g3, dlam * w3);
                    }
                }
            }

            // 2. Hydrostatic constraint: C_H = det(F) - gamma (100% inversion-safe!)
            {
                Vec3 f1, f2, f3;
                compute_F(f1, f2, f3);
                float det_F = f1.cross(f2).dot(f3);
                float C_H = det_F - nh.gamma;

                // Cofactor matrix P_H = [f2 x f3, f3 x f1, f1 x f2]
                Vec3 p1 = f2.cross(f3);
                Vec3 p2 = f3.cross(f1);
                Vec3 p3 = f1.cross(f2);

                Vec3 g1 = p1 * Q[0] + p2 * Q[3] + p3 * Q[6];
                Vec3 g2 = p1 * Q[1] + p2 * Q[4] + p3 * Q[7];
                Vec3 g3 = p1 * Q[2] + p2 * Q[5] + p3 * Q[8];
                Vec3 g0 = -(g1 + g2 + g3);

                float denom = w0 * g0.length_sq() + w1 * g1.length_sq() +
                              w2 * g2.length_sq() + w3 * g3.length_sq();
                float alpha_h = nh.lambda_compliance * inv_h2;
                if (denom + alpha_h > 1e-10f) {
                    float dlam = (-C_H - alpha_h * nh.lambda_h) / (denom + alpha_h);
                    nh.lambda_h += dlam;
                    apply_clamped(i0, g0, dlam * w0);
                    apply_clamped(i1, g1, dlam * w1);
                    apply_clamped(i2, g2, dlam * w2);
                    apply_clamped(i3, g3, dlam * w3);
                }
            }

            // 3. Optional permanent plastic deformation (rotation-invariant Green-Lagrange strain ||F^T F - I||_F)
            if (nh.plastic_yield > 0.0f && nh.plastic_rate > 0.0f) {
                Vec3 f1, f2, f3;
                compute_F(f1, f2, f3);
                float c11 = f1.length_sq() - 1.0f;
                float c22 = f2.length_sq() - 1.0f;
                float c33 = f3.length_sq() - 1.0f;
                float c12 = f1.dot(f2);
                float c23 = f2.dot(f3);
                float c31 = f3.dot(f1);
                float distortion = std::sqrt(
                    c11 * c11 + c22 * c22 + c33 * c33 +
                    2.0f * (c12 * c12 + c23 * c23 + c31 * c31)
                );
                if (distortion > nh.plastic_yield) {
                    Vec3 p0{px[i0], py[i0], pz[i0]};
                    Vec3 ds1{px[i1] - p0.x, py[i1] - p0.y, pz[i1] - p0.z};
                    Vec3 ds2{px[i2] - p0.x, py[i2] - p0.y, pz[i2] - p0.z};
                    Vec3 ds3{px[i3] - p0.x, py[i3] - p0.y, pz[i3] - p0.z};
                    float det_ds = ds1.cross(ds2).dot(ds3);
                    if (det_ds > 0.25f * (6.0f * nh.rest_volume)) {
                        // Invert current D_m^{-1} to recover D_m, blend toward D_s, re-invert
                        Vec3 q0{Q[0], Q[1], Q[2]};
                        Vec3 q1{Q[3], Q[4], Q[5]};
                        Vec3 q2{Q[6], Q[7], Q[8]};
                        float det_q = q0.cross(q1).dot(q2);
                        if (std::abs(det_q) > 1e-9f) {
                            float inv_dq = 1.0f / det_q;
                            Vec3 mr0 = q1.cross(q2) * inv_dq;
                            Vec3 mr1 = q2.cross(q0) * inv_dq;
                            Vec3 mr2 = q0.cross(q1) * inv_dq;
                            Vec3 dm1{mr0.x, mr1.x, mr2.x};
                            Vec3 dm2{mr0.y, mr1.y, mr2.y};
                            Vec3 dm3{mr0.z, mr1.z, mr2.z};

                            float blend = clampf(nh.plastic_rate * h, 0.0f, 0.25f);
                            Vec3 n1 = lerp_vec3(dm1, ds1, blend);
                            Vec3 n2 = lerp_vec3(dm2, ds2, blend);
                            Vec3 n3 = lerp_vec3(dm3, ds3, blend);
                            float ndet = n1.cross(n2).dot(n3);
                            float target_det = 6.0f * nh.rest_volume;
                            if (ndet > 0.20f * target_det) {
                                // Volume-preserving (isochoric / J2) plasticity: clay/metal dents and bulges
                                // permanently without ever collapsing to zero volume under gravity!
                                float vol_scale = std::cbrt(target_det / ndet);
                                n1 *= vol_scale;
                                n2 *= vol_scale;
                                n3 *= vol_scale;
                                float inv_nd = 1.0f / target_det;
                                Vec3 nr0 = n2.cross(n3) * inv_nd;
                                Vec3 nr1 = n3.cross(n1) * inv_nd;
                                Vec3 nr2 = n1.cross(n2) * inv_nd;
                                nh.inv_dm[0] = nr0.x; nh.inv_dm[1] = nr1.x; nh.inv_dm[2] = nr2.x;
                                nh.inv_dm[3] = nr0.y; nh.inv_dm[4] = nr1.y; nh.inv_dm[5] = nr2.y;
                                nh.inv_dm[6] = nr0.z; nh.inv_dm[7] = nr1.z; nh.inv_dm[8] = nr2.z;
                            }
                        }
                    }
                }
            }
        }
    });
}

void XPBDSolver::substep_solve_pressure(float inv_h2) {
    const uint32_t vcount = particles_.count;
    const uint32_t tri_count = static_cast<uint32_t>(triangles_.size() / 3);
    if (vcount == 0 || tri_count == 0) return;

    pressure_gx_.assign(vcount, 0.0f);
    pressure_gy_.assign(vcount, 0.0f);
    pressure_gz_.assign(vcount, 0.0f);

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    float* __restrict gx = pressure_gx_.data();
    float* __restrict gy = pressure_gy_.data();
    float* __restrict gz = pressure_gz_.data();

    // Translation-invariant centroid for numerical accuracy
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    for (uint32_t i = 0; i < vcount; ++i) { cx += px[i]; cy += py[i]; cz += pz[i]; }
    const float inv_n = 1.0f / static_cast<float>(vcount);
    cx *= inv_n; cy *= inv_n; cz *= inv_n;

    const bool has_active = (triangle_active_.size() == tri_count);
    const float sign_scale = pressure_volume_sign_ / 6.0f;
    double cur_vol = 0.0;

    for (uint32_t t = 0; t < tri_count; ++t) {
        if (has_active && !triangle_active_[t]) continue;
        const uint32_t i0 = triangles_[t * 3 + 0];
        const uint32_t i1 = triangles_[t * 3 + 1];
        const uint32_t i2 = triangles_[t * 3 + 2];

        Vec3 q0{px[i0] - cx, py[i0] - cy, pz[i0] - cz};
        Vec3 q1{px[i1] - cx, py[i1] - cy, pz[i1] - cz};
        Vec3 q2{px[i2] - cx, py[i2] - cy, pz[i2] - cz};

        Vec3 c21 = q2.cross(q1);
        cur_vol += static_cast<double>(c21.dot(q0)) * static_cast<double>(sign_scale);

        Vec3 g0 = c21 * sign_scale;
        Vec3 g1 = q0.cross(q2) * sign_scale;
        Vec3 g2 = q1.cross(q0) * sign_scale;

        gx[i0] += g0.x; gy[i0] += g0.y; gz[i0] += g0.z;
        gx[i1] += g1.x; gy[i1] += g1.y; gz[i1] += g1.z;
        gx[i2] += g2.x; gy[i2] += g2.y; gz[i2] += g2.z;
    }

    double denom = 0.0;
    for (uint32_t i = 0; i < vcount; ++i) {
        if (inv_m[i] <= 0.0f) continue;
        float g2 = gx[i] * gx[i] + gy[i] * gy[i] + gz[i] * gz[i];
        denom += static_cast<double>(inv_m[i] * g2);
    }

    const float target_vol = rest_enclosed_volume_ * effective_pressure_factor_;
    const float C = static_cast<float>(cur_vol) - target_vol;
    const float alpha_tilde = config_.pressure_compliance * inv_h2;
    const double total_denom = denom + static_cast<double>(alpha_tilde);
    if (total_denom < 1e-12) return;

    const float dlambda = static_cast<float>((-static_cast<double>(C) - static_cast<double>(alpha_tilde * pressure_lambda_)) / total_denom);
    pressure_lambda_ += dlambda;

    const float max_corr = config_.max_correction;
    const float max_corr2 = max_corr * max_corr;
    for (uint32_t i = 0; i < vcount; ++i) {
        float w = inv_m[i];
        if (w <= 0.0f) continue;
        float s = dlambda * w;
        float dx = gx[i] * s, dy = gy[i] * s, dz = gz[i] * s;
        float l2 = dx * dx + dy * dy + dz * dz;
        if (l2 > max_corr2) {
            float sc = max_corr / std::sqrt(l2);
            dx *= sc; dy *= sc; dz *= sc;
        }
        px[i] += dx;
        py[i] += dy;
        pz[i] += dz;
    }
}

void XPBDSolver::substep_apply_soft_pins(float substep_alpha, uint32_t substeps) {
    const uint32_t n = particles_.count;
    if (n == 0 || particle_originally_pinned_.size() != n) return;

    const float inv_sub = 1.0f / static_cast<float>(std::max(1u, substeps));
    auto pull_particle = [&](uint32_t i, const Vec3& target) {
        if (i >= n || !particle_originally_pinned_[i]) return;
        float s = get_particle_pin_strength(i);
        if (s <= 1e-5f || s >= 0.999f) return; // 0 = free; 1 = already snapped rigidly
        float pull = 1.0f - std::pow(1.0f - s, inv_sub);
        Vec3 p = particles_.get_pos(i);
        particles_.set_pos(i, lerp_vec3(p, target, pull));
    };

    if (!skinned_tethers_.empty()) {
        for (const auto& t : skinned_tethers_) {
            if (t.particle < n && particle_originally_pinned_[t.particle]) {
                Vec3 target = t.has_prev
                    ? lerp_vec3(t.prev_target_pos, t.target_pos, substep_alpha)
                    : t.target_pos;
                pull_particle(t.particle, target);
            }
        }
        return;
    }

    if (!pins_.empty()) {
        for (const auto& pin : pins_) {
            pull_particle(pin.particle, pin.target);
        }
        return;
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (particle_originally_pinned_[i]) {
            pull_particle(i, Vec3{particles_.rest_x[i], particles_.rest_y[i], particles_.rest_z[i]});
        }
    }
}

void XPBDSolver::substep_solve_collisions(float substep_alpha, float h) {
    if (colliders_.empty()) return;

    // Continuous substep collider interpolation + standing velocity radius relief!
    const size_t col_count = colliders_.size();
    bool has_two_way = false;
    const bool use_standing_scale =
        (config_.standing_collider_scale < 0.999f && config_.standing_speed_threshold > 1e-5f);

    interp_colliders_.resize(col_count);
    for (size_t c = 0; c < col_count; ++c) {
        Collider col = config_.interpolate_colliders ? colliders_[c].interpolated(substep_alpha) : colliders_[c];
        if (use_standing_scale && col.type != ColliderType::PLANE) {
            float speed = col.velocity.length();
            float move_t = clampf(speed / config_.standing_speed_threshold, 0.0f, 1.0f);
            float eff_scale = config_.standing_collider_scale + (1.0f - config_.standing_collider_scale) * move_t;
            if (col.type == ColliderType::BOX || col.type == ColliderType::ELLIPSOID) {
                col.pos_b *= eff_scale;
            } else {
                col.radius *= eff_scale;
            }
        }
        interp_colliders_[c] = col;
        if (colliders_[c].body_instance_id != 0) has_two_way = true;
    }

    const Collider* cols = interp_colliders_.data();
    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict ox = particles_.prev_x.data();
    const float* __restrict oy = particles_.prev_y.data();
    const float* __restrict oz = particles_.prev_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    const float* __restrict rest_clr =
        (particle_rest_clearance_.size() == particles_.count) ? particle_rest_clearance_.data() : nullptr;
    const float radius = config_.particle_radius;
    const float inv_h = 1.0f / std::max(h, 1e-5f);

    if (!has_two_way) {
        jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
            Vec3 corr;
            for (uint32_t i = begin; i < end; ++i) {
                if (inv_m[i] <= 0.0f) continue;
                const float clr = rest_clr ? rest_clr[i] : 0.0f;
                for (size_t c = 0; c < col_count; ++c) {
                    const float eff_r = (cols[c].type == ColliderType::PLANE) ? radius : (radius - clr);
                    solve_collider_for_particle(
                        cols[c], eff_r, h,
                        px[i], py[i], pz[i],
                        ox[i], oy[i], oz[i],
                        corr
                    );
                }
            }
        });
    } else {
        // Accumulate clamped reaction impulses back to dynamic RigidBody3D colliders (race-free single pass)
        Vec3 corr;
        for (uint32_t i = 0; i < particles_.count; ++i) {
            float w = inv_m[i];
            if (w <= 0.0f) continue;
            float mass = 1.0f / w;
            const float clr = rest_clr ? rest_clr[i] : 0.0f;
            for (size_t c = 0; c < col_count; ++c) {
                const float eff_r = (cols[c].type == ColliderType::PLANE) ? radius : (radius - clr);
                if (solve_collider_for_particle(
                        cols[c], eff_r, h,
                        px[i], py[i], pz[i],
                        ox[i], oy[i], oz[i],
                        corr
                    )) {
                    if (cols[c].body_instance_id != 0 && c < collider_feedback_.size()) {
                        Vec3 reaction = corr * (-mass * inv_h * cols[c].feedback_scale);
                        float rlen = reaction.length();
                        if (rlen > 5.0f) reaction *= (5.0f / rlen); // Safety clamp per particle contact
                        collider_feedback_[c].impulse += reaction;
                        collider_feedback_[c].local_point += Vec3{px[i], py[i], pz[i]};
                        collider_feedback_[c].hit_count++;
                    }
                }
            }
        }
    }
}

void XPBDSolver::substep_solve_self_collisions() {
    const float thickness = config_.particle_radius * 2.0f;
    if (thickness <= 1e-5f) return;

    if (std::abs(self_collision_grid_.cell_size() - thickness) > 1e-4f) {
        self_collision_grid_.configure(thickness, std::max(4096u, particles_.count * 2u));
    }
    self_collision_grid_.build(
        particles_.pos_x.data(),
        particles_.pos_y.data(),
        particles_.pos_z.data(),
        particles_.count
    );

    const float thickness_sq = thickness * thickness;
    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict rx = particles_.rest_x.data();
    const float* __restrict ry = particles_.rest_y.data();
    const float* __restrict rz = particles_.rest_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();

    for (uint32_t i = 0; i < particles_.count; ++i) {
        float wi = inv_m[i];
        if (wi <= 0.0f) continue;
        self_collision_grid_.query_neighbors_3x3x3(px[i], py[i], pz[i], [&](uint32_t j) {
            if (j <= i) return;
            float wj = inv_m[j];
            float w_sum = wi + wj;
            if (w_sum <= 0.0f) return;

            float rdx = rx[i] - rx[j], rdy = ry[i] - ry[j], rdz = rz[i] - rz[j];
            if (rdx * rdx + rdy * rdy + rdz * rdz < thickness_sq) return;

            float dx = px[i] - px[j];
            float dy = py[i] - py[j];
            float dz = pz[i] - pz[j];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= thickness_sq || d2 < 1e-12f) return;

            float d = std::sqrt(d2);
            float corr = (thickness - d) / (d * w_sum);
            px[i] += dx * corr * wi;
            py[i] += dy * corr * wi;
            pz[i] += dz * corr * wi;
            if (wj > 0.0f) {
                px[j] -= dx * corr * wj;
                py[j] -= dy * corr * wj;
                pz[j] -= dz * corr * wj;
            }
        });
    }
}

void XPBDSolver::substep_integrate(float h) {
    const float inv_h = 1.0f / h;
    const float max_v = config_.max_velocity;
    const float max_v2 = max_v * max_v;
    const float sleep_v2 = config_.sleep_velocity * config_.sleep_velocity;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict ox = particles_.prev_x.data();
    const float* __restrict oy = particles_.prev_y.data();
    const float* __restrict oz = particles_.prev_z.data();
    float* __restrict vx = particles_.vel_x.data();
    float* __restrict vy = particles_.vel_y.data();
    float* __restrict vz = particles_.vel_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();

    jobs_->parallel_for(particles_.count, 1024, [&](uint32_t begin, uint32_t end) {
        uint32_t local_nan = 0;
        for (uint32_t i = begin; i < end; ++i) {
            if (inv_m[i] <= 0.0f) {
                vx[i] = vy[i] = vz[i] = 0.0f;
                continue;
            }
            // NaN / Inf firewall: never allow a corrupt particle to propagate!
            if (!is_finite3(px[i], py[i], pz[i])) {
                px[i] = ox[i];
                py[i] = oy[i];
                pz[i] = oz[i];
                vx[i] = vy[i] = vz[i] = 0.0f;
                local_nan++;
                continue;
            }
            float nvx = (px[i] - ox[i]) * inv_h;
            float nvy = (py[i] - oy[i]) * inv_h;
            float nvz = (pz[i] - oz[i]) * inv_h;
            float v2 = nvx * nvx + nvy * nvy + nvz * nvz;
            if (v2 > max_v2) {
                float s = max_v / std::sqrt(v2);
                nvx *= s; nvy *= s; nvz *= s;
            } else if (v2 < sleep_v2) {
                nvx = nvy = nvz = 0.0f;
            }
            vx[i] = nvx;
            vy[i] = nvy;
            vz[i] = nvz;
        }
        if (local_nan > 0) {
            sanitized_nan_count_.fetch_add(local_nan, std::memory_order_relaxed);
        }
    });
}

void XPBDSolver::prune_broken_triangles() {
    std::unordered_set<uint64_t> broken_edges;
    broken_edges.reserve(dist_constraints_.size() / 4);
    for (const auto& c : dist_constraints_) {
        if (!c.active) {
            broken_edges.insert(edge_key(c.i0, c.i1));
        }
    }
    if (broken_edges.empty()) return;

    // Deactivate bending constraints crossing any broken edge so torn cloth halves separate cleanly
    // without invisible springs pulling ragged shards across the slit!
    for (auto& b : bend_constraints_) {
        if (!b.active) continue;
        if (broken_edges.count(edge_key(b.i0, b.i1)) ||
            broken_edges.count(edge_key(b.i0, b.i2)) ||
            broken_edges.count(edge_key(b.i1, b.i2)) ||
            broken_edges.count(edge_key(b.i0, b.i3)) ||
            broken_edges.count(edge_key(b.i1, b.i3)) ||
            broken_edges.count(edge_key(b.i2, b.i3))) {
            b.active = 0;
        }
    }

    // Deactivate volume constraints on fractured tetrahedra so blasted chunks don't implode into spikes!
    for (auto& v : vol_constraints_) {
        if (!v.active) continue;
        if (broken_edges.count(edge_key(v.i0, v.i1)) ||
            broken_edges.count(edge_key(v.i0, v.i2)) ||
            broken_edges.count(edge_key(v.i0, v.i3)) ||
            broken_edges.count(edge_key(v.i1, v.i2)) ||
            broken_edges.count(edge_key(v.i1, v.i3)) ||
            broken_edges.count(edge_key(v.i2, v.i3))) {
            v.active = 0;
        }
    }

    for (auto& nh : neohookean_constraints_) {
        if (!nh.active) continue;
        if (broken_edges.count(edge_key(nh.i0, nh.i1)) ||
            broken_edges.count(edge_key(nh.i0, nh.i2)) ||
            broken_edges.count(edge_key(nh.i0, nh.i3)) ||
            broken_edges.count(edge_key(nh.i1, nh.i2)) ||
            broken_edges.count(edge_key(nh.i1, nh.i3)) ||
            broken_edges.count(edge_key(nh.i2, nh.i3))) {
            nh.active = 0;
        }
    }

    if (triangles_.empty()) return;
    const uint32_t tri_count = static_cast<uint32_t>(triangles_.size() / 3);
    if (triangle_active_.size() != tri_count) triangle_active_.assign(tri_count, 1u);

    for (uint32_t t = 0; t < tri_count; ++t) {
        if (!triangle_active_[t]) continue;
        uint32_t a = triangles_[t * 3 + 0];
        uint32_t b = triangles_[t * 3 + 1];
        uint32_t c = triangles_[t * 3 + 2];
        if (broken_edges.count(edge_key(a, b)) ||
            broken_edges.count(edge_key(b, c)) ||
            broken_edges.count(edge_key(c, a))) {
            triangle_active_[t] = 0;
        }
    }
}

} // namespace xpbd
