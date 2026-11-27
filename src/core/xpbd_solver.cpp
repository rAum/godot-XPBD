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

// Analytical collision projection supporting Plane, Sphere, Capsule, and full Oriented Box (OBB).
// Returns true on contact, writing position correction vector `out_corr` for two-way impulse feedback.
inline bool solve_collider_for_particle(
    const Collider& col,
    float radius,
    float h,
    float& px, float& py, float& pz,
    float prev_x, float prev_y, float prev_z,
    Vec3& out_corr
) {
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
            float min_dist = col.radius + radius;
            if (dist_sq < min_dist * min_dist) {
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
            float min_dist = col.radius + radius;
            if (dist_sq < min_dist * min_dist) {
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
            Vec3 he = col.pos_b + Vec3{radius, radius, radius};
            if (std::abs(local.x) < he.x && std::abs(local.y) < he.y && std::abs(local.z) < he.z) {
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
    }

    if (hit) {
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
    pins_.clear();
    skinned_tethers_.clear();
    dist_batches_.clear();
    bend_batches_.clear();
    vol_batches_.clear();
    triangles_.clear();
    triangle_active_.clear();
    collider_feedback_.clear();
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
    }
}

void XPBDSolver::substep_solve_pins(float inv_h2) {
    for (const auto& pin : pins_) {
        uint32_t i = pin.particle;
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

void XPBDSolver::substep_solve_skinned_tethers(float substep_alpha) {
    const uint32_t count = static_cast<uint32_t>(skinned_tethers_.size());
    if (count == 0) return;

    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    const SkinnedTetherConstraint* tethers = skinned_tethers_.data();

    const uint32_t pcount = particles_.count;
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
                px[i] = target.x;
                py[i] = target.y;
                pz[i] = target.z;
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

            // 3. Max-distance tether sphere around animated skinned pose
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

void XPBDSolver::substep_solve_collisions(float substep_alpha, float h) {
    if (colliders_.empty()) return;

    // Continuous substep collider interpolation prevents fast-moving characters from tunneling through cloth!
    const size_t col_count = colliders_.size();
    bool has_two_way = false;
    if (config_.interpolate_colliders) {
        interp_colliders_.resize(col_count);
        for (size_t c = 0; c < col_count; ++c) {
            interp_colliders_[c] = colliders_[c].interpolated(substep_alpha);
            if (colliders_[c].body_instance_id != 0) has_two_way = true;
        }
    } else {
        for (size_t c = 0; c < col_count; ++c) {
            if (colliders_[c].body_instance_id != 0) has_two_way = true;
        }
    }

    const Collider* cols = config_.interpolate_colliders ? interp_colliders_.data() : colliders_.data();
    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();
    const float* __restrict ox = particles_.prev_x.data();
    const float* __restrict oy = particles_.prev_y.data();
    const float* __restrict oz = particles_.prev_z.data();
    const float* __restrict inv_m = particles_.inv_mass.data();
    const float radius = config_.particle_radius;
    const float inv_h = 1.0f / std::max(h, 1e-5f);

    if (!has_two_way) {
        jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
            Vec3 corr;
            for (uint32_t i = begin; i < end; ++i) {
                if (inv_m[i] <= 0.0f) continue;
                for (size_t c = 0; c < col_count; ++c) {
                    solve_collider_for_particle(
                        cols[c], radius, h,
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
            for (size_t c = 0; c < col_count; ++c) {
                if (solve_collider_for_particle(
                        cols[c], radius, h,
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
