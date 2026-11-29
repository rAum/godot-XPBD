#include "debris_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;

inline void quat_to_mat3(const Quat& q, float m[9]) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy - wz);        m[2] = 2.0f * (xz + wy);
    m[3] = 2.0f * (xy + wz);        m[4] = 1.0f - 2.0f * (xx + zz); m[5] = 2.0f * (yz - wx);
    m[6] = 2.0f * (xz - wy);        m[7] = 2.0f * (yz + wx);        m[8] = 1.0f - 2.0f * (xx + yy);
}

} // namespace

void DebrisPoolSolver::init(uint32_t capacity) {
    capacity = std::clamp(capacity, 64u, 16384u);
    items_.assign(capacity, DebrisItem{});
    gpu_pending_uploads_.clear();
    write_cursor_ = 0;
    stats_ = {};
    stats_.capacity = capacity;
}

void DebrisPoolSolver::clear() {
    for (auto& it : items_) {
        it = DebrisItem{};
    }
    gpu_pending_uploads_.clear();
    write_cursor_ = 0;
    stats_.active_count = 0;
}

uint32_t DebrisPoolSolver::spawn(const DebrisSpawnRequest& req) {
    if (items_.empty()) init(1024u);

    const uint32_t slot = write_cursor_;
    write_cursor_ = (write_cursor_ + 1u) % static_cast<uint32_t>(items_.size());

    DebrisItem item;
    item.pos = req.pos;
    item.age = 0.0f;
    item.vel = req.vel;
    item.lifetime = std::max(0.25f, req.lifetime);
    item.rot = req.rot.normalized();
    item.ang_vel = req.ang_vel;
    item.restitution = std::clamp(req.restitution, 0.0f, 0.85f);
    item.scale = {
        std::max(0.008f, req.scale.x),
        std::max(0.008f, req.scale.y),
        std::max(0.008f, req.scale.z)
    };
    item.friction = std::clamp(req.friction, 0.05f, 0.98f);
    for (int i = 0; i < 4; ++i) item.color[i] = req.color[i];

    items_[slot] = item;
    gpu_pending_uploads_.push_back({slot, item});
    stats_.total_spawned++;
    return slot;
}

void DebrisPoolSolver::spawn_batch(const std::vector<DebrisSpawnRequest>& reqs) {
    for (const auto& r : reqs) {
        spawn(r);
    }
}

void DebrisPoolSolver::step(float dt) {
    if (items_.empty() || dt <= 0.0f) return;
    dt = std::min(dt, 1.0f / 30.0f);

    auto t0 = Clock::now();
    const uint32_t n = static_cast<uint32_t>(items_.size());
    const float lin_damp = std::exp(-config_.linear_damping * dt);
    const float ang_damp = std::exp(-config_.angular_damping * dt);
    const Vec3 grav = config_.gravity;
    const float floor_y = config_.ground_y;
    const bool has_terrain = terrain_.valid();

    bool has_plane = false;
    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) { has_plane = true; break; }
    }

    auto process_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            auto& it = items_[i];
            if (it.lifetime <= 0.0f) continue;

            it.age += dt;
            if (it.age >= it.lifetime) {
                it.lifetime = 0.0f;
                it.pos = {0.0f, -1000.0f, 0.0f};
                continue;
            }

            it.vel = (it.vel + grav * dt) * lin_damp;
            it.ang_vel = it.ang_vel * ang_damp;
            it.pos += it.vel * dt;

            // Integrate quaternion spin
            Quat dq{0.5f * it.ang_vel.x * dt, 0.5f * it.ang_vel.y * dt, 0.5f * it.ang_vel.z * dt, 0.0f};
            Quat delta_q = dq * it.rot;
            it.rot.x += delta_q.x; it.rot.y += delta_q.y; it.rot.z += delta_q.z; it.rot.w += delta_q.w;
            it.rot = it.rot.normalized();

            const float r = std::max(0.015f, std::min({it.scale.x, it.scale.y, it.scale.z}) * 0.45f);

            auto bounce = [&](const Vec3& normal, float pen, float col_fric) {
                it.pos += normal * pen;
                float vn = it.vel.dot(normal);
                if (vn < 0.0f) {
                    Vec3 vt = it.vel - normal * vn;
                    float e = (vn < -0.6f) ? it.restitution : 0.0f;
                    float mu = std::sqrt(it.friction * std::max(0.05f, col_fric));
                    float vt_len = vt.length();
                    Vec3 vt_after = vt;
                    if (vt_len > 1e-4f) {
                        // True Coulomb friction impulse: allows realistic rolling/sliding down steep slopes
                        // where tan(slope) > mu while halting cleanly on gentle/flat ground!
                        float dv_fric = std::min(vt_len, mu * (1.0f + e) * (-vn));
                        vt_after = vt * ((vt_len - dv_fric) / vt_len);
                    }
                    it.vel = vt_after - normal * (vn * e);
                    // Damp bounce spin while imparting rolling tumble torque along tangential motion
                    it.ang_vel = it.ang_vel * 0.72f + normal.cross(vt_after) * (0.28f / std::max(0.04f, r));
                }
            };

            if (has_terrain) {
                float h_y = floor_y;
                Vec3 h_n{0.0f, 1.0f, 0.0f};
                terrain_.sample_or_flat(it.pos.x, it.pos.z, floor_y, h_y, h_n);
                float signed_dist = (it.pos.y - h_y) * std::max(0.12f, h_n.y) - r;
                if (signed_dist < 0.0f) {
                    bounce(h_n, std::min(-signed_dist, 0.45f), terrain_.friction);
                }
            } else if (!has_plane && it.pos.y - r < floor_y) {
                bounce({0, 1, 0}, floor_y - (it.pos.y - r), 0.72f);
            }

            for (const auto& col : colliders_) {
                if (col.type == ColliderType::PLANE) {
                    float d = it.pos.dot(col.pos_a) - col.radius - r;
                    if (d < 0.0f) bounce(col.pos_a, -d, col.friction);
                } else if (col.type == ColliderType::SPHERE) {
                    Vec3 diff = it.pos - col.pos_a;
                    float dist = diff.length();
                    float rad = col.radius + r;
                    if (dist < rad && dist > 1e-5f) bounce(diff / dist, rad - dist, col.friction);
                } else if (col.type == ColliderType::BOX) {
                    Vec3 lp = col.rot.inv_rotate(it.pos - col.pos_a);
                    Vec3 bhe = col.pos_b + Vec3{r, r, r};
                    if (std::abs(lp.x) < bhe.x && std::abs(lp.y) < bhe.y && std::abs(lp.z) < bhe.z) {
                        float dx = bhe.x - std::abs(lp.x);
                        float dy = bhe.y - std::abs(lp.y);
                        float dz = bhe.z - std::abs(lp.z);
                        Vec3 ln{0, 1, 0};
                        float pen = dy;
                        if (dx <= dy && dx <= dz) { ln = {lp.x >= 0 ? 1.0f : -1.0f, 0, 0}; pen = dx; }
                        else if (dz <= dx && dz <= dy) { ln = {0, 0, lp.z >= 0 ? 1.0f : -1.0f}; pen = dz; }
                        else { ln = {0, lp.y >= 0 ? 1.0f : -1.0f, 0}; pen = dy; }
                        bounce(col.rot.rotate(ln), pen, col.friction);
                    }
                }
            }

            if (!it.pos.is_finite() || !it.vel.is_finite() || !it.rot.is_finite()) {
                it.lifetime = 0.0f;
                it.pos = {0.0f, -1000.0f, 0.0f};
            }
        }
    };

    if (jobs_ && n >= 512u) {
        jobs_->parallel_for(n, 256u, process_range);
    } else {
        process_range(0u, n);
    }

    uint32_t active = 0;
    for (const auto& it : items_) {
        if (it.lifetime > 0.0f) ++active;
    }
    stats_.active_count = active;
    stats_.step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void DebrisPoolSolver::pack_multimesh_buffer(float* out_floats, bool include_color) const {
    if (!out_floats) return;
    const uint32_t stride = include_color ? 16u : 12u;
    const float fade_start = 1.0f - std::clamp(config_.fade_out_fraction, 0.05f, 0.8f);

    for (uint32_t i = 0; i < items_.size(); ++i) {
        const auto& it = items_[i];
        float* dst = out_floats + static_cast<size_t>(i) * stride;

        if (it.lifetime <= 0.0f) {
            for (uint32_t k = 0; k < 12; ++k) dst[k] = 0.0f;
            dst[7] = -1000.0f;
            if (include_color) { dst[12] = 0.0f; dst[13] = 0.0f; dst[14] = 0.0f; dst[15] = 0.0f; }
            continue;
        }

        float life_t = it.age / it.lifetime;
        float fade = (life_t > fade_start)
            ? std::max(0.0f, (1.0f - life_t) / (1.0f - fade_start))
            : 1.0f;

        float m[9];
        quat_to_mat3(it.rot, m);
        float sx = it.scale.x * fade;
        float sy = it.scale.y * fade;
        float sz = it.scale.z * fade;

        dst[0] = m[0] * sx; dst[1] = m[1] * sy; dst[2]  = m[2] * sz; dst[3]  = it.pos.x;
        dst[4] = m[3] * sx; dst[5] = m[4] * sy; dst[6]  = m[5] * sz; dst[7]  = it.pos.y;
        dst[8] = m[6] * sx; dst[9] = m[7] * sy; dst[10] = m[8] * sz; dst[11] = it.pos.z;

        if (include_color) {
            dst[12] = it.color[0];
            dst[13] = it.color[1];
            dst[14] = it.color[2];
            dst[15] = it.color[3] * fade;
        }
    }
}

void DebrisPoolSolver::drain_gpu_spawn_updates(std::vector<SlotUpdate>& out) {
    out.insert(out.end(), gpu_pending_uploads_.begin(), gpu_pending_uploads_.end());
    gpu_pending_uploads_.clear();
}

} // namespace xpbd
