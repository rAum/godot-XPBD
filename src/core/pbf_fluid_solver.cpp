#include "pbf_fluid_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;
constexpr float kPi = 3.14159265358979323846f;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

} // namespace

PBFFluidSolver::PBFFluidSolver(JobSystem* shared_jobs) : jobs_(shared_jobs) {
    if (!jobs_) {
        owned_jobs_ = std::make_unique<JobSystem>();
        jobs_ = owned_jobs_.get();
    }
}

void PBFFluidSolver::clear() {
    particles_.clear();
    spx_.clear(); spy_.clear(); spz_.clear();
    s_dx_.clear(); s_dy_.clear(); s_dz_.clear();
    svx_.clear(); svy_.clear(); svz_.clear();
    s_out_vx_.clear(); s_out_vy_.clear(); s_out_vz_.clear();
    density_.clear();
    lambda_.clear();
}

void PBFFluidSolver::init_dam_break(
    uint32_t nx, uint32_t ny, uint32_t nz,
    const Vec3& origin,
    float spacing
) {
    clear();
    const uint32_t total = nx * ny * nz;
    particles_.reserve(total);

    for (uint32_t y = 0; y < ny; ++y) {
        for (uint32_t z = 0; z < nz; ++z) {
            for (uint32_t x = 0; x < nx; ++x) {
                float jx = ((x + y * 3 + z * 7) & 3) * 0.001f * spacing;
                float jz = ((x * 5 + y + z * 3) & 3) * 0.001f * spacing;
                Vec3 p{
                    origin.x + x * spacing + jx,
                    origin.y + y * spacing,
                    origin.z + z * spacing + jz
                };
                particles_.add_particle(p, 1.0f / std::max(config_.particle_mass, 1e-4f));
            }
        }
    }

    spx_.resize(total, 0.0f); spy_.resize(total, 0.0f); spz_.resize(total, 0.0f);
    s_dx_.resize(total, 0.0f); s_dy_.resize(total, 0.0f); s_dz_.resize(total, 0.0f);
    svx_.resize(total, 0.0f); svy_.resize(total, 0.0f); svz_.resize(total, 0.0f);
    s_out_vx_.resize(total, 0.0f); s_out_vy_.resize(total, 0.0f); s_out_vz_.resize(total, 0.0f);
    density_.resize(total, config_.rest_density);
    lambda_.resize(total, 0.0f);

    grid_.configure(config_.smoothing_radius, std::max(8192u, total * 2u));
}

void PBFFluidSolver::gather_sorted_positions() {
    const uint32_t n = particles_.count;
    const uint32_t* __restrict entries = grid_.dense_entries();
    const float* __restrict px = particles_.pos_x.data();
    const float* __restrict py = particles_.pos_y.data();
    const float* __restrict pz = particles_.pos_z.data();
    float* __restrict dx = spx_.data();
    float* __restrict dy = spy_.data();
    float* __restrict dz = spz_.data();

    for (uint32_t k = 0; k < n; ++k) {
        uint32_t orig = entries[k];
        dx[k] = px[orig];
        dy[k] = py[orig];
        dz[k] = pz[orig];
    }
}

void PBFFluidSolver::scatter_sorted_positions() {
    const uint32_t n = particles_.count;
    const uint32_t* __restrict entries = grid_.dense_entries();
    const float* __restrict sx = spx_.data();
    const float* __restrict sy = spy_.data();
    const float* __restrict sz = spz_.data();
    float* __restrict px = particles_.pos_x.data();
    float* __restrict py = particles_.pos_y.data();
    float* __restrict pz = particles_.pos_z.data();

    for (uint32_t k = 0; k < n; ++k) {
        uint32_t orig = entries[k];
        px[orig] = sx[k];
        py[orig] = sy[k];
        pz[orig] = sz[k];
    }
}

void PBFFluidSolver::step(float dt) {
    auto t_total = Clock::now();
    stats_ = {};
    stats_.active_particles = particles_.count;
    stats_.worker_threads = jobs_->thread_count();

    if (particles_.count == 0 || !std::isfinite(dt) || dt <= 1e-6f) return;

    dt = clampf(dt, 1e-5f, 1.0f / 30.0f);
    const uint32_t substeps = std::max(1u, config_.substeps);
    const float h = dt / static_cast<float>(substeps);

    if (std::abs(grid_.cell_size() - config_.smoothing_radius) > 1e-4f) {
        grid_.configure(config_.smoothing_radius, std::max(8192u, particles_.count * 2u));
    }

    for (uint32_t s = 0; s < substeps; ++s) {
        const float substep_alpha = static_cast<float>(s + 1) / static_cast<float>(substeps);

        auto t0 = Clock::now();
        const float gx = config_.gravity.x * h;
        const float gy = config_.gravity.y * h;
        const float gz = config_.gravity.z * h;

        float* __restrict px = particles_.pos_x.data();
        float* __restrict py = particles_.pos_y.data();
        float* __restrict pz = particles_.pos_z.data();
        float* __restrict ox = particles_.prev_x.data();
        float* __restrict oy = particles_.prev_y.data();
        float* __restrict oz = particles_.prev_z.data();
        float* __restrict vx = particles_.vel_x.data();
        float* __restrict vy = particles_.vel_y.data();
        float* __restrict vz = particles_.vel_z.data();

        jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                ox[i] = px[i];
                oy[i] = py[i];
                oz[i] = pz[i];
                vx[i] += gx;
                vy[i] += gy;
                vz[i] += gz;
                px[i] += vx[i] * h;
                py[i] += vy[i] * h;
                pz[i] += vz[i] * h;
            }
        });
        stats_.predict_ms += ms_since(t0);

        auto t1 = Clock::now();
        grid_.build(px, py, pz, particles_.count);
        gather_sorted_positions();

        const uint32_t iters = std::max(1u, config_.solver_iterations);
        for (uint32_t it = 0; it < iters; ++it) {
            compute_lambda_sorted();
            compute_delta_pos_sorted();
            enforce_boundaries_sorted(substep_alpha);
        }

        scatter_sorted_positions();
        stats_.constraints_ms += ms_since(t1);

        auto t2 = Clock::now();
        const float inv_h = 1.0f / h;
        const float max_v = config_.max_velocity;
        const float max_v2 = max_v * max_v;

        jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i])) {
                    px[i] = ox[i]; py[i] = oy[i]; pz[i] = oz[i];
                    vx[i] = vy[i] = vz[i] = 0.0f;
                    continue;
                }
                float nvx = (px[i] - ox[i]) * inv_h;
                float nvy = (py[i] - oy[i]) * inv_h;
                float nvz = (pz[i] - oz[i]) * inv_h;
                float v2 = nvx * nvx + nvy * nvy + nvz * nvz;
                if (v2 > max_v2) {
                    float sc = max_v / std::sqrt(v2);
                    nvx *= sc; nvy *= sc; nvz *= sc;
                }
                vx[i] = nvx;
                vy[i] = nvy;
                vz[i] = nvz;
            }
        });

        if (config_.xsph_viscosity > 0.0f) {
            apply_xsph_sorted();
        }
        stats_.integrate_ms += ms_since(t2);
    }

    stats_.total_ms = ms_since(t_total);
}

void PBFFluidSolver::compute_lambda_sorted() {
    const float H = config_.smoothing_radius;
    const float H2 = H * H;
    const float poly6_c = 315.0f / (64.0f * kPi * std::pow(H, 9.0f));
    const float spiky_c = -45.0f / (kPi * std::pow(H, 6.0f));
    const float inv_rho0 = 1.0f / config_.rest_density;
    const float mass = config_.particle_mass;
    const float m_poly6 = mass * poly6_c;
    const float m_spiky_inv_rho0 = mass * spiky_c * inv_rho0;
    const float eps = config_.epsilon_cfm;
    const uint32_t max_cell_n = config_.max_neighbors_per_cell;

    const float* __restrict px = spx_.data();
    const float* __restrict py = spy_.data();
    const float* __restrict pz = spz_.data();
    float* __restrict rho_out = density_.data();
    float* __restrict lam_out = lambda_.data();

    jobs_->parallel_for(particles_.count, 256, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const float xi = px[i], yi = py[i], zi = pz[i];
            float rho = 0.0f;
            float grad_i_x = 0.0f, grad_i_y = 0.0f, grad_i_z = 0.0f;
            float sum_grad_sq = 0.0f;

            grid_.query_sorted_ranges_3x3x3(xi, yi, zi, [&](uint32_t start, uint32_t stop) {
                uint32_t limit = std::min(stop, start + max_cell_n);
                for (uint32_t j = start; j < limit; ++j) {
                    float dx = xi - px[j];
                    float dy = yi - py[j];
                    float dz = zi - pz[j];
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= H2) continue;

                    float d = H2 - r2;
                    rho += m_poly6 * d * d * d;

                    if (j != i && r2 > 1e-12f) {
                        float r = std::sqrt(r2);
                        float hr = H - r;
                        float g = m_spiky_inv_rho0 * (hr * hr / r);
                        float gx = dx * g;
                        float gy = dy * g;
                        float gz = dz * g;
                        grad_i_x += gx;
                        grad_i_y += gy;
                        grad_i_z += gz;
                        sum_grad_sq += gx * gx + gy * gy + gz * gz;
                    }
                }
            });

            rho_out[i] = rho;
            float C = rho * inv_rho0 - 1.0f;
            if (C <= 0.0f) {
                lam_out[i] = 0.0f;
            } else {
                sum_grad_sq += grad_i_x * grad_i_x + grad_i_y * grad_i_y + grad_i_z * grad_i_z;
                lam_out[i] = -C / (sum_grad_sq + eps);
            }
        }
    });
}

void PBFFluidSolver::compute_delta_pos_sorted() {
    const float H = config_.smoothing_radius;
    const float H2 = H * H;
    const float poly6_c = 315.0f / (64.0f * kPi * std::pow(H, 9.0f));
    const float spiky_c = -45.0f / (kPi * std::pow(H, 6.0f));
    const float inv_rho0 = 1.0f / config_.rest_density;
    const float m_spiky_inv_rho0 = config_.particle_mass * spiky_c * inv_rho0;
    const float dq = config_.scorr_dq_ratio * H;
    const float d_dq = H2 - dq * dq;
    const float inv_w_dq = 1.0f / std::max(poly6_c * d_dq * d_dq * d_dq, 1e-6f);
    const float poly6_over_wdq = poly6_c * inv_w_dq;
    const float k_scorr = config_.scorr_k;
    const uint32_t max_cell_n = config_.max_neighbors_per_cell;
    const float max_dp = H * 0.5f;

    float* __restrict px = spx_.data();
    float* __restrict py = spy_.data();
    float* __restrict pz = spz_.data();
    const float* __restrict lam = lambda_.data();
    float* __restrict dx_out = s_dx_.data();
    float* __restrict dy_out = s_dy_.data();
    float* __restrict dz_out = s_dz_.data();

    jobs_->parallel_for(particles_.count, 256, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const float xi = px[i], yi = py[i], zi = pz[i];
            const float li = lam[i];
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;

            grid_.query_sorted_ranges_3x3x3(xi, yi, zi, [&](uint32_t start, uint32_t stop) {
                uint32_t limit = std::min(stop, start + max_cell_n);
                for (uint32_t j = start; j < limit; ++j) {
                    if (j == i) continue;
                    float dx = xi - px[j];
                    float dy = yi - py[j];
                    float dz = zi - pz[j];
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= H2 || r2 < 1e-12f) continue;

                    float r = std::sqrt(r2);
                    float d = H2 - r2;
                    float ratio = poly6_over_wdq * d * d * d;
                    float r2_s = ratio * ratio;
                    float scorr = -k_scorr * (r2_s * r2_s);

                    float hr = H - r;
                    float coeff = (li + lam[j] + scorr) * (m_spiky_inv_rho0 * (hr * hr / r));
                    sx += dx * coeff;
                    sy += dy * coeff;
                    sz += dz * coeff;
                }
            });

            float dlen2 = sx * sx + sy * sy + sz * sz;
            if (dlen2 > max_dp * max_dp) {
                float sc = max_dp / std::sqrt(dlen2);
                sx *= sc; sy *= sc; sz *= sc;
            }
            dx_out[i] = sx;
            dy_out[i] = sy;
            dz_out[i] = sz;
        }
    });

    jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            px[i] += dx_out[i];
            py[i] += dy_out[i];
            pz[i] += dz_out[i];
        }
    });
}

void PBFFluidSolver::enforce_boundaries_sorted(float substep_alpha) {
    float* __restrict px = spx_.data();
    float* __restrict py = spy_.data();
    float* __restrict pz = spz_.data();
    const Vec3 bmin = config_.bounds_min;
    const Vec3 bmax = config_.bounds_max;
    const size_t col_count = colliders_.size();
    const float rad = config_.smoothing_radius * 0.25f;

    interp_colliders_.resize(col_count);
    for (size_t c = 0; c < col_count; ++c) {
        interp_colliders_[c] = colliders_[c].interpolated(substep_alpha);
    }
    const Collider* cols = interp_colliders_.data();

    jobs_->parallel_for(particles_.count, 1024, [=](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            px[i] = clampf(px[i], bmin.x, bmax.x);
            py[i] = clampf(py[i], bmin.y, bmax.y);
            pz[i] = clampf(pz[i], bmin.z, bmax.z);

            for (size_t c = 0; c < col_count; ++c) {
                const Collider& col = cols[c];
                if (col.type == ColliderType::SPHERE) {
                    float dx = px[i] - col.pos_a.x;
                    float dy = py[i] - col.pos_a.y;
                    float dz = pz[i] - col.pos_a.z;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    float min_d = col.radius + rad;
                    if (d2 < min_d * min_d && d2 > 1e-12f) {
                        float d = std::sqrt(d2);
                        float push = (min_d - d) / d;
                        px[i] += dx * push;
                        py[i] += dy * push;
                        pz[i] += dz * push;
                    }
                } else if (col.type == ColliderType::CAPSULE) {
                    Vec3 p{px[i], py[i], pz[i]};
                    Vec3 ab = col.pos_b - col.pos_a;
                    float ab2 = ab.length_sq();
                    float t = (ab2 > 1e-10f) ? clampf((p - col.pos_a).dot(ab) / ab2, 0.0f, 1.0f) : 0.0f;
                    Vec3 diff = p - (col.pos_a + ab * t);
                    float d2 = diff.length_sq();
                    float min_d = col.radius + rad;
                    if (d2 < min_d * min_d && d2 > 1e-12f) {
                        float d = std::sqrt(d2);
                        Vec3 push = diff * ((min_d - d) / d);
                        px[i] += push.x; py[i] += push.y; pz[i] += push.z;
                    }
                } else if (col.type == ColliderType::BOX) {
                    Vec3 local = col.rot.inv_rotate(Vec3{px[i], py[i], pz[i]} - col.pos_a);
                    Vec3 he = col.pos_b + Vec3{rad, rad, rad};
                    if (std::abs(local.x) < he.x && std::abs(local.y) < he.y && std::abs(local.z) < he.z) {
                        float dx = he.x - std::abs(local.x);
                        float dy = he.y - std::abs(local.y);
                        float dz = he.z - std::abs(local.z);
                        Vec3 lc{0, 0, 0};
                        if (dx <= dy && dx <= dz) lc.x = (local.x >= 0.0f ? dx : -dx);
                        else if (dy <= dx && dy <= dz) lc.y = (local.y >= 0.0f ? dy : -dy);
                        else lc.z = (local.z >= 0.0f ? dz : -dz);
                        Vec3 wc = col.rot.rotate(lc);
                        px[i] += wc.x; py[i] += wc.y; pz[i] += wc.z;
                    }
                }
            }

            // Re-clamp to tank bounds AFTER collider projection so moving colliders near walls/floor
            // can never push fluid particles outside the container!
            px[i] = clampf(px[i], bmin.x, bmax.x);
            py[i] = clampf(py[i], bmin.y, bmax.y);
            pz[i] = clampf(pz[i], bmin.z, bmax.z);
        }
    });
}

void PBFFluidSolver::apply_xsph_sorted() {
    const uint32_t n = particles_.count;
    const uint32_t* __restrict entries = grid_.dense_entries();
    const float* __restrict vx_orig = particles_.vel_x.data();
    const float* __restrict vy_orig = particles_.vel_y.data();
    const float* __restrict vz_orig = particles_.vel_z.data();

    for (uint32_t k = 0; k < n; ++k) {
        uint32_t orig = entries[k];
        svx_[k] = vx_orig[orig];
        svy_[k] = vy_orig[orig];
        svz_[k] = vz_orig[orig];
    }

    const float H = config_.smoothing_radius;
    const float H2 = H * H;
    const float m_poly6_inv_rho0 = (315.0f / (64.0f * kPi * std::pow(H, 9.0f))) * config_.particle_mass / config_.rest_density;
    const float c_xsph = config_.xsph_viscosity;
    const uint32_t max_cell_n = config_.max_neighbors_per_cell;

    const float* __restrict px = spx_.data();
    const float* __restrict py = spy_.data();
    const float* __restrict pz = spz_.data();
    const float* __restrict svx = svx_.data();
    const float* __restrict svy = svy_.data();
    const float* __restrict svz = svz_.data();
    float* __restrict ovx = s_out_vx_.data();
    float* __restrict ovy = s_out_vy_.data();
    float* __restrict ovz = s_out_vz_.data();

    jobs_->parallel_for(n, 256, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const float xi = px[i], yi = py[i], zi = pz[i];
            const float vxi = svx[i], vyi = svy[i], vzi = svz[i];
            float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;

            grid_.query_sorted_ranges_3x3x3(xi, yi, zi, [&](uint32_t start, uint32_t stop) {
                uint32_t limit = std::min(stop, start + max_cell_n);
                for (uint32_t j = start; j < limit; ++j) {
                    if (j == i) continue;
                    float dx = xi - px[j];
                    float dy = yi - py[j];
                    float dz = zi - pz[j];
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= H2) continue;
                    float d = H2 - r2;
                    float w = m_poly6_inv_rho0 * d * d * d;
                    dvx += (svx[j] - vxi) * w;
                    dvy += (svy[j] - vyi) * w;
                    dvz += (svz[j] - vzi) * w;
                }
            });

            ovx[i] = vxi + c_xsph * dvx;
            ovy[i] = vyi + c_xsph * dvy;
            ovz[i] = vzi + c_xsph * dvz;
        }
    });

    float* __restrict vx_dst = particles_.vel_x.data();
    float* __restrict vy_dst = particles_.vel_y.data();
    float* __restrict vz_dst = particles_.vel_z.data();
    for (uint32_t k = 0; k < n; ++k) {
        uint32_t orig = entries[k];
        vx_dst[orig] = ovx[k];
        vy_dst[orig] = ovy[k];
        vz_dst[orig] = ovz[k];
    }
}

void PBFFluidSolver::pack_multimesh_buffer(float* out_floats, float particle_scale, bool include_color) const {
    const uint32_t stride = include_color ? 16u : 12u;
    const float* __restrict px = particles_.pos_x.data();
    const float* __restrict py = particles_.pos_y.data();
    const float* __restrict pz = particles_.pos_z.data();
    const float* __restrict vx = particles_.vel_x.data();
    const float* __restrict vy = particles_.vel_y.data();
    const float* __restrict vz = particles_.vel_z.data();

    for (uint32_t i = 0; i < particles_.count; ++i) {
        float* dst = out_floats + i * stride;
        dst[0]  = particle_scale; dst[1]  = 0.0f;           dst[2]  = 0.0f;           dst[3]  = px[i];
        dst[4]  = 0.0f;           dst[5]  = particle_scale; dst[6]  = 0.0f;           dst[7]  = py[i];
        dst[8]  = 0.0f;           dst[9]  = 0.0f;           dst[10] = particle_scale; dst[11] = pz[i];
        if (include_color) {
            float speed = std::sqrt(vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
            float foam = std::min(speed * 0.22f, 1.0f);
            dst[12] = 0.08f + 0.85f * foam;
            dst[13] = 0.45f + 0.50f * foam;
            dst[14] = 0.88f + 0.12f * foam;
            dst[15] = 0.92f;
        }
    }
}

} // namespace xpbd
