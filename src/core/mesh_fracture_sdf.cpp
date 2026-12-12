#include "mesh_fracture_sdf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

namespace xpbd {

namespace {

inline float sdf_rand_unit(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float hash3_f(float x, float y, float z) {
    float h = std::sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453f;
    return h - std::floor(h);
}

inline float noise3_smooth(const Vec3& p) {
    Vec3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Vec3 f{p.x - i.x, p.y - i.y, p.z - i.z};
    f.x = f.x * f.x * (3.0f - 2.0f * f.x);
    f.y = f.y * f.y * (3.0f - 2.0f * f.y);
    f.z = f.z * f.z * (3.0f - 2.0f * f.z);

    auto h = [&](float dx, float dy, float dz) { return hash3_f(i.x + dx, i.y + dy, i.z + dz); };
    float n00 = h(0, 0, 0) + (h(1, 0, 0) - h(0, 0, 0)) * f.x;
    float n10 = h(0, 1, 0) + (h(1, 1, 0) - h(0, 1, 0)) * f.x;
    float n01 = h(0, 0, 1) + (h(1, 0, 1) - h(0, 0, 1)) * f.x;
    float n11 = h(0, 1, 1) + (h(1, 1, 1) - h(0, 1, 1)) * f.x;
    float n0 = n00 + (n10 - n00) * f.y;
    float n1 = n01 + (n11 - n01) * f.y;
    return n0 + (n1 - n0) * f.z;
}

inline float fbm3_crater(const Vec3& p) {
    float v = 0.0f;
    float a = 0.5f;
    Vec3 q = p;
    for (int i = 0; i < 3; ++i) {
        v += a * (noise3_smooth(q) * 2.0f - 1.0f);
        q = q * 2.09f + Vec3{13.7f, 29.3f, 7.1f};
        a *= 0.5f;
    }
    return v;
}

inline Vec3 canonical_dir(const Vec3& n) {
    if (std::abs(n.x) > 1e-4f) return (n.x > 0.0f) ? n : -n;
    if (std::abs(n.y) > 1e-4f) return (n.y > 0.0f) ? n : -n;
    return (n.z >= 0.0f) ? n : -n;
}

// Exact point-to-triangle squared distance (Ericson, Real-Time Collision Detection 5.1.5)
float point_triangle_dist_sq(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a;
    Vec3 ac = c - a;
    Vec3 ap = p - a;
    float d1 = ab.dot(ap);
    float d2 = ac.dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return ap.length_sq();

    Vec3 bp = p - b;
    float d3 = ab.dot(bp);
    float d4 = ac.dot(bp);
    if (d3 >= 0.0f && d4 <= d3) return bp.length_sq();

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / std::max(1e-12f, d1 - d3);
        return (p - (a + ab * v)).length_sq();
    }

    Vec3 cp = p - c;
    float d5 = ab.dot(cp);
    float d6 = ac.dot(cp);
    if (d6 >= 0.0f && d5 <= d6) return cp.length_sq();

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / std::max(1e-12f, d2 - d6);
        return (p - (a + ac * w)).length_sq();
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_sq();
    }

    float denom = 1.0f / std::max(1e-12f, va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    Vec3 closest = a + ab * v + ac * w;
    return (p - closest).length_sq();
}

// +Z ray vs triangle hit Z coordinate (returns true if hit)
bool ray_z_hit_triangle(float rx, float ry, const Vec3& a, const Vec3& b, const Vec3& c, float& out_z) {
    float e1x = b.x - a.x, e1y = b.y - a.y;
    float e2x = c.x - a.x, e2y = c.y - a.y;
    float det = e1x * e2y - e1y * e2x;
    if (std::abs(det) < 1e-10f) return false;
    float inv_det = 1.0f / det;
    float tx = rx - a.x, ty = ry - a.y;
    float u = (tx * e2y - ty * e2x) * inv_det;
    if (u < 0.0f || u > 1.0f) return false;
    float v = (e1x * ty - e1y * tx) * inv_det;
    if (v < 0.0f || (u + v) > 1.0f) return false;
    out_z = a.z + u * (b.z - a.z) + v * (c.z - a.z);
    return true;
}

inline ArtistTriVertex lerp_artist_vert(const ArtistTriVertex& a, const ArtistTriVertex& b, float t) {
    ArtistTriVertex r;
    r.pos = a.pos + (b.pos - a.pos) * t;
    r.normal = (a.normal + (b.normal - a.normal) * t).normalized();
    r.u = a.u + (b.u - a.u) * t;
    r.v = a.v + (b.v - a.v) * t;
    r.is_interior = (a.is_interior > 0.5f || b.is_interior > 0.5f) ? 1.0f : 0.0f;
    return r;
}

// Clip polygon (ArtistTriVertex loop) to half-space: n.dot(p) <= d
// Also records any crossing edge segment lying on the cut plane!
void clip_poly_to_plane(
    const std::vector<ArtistTriVertex>& in_poly,
    const Vec3& n,
    float d,
    std::vector<ArtistTriVertex>& out_poly,
    std::vector<Vec3>& out_cut_pts
) {
    out_poly.clear();
    if (in_poly.size() < 3) return;
    constexpr float kEps = 1e-5f;

    const size_t cnt = in_poly.size();
    for (size_t i = 0; i < cnt; ++i) {
        const auto& a = in_poly[i];
        const auto& b = in_poly[(i + 1) % cnt];
        float da = n.dot(a.pos) - d;
        float db = n.dot(b.pos) - d;
        bool in_a = (da <= kEps);
        bool in_b = (db <= kEps);

        if (in_a) {
            out_poly.push_back(a);
            if (std::abs(da) <= kEps * 2.0f) out_cut_pts.push_back(a.pos);
        }
        if (in_a != in_b) {
            float denom = da - db;
            float t = (std::abs(denom) > 1e-10f) ? std::clamp(da / denom, 0.0f, 1.0f) : 0.5f;
            ArtistTriVertex mid = lerp_artist_vert(a, b, t);
            out_poly.push_back(mid);
            out_cut_pts.push_back(mid.pos);
        }
    }
}

template <typename T>
inline void append_bytes(std::vector<uint8_t>& buf, const T& val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

template <typename T>
inline bool read_bytes(const uint8_t* data, size_t len, size_t& cursor, T& out) {
    if (cursor + sizeof(T) > len) return false;
    std::memcpy(&out, data + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

} // namespace

// =============================================================================
// Exact Signed Tetrahedron Volume & Centroid
// =============================================================================

MeshMassProperties compute_mesh_volume_and_centroid(
    const std::vector<ArtistTriVertex>& verts,
    const std::vector<uint32_t>& indices
) {
    MeshMassProperties mp;
    if (verts.empty() || indices.size() < 3) return mp;

    Vec3 bmin{1e30f, 1e30f, 1e30f};
    Vec3 bmax{-1e30f, -1e30f, -1e30f};
    for (const auto& v : verts) {
        bmin.x = std::min(bmin.x, v.pos.x); bmin.y = std::min(bmin.y, v.pos.y); bmin.z = std::min(bmin.z, v.pos.z);
        bmax.x = std::max(bmax.x, v.pos.x); bmax.y = std::max(bmax.y, v.pos.y); bmax.z = std::max(bmax.z, v.pos.z);
    }
    mp.aabb_min = bmin;
    mp.aabb_max = bmax;
    Vec3 ref = (bmin + bmax) * 0.5f; // Shift origin to AABB center for maximum floating-point precision!

    double signed_vol6 = 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
        Vec3 p0 = verts[i0].pos - ref;
        Vec3 p1 = verts[i1].pos - ref;
        Vec3 p2 = verts[i2].pos - ref;
        double v6 = static_cast<double>(p0.dot(p1.cross(p2)));
        signed_vol6 += v6;
        cx += v6 * static_cast<double>(p0.x + p1.x + p2.x);
        cy += v6 * static_cast<double>(p0.y + p1.y + p2.y);
        cz += v6 * static_cast<double>(p0.z + p1.z + p2.z);
    }

    double vol = std::abs(signed_vol6) / 6.0;
    if (vol > 1e-7 && std::abs(signed_vol6) > 1e-9) {
        mp.volume = static_cast<float>(vol);
        mp.centroid = ref + Vec3{
            static_cast<float>(cx / (4.0 * signed_vol6)),
            static_cast<float>(cy / (4.0 * signed_vol6)),
            static_cast<float>(cz / (4.0 * signed_vol6))
        };
    } else {
        // Fallback for non-watertight open sheets: bounding box estimate
        Vec3 ext = bmax - bmin;
        mp.volume = std::max(1e-4f, ext.x * ext.y * ext.z * 0.45f);
        mp.centroid = ref;
    }
    return mp;
}

// =============================================================================
// MeshSDF (Narrow-Band Exact Grid SDF + Volumetric Crater Carving + Surface Nets)
// =============================================================================

void MeshSDF::clear() {
    nx_ = ny_ = nz_ = 0;
    phi_.clear();
    carved_mask_.clear();
}

void MeshSDF::build_from_mesh(
    const std::vector<ArtistTriVertex>& verts,
    const std::vector<uint32_t>& indices,
    uint32_t max_axis_res,
    float padding
) {
    clear();
    if (verts.empty() || indices.size() < 3) return;

    Vec3 bmin{1e30f, 1e30f, 1e30f};
    Vec3 bmax{-1e30f, -1e30f, -1e30f};
    for (const auto& v : verts) {
        bmin.x = std::min(bmin.x, v.pos.x); bmin.y = std::min(bmin.y, v.pos.y); bmin.z = std::min(bmin.z, v.pos.z);
        bmax.x = std::max(bmax.x, v.pos.x); bmax.y = std::max(bmax.y, v.pos.y); bmax.z = std::max(bmax.z, v.pos.z);
    }

    max_axis_res = std::clamp(max_axis_res, 8u, 40u);
    Vec3 pad{padding, padding, padding};
    bmin -= pad;
    bmax += pad;
    Vec3 span = bmax - bmin;
    float max_span = std::max({span.x, span.y, span.z, 0.1f});
    voxel_size_ = max_span / static_cast<float>(max_axis_res - 1u);
    origin_ = bmin;
    nx_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.x / voxel_size_)) + 1u);
    ny_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.y / voxel_size_)) + 1u);
    nz_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.z / voxel_size_)) + 1u);

    const size_t total = static_cast<size_t>(nx_) * ny_ * nz_;
    phi_.assign(total, 1e6f);
    carved_mask_.assign(total, 0u);

    struct TriData {
        Vec3 a, b, c;
        Vec3 min_p, max_p;
    };
    std::vector<TriData> tris;
    tris.reserve(indices.size() / 3u);
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
        TriData t;
        t.a = verts[i0].pos; t.b = verts[i1].pos; t.c = verts[i2].pos;
        t.min_p = {std::min({t.a.x, t.b.x, t.c.x}), std::min({t.a.y, t.b.y, t.c.y}), std::min({t.a.z, t.b.z, t.c.z})};
        t.max_p = {std::max({t.a.x, t.b.x, t.c.x}), std::max({t.a.y, t.b.y, t.c.y}), std::max({t.a.z, t.b.z, t.c.z})};
        tris.push_back(t);
    }

    // 1. Exact unsigned distance in narrow band around every triangle (fast localized AABB sweep)
    const float band = voxel_size_ * 3.5f;
    for (const auto& t : tris) {
        int x0 = std::max(0, static_cast<int>(std::floor((t.min_p.x - band - origin_.x) / voxel_size_)));
        int y0 = std::max(0, static_cast<int>(std::floor((t.min_p.y - band - origin_.y) / voxel_size_)));
        int z0 = std::max(0, static_cast<int>(std::floor((t.min_p.z - band - origin_.z) / voxel_size_)));
        int x1 = std::min(static_cast<int>(nx_) - 1, static_cast<int>(std::ceil((t.max_p.x + band - origin_.x) / voxel_size_)));
        int y1 = std::min(static_cast<int>(ny_) - 1, static_cast<int>(std::ceil((t.max_p.y + band - origin_.y) / voxel_size_)));
        int z1 = std::min(static_cast<int>(nz_) - 1, static_cast<int>(std::ceil((t.max_p.z + band - origin_.z) / voxel_size_)));

        for (int z = z0; z <= z1; ++z) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    Vec3 p = voxel_pos(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
                    float d2 = point_triangle_dist_sq(p, t.a, t.b, t.c);
                    size_t id = idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
                    if (d2 < phi_[id] * phi_[id]) {
                        phi_[id] = std::sqrt(d2);
                    }
                }
            }
        }
    }

    // 2. Two-pass 3D Chamfer/Fast-Sweeping propagation to fill distances beyond narrow band smoothly!
    const float diag2 = voxel_size_ * 1.4142135f;
    auto sweep = [&](int sx, int ex, int dx, int sy, int ey, int dy, int sz, int ez, int dz) {
        for (int z = sz; z != ez; z += dz) {
            for (int y = sy; y != ey; y += dy) {
                for (int x = sx; x != ex; x += dx) {
                    float best = phi_[idx(x, y, z)];
                    if (x - dx >= 0 && x - dx < static_cast<int>(nx_)) best = std::min(best, phi_[idx(x - dx, y, z)] + voxel_size_);
                    if (y - dy >= 0 && y - dy < static_cast<int>(ny_)) best = std::min(best, phi_[idx(x, y - dy, z)] + voxel_size_);
                    if (z - dz >= 0 && z - dz < static_cast<int>(nz_)) best = std::min(best, phi_[idx(x, y, z - dz)] + voxel_size_);
                    if (x - dx >= 0 && x - dx < static_cast<int>(nx_) && y - dy >= 0 && y - dy < static_cast<int>(ny_))
                        best = std::min(best, phi_[idx(x - dx, y - dy, z)] + diag2);
                    phi_[idx(x, y, z)] = best;
                }
            }
        }
    };
    sweep(0, nx_, 1, 0, ny_, 1, 0, nz_, 1);
    sweep(nx_ - 1, -1, -1, ny_ - 1, -1, -1, nz_ - 1, -1, -1);

    // 3. Exact Z-column ray parity sign pass (handles hollow arches, windows, tori & concave meshes!)
    std::vector<float> z_hits;
    z_hits.reserve(16);
    for (uint32_t y = 0; y < ny_; ++y) {
        float ry = origin_.y + static_cast<float>(y) * voxel_size_ + 0.000173f;
        for (uint32_t x = 0; x < nx_; ++x) {
            float rx = origin_.x + static_cast<float>(x) * voxel_size_ + 0.000291f;
            z_hits.clear();
            for (const auto& t : tris) {
                if (rx < t.min_p.x || rx > t.max_p.x || ry < t.min_p.y || ry > t.max_p.y) continue;
                float zh = 0.0f;
                if (ray_z_hit_triangle(rx, ry, t.a, t.b, t.c, zh)) {
                    z_hits.push_back(zh);
                }
            }
            if (z_hits.empty()) continue;
            std::sort(z_hits.begin(), z_hits.end());

            size_t h_ptr = 0;
            bool inside = false;
            for (uint32_t z = 0; z < nz_; ++z) {
                float pz = origin_.z + static_cast<float>(z) * voxel_size_;
                while (h_ptr < z_hits.size() && z_hits[h_ptr] <= pz) {
                    inside = !inside;
                    ++h_ptr;
                }
                if (inside) {
                    phi_[idx(x, y, z)] = -phi_[idx(x, y, z)];
                }
            }
        }
    }
}

void MeshSDF::build_box_sdf(const Vec3& half_extents, uint32_t max_axis_res, float padding) {
    clear();
    max_axis_res = std::clamp(max_axis_res, 8u, 40u);
    Vec3 he = {std::max(0.05f, half_extents.x), std::max(0.05f, half_extents.y), std::max(0.05f, half_extents.z)};
    Vec3 bmin = -he - Vec3{padding, padding, padding};
    Vec3 bmax =  he + Vec3{padding, padding, padding};
    Vec3 span = bmax - bmin;
    float max_span = std::max({span.x, span.y, span.z, 0.1f});
    voxel_size_ = max_span / static_cast<float>(max_axis_res - 1u);
    origin_ = bmin;
    nx_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.x / voxel_size_)) + 1u);
    ny_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.y / voxel_size_)) + 1u);
    nz_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.z / voxel_size_)) + 1u);

    const size_t total = static_cast<size_t>(nx_) * ny_ * nz_;
    phi_.assign(total, 0.0f);
    carved_mask_.assign(total, 0u);

    for (uint32_t z = 0; z < nz_; ++z) {
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                Vec3 p = voxel_pos(x, y, z);
                Vec3 q{std::abs(p.x) - he.x, std::abs(p.y) - he.y, std::abs(p.z) - he.z};
                Vec3 q_pos{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
                float d = q_pos.length() + std::min(std::max({q.x, q.y, q.z}), 0.0f);
                phi_[idx(x, y, z)] = d;
            }
        }
    }
}

void MeshSDF::build_ellipsoid_sdf(const Vec3& radii, uint32_t max_axis_res, float padding) {
    clear();
    max_axis_res = std::clamp(max_axis_res, 8u, 40u);
    Vec3 r = {std::max(0.08f, radii.x), std::max(0.08f, radii.y), std::max(0.08f, radii.z)};
    Vec3 bmin = -r - Vec3{padding, padding, padding};
    Vec3 bmax =  r + Vec3{padding, padding, padding};
    Vec3 span = bmax - bmin;
    float max_span = std::max({span.x, span.y, span.z, 0.1f});
    voxel_size_ = max_span / static_cast<float>(max_axis_res - 1u);
    origin_ = bmin;
    nx_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.x / voxel_size_)) + 1u);
    ny_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.y / voxel_size_)) + 1u);
    nz_ = std::max(4u, static_cast<uint32_t>(std::ceil(span.z / voxel_size_)) + 1u);

    const size_t total = static_cast<size_t>(nx_) * ny_ * nz_;
    phi_.assign(total, 0.0f);
    carved_mask_.assign(total, 0u);

    for (uint32_t z = 0; z < nz_; ++z) {
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                Vec3 p = voxel_pos(x, y, z);
                // Organic sculpted boulder rock surface via subtle 3D FBM!
                Vec3 pr{p.x / r.x, p.y / r.y, p.z / r.z};
                float k0 = pr.length();
                float d = (k0 - 1.0f) * std::min({r.x, r.y, r.z}) + fbm3_crater(p * 1.9f) * 0.06f;
                phi_[idx(x, y, z)] = d;
            }
        }
    }
}

float MeshSDF::sample(const Vec3& p) const {
    if (!valid()) return 1e6f;
    float fx = (p.x - origin_.x) / voxel_size_;
    float fy = (p.y - origin_.y) / voxel_size_;
    float fz = (p.z - origin_.z) / voxel_size_;

    float cx = std::clamp(fx, 0.0f, static_cast<float>(nx_ - 2u));
    float cy = std::clamp(fy, 0.0f, static_cast<float>(ny_ - 2u));
    float cz = std::clamp(fz, 0.0f, static_cast<float>(nz_ - 2u));

    uint32_t x0 = static_cast<uint32_t>(cx), y0 = static_cast<uint32_t>(cy), z0 = static_cast<uint32_t>(cz);
    float tx = cx - static_cast<float>(x0);
    float ty = cy - static_cast<float>(y0);
    float tz = cz - static_cast<float>(z0);

    float c000 = phi_[idx(x0, y0, z0)],     c100 = phi_[idx(x0 + 1, y0, z0)];
    float c010 = phi_[idx(x0, y0 + 1, z0)], c110 = phi_[idx(x0 + 1, y0 + 1, z0)];
    float c001 = phi_[idx(x0, y0, z0 + 1)], c101 = phi_[idx(x0 + 1, y0, z0 + 1)];
    float c011 = phi_[idx(x0, y0 + 1, z0 + 1)], c111 = phi_[idx(x0 + 1, y0 + 1, z0 + 1)];

    float c00 = c000 + (c100 - c000) * tx;
    float c10 = c010 + (c110 - c010) * tx;
    float c01 = c001 + (c101 - c001) * tx;
    float c11 = c011 + (c111 - c011) * tx;
    float c0 = c00 + (c10 - c00) * ty;
    float c1 = c01 + (c11 - c01) * ty;
    float val = c0 + (c1 - c0) * tz;

    // Add outside-grid Euclidean distance if queried beyond grid bounds
    float dx = std::max({0.0f, origin_.x - p.x, p.x - (origin_.x + static_cast<float>(nx_ - 1u) * voxel_size_)});
    float dy = std::max({0.0f, origin_.y - p.y, p.y - (origin_.y + static_cast<float>(ny_ - 1u) * voxel_size_)});
    float dz = std::max({0.0f, origin_.z - p.z, p.z - (origin_.z + static_cast<float>(nz_ - 1u) * voxel_size_)});
    float out_d = std::sqrt(dx * dx + dy * dy + dz * dz);
    return val + out_d;
}

Vec3 MeshSDF::normal(const Vec3& p) const {
    float e = std::max(0.01f, voxel_size_ * 0.5f);
    Vec3 g{
        sample({p.x + e, p.y, p.z}) - sample({p.x - e, p.y, p.z}),
        sample({p.x, p.y + e, p.z}) - sample({p.x, p.y - e, p.z}),
        sample({p.x, p.y, p.z + e}) - sample({p.x, p.y, p.z - e})
    };
    return g.normalized();
}

std::vector<Vec3> MeshSDF::generate_sdf_guided_seeds(
    uint32_t count,
    FracturePattern pattern,
    uint32_t rng_seed
) const {
    std::vector<Vec3> seeds;
    if (!valid() || count == 0) return seeds;

    // Collect all solid interior voxels with thickness weight:
    // Thin bottlenecks (small |phi|) get slightly higher sampling priority so arches/pillars crack naturally!
    struct SolidSample {
        Vec3 pos;
        float depth;
    };
    std::vector<SolidSample> solids;
    float max_depth = 0.01f;
    for (uint32_t z = 0; z < nz_; ++z) {
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                float d = phi_[idx(x, y, z)];
                if (d < -voxel_size_ * 0.10f) {
                    solids.push_back({voxel_pos(x, y, z), -d});
                    max_depth = std::max(max_depth, -d);
                }
            }
        }
    }
    if (solids.empty()) {
        // Ultra-thin shell fallback: include near-surface voxels
        for (uint32_t z = 0; z < nz_; ++z)
            for (uint32_t y = 0; y < ny_; ++y)
                for (uint32_t x = 0; x < nx_; ++x)
                    if (phi_[idx(x, y, z)] < voxel_size_ * 0.45f)
                        solids.push_back({voxel_pos(x, y, z), 0.05f});
    }
    if (solids.empty()) return seeds;

    uint32_t rng = rng_seed ^ 0x5DF12345u;
    if (rng == 0) rng = 1u;

    // Mitchell's best-candidate blue-noise sampling INSIDE the SDF with thickness awareness!
    seeds.reserve(count);
    const uint32_t candidates_per_seed = 12u;
    for (uint32_t s = 0; s < count; ++s) {
        Vec3 best_p = solids[static_cast<size_t>(sdf_rand_unit(rng) * solids.size()) % solids.size()].pos;
        float best_score = -1.0f;

        for (uint32_t c = 0; c < candidates_per_seed; ++c) {
            const auto& cand = solids[static_cast<size_t>(sdf_rand_unit(rng) * solids.size()) % solids.size()];
            Vec3 p = cand.pos + Vec3{
                (sdf_rand_unit(rng) - 0.5f) * voxel_size_ * 0.6f,
                (sdf_rand_unit(rng) - 0.5f) * voxel_size_ * 0.6f,
                (sdf_rand_unit(rng) - 0.5f) * voxel_size_ * 0.6f
            };
            if (sample(p) > 0.0f) p = cand.pos;

            float min_d = 1e6f;
            for (const auto& prev : seeds) {
                Vec3 diff = p - prev;
                if (pattern == FracturePattern::WOOD_SPLINTER) {
                    diff.x *= 2.4f;
                    diff.z *= 2.4f;
                    diff.y *= 0.45f;
                }
                min_d = std::min(min_d, diff.length());
            }
            // Mild thickness bonus near thin arches/bottlenecks (1.0 .. 1.35x)
            float thin_bonus = 1.0f + 0.35f * (1.0f - std::clamp(cand.depth / max_depth, 0.0f, 1.0f));
            float score = (seeds.empty() ? 1.0f : min_d) * thin_bonus;
            if (score > best_score) {
                best_score = score;
                best_p = p;
            }
        }
        seeds.push_back(best_p);
    }
    return seeds;
}

uint32_t MeshSDF::carve_crater(
    const Vec3& local_center,
    float radius,
    float noise_amp,
    std::vector<Vec3>* out_carved_points
) {
    if (!valid() || radius <= 0.01f) return 0;
    const float bound_r = radius + std::abs(noise_amp) + voxel_size_ * 2.0f;
    int x0 = std::max(0, static_cast<int>(std::floor((local_center.x - bound_r - origin_.x) / voxel_size_)));
    int y0 = std::max(0, static_cast<int>(std::floor((local_center.y - bound_r - origin_.y) / voxel_size_)));
    int z0 = std::max(0, static_cast<int>(std::floor((local_center.z - bound_r - origin_.z) / voxel_size_)));
    int x1 = std::min(static_cast<int>(nx_) - 1, static_cast<int>(std::ceil((local_center.x + bound_r - origin_.x) / voxel_size_)));
    int y1 = std::min(static_cast<int>(ny_) - 1, static_cast<int>(std::ceil((local_center.y + bound_r - origin_.y) / voxel_size_)));
    int z1 = std::min(static_cast<int>(nz_) - 1, static_cast<int>(std::ceil((local_center.z + bound_r - origin_.z) / voxel_size_)));

    uint32_t carved = 0;
    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                Vec3 p = voxel_pos(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
                float n = fbm3_crater(p * 3.8f) * noise_amp;
                float d_crater = (p - local_center).length() - radius + n;
                size_t id = idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
                float old_phi = phi_[id];
                float new_phi = std::max(old_phi, -d_crater);
                if (new_phi > old_phi + 1e-4f) {
                    phi_[id] = new_phi;
                    carved_mask_[id] = 1u;
                    if (old_phi < 0.0f && new_phi >= 0.0f) {
                        ++carved;
                        if (out_carved_points && out_carved_points->size() < 48u && (carved % 2u == 1u)) {
                            out_carved_points->push_back(p);
                        }
                    }
                }
            }
        }
    }
    return carved;
}

float MeshSDF::estimate_solid_volume() const {
    if (!valid()) return 0.0f;
    uint32_t count = 0;
    for (float d : phi_) {
        if (d < 0.0f) ++count;
    }
    return static_cast<float>(count) * voxel_size_ * voxel_size_ * voxel_size_;
}

uint32_t MeshSDF::extract_disconnected_components(
    std::vector<DetachedComponent>& out_detached,
    uint32_t min_voxels,
    std::vector<Vec3>* out_erased_specks
) {
    out_detached.clear();
    if (!valid()) return 0;

    const size_t total = static_cast<size_t>(nx_) * ny_ * nz_;
    std::vector<int32_t> comp_id(total, -1);

    struct CompInfo {
        uint32_t count = 0;
        uint32_t min_x = 0xFFFFFFFFu, min_y = 0xFFFFFFFFu, min_z = 0xFFFFFFFFu;
        uint32_t max_x = 0, max_y = 0, max_z = 0;
        Vec3 pos_sum{0, 0, 0};
    };
    std::vector<CompInfo> comps;
    std::vector<uint32_t> queue;
    queue.reserve(1024);

    uint32_t global_min_y = 0xFFFFFFFFu;
    static constexpr int kDirs[6][3] = {
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}
    };

    for (uint32_t z = 0; z < nz_; ++z) {
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                size_t start = idx(x, y, z);
                if (phi_[start] >= 0.0f || comp_id[start] >= 0) continue;

                int32_t cid = static_cast<int32_t>(comps.size());
                CompInfo info;
                comp_id[start] = cid;
                queue.clear();
                queue.push_back(static_cast<uint32_t>(start));

                for (size_t qh = 0; qh < queue.size(); ++qh) {
                    uint32_t cur = queue[qh];
                    uint32_t cx = cur % nx_;
                    uint32_t cy = (cur / nx_) % ny_;
                    uint32_t cz = cur / (nx_ * ny_);

                    ++info.count;
                    info.min_x = std::min(info.min_x, cx); info.max_x = std::max(info.max_x, cx);
                    info.min_y = std::min(info.min_y, cy); info.max_y = std::max(info.max_y, cy);
                    info.min_z = std::min(info.min_z, cz); info.max_z = std::max(info.max_z, cz);
                    info.pos_sum += voxel_pos(cx, cy, cz);
                    global_min_y = std::min(global_min_y, cy);

                    for (int d = 0; d < 6; ++d) {
                        int nx_i = static_cast<int>(cx) + kDirs[d][0];
                        int ny_i = static_cast<int>(cy) + kDirs[d][1];
                        int nz_i = static_cast<int>(cz) + kDirs[d][2];
                        if (nx_i < 0 || nx_i >= static_cast<int>(nx_) ||
                            ny_i < 0 || ny_i >= static_cast<int>(ny_) ||
                            nz_i < 0 || nz_i >= static_cast<int>(nz_)) {
                            continue;
                        }
                        size_t nb = idx(static_cast<uint32_t>(nx_i), static_cast<uint32_t>(ny_i), static_cast<uint32_t>(nz_i));
                        if (phi_[nb] < 0.0f && comp_id[nb] < 0) {
                            comp_id[nb] = cid;
                            queue.push_back(static_cast<uint32_t>(nb));
                        }
                    }
                }
                comps.push_back(info);
            }
        }
    }

    if (comps.size() <= 1u) return 0u;

    // Anchor any component touching the grounded bottom support band (within 2 voxels of lowest solid voxel).
    std::vector<uint8_t> anchored(comps.size(), 0u);
    uint32_t anchored_count = 0;
    for (size_t i = 0; i < comps.size(); ++i) {
        if (comps[i].min_y <= global_min_y + 2u) {
            anchored[i] = 1u;
            ++anchored_count;
        }
    }
    if (anchored_count == 0u) {
        size_t best = 0;
        for (size_t i = 1; i < comps.size(); ++i) {
            if (comps[i].count > comps[best].count) best = i;
        }
        anchored[best] = 1u;
    }

    const float vox_vol = voxel_size_ * voxel_size_ * voxel_size_;
    for (size_t ci = 0; ci < comps.size(); ++ci) {
        if (anchored[ci]) continue;
        const CompInfo& info = comps[ci];
        if (info.count < min_voxels) {
            // Erase tiny floating specks cleanly into debris points!
            for (uint32_t z = info.min_z; z <= info.max_z; ++z) {
                for (uint32_t y = info.min_y; y <= info.max_y; ++y) {
                    for (uint32_t x = info.min_x; x <= info.max_x; ++x) {
                        size_t id = idx(x, y, z);
                        if (comp_id[id] == static_cast<int32_t>(ci)) {
                            phi_[id] = voxel_size_ * 0.75f;
                            carved_mask_[id] = 1u;
                            if (out_erased_specks && out_erased_specks->size() < 24u) {
                                out_erased_specks->push_back(voxel_pos(x, y, z));
                            }
                        }
                    }
                }
            }
            continue;
        }

        DetachedComponent det;
        det.centroid = info.pos_sum / static_cast<float>(info.count);
        det.volume = static_cast<float>(info.count) * vox_vol;
        Vec3 bmin = voxel_pos(info.min_x, info.min_y, info.min_z);
        Vec3 bmax = voxel_pos(info.max_x, info.max_y, info.max_z);
        det.half_extents = {
            std::max(voxel_size_ * 0.75f, (bmax.x - bmin.x) * 0.5f + voxel_size_ * 0.5f),
            std::max(voxel_size_ * 0.75f, (bmax.y - bmin.y) * 0.5f + voxel_size_ * 0.5f),
            std::max(voxel_size_ * 0.75f, (bmax.z - bmin.z) * 0.5f + voxel_size_ * 0.5f)
        };

        // Build tight child SDF centered in local COM space (padded by 2 voxels on every side for watertight Surface Nets!)
        uint32_t sx = (info.max_x - info.min_x + 1u) + 4u;
        uint32_t sy = (info.max_y - info.min_y + 1u) + 4u;
        uint32_t sz = (info.max_z - info.min_z + 1u) + 4u;
        det.sdf.nx_ = sx;
        det.sdf.ny_ = sy;
        det.sdf.nz_ = sz;
        det.sdf.voxel_size_ = voxel_size_;
        det.sdf.origin_ = Vec3{
            origin_.x + (static_cast<float>(info.min_x) - 2.0f) * voxel_size_ - det.centroid.x,
            origin_.y + (static_cast<float>(info.min_y) - 2.0f) * voxel_size_ - det.centroid.y,
            origin_.z + (static_cast<float>(info.min_z) - 2.0f) * voxel_size_ - det.centroid.z
        };
        const size_t ctotal = static_cast<size_t>(sx) * sy * sz;
        det.sdf.phi_.assign(ctotal, voxel_size_ * 1.5f);
        det.sdf.carved_mask_.assign(ctotal, 0u);

        uint32_t hull_stride = std::max(1u, info.count / 24u);
        uint32_t seen = 0;

        for (uint32_t lz = 0; lz < sz; ++lz) {
            int gz = static_cast<int>(info.min_z) - 2 + static_cast<int>(lz);
            for (uint32_t ly = 0; ly < sy; ++ly) {
                int gy = static_cast<int>(info.min_y) - 2 + static_cast<int>(ly);
                for (uint32_t lx = 0; lx < sx; ++lx) {
                    int gx = static_cast<int>(info.min_x) - 2 + static_cast<int>(lx);
                    if (gx < 0 || gx >= static_cast<int>(nx_) ||
                        gy < 0 || gy >= static_cast<int>(ny_) ||
                        gz < 0 || gz >= static_cast<int>(nz_)) {
                        continue;
                    }
                    size_t gid = idx(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), static_cast<uint32_t>(gz));
                    size_t lid = det.sdf.idx(lx, ly, lz);
                    if (comp_id[gid] == static_cast<int32_t>(ci)) {
                        det.sdf.phi_[lid] = phi_[gid];
                        det.sdf.carved_mask_[lid] = carved_mask_[gid];
                        if ((seen++ % hull_stride) == 0u && det.hull_verts.size() < 28u) {
                            det.hull_verts.push_back(voxel_pos(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), static_cast<uint32_t>(gz)) - det.centroid);
                        }
                    } else if (phi_[gid] >= 0.0f) {
                        det.sdf.phi_[lid] = phi_[gid];
                        det.sdf.carved_mask_[lid] = carved_mask_[gid];
                    }
                }
            }
        }

        // Clear severed component from parent SDF cleanly!
        for (uint32_t z = info.min_z; z <= info.max_z; ++z) {
            for (uint32_t y = info.min_y; y <= info.max_y; ++y) {
                for (uint32_t x = info.min_x; x <= info.max_x; ++x) {
                    size_t id = idx(x, y, z);
                    if (comp_id[id] == static_cast<int32_t>(ci)) {
                        phi_[id] = std::max(phi_[id], voxel_size_ * 0.75f);
                        carved_mask_[id] = 1u;
                    }
                }
            }
        }

        out_detached.push_back(std::move(det));
    }

    return static_cast<uint32_t>(out_detached.size());
}

void MeshSDF::extract_surface_mesh(
    uint32_t chunk_id,
    const float color[4],
    float uv_scale,
    std::vector<PackedChunkVertex>& out_verts,
    std::vector<uint32_t>& out_indices
) const {
    if (!valid()) return;
    const uint32_t cx_n = nx_ - 1u, cy_n = ny_ - 1u, cz_n = nz_ - 1u;
    std::vector<int32_t> cell_vert(static_cast<size_t>(cx_n) * cy_n * cz_n, -1);

    auto cidx = [&](uint32_t x, uint32_t y, uint32_t z) -> size_t {
        return (static_cast<size_t>(z) * cy_n + y) * cx_n + x;
    };

    static constexpr uint32_t kEdgePairs[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    // 1. Place 1 dual Surface Nets vertex inside every sign-changing cell
    for (uint32_t z = 0; z < cz_n; ++z) {
        for (uint32_t y = 0; y < cy_n; ++y) {
            for (uint32_t x = 0; x < cx_n; ++x) {
                float d[8];
                Vec3 p[8];
                uint8_t carved_any = 0;
                int neg_count = 0;
                for (int c = 0; c < 8; ++c) {
                    uint32_t vx = x + (c & 1u);
                    uint32_t vy = y + ((c >> 1) & 1u);
                    uint32_t vz = z + ((c >> 2) & 1u);
                    size_t vid = idx(vx, vy, vz);
                    d[c] = phi_[vid];
                    p[c] = voxel_pos(vx, vy, vz);
                    carved_any |= carved_mask_[vid];
                    if (d[c] < 0.0f) ++neg_count;
                }
                if (neg_count == 0 || neg_count == 8) continue;

                Vec3 avg{0, 0, 0};
                int crossings = 0;
                for (int e = 0; e < 12; ++e) {
                    int a = kEdgePairs[e][0], b = kEdgePairs[e][1];
                    if ((d[a] < 0.0f) != (d[b] < 0.0f)) {
                        float t = std::clamp(d[a] / (d[a] - d[b]), 0.0f, 1.0f);
                        avg += p[a] + (p[b] - p[a]) * t;
                        ++crossings;
                    }
                }
                if (crossings == 0) continue;
                Vec3 pos = avg / static_cast<float>(crossings);
                Vec3 nrm = normal(pos);

                PackedChunkVertex pv;
                pv.pos = pos;
                pv.normal = nrm;
                // Triplanar-style UV projection matching our Voronoi exterior/interior shader
                if (std::abs(nrm.y) > 0.7f) { pv.u = pos.x * uv_scale; pv.v = pos.z * uv_scale; }
                else if (std::abs(nrm.x) > 0.7f) { pv.u = pos.z * uv_scale; pv.v = pos.y * uv_scale; }
                else { pv.u = pos.x * uv_scale; pv.v = pos.y * uv_scale; }
                pv.chunk_id = chunk_id;
                pv.is_interior = carved_any ? 1.0f : 0.0f; // Carved craters automatically get craggy interior PBR!
                for (int c = 0; c < 4; ++c) pv.color[c] = color[c];

                cell_vert[cidx(x, y, z)] = static_cast<int32_t>(out_verts.size());
                out_verts.push_back(pv);
            }
        }
    }

    auto emit_quad = [&](int32_t v0, int32_t v1, int32_t v2, int32_t v3, const Vec3& expected_n) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        // Enforce Godot 4 CW front-face winding: (p2 - p0).cross(p1 - p0) aligns with outward normal!
        const Vec3& p0 = out_verts[static_cast<size_t>(v0)].pos;
        const Vec3& p1 = out_verts[static_cast<size_t>(v1)].pos;
        const Vec3& p2 = out_verts[static_cast<size_t>(v2)].pos;
        Vec3 cw_n = (p2 - p0).cross(p1 - p0);
        if (cw_n.dot(expected_n) >= 0.0f) {
            out_indices.push_back(static_cast<uint32_t>(v0));
            out_indices.push_back(static_cast<uint32_t>(v1));
            out_indices.push_back(static_cast<uint32_t>(v2));
            out_indices.push_back(static_cast<uint32_t>(v0));
            out_indices.push_back(static_cast<uint32_t>(v2));
            out_indices.push_back(static_cast<uint32_t>(v3));
        } else {
            out_indices.push_back(static_cast<uint32_t>(v0));
            out_indices.push_back(static_cast<uint32_t>(v3));
            out_indices.push_back(static_cast<uint32_t>(v2));
            out_indices.push_back(static_cast<uint32_t>(v0));
            out_indices.push_back(static_cast<uint32_t>(v2));
            out_indices.push_back(static_cast<uint32_t>(v1));
        }
    };

    // 2. Connect dual quads across every sign-changing interior grid edge!
    for (uint32_t z = 1; z < cz_n; ++z) {
        for (uint32_t y = 1; y < cy_n; ++y) {
            for (uint32_t x = 1; x < cx_n; ++x) {
                float d0 = phi_[idx(x, y, z)];
                // X-edge: (x,y,z) -> (x+1,y,z)
                if (x + 1 < nx_) {
                    float d1 = phi_[idx(x + 1, y, z)];
                    if ((d0 < 0.0f) != (d1 < 0.0f)) {
                        Vec3 n_out = (d0 < 0.0f) ? Vec3{1, 0, 0} : Vec3{-1, 0, 0};
                        emit_quad(cell_vert[cidx(x, y - 1, z - 1)], cell_vert[cidx(x, y, z - 1)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y - 1, z)], n_out);
                    }
                }
                // Y-edge: (x,y,z) -> (x,y+1,z)
                if (y + 1 < ny_) {
                    float d1 = phi_[idx(x, y + 1, z)];
                    if ((d0 < 0.0f) != (d1 < 0.0f)) {
                        Vec3 n_out = (d0 < 0.0f) ? Vec3{0, 1, 0} : Vec3{0, -1, 0};
                        emit_quad(cell_vert[cidx(x - 1, y, z - 1)], cell_vert[cidx(x - 1, y, z)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y, z - 1)], n_out);
                    }
                }
                // Z-edge: (x,y,z) -> (x,y,z+1)
                if (z + 1 < nz_) {
                    float d1 = phi_[idx(x, y, z + 1)];
                    if ((d0 < 0.0f) != (d1 < 0.0f)) {
                        Vec3 n_out = (d0 < 0.0f) ? Vec3{0, 0, 1} : Vec3{0, 0, -1};
                        emit_quad(cell_vert[cidx(x - 1, y - 1, z)], cell_vert[cidx(x, y - 1, z)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x - 1, y, z)], n_out);
                    }
                }
            }
        }
    }
}

// =============================================================================
// True Arbitrary Triangle-Mesh Voronoi Slicer (SDF-Guided + UV-Preserving!)
// =============================================================================

ArbitraryMeshFractureResult slice_arbitrary_mesh_voronoi(
    const std::vector<ArtistTriVertex>& mesh_verts,
    const std::vector<uint32_t>& mesh_indices,
    uint32_t cell_count,
    FracturePattern pattern,
    bool displace_interior,
    float interior_roughness,
    uint32_t rng_seed,
    uint32_t sdf_res
) {
    ArbitraryMeshFractureResult result;
    if (mesh_verts.empty() || mesh_indices.size() < 3 || cell_count == 0) return result;

    // 1. Build narrow-band SDF & generate thickness-aware seeds strictly INSIDE the solid mesh!
    MeshSDF sdf;
    sdf.build_from_mesh(mesh_verts, mesh_indices, sdf_res, 0.12f);
    std::vector<Vec3> seeds = sdf.generate_sdf_guided_seeds(cell_count, pattern, rng_seed);
    if (seeds.empty()) return result;

    struct CellPlane {
        uint32_t neighbor;
        Vec3 normal;
        float dist;
    };

    const size_t n_seeds = seeds.size();
    std::vector<int32_t> seed_to_cell(n_seeds, -1);
    std::map<uint64_t, VoronoiAdjacency> bond_map;

    std::vector<ArtistTriVertex> poly_a, poly_b;
    poly_a.reserve(16);
    poly_b.reserve(16);

    for (size_t si = 0; si < n_seeds; ++si) {
        const Vec3& s_i = seeds[si];

        // Build neighbor bisector planes for Voronoi cell si
        std::vector<CellPlane> planes;
        planes.reserve(n_seeds - 1u);
        for (size_t sj = 0; sj < n_seeds; ++sj) {
            if (si == sj) continue;
            Vec3 diff = seeds[sj] - s_i;
            float l = diff.length();
            if (l < 1e-5f) continue;
            Vec3 n = diff / l;
            float d = n.dot((s_i + seeds[sj]) * 0.5f);
            planes.push_back({static_cast<uint32_t>(sj), n, d});
        }
        // Sort nearest planes first so distant triangles cull immediately!
        std::sort(planes.begin(), planes.end(), [&](const CellPlane& a, const CellPlane& b) {
            return (seeds[a.neighbor] - s_i).length_sq() < (seeds[b.neighbor] - s_i).length_sq();
        });

        SlicedMeshCell cell;
        std::vector<std::vector<Vec3>> plane_cut_pts(planes.size());

        // Clip every artist triangle against cell si's Voronoi half-spaces!
        for (size_t ti = 0; ti + 2 < mesh_indices.size(); ti += 3) {
            uint32_t i0 = mesh_indices[ti], i1 = mesh_indices[ti + 1], i2 = mesh_indices[ti + 2];
            if (i0 >= mesh_verts.size() || i1 >= mesh_verts.size() || i2 >= mesh_verts.size()) continue;

            poly_a.clear();
            poly_a.push_back(mesh_verts[i0]);
            poly_a.push_back(mesh_verts[i1]);
            poly_a.push_back(mesh_verts[i2]);

            bool culled = false;
            for (size_t pi = 0; pi < planes.size(); ++pi) {
                clip_poly_to_plane(poly_a, planes[pi].normal, planes[pi].dist, poly_b, plane_cut_pts[pi]);
                poly_a.swap(poly_b);
                if (poly_a.size() < 3) { culled = true; break; }
            }
            if (culled || poly_a.size() < 3) continue;

            // Emit clipped exterior polygon preserving original Godot 4 CW winding & artist UVs!
            uint32_t base_v = static_cast<uint32_t>(cell.verts.size());
            for (const auto& v : poly_a) cell.verts.push_back(v);
            for (size_t k = 1; k + 1 < poly_a.size(); ++k) {
                cell.indices.push_back(base_v);
                cell.indices.push_back(base_v + static_cast<uint32_t>(k));
                cell.indices.push_back(base_v + static_cast<uint32_t>(k + 1));
            }
        }

        if (cell.verts.size() < 3) continue;

        // Triangulate clean interior fracture caps for every active cut plane!
        for (size_t pi = 0; pi < planes.size(); ++pi) {
            auto& pts = plane_cut_pts[pi];
            if (pts.size() < 3) continue;

            // Deduplicate cut-plane boundary points
            std::vector<Vec3> uniq;
            uniq.reserve(pts.size());
            for (const auto& p : pts) {
                bool dup = false;
                for (const auto& u : uniq) {
                    if ((p - u).length_sq() < 1e-6f) { dup = true; break; }
                }
                if (!dup) uniq.push_back(p);
            }
            if (uniq.size() < 3) continue;

            const Vec3& pn = planes[pi].normal;
            Vec3 ref = (std::abs(pn.x) < 0.85f) ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
            Vec3 ax_u = pn.cross(ref).normalized();
            Vec3 ax_v = pn.cross(ax_u).normalized();

            Vec3 center{0, 0, 0};
            for (const auto& p : uniq) center += p;
            center = center / static_cast<float>(uniq.size());

            // Order cap loop around plane centroid in Godot 4 CW winding facing +pn!
            std::sort(uniq.begin(), uniq.end(), [&](const Vec3& a, const Vec3& b) {
                Vec3 da = a - center, db = b - center;
                float aa = std::atan2(da.dot(ax_v), da.dot(ax_u));
                float ab = std::atan2(db.dot(ax_v), db.dot(ax_u));
                return aa < ab;
            });

            // Compute cap area & record shared Voronoi neighbor bond!
            float cap_area = 0.0f;
            for (size_t k = 0; k < uniq.size(); ++k) {
                const Vec3& p1 = uniq[k];
                const Vec3& p2 = uniq[(k + 1) % uniq.size()];
                cap_area += 0.5f * (p1 - center).cross(p2 - center).length();
            }
            if (cap_area < 1e-5f) continue;

            // Optional symmetric world-space FBM roughness on cap center so broken rock/wood looks craggy!
            Vec3 cap_center_p = center;
            if (displace_interior) {
                Vec3 cdir = canonical_dir(pn);
                float disp = fbm3_crater(center * 7.5f) * interior_roughness;
                cap_center_p += cdir * disp;
            }

            uint32_t c_idx = static_cast<uint32_t>(cell.verts.size());
            ArtistTriVertex cv;
            cv.pos = cap_center_p;
            cv.normal = pn;
            cv.u = center.dot(ax_u) * 0.85f;
            cv.v = center.dot(ax_v) * 0.85f;
            cv.is_interior = 1.0f;
            cell.verts.push_back(cv);

            uint32_t ring_start = static_cast<uint32_t>(cell.verts.size());
            for (const auto& p : uniq) {
                ArtistTriVertex rv;
                rv.pos = p;
                rv.normal = pn;
                rv.u = p.dot(ax_u) * 0.85f;
                rv.v = p.dot(ax_v) * 0.85f;
                rv.is_interior = 1.0f;
                cell.verts.push_back(rv);
            }

            // Emit Godot 4 CW triangles facing outward (+pn)
            const size_t rc = uniq.size();
            for (size_t k = 0; k < rc; ++k) {
                uint32_t a = ring_start + static_cast<uint32_t>(k);
                uint32_t b = ring_start + static_cast<uint32_t>((k + 1) % rc);
                Vec3 cw_n = (cell.verts[b].pos - cell.verts[c_idx].pos).cross(cell.verts[a].pos - cell.verts[c_idx].pos);
                if (cw_n.dot(pn) >= 0.0f) {
                    cell.indices.push_back(c_idx);
                    cell.indices.push_back(a);
                    cell.indices.push_back(b);
                } else {
                    cell.indices.push_back(c_idx);
                    cell.indices.push_back(b);
                    cell.indices.push_back(a);
                }
            }

            // Register neighbor bond between seed si and planes[pi].neighbor
            uint32_t lo = std::min(static_cast<uint32_t>(si), planes[pi].neighbor);
            uint32_t hi = std::max(static_cast<uint32_t>(si), planes[pi].neighbor);
            uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
            if (bond_map.find(key) == bond_map.end()) {
                VoronoiAdjacency b;
                b.cell_a = lo;
                b.cell_b = hi;
                b.contact_point = center;
                b.contact_normal = (static_cast<uint32_t>(si) == lo) ? pn : -pn;
                b.contact_area = cap_area;
                bond_map[key] = b;
            }
        }

        // Compute exact signed volume & centroid, recenter into local COM space, and sample hull verts
        MeshMassProperties mp = compute_mesh_volume_and_centroid(cell.verts, cell.indices);
        cell.volume = mp.volume;
        cell.centroid = mp.centroid;
        Vec3 he = (mp.aabb_max - mp.aabb_min) * 0.5f;
        cell.half_extents = {std::max(0.02f, he.x), std::max(0.02f, he.y), std::max(0.02f, he.z)};

        for (auto& v : cell.verts) {
            v.pos -= cell.centroid;
        }
        const size_t step_h = std::max<size_t>(1u, cell.verts.size() / 24u);
        for (size_t vi = 0; vi < cell.verts.size(); vi += step_h) {
            cell.hull_verts.push_back(cell.verts[vi].pos);
        }

        seed_to_cell[si] = static_cast<int32_t>(result.cells.size());
        result.cells.push_back(std::move(cell));
    }

    // Remap Voronoi neighbor bond indices from seed space to surviving cell space
    for (const auto& kv : bond_map) {
        int32_t ca = seed_to_cell[kv.second.cell_a];
        int32_t cb = seed_to_cell[kv.second.cell_b];
        if (ca >= 0 && cb >= 0 && ca != cb) {
            VoronoiAdjacency b = kv.second;
            b.cell_a = static_cast<uint32_t>(ca);
            b.cell_b = static_cast<uint32_t>(cb);
            result.bonds.push_back(b);
        }
    }

    return result;
}

// =============================================================================
// Offline Binary Baked Destruction Asset (.xpbd_dest)
// =============================================================================

BakedDestructionAsset BakedDestructionAsset::capture_from_solver(
    const StructuralDestructionSolver& solver,
    const std::vector<PackedChunkVertex>& op_verts,
    const std::vector<uint32_t>& op_indices,
    const std::vector<PackedChunkVertex>& gl_verts,
    const std::vector<uint32_t>& gl_indices
) {
    BakedDestructionAsset a;
    a.chunks.reserve(solver.chunks().size());
    for (const auto& ch : solver.chunks()) {
        BakedChunk bc;
        bc.rest_pos = ch.rest_pos;
        bc.rest_rot = ch.rest_rot;
        bc.half_extents = ch.half_extents;
        bc.mass = ch.mass;
        bc.cluster_id = ch.cluster_id;
        bc.role = ch.role;
        bc.material = ch.material;
        bc.flags = ch.flags & ~(CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED);
        bc.parent_chunk = ch.parent_chunk;
        for (int c = 0; c < 4; ++c) bc.color[c] = ch.color[c];
        bc.hull_verts = ch.geometry.unique_verts;
        a.chunks.push_back(std::move(bc));
    }

    a.bonds.reserve(solver.bonds().size());
    for (const auto& b : solver.bonds()) {
        BakedBond bb;
        bb.chunk_a = b.chunk_a;
        bb.chunk_b = b.chunk_b;
        bb.contact_point = b.contact_point;
        bb.contact_normal = b.contact_normal;
        bb.contact_area = b.contact_area;
        bb.max_compression = b.max_compression;
        bb.max_tension = b.max_tension;
        bb.max_shear = b.max_shear;
        bb.max_bending = b.max_bending;
        a.bonds.push_back(bb);
    }

    a.opaque_verts = op_verts;
    a.opaque_indices = op_indices;
    a.glass_verts = gl_verts;
    a.glass_indices = gl_indices;
    return a;
}

bool BakedDestructionAsset::restore_into_solver(StructuralDestructionSolver& solver) const {
    if (chunks.empty()) return false;
    solver.clear();

    for (const auto& bc : chunks) {
        uint32_t cid = solver.add_chunk(bc.rest_pos, bc.rest_rot, bc.half_extents, bc.material, bc.role, bc.flags, bc.parent_chunk);
        auto& ch = solver.chunks()[cid];
        ch.mass = std::max(0.4f, bc.mass);
        ch.cluster_id = bc.cluster_id;
        for (int c = 0; c < 4; ++c) ch.color[c] = bc.color[c];
        if (bc.hull_verts.size() >= 4u) {
            ConvexPolyhedron rebuilt = make_convex_hull(bc.hull_verts);
            finalize_convex_polyhedron(rebuilt);
            if (!rebuilt.empty()) {
                // Re-center vertices around the original chunk origin (bc.hull_verts are already chunk-local)
                ch.geometry = std::move(rebuilt);
                ch.geometry.unique_verts = bc.hull_verts;
            } else {
                ch.geometry.unique_verts = bc.hull_verts;
            }
        } else if (!bc.hull_verts.empty()) {
            ch.geometry.unique_verts = bc.hull_verts;
        }
    }

    // Legacy v1 (.xpbd_dest "XPBDEST1") assets stored pre-v0.5 AABB bonds: auto-upgrade to contact-based bonds!
    bool upgraded_bonds = false;
    if (format_version < 2u && !bonds.empty()) {
        upgraded_bonds = solver.auto_generate_bonds(0.08f, 1.0f) > 0u;
    }
    if (!upgraded_bonds) {
        for (const auto& bb : bonds) {
            uint32_t bi = solver.add_bond(bb.chunk_a, bb.chunk_b, bb.contact_point, bb.contact_normal, bb.contact_area, 1.0f);
            if (bi != UINT32_MAX) {
                auto& b = const_cast<StructuralBond&>(solver.bonds()[bi]);
                b.max_compression = bb.max_compression;
                b.max_tension = bb.max_tension;
                b.max_shear = bb.max_shear;
                b.max_bending = bb.max_bending;
            }
        }
    }

    solver.analyze_structure();
    return true;
}

std::vector<uint8_t> BakedDestructionAsset::serialize_binary() const {
    std::vector<uint8_t> buf;
    buf.reserve(chunks.size() * 256u + opaque_verts.size() * sizeof(PackedChunkVertex) + 1024u);

    const char magic[8] = {'X', 'P', 'B', 'D', 'E', 'S', 'T', '2'};
    buf.insert(buf.end(), magic, magic + 8);

    const uint32_t nc = static_cast<uint32_t>(chunks.size());
    const uint32_t nb = static_cast<uint32_t>(bonds.size());
    const uint32_t nov = static_cast<uint32_t>(opaque_verts.size());
    const uint32_t noi = static_cast<uint32_t>(opaque_indices.size());
    const uint32_t ngv = static_cast<uint32_t>(glass_verts.size());
    const uint32_t ngi = static_cast<uint32_t>(glass_indices.size());

    append_bytes(buf, nc);
    append_bytes(buf, nb);
    append_bytes(buf, nov);
    append_bytes(buf, noi);
    append_bytes(buf, ngv);
    append_bytes(buf, ngi);

    for (const auto& bc : chunks) {
        append_bytes(buf, bc.rest_pos);
        append_bytes(buf, bc.rest_rot);
        append_bytes(buf, bc.half_extents);
        append_bytes(buf, bc.mass);
        append_bytes(buf, bc.cluster_id);
        uint8_t role_u = static_cast<uint8_t>(bc.role);
        uint8_t mat_u = static_cast<uint8_t>(bc.material);
        append_bytes(buf, role_u);
        append_bytes(buf, mat_u);
        append_bytes(buf, bc.flags);
        append_bytes(buf, bc.parent_chunk);
        append_bytes(buf, bc.color);
        uint32_t nh = static_cast<uint32_t>(bc.hull_verts.size());
        append_bytes(buf, nh);
        if (nh > 0) {
            const size_t off = buf.size();
            buf.resize(off + nh * sizeof(Vec3));
            std::memcpy(buf.data() + off, bc.hull_verts.data(), nh * sizeof(Vec3));
        }
    }

    if (nb > 0) {
        const size_t off = buf.size();
        buf.resize(off + nb * sizeof(BakedBond));
        std::memcpy(buf.data() + off, bonds.data(), nb * sizeof(BakedBond));
    }
    auto write_vec = [&](const auto& vec) {
        if (vec.empty()) return;
        const size_t bytes = vec.size() * sizeof(vec[0]);
        const size_t off = buf.size();
        buf.resize(off + bytes);
        std::memcpy(buf.data() + off, vec.data(), bytes);
    };
    write_vec(opaque_verts);
    write_vec(opaque_indices);
    write_vec(glass_verts);
    write_vec(glass_indices);
    return buf;
}

bool BakedDestructionAsset::deserialize_binary(const uint8_t* data, size_t len, BakedDestructionAsset& out) {
    if (!data || len < 32u) return false;
    if (std::memcmp(data, "XPBDEST2", 8) == 0) {
        out.format_version = 2;
    } else if (std::memcmp(data, "XPBDEST1", 8) == 0) {
        out.format_version = 1;
    } else {
        return false;
    }

    size_t cur = 8;
    uint32_t nc = 0, nb = 0, nov = 0, noi = 0, ngv = 0, ngi = 0;
    if (!read_bytes(data, len, cur, nc) || !read_bytes(data, len, cur, nb) ||
        !read_bytes(data, len, cur, nov) || !read_bytes(data, len, cur, noi) ||
        !read_bytes(data, len, cur, ngv) || !read_bytes(data, len, cur, ngi)) {
        return false;
    }
    if (nc > 65536u || nb > 524288u) return false;

    out.chunks.clear();
    out.chunks.resize(nc);
    for (uint32_t i = 0; i < nc; ++i) {
        auto& bc = out.chunks[i];
        uint8_t role_u = 0, mat_u = 0;
        uint32_t nh = 0;
        if (!read_bytes(data, len, cur, bc.rest_pos) || !read_bytes(data, len, cur, bc.rest_rot) ||
            !read_bytes(data, len, cur, bc.half_extents) || !read_bytes(data, len, cur, bc.mass) ||
            !read_bytes(data, len, cur, bc.cluster_id) || !read_bytes(data, len, cur, role_u) ||
            !read_bytes(data, len, cur, mat_u) || !read_bytes(data, len, cur, bc.flags) ||
            !read_bytes(data, len, cur, bc.parent_chunk) || !read_bytes(data, len, cur, bc.color) ||
            !read_bytes(data, len, cur, nh)) {
            return false;
        }
        bc.role = static_cast<ChunkRole>(std::min<uint8_t>(role_u, 2u));
        bc.material = static_cast<DestructionMaterialType>(std::min<uint8_t>(mat_u, static_cast<uint8_t>(DestructionMaterialType::COUNT) - 1u));
        if (nh > 4096u || cur + nh * sizeof(Vec3) > len) return false;
        bc.hull_verts.resize(nh);
        if (nh > 0) {
            std::memcpy(bc.hull_verts.data(), data + cur, nh * sizeof(Vec3));
            cur += nh * sizeof(Vec3);
        }
    }

    auto read_vec = [&](auto& vec, uint32_t count) -> bool {
        const size_t bytes = static_cast<size_t>(count) * sizeof(vec[0]);
        if (cur + bytes > len) return false;
        vec.resize(count);
        if (bytes > 0) {
            std::memcpy(vec.data(), data + cur, bytes);
            cur += bytes;
        }
        return true;
    };

    if (!read_vec(out.bonds, nb) || !read_vec(out.opaque_verts, nov) ||
        !read_vec(out.opaque_indices, noi) || !read_vec(out.glass_verts, ngv) ||
        !read_vec(out.glass_indices, ngi)) {
        return false;
    }
    return true;
}

} // namespace xpbd
