#include "structural_destruction.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <queue>
#include <set>
#include <tuple>
#include <utility>

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;

inline Vec3 clamp_vec_length(const Vec3& v, float max_len) {
    float l2 = v.length_sq();
    if (!std::isfinite(l2) || l2 > max_len * max_len) {
        if (!std::isfinite(l2) || l2 <= 1e-12f) return {0, 0, 0};
        return v * (max_len / std::sqrt(l2));
    }
    return v;
}

inline Vec3 box_local_inertia(float mass, const Vec3& h) {
    float sx = 2.0f * h.x;
    float sy = 2.0f * h.y;
    float sz = 2.0f * h.z;
    float c = mass / 12.0f;
    return {
        std::max(1e-4f, c * (sy * sy + sz * sz)),
        std::max(1e-4f, c * (sx * sx + sz * sz)),
        std::max(1e-4f, c * (sx * sx + sy * sy))
    };
}

inline void quat_to_mat3(const Quat& q, float m[9]) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy - wz);        m[2] = 2.0f * (xz + wy);
    m[3] = 2.0f * (xy + wz);        m[4] = 1.0f - 2.0f * (xx + zz); m[5] = 2.0f * (yz - wx);
    m[6] = 2.0f * (xz - wy);        m[7] = 2.0f * (yz + wx);        m[8] = 1.0f - 2.0f * (xx + yy);
}

inline Vec3 world_inv_inertia_mul(const Quat& rot, const Vec3& inv_i_local, const Vec3& v_world) {
    Vec3 v_local = rot.inv_rotate(v_world);
    Vec3 scaled{v_local.x * inv_i_local.x, v_local.y * inv_i_local.y, v_local.z * inv_i_local.z};
    return rot.rotate(scaled);
}

inline AABB obb_world_aabb(const Vec3& pos, const Quat& rot, const Vec3& h) {
    float m[9];
    quat_to_mat3(rot, m);
    Vec3 ext{
        std::abs(m[0]) * h.x + std::abs(m[1]) * h.y + std::abs(m[2]) * h.z,
        std::abs(m[3]) * h.x + std::abs(m[4]) * h.y + std::abs(m[5]) * h.z,
        std::abs(m[6]) * h.x + std::abs(m[7]) * h.y + std::abs(m[8]) * h.z
    };
    AABB box;
    box.min_pt = pos - ext;
    box.max_pt = pos + ext;
    return box;
}

inline Vec3 hash_jitter(uint32_t idx, float t, float amp) {
    float p = static_cast<float>(idx) * 1.713f + t * 44.0f;
    return {std::sin(p) * amp, std::cos(p * 1.37f) * amp * 0.5f, std::sin(p * 0.83f + 1.1f) * amp};
}

constexpr float kPiF = 3.14159265358979323846f;

// Solid second-moment (covariance) integral of a convex polyhedron about its local origin.
// Faces are fan-triangulated into tetrahedra with the origin (the COM after finalize). Returns the volume.
double poly_covariance(const ConvexPolyhedron& poly, double c[9]) {
    for (int i = 0; i < 9; ++i) c[i] = 0.0;
    double vol = 0.0;
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        const Vec3& a = f.verts[0];
        for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
            const Vec3& b = f.verts[i];
            const Vec3& d = f.verts[i + 1];
            double v = std::abs(static_cast<double>(a.dot(b.cross(d)))) / 6.0;
            if (v <= 0.0) continue;
            vol += v;
            const double p[3][3] = {{a.x, a.y, a.z}, {b.x, b.y, b.z}, {d.x, d.y, d.z}};
            const double sv[3] = {p[0][0] + p[1][0] + p[2][0], p[0][1] + p[1][1] + p[2][1], p[0][2] + p[1][2] + p[2][2]};
            for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                    double acc = sv[r] * sv[col];
                    for (int k = 0; k < 3; ++k) acc += p[k][r] * p[k][col];
                    c[r * 3 + col] += acc * v / 20.0;
                }
            }
        }
    }
    return vol;
}

// Full inertia tensor of one chunk about its own COM in chunk-local axes (exact for its convex hull).
void chunk_local_inertia(const DestructibleChunk& ch, double out[9]) {
    double c[9];
    double vol = poly_covariance(ch.geometry, c);
    if (vol < 1e-9) {
        Vec3 bi = box_local_inertia(ch.mass, ch.half_extents);
        for (int i = 0; i < 9; ++i) out[i] = 0.0;
        out[0] = bi.x; out[4] = bi.y; out[8] = bi.z;
        return;
    }
    const double k = static_cast<double>(ch.mass) / vol;
    const double tr = c[0] + c[4] + c[8];
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            out[r * 3 + col] = k * (((r == col) ? tr : 0.0) - c[r * 3 + col]);
        }
    }
}

// Cyclic Jacobi diagonalisation of a symmetric 3x3 matrix. On return `a` is diagonal and the columns of
// `v` are the matching unit eigenvectors (a proper rotation). An already-diagonal input yields identity.
void jacobi_eigen_sym3(double a[9], double v[9]) {
    for (int i = 0; i < 9; ++i) v[i] = (i % 4 == 0) ? 1.0 : 0.0;
    const double scale = std::abs(a[0]) + std::abs(a[4]) + std::abs(a[8]);
    if (scale <= 0.0) return;
    const double tiny = scale * 1e-7;
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 16; ++sweep) {
        double off = std::abs(a[1]) + std::abs(a[2]) + std::abs(a[5]);
        if (off < tiny) break;
        for (const auto& pq : pairs) {
            const int p = pq[0], q = pq[1];
            const double apq = a[p * 3 + q];
            if (std::abs(apq) < tiny * 0.01) continue;
            const double theta = (a[q * 3 + q] - a[p * 3 + p]) / (2.0 * apq);
            const double t = ((theta >= 0.0) ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
            const double cs = 1.0 / std::sqrt(t * t + 1.0);
            const double sn = t * cs;
            for (int k = 0; k < 3; ++k) { // A <- A * J
                const double akp = a[k * 3 + p], akq = a[k * 3 + q];
                a[k * 3 + p] = cs * akp - sn * akq;
                a[k * 3 + q] = sn * akp + cs * akq;
            }
            for (int k = 0; k < 3; ++k) { // A <- J^T * A
                const double apk = a[p * 3 + k], aqk = a[q * 3 + k];
                a[p * 3 + k] = cs * apk - sn * aqk;
                a[q * 3 + k] = sn * apk + cs * aqk;
            }
            for (int k = 0; k < 3; ++k) { // V <- V * J
                const double vkp = v[k * 3 + p], vkq = v[k * 3 + q];
                v[k * 3 + p] = cs * vkp - sn * vkq;
                v[k * 3 + q] = sn * vkp + cs * vkq;
            }
        }
    }
}

// Row-major rotation matrix -> quaternion
Quat quat_from_mat3(const double m[9]) {
    const double tr = m[0] + m[4] + m[8];
    double x, y, z, w;
    if (tr > 0.0) {
        double s4 = std::sqrt(tr + 1.0) * 2.0;
        w = 0.25 * s4; x = (m[7] - m[5]) / s4; y = (m[2] - m[6]) / s4; z = (m[3] - m[1]) / s4;
    } else if (m[0] > m[4] && m[0] > m[8]) {
        double s4 = std::sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0;
        w = (m[7] - m[5]) / s4; x = 0.25 * s4; y = (m[1] + m[3]) / s4; z = (m[2] + m[6]) / s4;
    } else if (m[4] > m[8]) {
        double s4 = std::sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0;
        w = (m[2] - m[6]) / s4; x = (m[1] + m[3]) / s4; y = 0.25 * s4; z = (m[5] + m[7]) / s4;
    } else {
        double s4 = std::sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0;
        w = (m[3] - m[1]) / s4; x = (m[2] + m[6]) / s4; y = (m[5] + m[7]) / s4; z = 0.25 * s4;
    }
    return Quat{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), static_cast<float>(w)}.normalized();
}

inline float point_segment_dist(const Vec3& p, const Vec3& a, const Vec3& b) {
    Vec3 ab = b - a;
    float l2 = ab.length_sq();
    float t = (l2 > 1e-12f) ? std::clamp((p - a).dot(ab) / l2, 0.0f, 1.0f) : 0.0f;
    return (p - (a + ab * t)).length();
}

// Does the blade polygon (a segment when count == 2, a convex quad when count == 4) cross the disc
// of radius `r` centred at `c` lying in the plane with unit normal `n`?
bool blade_crosses_disc(const Vec3* q, int count, const Vec3& c, const Vec3& n, float r) {
    float sd[4];
    bool all_near = true;
    const float thick = 0.015f;
    for (int i = 0; i < count; ++i) {
        sd[i] = n.dot(q[i] - c);
        if (std::abs(sd[i]) > thick) all_near = false;
    }
    const int edges = (count == 2) ? 1 : count;

    if (all_near) {
        // Blade lies in the bond plane (sliding between two chunks): flat distance from the patch centre
        Vec3 fq[4];
        for (int i = 0; i < count; ++i) fq[i] = q[i] - n * sd[i];
        float best = 1e30f;
        bool inside = (count == 4);
        float sign_ref = 0.0f;
        for (int i = 0; i < edges; ++i) {
            const Vec3& a = fq[i];
            const Vec3& b = fq[(i + 1) % count];
            best = std::min(best, point_segment_dist(c, a, b));
            if (count == 4) {
                float side = (b - a).cross(c - a).dot(n);
                if (std::abs(side) > 1e-9f) {
                    if (sign_ref == 0.0f) sign_ref = side;
                    else if (side * sign_ref < 0.0f) inside = false;
                }
            }
        }
        return inside || best <= r;
    }

    Vec3 hits[8];
    int hc = 0;
    for (int i = 0; i < edges; ++i) {
        int j = (i + 1) % count;
        if ((sd[i] < 0.0f && sd[j] > 0.0f) || (sd[i] > 0.0f && sd[j] < 0.0f)) {
            float t = sd[i] / (sd[i] - sd[j]);
            hits[hc++] = q[i] + (q[j] - q[i]) * t;
        } else if (sd[i] == 0.0f) {
            hits[hc++] = q[i];
        }
    }
    if (count == 2 && sd[1] == 0.0f) hits[hc++] = q[1];
    if (hc == 0) return false;
    if (hc == 1) return (hits[0] - c).length() <= r;
    int far_i = 1;
    float far_d = -1.0f;
    for (int i = 1; i < hc; ++i) {
        float d2 = (hits[i] - hits[0]).length_sq();
        if (d2 > far_d) { far_d = d2; far_i = i; }
    }
    return point_segment_dist(c, hits[0], hits[far_i]) <= r;
}

// Structure-space convex hull snapshot of a chunk at rest (for contact-based bond generation)
struct RestHull {
    std::vector<Vec3> verts;
    std::vector<std::vector<Vec3>> polys;
    std::vector<Vec3> normals;
    std::vector<float> offsets;
    bool axis_box = false; // Unrotated axis-aligned box: its AABB already is the exact shape
};

RestHull make_rest_hull(const DestructibleChunk& ch) {
    RestHull h;
    const Quat& q = ch.rest_rot;
    const bool unrotated = std::abs(q.w) > 0.999999f;
    bool axis_faces = true;

    const ConvexPolyhedron* geo = &ch.geometry;
    ConvexPolyhedron fallback;
    if (geo->faces.empty()) {
        fallback = make_convex_box(ch.half_extents);
        geo = &fallback;
    }
    for (const auto& f : geo->faces) {
        if (f.verts.size() < 3) continue;
        if (std::max({std::abs(f.normal.x), std::abs(f.normal.y), std::abs(f.normal.z)}) < 0.9999f) axis_faces = false;
        std::vector<Vec3> poly;
        poly.reserve(f.verts.size());
        for (const auto& v : f.verts) poly.push_back(ch.rest_pos + q.rotate(v));
        Vec3 n = q.rotate(f.normal).normalized();
        h.offsets.push_back(n.dot(poly[0]));
        h.normals.push_back(n);
        h.polys.push_back(std::move(poly));
    }
    if (!ch.geometry.unique_verts.empty() && !ch.geometry.faces.empty()) {
        for (const auto& v : ch.geometry.unique_verts) h.verts.push_back(ch.rest_pos + q.rotate(v));
    } else {
        for (const auto& poly : h.polys) for (const auto& v : poly) h.verts.push_back(v);
    }
    h.axis_box = unrotated && axis_faces && h.polys.size() == 6u;
    return h;
}

// Real contact patch between two rest hulls: a face of one hull clipped by the (tolerance-inflated)
// half-spaces of the other. Returns false when the hulls are further apart than `tol` or only graze.
bool hull_contact_patch(const RestHull& a, const RestHull& b, float tol, Vec3& out_pt, Vec3& out_n, float& out_area) {
    auto face_separations = [](const RestHull& h, const RestHull& o, std::vector<float>& sep) {
        float best = -1e30f;
        sep.resize(h.normals.size());
        for (size_t f = 0; f < h.normals.size(); ++f) {
            float mn = 1e30f;
            for (const auto& v : o.verts) mn = std::min(mn, h.normals[f].dot(v) - h.offsets[f]);
            sep[f] = mn;
            best = std::max(best, mn);
        }
        return best;
    };
    std::vector<float> sep_a, sep_b;
    float sa = face_separations(a, b, sep_a);
    if (sa > tol) return false;
    float sb = face_separations(b, a, sep_b);
    if (sb > tol) return false;
    const float ref_floor = std::max(sa, sb) - 0.5f * tol - 1e-3f;

    float best_area = 0.0f;
    std::vector<Vec3> poly, next;
    auto try_faces = [&](const RestHull& h, const RestHull& o, const std::vector<float>& sep, float n_sign) {
        for (size_t f = 0; f < h.polys.size(); ++f) {
            if (sep[f] < ref_floor) continue;
            poly = h.polys[f];
            for (size_t pl = 0; pl < o.normals.size() && poly.size() >= 3u; ++pl) {
                next.clear();
                const Vec3& pn = o.normals[pl];
                const float pd = o.offsets[pl] + tol;
                for (size_t i = 0; i < poly.size(); ++i) {
                    const Vec3& p0 = poly[i];
                    const Vec3& p1 = poly[(i + 1) % poly.size()];
                    float d0 = pn.dot(p0) - pd;
                    float d1 = pn.dot(p1) - pd;
                    if (d0 <= 0.0f) next.push_back(p0);
                    if ((d0 < 0.0f && d1 > 0.0f) || (d0 > 0.0f && d1 < 0.0f)) {
                        next.push_back(p0 + (p1 - p0) * (d0 / (d0 - d1)));
                    }
                }
                poly.swap(next);
            }
            if (poly.size() < 3u) continue;
            Vec3 area_vec{0, 0, 0};
            Vec3 cen{0, 0, 0};
            float wsum = 0.0f;
            for (size_t i = 1; i + 1 < poly.size(); ++i) {
                Vec3 cr = (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]);
                float w = cr.length();
                area_vec += cr;
                cen += (poly[0] + poly[i] + poly[i + 1]) * (w / 3.0f);
                wsum += w;
            }
            float area = 0.5f * area_vec.length();
            if (area > best_area && wsum > 1e-10f) {
                best_area = area;
                out_pt = cen / wsum;
                out_n = h.normals[f] * n_sign;
            }
        }
    };
    try_faces(a, b, sep_a, 1.0f);
    try_faces(b, a, sep_b, -1.0f);
    out_area = best_area;
    return best_area >= 0.0004f;
}

// 3D OBB-vs-OBB Separating Axis Theorem (SAT) test (returns true on overlap with minimum translation normal A->B & depth)
bool sat_obb_obb(
    const Vec3& pos_a, const Quat& rot_a, const Vec3& he_a,
    const Vec3& pos_b, const Quat& rot_b, const Vec3& he_b,
    Vec3& out_normal, float& out_penetration, Vec3& out_contact_pt
) {
    Vec3 ax_a[3] = {rot_a.rotate({1, 0, 0}), rot_a.rotate({0, 1, 0}), rot_a.rotate({0, 0, 1})};
    Vec3 ax_b[3] = {rot_b.rotate({1, 0, 0}), rot_b.rotate({0, 1, 0}), rot_b.rotate({0, 0, 1})};
    const float ea[3] = {he_a.x, he_a.y, he_a.z};
    const float eb[3] = {he_b.x, he_b.y, he_b.z};
    Vec3 d = pos_b - pos_a;

    float min_pen = 1e30f;
    Vec3 best_axis{0, 1, 0};

    auto test_axis = [&](const Vec3& raw_axis) -> bool {
        float l2 = raw_axis.length_sq();
        if (l2 < 1e-6f) return true;
        Vec3 axis = raw_axis / std::sqrt(l2);
        float ra = ea[0] * std::abs(axis.dot(ax_a[0])) + ea[1] * std::abs(axis.dot(ax_a[1])) + ea[2] * std::abs(axis.dot(ax_a[2]));
        float rb = eb[0] * std::abs(axis.dot(ax_b[0])) + eb[1] * std::abs(axis.dot(ax_b[1])) + eb[2] * std::abs(axis.dot(ax_b[2]));
        float dist = std::abs(d.dot(axis));
        float pen = (ra + rb) - dist;
        if (pen <= 0.0f) return false;
        if (pen < min_pen) {
            min_pen = pen;
            best_axis = (d.dot(axis) < 0.0f) ? -axis : axis;
        }
        return true;
    };

    for (int i = 0; i < 3; ++i) if (!test_axis(ax_a[i])) return false;
    for (int i = 0; i < 3; ++i) if (!test_axis(ax_b[i])) return false;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!test_axis(ax_a[i].cross(ax_b[j]))) return false;
        }
    }

    out_normal = best_axis;
    out_penetration = min_pen;

    // Approximate contact point via support vertices along normal
    Vec3 sup_a = pos_a;
    for (int i = 0; i < 3; ++i) sup_a += ax_a[i] * ((best_axis.dot(ax_a[i]) >= 0.0f) ? ea[i] : -ea[i]);
    Vec3 sup_b = pos_b;
    for (int i = 0; i < 3; ++i) sup_b += ax_b[i] * ((best_axis.dot(ax_b[i]) >= 0.0f) ? -eb[i] : eb[i]);
    out_contact_pt = (sup_a + sup_b) * 0.5f;
    return true;
}

constexpr int HULL_MAX_EDGE_DIRS = 12;
constexpr size_t HULL_MAX_VERTS = 48;

// Unique undirected edge directions of a hull in its local frame. Returns -1 when there are more
// than HULL_MAX_EDGE_DIRS (the hull is then too faceted for the edge-edge stage).
int collect_hull_edge_dirs(const ConvexPolyhedron& g, Vec3* out) {
    int count = 0;
    for (const auto& f : g.faces) {
        const size_t nv = f.verts.size();
        for (size_t i = 0; i < nv; ++i) {
            Vec3 e = f.verts[(i + 1) % nv] - f.verts[i];
            float len = e.length();
            if (len < 1e-5f) continue;
            e = e * (1.0f / len);
            bool dup = false;
            for (int k = 0; k < count && !dup; ++k) dup = std::abs(out[k].dot(e)) > 0.999f;
            if (dup) continue;
            if (count == HULL_MAX_EDGE_DIRS) return -1;
            out[count++] = e;
        }
    }
    return count;
}

void cache_hull_edge_dirs(ConvexPolyhedron& g) {
    Vec3 dirs[HULL_MAX_EDGE_DIRS];
    const int n = collect_hull_edge_dirs(g, dirs);
    g.edge_dirs.assign(dirs, dirs + std::max(0, n));
    g.edge_dirs_cached = true;
    float r2 = 0.0f;
    for (const auto& v : g.unique_verts) r2 = std::max(r2, v.length_sq());
    g.bound_radius = std::sqrt(r2);
}

// Radius of the sphere around the chunk centre that contains both its box and its hull contact shape
inline float chunk_contact_radius(const DestructibleChunk& c) {
    const float box_r = c.half_extents.length();
    return (c.geometry.bound_radius > 0.0f) ? std::min(box_r, c.geometry.bound_radius * 1.02f) : box_r;
}

// Narrow the OBB contact down to the chunks' real convex hulls (wheels, wedges, Voronoi cells).
// Tests the face planes of both hulls, plus edge x edge axes for simple shape pairs: a separating
// axis rejects the contact outright, otherwise the shallowest axis replaces the OBB one when it is
// shallower. Plain boxes keep the OBB result as is. `n` points from A to B.
// Returns false when the hulls do not actually touch.
// World-space hull vertices of a chunk pair, relative to A's centre. Filled by the hull refinement
// and reused by the contact patch so the vertices are only transformed once per contact.
struct HullPairVerts {
    Vec3 wa[HULL_MAX_VERTS];
    Vec3 wb[HULL_MAX_VERTS];
    bool valid = false;
};

bool refine_contact_with_hulls(
    const DestructibleChunk& a, const Vec3& pa, const Quat& qa,
    const DestructibleChunk& b, const Vec3& pb, const Quat& qb,
    Vec3& n, float& pen, Vec3& contact_pt, HullPairVerts& hv
) {
    hv.valid = false;
    const auto& ga = a.geometry;
    const auto& gb = b.geometry;
    const size_t va_n = ga.unique_verts.size();
    const size_t vb_n = gb.unique_verts.size();
    if (ga.faces.empty() || gb.faces.empty() || va_n < 4u || vb_n < 4u) return true;
    if (va_n > HULL_MAX_VERTS || vb_n > HULL_MAX_VERTS) return true;
    const bool box_a = ga.faces.size() == 6u && va_n == 8u;
    const bool box_b = gb.faces.size() == 6u && vb_n == 8u;
    if (box_a && box_b) return true;

    // Both hulls in world space, relative to A's centre (keeps the dot products small and exact)
    Vec3* const wa = hv.wa;
    Vec3* const wb = hv.wb;
    const Vec3 delta = pb - pa;
    for (size_t i = 0; i < vb_n; ++i) wb[i] = delta + qb.rotate(gb.unique_verts[i]);

    float best_pen = 1e30f;
    Vec3 best_n = n;
    Vec3 best_pt = contact_pt;

    // Face planes of `ref` against the vertices of the other hull. `toward` points from ref to the
    // other hull: a face looking away from it can neither separate the pair nor be the contact face.
    auto scan = [&](const ConvexPolyhedron& ref, const Quat& qr, const Vec3& ref_origin,
                    const Vec3* inc, size_t inc_n, const Vec3& toward, float sign) -> bool {
        for (const auto& f : ref.faces) {
            if (f.verts.empty()) continue;
            const Vec3 nw = qr.rotate(f.normal);
            if (nw.dot(toward) <= 0.0f) continue;
            const float dw = nw.dot(ref_origin + qr.rotate(f.verts[0]));
            float min_sd = 1e30f;
            size_t deep = 0;
            for (size_t i = 0; i < inc_n; ++i) {
                const float sd = nw.dot(inc[i]);
                if (sd < min_sd) { min_sd = sd; deep = i; }
            }
            min_sd -= dw;
            if (min_sd > 0.0f) return false; // this face separates the hulls
            if (-min_sd < best_pen) {
                best_pen = -min_sd;
                best_n = nw * sign;
                best_pt = inc[deep] + nw * (0.5f * best_pen);
            }
        }
        return true;
    };
    if (!scan(ga, qa, Vec3{0, 0, 0}, wb, vb_n, delta, 1.0f)) return false;
    for (size_t i = 0; i < va_n; ++i) wa[i] = qa.rotate(ga.unique_verts[i]); // only needed past this point
    if (!scan(gb, qb, delta, wa, va_n, delta * -1.0f, -1.0f)) return false;

    // Edge x edge axes: without them two hulls that pass corner to corner (a diamond beside a pillar)
    // still report a face contact. Only for simple shape pairs; faceted hulls rely on their faces.
    Vec3 tmp_a[HULL_MAX_EDGE_DIRS], tmp_b[HULL_MAX_EDGE_DIRS];
    auto local_dirs = [](const ConvexPolyhedron& g, Vec3* tmp, int& count) -> const Vec3* {
        if (g.edge_dirs_cached) {
            count = static_cast<int>(g.edge_dirs.size());
            return g.edge_dirs.data();
        }
        count = collect_hull_edge_dirs(g, tmp);
        return tmp;
    };
    int na = 0, nb = 0;
    const Vec3* la = local_dirs(ga, tmp_a, na);
    const Vec3* lb = na > 0 ? local_dirs(gb, tmp_b, nb) : nullptr;
    if (na > 0 && nb > 0 && na * nb <= 36) {
        Vec3 da[HULL_MAX_EDGE_DIRS], db[HULL_MAX_EDGE_DIRS];
        for (int i = 0; i < na; ++i) da[i] = qa.rotate(la[i]);
        for (int j = 0; j < nb; ++j) db[j] = qb.rotate(lb[j]);
        for (int i = 0; i < na; ++i) {
            for (int j = 0; j < nb; ++j) {
                Vec3 axis = da[i].cross(db[j]);
                const float len = axis.length();
                if (len < 1e-4f) continue;
                axis = axis * (1.0f / len);
                if (axis.dot(delta) < 0.0f) axis = axis * -1.0f;
                float max_a = -1e30f, min_b = 1e30f;
                size_t deep = 0;
                for (size_t k = 0; k < va_n; ++k) max_a = std::max(max_a, axis.dot(wa[k]));
                for (size_t k = 0; k < vb_n; ++k) {
                    const float d = axis.dot(wb[k]);
                    if (d < min_b) { min_b = d; deep = k; }
                }
                const float overlap = max_a - min_b;
                if (overlap < 0.0f) return false;
                // Slight bias toward face contacts: they give steadier resting normals
                if (overlap < best_pen * 0.95f) {
                    best_pen = overlap;
                    best_n = axis;
                    best_pt = wb[deep] + axis * (0.5f * overlap);
                }
            }
        }
    }

    if (best_pen < pen) {
        pen = best_pen;
        n = best_n;
        contact_pt = pa + best_pt;
    }
    hv.valid = true;
    return true;
}

// ---- Body contact patches + joint velocity solve (body-vs-body and body-vs-structure) ----

using BodyContact = DestructionBodyContact;

// Contact patch of two touching hulls for a known contact normal (A -> B): the vertices of each hull
// that sit on its contact side and lie inside the other hull's footprint. A box resting on a box gives
// the corners of the overlap instead of one point, so it cannot rock on its contact.
// `pts` are world positions. Returns the number of points (0 = caller keeps its single SAT point).
int build_contact_patch(
    const DestructibleChunk& a, const Vec3& pa, const Quat& qa,
    const DestructibleChunk& b, const Vec3& pb, const Quat& qb,
    const Vec3& n, Vec3 pts[4], HullPairVerts& hv
) {
    const auto& ga = a.geometry;
    const auto& gb = b.geometry;
    const size_t va_n = ga.unique_verts.size();
    const size_t vb_n = gb.unique_verts.size();
    if (ga.faces.size() < 4u || gb.faces.size() < 4u || va_n < 4u || vb_n < 4u) return 0;
    if (va_n > HULL_MAX_VERTS || vb_n > HULL_MAX_VERTS) return 0;
    if (ga.faces.size() > 32u || gb.faces.size() > 32u) return 0;

    constexpr float kSideTol = 0.02f;   // how far outside the other hull's side faces a point may sit
    constexpr float kDepthTol = 0.025f; // how far behind the support plane a vertex still counts

    Vec3* const wa = hv.wa;
    Vec3* const wb = hv.wb;
    const Vec3 delta = pb - pa;
    if (!hv.valid) {
        for (size_t i = 0; i < va_n; ++i) wa[i] = qa.rotate(ga.unique_verts[i]);
        for (size_t i = 0; i < vb_n; ++i) wb[i] = delta + qb.rotate(gb.unique_verts[i]);
    }
    float max_a = -1e30f, min_b = 1e30f;
    for (size_t i = 0; i < va_n; ++i) max_a = std::max(max_a, n.dot(wa[i]));
    for (size_t i = 0; i < vb_n; ++i) min_b = std::min(min_b, n.dot(wb[i]));

    Vec3 cand[2u * HULL_MAX_VERTS];
    int cand_n = 0;
    // Vertices of `inc` near its support plane that fall inside the side faces of `ref`.
    // `ref_out` is the direction from ref toward inc; faces looking that way are the contact faces.
    auto gather = [&](const ConvexPolyhedron& ref, const Quat& qr, const Vec3& ref_origin, const Vec3& ref_out,
                      const Vec3* inc, size_t inc_n, bool inc_is_b) {
        Vec3 fn[32];
        float fd[32];
        int side_n = 0;
        for (const auto& f : ref.faces) {
            if (f.verts.empty()) continue;
            const Vec3 nw = qr.rotate(f.normal);
            if (nw.dot(ref_out) > 0.5f) continue;
            fn[side_n] = nw;
            fd[side_n] = nw.dot(ref_origin + qr.rotate(f.verts[0]));
            ++side_n;
        }
        for (size_t i = 0; i < inc_n; ++i) {
            const float d = n.dot(inc[i]);
            if (inc_is_b ? (d > min_b + kDepthTol) : (d < max_a - kDepthTol)) continue;
            bool inside = true;
            for (int k = 0; k < side_n && inside; ++k) inside = fn[k].dot(inc[i]) - fd[k] <= kSideTol;
            if (inside) cand[cand_n++] = inc[i];
        }
    };
    gather(ga, qa, Vec3{0, 0, 0}, n, wb, vb_n, true);
    gather(gb, qb, delta, n * -1.0f, wa, va_n, false);
    if (cand_n == 0) return 0;

    // Put every point on the mid plane between the two support planes
    const float mid = 0.5f * (max_a + min_b);
    for (int i = 0; i < cand_n; ++i) cand[i] = cand[i] + n * (mid - n.dot(cand[i]));

    int out_n = 0;
    if (cand_n <= 4) {
        for (int i = 0; i < cand_n; ++i) pts[out_n++] = pa + cand[i];
        return out_n;
    }
    // Keep the extreme points along two tangent directions (widest support polygon)
    Vec3 t1 = (std::abs(n.x) < 0.57f) ? Vec3{1, 0, 0}.cross(n) : Vec3{0, 1, 0}.cross(n);
    t1 = t1.normalized();
    const Vec3 t2 = n.cross(t1);
    int pick[4] = {0, 0, 0, 0};
    float best[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < cand_n; ++i) {
        const float u = t1.dot(cand[i]), v = t2.dot(cand[i]);
        const float key[4] = {u + v, -u - v, u - v, v - u};
        for (int k = 0; k < 4; ++k) if (key[k] > best[k]) { best[k] = key[k]; pick[k] = i; }
    }
    for (int k = 0; k < 4; ++k) {
        bool dup = false;
        for (int j = 0; j < k && !dup; ++j) dup = pick[j] == pick[k];
        if (!dup) pts[out_n++] = pa + cand[pick[k]];
    }
    return out_n;
}

// Fills the solver terms of a contact whose ia / ib / ra / rb / n / rest / mu are already set
void prepare_body_contact(BodyContact& c, const std::vector<DynamicIsland>& islands) {
    const DynamicIsland& A = islands[static_cast<size_t>(c.ia)];
    const DynamicIsland* B = (c.ib >= 0) ? &islands[static_cast<size_t>(c.ib)] : nullptr;
    const bool a_free = !A.sleeping;
    const bool b_free = B && !B->sleeping;
    c.inv_ma = a_free ? A.inv_mass : 0.0f;
    c.inv_mb = b_free ? B->inv_mass : 0.0f;
    c.t1 = ((std::abs(c.n.x) < 0.57f) ? Vec3{1, 0, 0}.cross(c.n) : Vec3{0, 1, 0}.cross(c.n)).normalized();
    c.t2 = c.n.cross(c.t1);
    auto term = [&](const Vec3& dir, Vec3& ang_a, Vec3& ang_b) {
        float w = c.inv_ma + c.inv_mb;
        ang_a = {0, 0, 0};
        ang_b = {0, 0, 0};
        if (a_free) {
            const Vec3 rc = c.ra.cross(dir);
            ang_a = world_inv_inertia_mul(A.rot, A.inv_inertia_local, rc);
            w += rc.dot(ang_a);
        }
        if (b_free) {
            const Vec3 rc = c.rb.cross(dir);
            ang_b = world_inv_inertia_mul(B->rot, B->inv_inertia_local, rc);
            w += rc.dot(ang_b);
        }
        return w;
    };
    c.wn = term(c.n, c.ang_an, c.ang_bn);
    c.wt1 = term(c.t1, c.ang_at1, c.ang_bt1);
    c.wt2 = term(c.t2, c.ang_at2, c.ang_bt2);
    Vec3 rv = Vec3{0, 0, 0} - (A.vel + A.ang_vel.cross(c.ra));
    if (B) rv += B->vel + B->ang_vel.cross(c.rb);
    c.vn0 = rv.dot(c.n);
    c.jn = c.jt1 = c.jt2 = 0.0f;
}

// Solves all contacts together: accumulated normal impulses (never pulling) and Coulomb friction,
// a few alternating sweeps, stopping early once nothing changes any more
void solve_body_contacts(std::vector<BodyContact>& contacts, std::vector<DynamicIsland>& islands) {
    if (contacts.empty()) return;
    constexpr int kSweeps = 4;
    static DynamicIsland fixed_body; // stands in for the structure / never written (inverse mass is 0)
    const size_t count = contacts.size();
    for (int sweep = 0; sweep < kSweeps; ++sweep) {
        float max_dv = 0.0f;
        for (size_t k = 0; k < count; ++k) {
            BodyContact& c = contacts[(sweep & 1) ? (count - 1 - k) : k];
            if (c.wn <= 1e-8f) continue;
            DynamicIsland& A = islands[static_cast<size_t>(c.ia)];
            const bool has_b = c.ib >= 0;
            DynamicIsland& B = has_b ? islands[static_cast<size_t>(c.ib)] : fixed_body;

            // One relative velocity per contact and sweep: the normal and both friction rows are
            // solved from it together (block Jacobi inside the contact, Gauss-Seidel between contacts)
            Vec3 rv = Vec3{0, 0, 0} - (A.vel + A.ang_vel.cross(c.ra));
            if (has_b) rv += B.vel + B.ang_vel.cross(c.rb);

            const float target = (c.vn0 < -1.2f) ? (-c.rest * c.vn0) : 0.0f;
            const float jn_new = std::max(0.0f, c.jn + (target - rv.dot(c.n)) / c.wn);
            const float dn = jn_new - c.jn;
            c.jn = jn_new;

            const float limit = c.mu * c.jn;
            float d1 = 0.0f, d2 = 0.0f;
            if (c.wt1 > 1e-8f) {
                const float jt_new = std::clamp(c.jt1 - rv.dot(c.t1) / c.wt1, -limit, limit);
                d1 = jt_new - c.jt1;
                c.jt1 = jt_new;
            }
            if (c.wt2 > 1e-8f) {
                const float jt_new = std::clamp(c.jt2 - rv.dot(c.t2) / c.wt2, -limit, limit);
                d2 = jt_new - c.jt2;
                c.jt2 = jt_new;
            }
            if (dn == 0.0f && d1 == 0.0f && d2 == 0.0f) continue;

            const Vec3 lin = c.n * dn + c.t1 * d1 + c.t2 * d2;
            if (c.inv_ma > 0.0f) {
                A.vel -= lin * c.inv_ma;
                A.ang_vel -= c.ang_an * dn + c.ang_at1 * d1 + c.ang_at2 * d2;
            }
            if (c.inv_mb > 0.0f) {
                B.vel += lin * c.inv_mb;
                B.ang_vel += c.ang_bn * dn + c.ang_bt1 * d1 + c.ang_bt2 * d2;
            }
            max_dv = std::max(max_dv, std::max(std::abs(dn) * c.wn, std::max(std::abs(d1) * c.wt1, std::abs(d2) * c.wt2)));
        }
        if (max_dv < 1e-5f) break;
    }
}

} // namespace

void StructuralDestructionSolver::clear() {
    chunks_.clear();
    bonds_.clear();
    chunk_bonds_.clear();
    islands_.clear();
    hinge_joints_.clear();
    rebar_stubs_.clear();
    pending_debris_.clear();
    pending_events_.clear();
    stats_ = {};
    intact_ = true;
    graph_dirty_ = false;
    adjacency_dirty_ = true;
    elapsed_time_ = 0.0f;
}

float StructuralDestructionSolver::next_rand_signed() {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    float u = static_cast<float>(rng_state_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return u * 2.0f - 1.0f;
}

uint32_t StructuralDestructionSolver::add_poly_chunk(
    const ConvexPolyhedron& finalized_poly,
    const Vec3& world_offset,
    const Quat& rot,
    DestructionMaterialType material,
    ChunkRole role,
    uint16_t flags,
    int32_t parent_chunk,
    uint32_t cluster_id
) {
    DestructibleChunk c;
    c.geometry = finalized_poly;
    cache_hull_edge_dirs(c.geometry);
    c.rest_pos = world_offset + rot.rotate(finalized_poly.centroid);
    c.rest_rot = rot.normalized();
    c.pos = c.rest_pos;
    c.rot = c.rest_rot;
    c.half_extents = {
        std::max(0.015f, finalized_poly.half_extents.x),
        std::max(0.015f, finalized_poly.half_extents.y),
        std::max(0.015f, finalized_poly.half_extents.z)
    };
    c.role = role;
    c.material = material;
    c.flags = flags;
    c.parent_chunk = parent_chunk;
    c.cluster_id = cluster_id;

    const auto& mat = get_material(material);
    float vol = std::max(1e-4f, finalized_poly.volume);
    c.mass = std::max(0.4f, vol * mat.density);
    for (int i = 0; i < 4; ++i) c.color[i] = mat.color[i];

    // Subtle organic shade variation per fractured piece
    float tint = 1.0f + 0.055f * next_rand_signed();
    c.color[0] = std::clamp(c.color[0] * tint, 0.0f, 1.0f);
    c.color[1] = std::clamp(c.color[1] * tint, 0.0f, 1.0f);
    c.color[2] = std::clamp(c.color[2] * tint, 0.0f, 1.0f);

    if (role == ChunkRole::VISUAL_ONLY && parent_chunk >= 0 &&
        parent_chunk < static_cast<int32_t>(chunks_.size())) {
        const auto& p = chunks_[static_cast<uint32_t>(parent_chunk)];
        c.rider_local_pos = p.rest_rot.inv_rotate(c.rest_pos - p.rest_pos);
        c.rider_local_rot = (p.rest_rot.conjugate() * c.rest_rot).normalized();
    }

    uint32_t idx = static_cast<uint32_t>(chunks_.size());
    chunks_.push_back(std::move(c));
    adjacency_dirty_ = true;
    return idx;
}

uint32_t StructuralDestructionSolver::add_chunk(
    const Vec3& pos,
    const Quat& rot,
    const Vec3& half_extents,
    DestructionMaterialType material,
    ChunkRole role,
    uint16_t flags,
    int32_t parent_chunk
) {
    ConvexPolyhedron box = make_convex_box(half_extents);
    finalize_convex_polyhedron(box);
    return add_poly_chunk(box, pos, rot, material, role, flags, parent_chunk, 0u);
}

uint32_t StructuralDestructionSolver::add_convex_chunk(
    const std::vector<Vec3>& points,
    DestructionMaterialType material,
    ChunkRole role,
    uint16_t flags,
    int32_t parent_chunk,
    uint32_t cluster_id
) {
    ConvexPolyhedron hull = make_convex_hull(points);
    finalize_convex_polyhedron(hull);
    if (hull.empty()) return UINT32_MAX;

    // Fit the chunk frame to the solid's principal axes (identity for axis-aligned shapes)
    double cov[9], axes[9];
    poly_covariance(hull, cov);
    jacobi_eigen_sym3(cov, axes);
    Quat rot = quat_from_mat3(axes);

    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    for (auto& f : hull.faces) {
        f.normal = rot.inv_rotate(f.normal).normalized();
        for (auto& v : f.verts) {
            v = rot.inv_rotate(v);
            mn.x = std::min(mn.x, v.x); mx.x = std::max(mx.x, v.x);
            mn.y = std::min(mn.y, v.y); mx.y = std::max(mx.y, v.y);
            mn.z = std::min(mn.z, v.z); mx.z = std::max(mx.z, v.z);
        }
        for (auto& vn : f.vert_normals) vn = rot.inv_rotate(vn);
    }
    for (auto& u : hull.unique_verts) u = rot.inv_rotate(u);
    hull.half_extents = {
        std::max(0.015f, 0.5f * (mx.x - mn.x)),
        std::max(0.015f, 0.5f * (mx.y - mn.y)),
        std::max(0.015f, 0.5f * (mx.z - mn.z))
    };
    hull.centroid = rot.inv_rotate(hull.centroid);
    return add_poly_chunk(hull, {0, 0, 0}, rot, material, role, flags, parent_chunk, cluster_id);
}

uint32_t StructuralDestructionSolver::spawn_detached_dynamic_chunk(
    const Vec3& local_pos,
    const Vec3& half_extents,
    float volume,
    const std::vector<Vec3>& hull_verts,
    DestructionMaterialType material,
    const Vec3& initial_vel,
    const Vec3& initial_ang_vel
) {
    Vec3 he{
        std::max(0.03f, half_extents.x),
        std::max(0.03f, half_extents.y),
        std::max(0.03f, half_extents.z)
    };
    ConvexPolyhedron poly = make_convex_box(he);
    finalize_convex_polyhedron(poly);
    if (volume > 1e-5f) poly.volume = volume;
    if (hull_verts.size() >= 4u) poly.unique_verts = hull_verts;

    uint32_t cid = add_poly_chunk(poly, local_pos, Quat{}, material, ChunkRole::STRUCTURAL, CHUNK_DYNAMIC, -1, 0u);
    auto& ch = chunks_[cid];
    const auto& mat = get_material(material);

    DynamicIsland isl;
    isl.pos = local_pos;
    isl.prev_pos = local_pos;
    isl.vel = initial_vel;
    isl.rot = Quat{};
    isl.prev_rot = Quat{};
    isl.ang_vel = initial_ang_vel;
    isl.mass = std::max(1.5f, ch.mass);
    isl.inv_mass = 1.0f / isl.mass;
    isl.local_half_extents = he;
    isl.bounding_radius = he.length();
    isl.restitution = mat.restitution;
    isl.friction = mat.friction;

    float sx = 2.0f * he.x, sy = 2.0f * he.y, sz = 2.0f * he.z;
    float ix = std::max(0.05f, (1.0f / 12.0f) * isl.mass * (sy * sy + sz * sz));
    float iy = std::max(0.05f, (1.0f / 12.0f) * isl.mass * (sx * sx + sz * sz));
    float iz = std::max(0.05f, (1.0f / 12.0f) * isl.mass * (sx * sx + sy * sy));
    isl.inv_inertia_local = {1.0f / ix, 1.0f / iy, 1.0f / iz};
    isl.chunks.push_back(cid);

    int32_t isl_idx = static_cast<int32_t>(islands_.size());
    islands_.push_back(std::move(isl));

    ch.island_index = isl_idx;
    ch.island_local_pos = {0, 0, 0};
    ch.island_local_rot = Quat{};
    intact_ = false;
    refresh_stats_counts();

    DestructionEvent ev;
    ev.type = DestructionEvent::ISLAND_DETACHED;
    ev.pos = local_pos;
    ev.normal = {0, 1, 0};
    ev.intensity = std::clamp(ch.mass / 120.0f, 0.5f, 3.0f);
    ev.material = material;
    ev.island_index = isl_idx;
    ev.chunks.push_back(cid);
    pending_events_.push_back(std::move(ev));
    return cid;
}

std::vector<uint32_t> StructuralDestructionSolver::add_voronoi_element(
    const ConvexPolyhedron& base_shape,
    const Vec3& world_offset,
    uint32_t cell_count,
    FracturePattern pattern,
    DestructionMaterialType material,
    ChunkRole role,
    float ground_y_threshold,
    float bond_strength_scale,
    uint32_t rng_seed,
    uint32_t cluster_id,
    float bond_health,
    const Quat& rot
) {
    VoronoiFractureResult vf = fracture_convex_voronoi(base_shape, cell_count, pattern, rng_seed);
    std::vector<uint32_t> created;
    created.reserve(vf.cells.size());
    const Quat q = rot.normalized();
    const bool rotated = std::abs(q.w) < 0.999999f;

    for (const auto& cell : vf.cells) {
        Vec3 world_pos = world_offset + q.rotate(cell.centroid);
        float min_y = world_pos.y - cell.half_extents.y;
        if (rotated) {
            min_y = 1e30f;
            for (const auto& uv : cell.unique_verts) min_y = std::min(min_y, (world_pos + q.rotate(uv)).y);
        }
        uint16_t flags = (role != ChunkRole::VISUAL_ONLY && min_y <= ground_y_threshold) ? CHUNK_GROUNDED : CHUNK_NONE;
        uint32_t cid = add_poly_chunk(cell, world_offset, q, material, role, flags, -1, cluster_id);
        created.push_back(cid);
    }

    // Add exact shared Voronoi interface bonds!
    if (role != ChunkRole::VISUAL_ONLY) {
        for (const auto& adj : vf.bonds) {
            if (adj.cell_a >= created.size() || adj.cell_b >= created.size()) continue;
            uint32_t bi = add_bond(
                created[adj.cell_a],
                created[adj.cell_b],
                world_offset + q.rotate(adj.contact_point),
                q.rotate(adj.contact_normal),
                adj.contact_area,
                bond_strength_scale
            );
            if (bi != UINT32_MAX) {
                bonds_[bi].health = bond_health;
            }
        }
    }
    return created;
}

uint32_t StructuralDestructionSolver::add_bond(
    uint32_t chunk_a,
    uint32_t chunk_b,
    const Vec3& contact_point,
    const Vec3& contact_normal,
    float contact_area,
    float strength_scale
) {
    if (chunk_a >= chunks_.size() || chunk_b >= chunks_.size() || chunk_a == chunk_b) {
        return UINT32_MAX;
    }
    const auto& ca = chunks_[chunk_a];
    const auto& cb = chunks_[chunk_b];
    if (ca.role == ChunkRole::VISUAL_ONLY || cb.role == ChunkRole::VISUAL_ONLY) {
        return UINT32_MAX;
    }

    const auto& ma = get_material(ca.material);
    const auto& mb = get_material(cb.material);
    float area = std::max(0.02f, contact_area);
    float scale = std::max(0.05f, strength_scale);

    StructuralBond b;
    b.chunk_a = chunk_a;
    b.chunk_b = chunk_b;
    b.contact_point = contact_point;
    b.contact_normal = contact_normal.normalized();
    b.contact_area = area;
    b.max_compression = std::min(ma.compressive_strength, mb.compressive_strength) * area * scale;
    b.max_tension     = std::min(ma.tensile_strength,     mb.tensile_strength)     * area * scale;
    b.max_shear       = std::min(ma.shear_strength,       mb.shear_strength)       * area * scale;
    b.max_bending     = std::min(ma.bending_strength,     mb.bending_strength)     * area * scale;

    uint32_t idx = static_cast<uint32_t>(bonds_.size());
    bonds_.push_back(b);
    adjacency_dirty_ = true;
    return idx;
}

uint32_t StructuralDestructionSolver::auto_generate_bonds(float gap_tolerance, float strength_scale) {
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    std::vector<AABB> boxes(n);
    for (uint32_t i = 0; i < n; ++i) {
        boxes[i] = obb_world_aabb(chunks_[i].rest_pos, chunks_[i].rest_rot, chunks_[i].half_extents);
    }

    // Track already-existing Voronoi internal bonds so we never duplicate pairs!
    std::set<uint64_t> existing;
    for (const auto& b : bonds_) {
        uint32_t lo = std::min(b.chunk_a, b.chunk_b);
        uint32_t hi = std::max(b.chunk_a, b.chunk_b);
        existing.insert((static_cast<uint64_t>(lo) << 32) | hi);
    }

    uint32_t created = 0;
    const float tol = std::max(0.005f, gap_tolerance);

    // Rest hulls for contact-based bonding. Pairs of plain axis-aligned boxes keep the exact AABB rule;
    // everything rotated or non-box (Voronoi cells, convex chunks) must share a real contact patch.
    std::vector<RestHull> hulls(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].role != ChunkRole::VISUAL_ONLY) hulls[i] = make_rest_hull(chunks_[i]);
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].role == ChunkRole::VISUAL_ONLY) continue;
        for (uint32_t j = i + 1; j < n; ++j) {
            if (chunks_[j].role == ChunkRole::VISUAL_ONLY) continue;
            // Skip pairs already bonded inside the same Voronoi element!
            uint64_t key = (static_cast<uint64_t>(i) << 32) | j;
            if (existing.count(key)) continue;

            float ox = std::min(boxes[i].max_pt.x, boxes[j].max_pt.x) - std::max(boxes[i].min_pt.x, boxes[j].min_pt.x);
            float oy = std::min(boxes[i].max_pt.y, boxes[j].max_pt.y) - std::max(boxes[i].min_pt.y, boxes[j].min_pt.y);
            float oz = std::min(boxes[i].max_pt.z, boxes[j].max_pt.z) - std::max(boxes[i].min_pt.z, boxes[j].min_pt.z);
            if (ox < -tol || oy < -tol || oz < -tol) continue;

            if (!(hulls[i].axis_box && hulls[j].axis_box)) {
                Vec3 patch_pt{0, 0, 0}, patch_n{0, 1, 0};
                float patch_area = 0.0f;
                if (!hull_contact_patch(hulls[i], hulls[j], tol, patch_pt, patch_n, patch_area)) continue;
                add_bond(i, j, patch_pt, patch_n, patch_area, strength_scale);
                existing.insert(key);
                ++created;
                continue;
            }

            int pos_axes = (ox > 0.015f ? 1 : 0) + (oy > 0.015f ? 1 : 0) + (oz > 0.015f ? 1 : 0);
            if (pos_axes < 2) continue;

            float ov[3] = {std::max(0.02f, ox), std::max(0.02f, oy), std::max(0.02f, oz)};
            std::sort(ov, ov + 3);
            float area = ov[1] * ov[2];

            Vec3 delta = chunks_[j].rest_pos - chunks_[i].rest_pos;
            Vec3 normal = delta.normalized();
            Vec3 contact_pt{
                0.5f * (std::max(boxes[i].min_pt.x, boxes[j].min_pt.x) + std::min(boxes[i].max_pt.x, boxes[j].max_pt.x)),
                0.5f * (std::max(boxes[i].min_pt.y, boxes[j].min_pt.y) + std::min(boxes[i].max_pt.y, boxes[j].max_pt.y)),
                0.5f * (std::max(boxes[i].min_pt.z, boxes[j].min_pt.z) + std::min(boxes[i].max_pt.z, boxes[j].max_pt.z))
            };

            add_bond(i, j, contact_pt, normal, area, strength_scale);
            existing.insert(key);
            ++created;
        }
    }

    // Link any unparented VISUAL_ONLY riders to their nearest physical chunk
    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].role != ChunkRole::VISUAL_ONLY || chunks_[i].parent_chunk >= 0) continue;
        int32_t best = -1;
        float best_d2 = 1e30f;
        for (uint32_t j = 0; j < n; ++j) {
            if (chunks_[j].role == ChunkRole::VISUAL_ONLY) continue;
            float d2 = (chunks_[j].rest_pos - chunks_[i].rest_pos).length_sq();
            if (d2 < best_d2) {
                best_d2 = d2;
                best = static_cast<int32_t>(j);
            }
        }
        if (best >= 0) {
            chunks_[i].parent_chunk = best;
            const auto& p = chunks_[static_cast<uint32_t>(best)];
            chunks_[i].rider_local_pos = p.rest_rot.inv_rotate(chunks_[i].rest_pos - p.rest_pos);
            chunks_[i].rider_local_rot = (p.rest_rot.conjugate() * chunks_[i].rest_rot).normalized();
        }
    }

    rebuild_adjacency();
    return created;
}

// =============================================================================
// SOTA 3D Voronoi Procedural Structure Presets
// =============================================================================

void StructuralDestructionSolver::build_wooden_barrel(
    const Vec3& origin,
    float radius,
    float height,
    uint32_t staves
) {
    clear();
    float dscale = std::clamp(config_.voronoi_detail_scale, 0.4f, 1.5f);
    staves = std::clamp(static_cast<uint32_t>(std::round(static_cast<float>(staves) * dscale)), 6u, 20u);
    radius = std::max(0.22f, radius);
    height = std::max(0.45f, height);

    // 1. Grounded bottom rim disc (thin base so the barrel stands stably while upper staves shatter outward!)
    uint32_t base_disc = add_chunk(
        origin + Vec3{0.0f, 0.03f, 0.0f}, Quat{},
        {radius * 0.72f, 0.03f, radius * 0.72f},
        DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_GROUNDED
    );
    (void)base_disc;

    // 2. Smooth 16-sided cylindrical barrel fractured with ANISOTROPIC WOOD_SPLINTER Voronoi!
    // Exterior has smooth cylindrical normals (zero visible seams when intact!),
    // interior faces are bright rough splintered wood!
    ConvexPolyhedron cyl = make_convex_cylinder(radius, height - 0.04f, 16);
    auto wood_cells = add_voronoi_element(
        cyl,
        origin + Vec3{0.0f, height * 0.5f + 0.02f, 0.0f},
        staves,
        FracturePattern::WOOD_SPLINTER,
        DestructionMaterialType::WOOD,
        ChunkRole::PHYSICAL_DEBRIS,
        -100.0f, // Not grounded directly; bonded to base_disc with fragile wooden joinery!
        0.42f,
        0xBA55E101u,
        1u,
        0.52f
    );

    // 3. Layer-3 VISUAL_ONLY dark forged-iron barrel hoops (12 segments x 2 bands = 24 cosmetic steel riders!)
    constexpr float kTwoPi = 6.28318530718f;
    const uint32_t hoop_segs = 10u;
    const float chord = (kTwoPi * (radius + 0.012f)) / static_cast<float>(hoop_segs);
    for (int band = 0; band < 2; ++band) {
        float hy = (band == 0) ? (height * 0.26f) : (height * 0.76f);
        for (uint32_t k = 0; k < hoop_segs; ++k) {
            float ang = (kTwoPi * static_cast<float>(k)) / static_cast<float>(hoop_segs);
            Vec3 radial{std::cos(ang), 0.0f, std::sin(ang)};
            Quat rot = Quat::from_axis_angle({0, 1, 0}, -ang);
            Vec3 hp = origin + Vec3{radial.x * (radius + 0.012f), hy, radial.z * (radius + 0.012f)};
            uint32_t hid = add_chunk(
                hp, rot, {0.014f, 0.032f, chord * 0.51f},
                DestructionMaterialType::STEEL, ChunkRole::VISUAL_ONLY, CHUNK_NONE, -1
            );
            chunks_[hid].color[0] = 0.18f;
            chunks_[hid].color[1] = 0.20f;
            chunks_[hid].color[2] = 0.23f;
        }
    }

    (void)wood_cells;
    auto_generate_bonds(0.06f, 0.35f);
    for (auto& b : bonds_) b.health = 0.52f;
    analyze_structure();
}

void StructuralDestructionSolver::build_wooden_crate(const Vec3& origin, const Vec3& size) {
    clear();
    float sx = std::max(0.4f, size.x);
    float sy = std::max(0.4f, size.y);
    float sz = std::max(0.4f, size.z);
    float hx = sx * 0.5f;
    float hz = sz * 0.5f;

    // Grounded wooden pallet base
    add_chunk(
        origin + Vec3{0.0f, 0.035f, 0.0f}, Quat{},
        {hx * 0.92f, 0.035f, hz * 0.92f},
        DestructionMaterialType::WOOD, ChunkRole::STRUCTURAL, CHUNK_GROUNDED
    );

    // Anisotropic WOOD_SPLINTER Voronoi fractured crate body (scaled by voronoi_detail_scale!)
    uint32_t crate_cells = std::clamp(static_cast<uint32_t>(std::round(14.0f * config_.voronoi_detail_scale)), 6u, 20u);
    ConvexPolyhedron box = make_convex_box({hx, (sy - 0.07f) * 0.5f, hz});
    add_voronoi_element(
        box,
        origin + Vec3{0.0f, 0.07f + (sy - 0.07f) * 0.5f, 0.0f},
        crate_cells,
        FracturePattern::WOOD_SPLINTER,
        DestructionMaterialType::WOOD,
        ChunkRole::PHYSICAL_DEBRIS,
        -100.0f,
        0.48f,
        0xC5A7E002u,
        1u,
        0.58f
    );

    // Layer-3 VISUAL_ONLY forged steel corner brackets (8 riders!)
    for (int ix = -1; ix <= 1; ix += 2) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = -1; iz <= 1; iz += 2) {
                float by = (iy == 0) ? 0.10f : (sy - 0.07f);
                uint32_t bid = add_chunk(
                    origin + Vec3{ix * (hx + 0.008f), by, iz * (hz + 0.008f)}, Quat{},
                    {0.06f, 0.055f, 0.06f},
                    DestructionMaterialType::STEEL, ChunkRole::VISUAL_ONLY, CHUNK_NONE, -1
                );
                chunks_[bid].color[0] = 0.22f; chunks_[bid].color[1] = 0.24f; chunks_[bid].color[2] = 0.28f;
            }
        }
    }

    auto_generate_bonds(0.06f, 0.42f);
    for (auto& b : bonds_) b.health = 0.58f;
    analyze_structure();
}

void StructuralDestructionSolver::build_brick_wall(
    const Vec3& origin,
    uint32_t cols,
    uint32_t rows,
    float brick_w,
    float brick_h,
    float brick_d
) {
    clear();
    cols = std::clamp(cols, 3u, 16u);
    rows = std::clamp(rows, 2u, 12u);

    const float total_w = static_cast<float>(cols) * brick_w;
    const float total_h = static_cast<float>(rows) * brick_h;
    const uint32_t base_chunks = std::clamp(cols * rows / 2u + 8u, 18u, 42u);
    const uint32_t voronoi_chunks = std::clamp(static_cast<uint32_t>(std::round(static_cast<float>(base_chunks) * config_.voronoi_detail_scale)), 10u, 48u);

    // True 3D jagged Voronoi masonry wall (blows organic irregular breach craters + natural compression arches!)
    ConvexPolyhedron wall_box = make_convex_box({total_w * 0.5f, total_h * 0.5f, brick_d * 0.5f});
    add_voronoi_element(
        wall_box,
        origin + Vec3{0.0f, total_h * 0.5f, 0.0f},
        voronoi_chunks,
        FracturePattern::ISOTROPIC,
        DestructionMaterialType::BRICK,
        ChunkRole::PHYSICAL_DEBRIS,
        origin.y + 0.08f, // Bottom chunks touching ground auto-grounded!
        1.15f,
        0xB41C0003u,
        1u,
        1.0f
    );

    // Promote end-pier chunks to STRUCTURAL priority so edges stay rock-solid during Steam Deck spillover
    for (auto& ch : chunks_) {
        if (std::abs(ch.rest_pos.x - origin.x) > total_w * 0.34f || (ch.flags & CHUNK_GROUNDED)) {
            ch.role = ChunkRole::STRUCTURAL;
        }
    }

    // Layer-3 VISUAL_ONLY architectural limestone coping slabs along top of wall
    uint32_t coping_n = std::max(4u, cols / 2u);
    float cw = total_w / static_cast<float>(coping_n);
    for (uint32_t i = 0; i < coping_n; ++i) {
        float x = -0.5f * total_w + (static_cast<float>(i) + 0.5f) * cw;
        uint32_t cid = add_chunk(
            origin + Vec3{x, total_h + 0.055f, 0.0f}, Quat{},
            {cw * 0.495f, 0.055f, brick_d * 0.65f},
            DestructionMaterialType::CONCRETE, ChunkRole::VISUAL_ONLY, CHUNK_NONE, -1
        );
        chunks_[cid].color[0] = 0.74f; chunks_[cid].color[1] = 0.72f; chunks_[cid].color[2] = 0.67f;
    }

    auto_generate_bonds(0.05f, 1.0f);
    analyze_structure();
}

void StructuralDestructionSolver::build_multi_story_building(
    const Vec3& origin,
    uint32_t floors,
    float width,
    float depth,
    float floor_height
) {
    clear();
    floors = std::clamp(floors, 1u, 3u);
    width = std::max(3.8f, width);
    depth = std::max(3.4f, depth);
    floor_height = std::max(2.1f, floor_height);

    const float hw = width * 0.5f;
    const float hd = depth * 0.5f;
    const float col_r = 0.25f;
    const float slab_h = 0.26f;
    const float wall_t = 0.22f;
    const float found_h = 0.28f;
    const float span_x = (width - 4.0f * col_r) * 0.5f;
    const float span_z = (depth - 4.0f * col_r) * 0.5f;

    const Vec3 corners[4] = {
        {-hw + col_r, 0.0f, -hd + col_r},
        { hw - col_r, 0.0f, -hd + col_r},
        { hw - col_r, 0.0f,  hd - col_r},
        {-hw + col_r, 0.0f,  hd - col_r}
    };

    uint32_t seed_counter = 0x507A0001u;
    uint32_t cluster_counter = 1u;

    // 1. Grounded reinforced concrete foundation plinths & grade beams
    for (int c = 0; c < 4; ++c) {
        add_chunk(
            origin + Vec3{corners[c].x, found_h * 0.5f, corners[c].z}, Quat{},
            {col_r * 1.18f, found_h * 0.5f, col_r * 1.18f},
            DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED
        );
    }
    add_chunk(origin + Vec3{0.0f, found_h * 0.5f, -hd + col_r}, Quat{}, {span_x, found_h * 0.5f, col_r * 0.92f},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{0.0f, found_h * 0.5f,  hd - col_r}, Quat{}, {span_x, found_h * 0.5f, col_r * 0.92f},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{-hw + col_r, found_h * 0.5f, 0.0f}, Quat{}, {col_r * 0.92f, found_h * 0.5f, span_z},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{ hw - col_r, found_h * 0.5f, 0.0f}, Quat{}, {col_r * 0.92f, found_h * 0.5f, span_z},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);

    // 2. Per-floor SOTA Voronoi architectural elements:
    //    - 4 Voronoi-fractured concrete corner columns (4 jagged blocks each)
    //    - Voronoi-fractured brick perimeter walls (organic jagged breach holes!)
    //    - Radial spiderweb-fractured VISUAL_ONLY glass windows (shatter into glass shards!)
    //    - Voronoi-fractured reinforced concrete floor/roof slabs (12 angular concrete pieces per floor!)
    // Scale Voronoi subdivision cleanly for Low-End PC (0.55) vs Steam Deck (0.85) vs Desktop High (1.15)
    const float ds = std::clamp(config_.voronoi_detail_scale, 0.45f, 1.4f);
    const uint32_t col_cells   = std::clamp(static_cast<uint32_t>(std::round(4.0f * ds)), 2u, 6u);
    const uint32_t pier_cells  = std::clamp(static_cast<uint32_t>(std::round(4.0f * ds)), 2u, 6u);
    const uint32_t sill_cells  = std::clamp(static_cast<uint32_t>(std::round(3.0f * ds)), 2u, 4u);
    const uint32_t glass_cells = std::clamp(static_cast<uint32_t>(std::round(8.0f * ds)), 4u, 12u);
    const uint32_t side_cells  = std::clamp(static_cast<uint32_t>(std::round(10.0f * ds)), 5u, 14u);
    const uint32_t slab_cells  = std::clamp(static_cast<uint32_t>(std::round(12.0f * ds)), 6u, 16u);

    for (uint32_t f = 0; f < floors; ++f) {
        float y_base = found_h + static_cast<float>(f) * floor_height;
        float clear_h = floor_height - slab_h;

        // 4 Corner Reinforced Concrete Columns
        for (int c = 0; c < 4; ++c) {
            ConvexPolyhedron col_box = make_convex_box({col_r, clear_h * 0.5f, col_r});
            add_voronoi_element(
                col_box,
                origin + Vec3{corners[c].x, y_base + clear_h * 0.5f, corners[c].z},
                col_cells,
                FracturePattern::ISOTROPIC,
                DestructionMaterialType::CONCRETE,
                ChunkRole::STRUCTURAL,
                -100.0f,
                1.65f,
                seed_counter++,
                cluster_counter++
            );
        }

        // Front & Back brick infill walls around panoramic windows (Voronoi-fractured piers + sill + RADIAL glass!)
        for (int side = 0; side < 2; ++side) {
            float wz = (side == 0) ? (-hd + col_r) : (hd - col_r);
            float win_w = span_x * 0.74f;
            float pier_w = std::max(0.28f, span_x - win_w * 0.5f);
            float sill_h = clear_h * 0.35f;

            ConvexPolyhedron pier_box = make_convex_box({pier_w * 0.5f, clear_h * 0.5f, wall_t * 0.5f});
            add_voronoi_element(
                pier_box,
                origin + Vec3{-hw + 2.0f * col_r + pier_w * 0.5f, y_base + clear_h * 0.5f, wz},
                pier_cells, FracturePattern::ISOTROPIC, DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS,
                -100.0f, 1.05f, seed_counter++, cluster_counter++
            );
            add_voronoi_element(
                pier_box,
                origin + Vec3{ hw - 2.0f * col_r - pier_w * 0.5f, y_base + clear_h * 0.5f, wz},
                pier_cells, FracturePattern::ISOTROPIC, DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS,
                -100.0f, 1.05f, seed_counter++, cluster_counter++
            );

            ConvexPolyhedron sill_box = make_convex_box({win_w * 0.5f, sill_h * 0.5f, wall_t * 0.5f});
            auto sill_chunks = add_voronoi_element(
                sill_box,
                origin + Vec3{0.0f, y_base + sill_h * 0.5f, wz},
                sill_cells, FracturePattern::ISOTROPIC, DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS,
                -100.0f, 1.05f, seed_counter++, cluster_counter++
            );

            float glass_h = clear_h - sill_h - 0.10f;
            if (glass_h > 0.25f) {
                ConvexPolyhedron glass_box = make_convex_box({win_w * 0.48f, glass_h * 0.48f, 0.024f});
                auto glass_shards = add_voronoi_element(
                    glass_box,
                    origin + Vec3{0.0f, y_base + sill_h + glass_h * 0.5f, wz},
                    glass_cells, FracturePattern::RADIAL_SHARDS, DestructionMaterialType::GLASS, ChunkRole::VISUAL_ONLY,
                    -100.0f, 1.0f, seed_counter++, cluster_counter++
                );
                if (!sill_chunks.empty()) {
                    uint32_t parent_sill = sill_chunks[sill_chunks.size() / 2];
                    const auto& ps = chunks_[parent_sill];
                    for (uint32_t gid : glass_shards) {
                        chunks_[gid].parent_chunk = static_cast<int32_t>(parent_sill);
                        chunks_[gid].rider_local_pos = ps.rest_rot.inv_rotate(chunks_[gid].rest_pos - ps.rest_pos);
                        chunks_[gid].rider_local_rot = (ps.rest_rot.conjugate() * chunks_[gid].rest_rot).normalized();
                    }
                }
            }
        }

        // Left & Right solid Voronoi brick facade walls
        for (int side = 0; side < 2; ++side) {
            float wx = (side == 0) ? (-hw + col_r) : (hw - col_r);
            ConvexPolyhedron side_wall = make_convex_box({wall_t * 0.5f, clear_h * 0.5f, span_z});
            add_voronoi_element(
                side_wall,
                origin + Vec3{wx, y_base + clear_h * 0.5f, 0.0f},
                side_cells, FracturePattern::ISOTROPIC, DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS,
                -100.0f, 1.05f, seed_counter++, cluster_counter++
            );
        }

        // Floor / Roof Reinforced Concrete Slab
        float slab_y = y_base + clear_h + slab_h * 0.5f;
        ConvexPolyhedron slab_box = make_convex_box({hw, slab_h * 0.5f, hd});
        auto slab_chunks = add_voronoi_element(
            slab_box,
            origin + Vec3{0.0f, slab_y, 0.0f},
            slab_cells, FracturePattern::ISOTROPIC, DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL,
            -100.0f, 2.35f, seed_counter++, cluster_counter++
        );
        for (uint32_t sid : slab_chunks) {
            chunks_[sid].color[0] = 0.56f;
            chunks_[sid].color[1] = 0.55f;
            chunks_[sid].color[2] = 0.54f;
        }

        // Layer-3 VISUAL_ONLY dark architectural roof parapet cornice on top floor
        if (f + 1u == floors) {
            float py = slab_y + slab_h * 0.5f + 0.14f;
            const Vec3 p_pos[4] = {
                {0.0f, py, -hd + 0.10f}, {0.0f, py, hd - 0.10f},
                {-hw + 0.10f, py, 0.0f}, {hw - 0.10f, py, 0.0f}
            };
            const Vec3 p_he[4] = {
                {hw * 0.98f, 0.14f, 0.10f}, {hw * 0.98f, 0.14f, 0.10f},
                {0.10f, 0.14f, hd * 0.92f}, {0.10f, 0.14f, hd * 0.92f}
            };
            for (int p = 0; p < 4; ++p) {
                ConvexPolyhedron pbox = make_convex_box(p_he[p]);
                auto p_ids = add_voronoi_element(
                    pbox, origin + p_pos[p], 3, FracturePattern::ISOTROPIC,
                    DestructionMaterialType::CONCRETE, ChunkRole::VISUAL_ONLY,
                    -100.0f, 1.0f, seed_counter++, cluster_counter++
                );
                for (uint32_t pid : p_ids) {
                    chunks_[pid].color[0] = 0.42f; chunks_[pid].color[1] = 0.43f; chunks_[pid].color[2] = 0.46f;
                }
            }
        }
    }

    // Inter-element architectural bonds calibrated so intact 4-column building holds solidly (~0.55 stress),
    // while blowing out 1-2 corner columns overloads the overhanging 2nd-floor slab & walls under their own weight!
    auto_generate_bonds(0.08f, 2.05f);
    analyze_structure();
}

void StructuralDestructionSolver::build_fantasy_watchtower(const Vec3& origin) {
    clear();

    auto scale_cells = [&](uint32_t base, uint32_t min_c = 2u) -> uint32_t {
        return std::max(min_c, static_cast<uint32_t>(std::round(static_cast<float>(base) * config_.voronoi_detail_scale)));
    };

    const float half_w = 1.25f;
    const float half_d = 1.15f;
    const float base_h = 2.05f;
    const float col_w = 0.50f;
    const float wall_t = 0.34f;
    const float deck_t = 0.26f;
    const float ground_eps = origin.y + 0.14f;
    uint32_t seed = 0xFA7A5100u;
    uint32_t cluster = 600u;

    // 1. Four massive Ashlar STONE corner buttresses (grounded load-bearing pillars!)
    const float cx[4] = {-half_w + col_w * 0.5f, half_w - col_w * 0.5f, -half_w + col_w * 0.5f, half_w - col_w * 0.5f};
    const float cz[4] = {-half_d + col_w * 0.5f, -half_d + col_w * 0.5f, half_d - col_w * 0.5f, half_d - col_w * 0.5f};
    const uint32_t col_cells = scale_cells(4u, 2u);
    for (int i = 0; i < 4; ++i) {
        ConvexPolyhedron col_box = make_convex_box({col_w * 0.5f, base_h * 0.5f, col_w * 0.5f});
        add_voronoi_element(
            col_box, origin + Vec3{cx[i], base_h * 0.5f, cz[i]}, col_cells,
            FracturePattern::ISOTROPIC, DestructionMaterialType::STONE, ChunkRole::STRUCTURAL,
            ground_eps, 1.55f, seed++, cluster++
        );
    }

    // 2. Rustic COBBLESTONE side & back curtain walls (crumbly lime-mortar masonry -> fun avalanches!)
    const float side_span = (half_d - col_w) * 2.0f + 0.04f;
    const uint32_t cobble_cells = scale_cells(7u, 3u);
    for (int side = -1; side <= 1; side += 2) {
        ConvexPolyhedron sw = make_convex_box({wall_t * 0.5f, base_h * 0.5f, side_span * 0.5f});
        add_voronoi_element(
            sw, origin + Vec3{side * (half_w - wall_t * 0.5f), base_h * 0.5f, 0.0f}, cobble_cells,
            FracturePattern::ISOTROPIC, DestructionMaterialType::COBBLESTONE, ChunkRole::PHYSICAL_DEBRIS,
            ground_eps, 1.05f, seed++, cluster++
        );
    }
    const float back_span = (half_w - col_w) * 2.0f + 0.04f;
    ConvexPolyhedron bw = make_convex_box({back_span * 0.5f, base_h * 0.5f, wall_t * 0.5f});
    add_voronoi_element(
        bw, origin + Vec3{0.0f, base_h * 0.5f, -half_d + wall_t * 0.5f}, cobble_cells,
        FracturePattern::ISOTROPIC, DestructionMaterialType::COBBLESTONE, ChunkRole::PHYSICAL_DEBRIS,
        ground_eps, 1.05f, seed++, cluster++
    );

    // 3. Heavy Ashlar STONE front archway lintel (leaves open walkable doorway underneath!)
    ConvexPolyhedron lintel = make_convex_box({back_span * 0.5f + 0.08f, 0.26f, col_w * 0.45f});
    add_voronoi_element(
        lintel, origin + Vec3{0.0f, base_h - 0.26f, half_d - col_w * 0.5f}, scale_cells(4u, 2u),
        FracturePattern::ISOTROPIC, DestructionMaterialType::STONE, ChunkRole::STRUCTURAL,
        -10.0f, 1.50f, seed++, cluster++
    );

    // 4. Heavy Medieval TIMBER_LOG deck & battlements (ductile sagging & wood-splinter fracture!)
    const float deck_y = base_h + deck_t * 0.5f;
    ConvexPolyhedron deck = make_convex_box({half_w + 0.14f, deck_t * 0.5f, half_d + 0.14f});
    add_voronoi_element(
        deck, origin + Vec3{0.0f, deck_y, 0.0f}, scale_cells(8u, 4u),
        FracturePattern::WOOD_SPLINTER, DestructionMaterialType::TIMBER_LOG, ChunkRole::STRUCTURAL,
        -10.0f, 1.65f, seed++, cluster++
    );

    const float para_y = base_h + deck_t + 0.34f;
    for (int side = -1; side <= 1; side += 2) {
        ConvexPolyhedron rail = make_convex_box({0.14f, 0.34f, half_d + 0.06f});
        add_voronoi_element(
            rail, origin + Vec3{side * (half_w - 0.02f), para_y, 0.0f}, scale_cells(4u, 2u),
            FracturePattern::WOOD_SPLINTER, DestructionMaterialType::TIMBER_LOG, ChunkRole::PHYSICAL_DEBRIS,
            -10.0f, 1.15f, seed++, cluster++
        );
    }

    // 5. Glacial ICE barricade shield on front parapet (translucent cyan, slides when broken!)
    ConvexPolyhedron ice_wall = make_convex_box({half_w - 0.22f, 0.36f, 0.13f});
    add_voronoi_element(
        ice_wall, origin + Vec3{0.0f, base_h + deck_t + 0.36f, half_d - 0.06f}, scale_cells(6u, 3u),
        FracturePattern::RADIAL_SHARDS, DestructionMaterialType::ICE, ChunkRole::PHYSICAL_DEBRIS,
        -10.0f, 1.30f, seed++, cluster++
    );

    // 6. Glowing Arcane Mana CRYSTAL spire perched at the crown of the timber deck!
    ConvexPolyhedron spire = make_convex_box({0.34f, 0.72f, 0.34f});
    add_voronoi_element(
        spire, origin + Vec3{0.0f, base_h + deck_t + 0.72f, -0.15f}, scale_cells(7u, 3u),
        FracturePattern::RADIAL_SHARDS, DestructionMaterialType::CRYSTAL, ChunkRole::PHYSICAL_DEBRIS,
        -10.0f, 1.40f, seed++, cluster++
    );

    auto_generate_bonds(0.08f, 1.85f);
    analyze_structure();
}

ImpactMomentumQuery StructuralDestructionSolver::query_impact_at_point(const Vec3& local_pos, float radius) const {
    ImpactMomentumQuery best;
    const float r_pad = std::max(0.05f, radius);
    for (const auto& isl : islands_) {
        if (!isl.alive || isl.sleeping) continue;
        float spd = isl.vel.length();
        if (spd < 0.75f) continue;

        float broad_r = isl.bounding_radius + r_pad;
        if ((local_pos - isl.pos).length_sq() > broad_r * broad_r) continue;

        for (uint32_t ci : isl.chunks) {
            const auto& ch = chunks_[ci];
            Vec3 d = ch.rot.inv_rotate(local_pos - ch.pos);
            Vec3 clamped{
                std::clamp(d.x, -ch.half_extents.x, ch.half_extents.x),
                std::clamp(d.y, -ch.half_extents.y, ch.half_extents.y),
                std::clamp(d.z, -ch.half_extents.z, ch.half_extents.z)
            };
            if ((d - clamped).length_sq() <= r_pad * r_pad) {
                float mom = isl.mass * spd;
                if (mom > best.momentum) {
                    best.hit = true;
                    best.speed = spd;
                    best.mass = isl.mass;
                    best.momentum = mom;
                    // Fun semi-realistic damage curve: 500 kg*m/s ~ 15 dmg, 5000 kg*m/s ~ lethal 100+
                    best.damage_hint = std::clamp(mom * 0.025f, 2.0f, 250.0f);
                    best.material = ch.material;
                    best.velocity = isl.vel;
                }
                break;
            }
        }
    }
    return best;
}

void StructuralDestructionSolver::rebuild_adjacency() {
    chunk_bonds_.assign(chunks_.size(), {});
    for (uint32_t bi = 0; bi < bonds_.size(); ++bi) {
        const auto& b = bonds_[bi];
        if (b.chunk_a < chunks_.size()) chunk_bonds_[b.chunk_a].push_back(bi);
        if (b.chunk_b < chunks_.size()) chunk_bonds_[b.chunk_b].push_back(bi);
    }
    adjacency_dirty_ = false;
}

void StructuralDestructionSolver::emit_bond_break_debris(const StructuralBond& b, const Vec3& blast_vel) {
    const auto& ca = chunks_[b.chunk_a];
    const auto& mat = get_material(ca.material);
    uint32_t count = mat.debris_burst_count;

    DestructionEvent ev;
    ev.type = DestructionEvent::BOND_BROKEN;
    ev.pos = b.contact_point;
    ev.normal = b.contact_normal;
    ev.intensity = std::clamp(0.4f + blast_vel.length() * 0.12f, 0.3f, 2.5f);
    ev.material = ca.material;
    pending_events_.push_back(ev);

    // Spawn protruding bent steel rebar stubs on fractured reinforced concrete structural faces!
    if (config_.enable_rebar_spawning &&
        ca.material == DestructionMaterialType::CONCRETE &&
        ca.role == ChunkRole::STRUCTURAL &&
        rebar_stubs_.size() < 96u &&
        b.contact_area > 0.08f) {
        uint32_t rods = (b.contact_area > 0.25f) ? 2u : 1u;
        for (uint32_t r = 0; r < rods; ++r) {
            uint32_t owner = (r == 0) ? b.chunk_a : b.chunk_b;
            const auto& co = chunks_[owner];
            if (co.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            RebarStub stub;
            Vec3 jitter{next_rand_signed() * 0.08f, next_rand_signed() * 0.08f, next_rand_signed() * 0.08f};
            stub.pos = b.contact_point + jitter;
            Vec3 base_n = (owner == b.chunk_a) ? b.contact_normal : -b.contact_normal;
            // Slightly bent steel rebar!
            stub.dir = (base_n + Vec3{next_rand_signed() * 0.32f, -0.18f + next_rand_signed() * 0.2f, next_rand_signed() * 0.32f}).normalized();
            stub.length = 0.20f + std::abs(next_rand_signed()) * 0.22f;
            stub.owner_chunk = static_cast<int32_t>(owner);
            stub.owner_local_pos = co.rot.inv_rotate(stub.pos - co.pos);
            stub.owner_local_dir = co.rot.inv_rotate(stub.dir).normalized();
            rebar_stubs_.push_back(stub);
        }
    }

    for (uint32_t k = 0; k < count; ++k) {
        DebrisSpawnRequest req;
        Vec3 jitter{next_rand_signed() * 0.18f, next_rand_signed() * 0.15f, next_rand_signed() * 0.18f};
        req.pos = b.contact_point + jitter;
        Vec3 scatter{next_rand_signed() * 2.8f, 1.2f + std::abs(next_rand_signed()) * 2.6f, next_rand_signed() * 2.8f};
        req.vel = blast_vel * 0.65f + scatter;
        req.rot = Quat{next_rand_signed(), next_rand_signed(), next_rand_signed(), 1.0f}.normalized();
        req.ang_vel = {next_rand_signed() * 11.0f, next_rand_signed() * 11.0f, next_rand_signed() * 11.0f};
        req.material = ca.material;
        req.restitution = mat.restitution + 0.12f;
        req.friction = mat.friction;
        req.lifetime = 3.5f + std::abs(next_rand_signed()) * 3.0f;

        if (ca.material == DestructionMaterialType::WOOD || ca.material == DestructionMaterialType::TIMBER_LOG) {
            req.scale = {0.032f + std::abs(next_rand_signed()) * 0.035f,
                         0.024f,
                         0.18f + std::abs(next_rand_signed()) * 0.18f};
        } else if (is_translucent_material(ca.material)) {
            req.scale = {0.09f + std::abs(next_rand_signed()) * 0.10f,
                         (ca.material == DestructionMaterialType::GLASS) ? 0.014f : 0.055f,
                         0.09f + std::abs(next_rand_signed()) * 0.10f};
        } else {
            float sz = 0.055f + std::abs(next_rand_signed()) * 0.075f;
            req.scale = {sz, sz * (0.6f + 0.4f * std::abs(next_rand_signed())), sz * (0.7f + 0.5f * std::abs(next_rand_signed()))};
        }

        for (int c = 0; c < 4; ++c) req.color[c] = ca.color[c];
        pending_debris_.push_back(req);
    }
}

void StructuralDestructionSolver::demote_chunk_to_visual_debris(
    uint32_t chunk_idx,
    const Vec3& vel,
    const Vec3& ang_vel
) {
    auto& ch = chunks_[chunk_idx];
    if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return;
    ch.flags |= CHUNK_DEMOTED;
    ch.flags &= ~CHUNK_DYNAMIC;
    ch.island_index = -1;

    DestructionEvent removed;
    removed.type = DestructionEvent::CHUNK_REMOVED;
    removed.pos = ch.pos;
    removed.intensity = 0.0f;
    removed.material = ch.material;
    removed.chunks.push_back(chunk_idx);
    pending_events_.push_back(std::move(removed));

    const auto& mat = get_material(ch.material);
    DebrisSpawnRequest main_req;
    main_req.pos = ch.pos;
    main_req.vel = vel;
    main_req.rot = ch.rot;
    main_req.ang_vel = ang_vel;
    main_req.scale = ch.half_extents * 1.85f;
    main_req.lifetime = 5.5f + std::abs(next_rand_signed()) * 2.5f;
    main_req.restitution = mat.restitution + 0.08f;
    main_req.friction = mat.friction;
    main_req.material = ch.material;
    for (int i = 0; i < 4; ++i) main_req.color[i] = ch.color[i];
    pending_debris_.push_back(main_req);

    uint32_t extra = is_translucent_material(ch.material) ? 6u : 3u;
    for (uint32_t k = 0; k < extra; ++k) {
        DebrisSpawnRequest chip = main_req;
        chip.pos = ch.pos + Vec3{
            next_rand_signed() * ch.half_extents.x,
            next_rand_signed() * ch.half_extents.y,
            next_rand_signed() * ch.half_extents.z
        };
        chip.vel = vel * 0.85f + Vec3{next_rand_signed() * 3.0f, 1.0f + std::abs(next_rand_signed()) * 2.5f, next_rand_signed() * 3.0f};
        chip.ang_vel = {next_rand_signed() * 14.0f, next_rand_signed() * 14.0f, next_rand_signed() * 14.0f};
        chip.scale = ch.half_extents * (0.35f + 0.30f * std::abs(next_rand_signed()));
        chip.lifetime = 3.0f + std::abs(next_rand_signed()) * 2.5f;
        pending_debris_.push_back(chip);
    }
}

RaycastChunkHit StructuralDestructionSolver::raycast(
    const Vec3& local_origin,
    const Vec3& local_dir,
    float max_dist
) const {
    RaycastChunkHit best;
    best.distance = max_dist;
    Vec3 dir = local_dir.normalized();

    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        const auto& ch = chunks_[i];
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;

        Vec3 ro = ch.rot.inv_rotate(local_origin - ch.pos);
        Vec3 rd = ch.rot.inv_rotate(dir);

        // Quick bounding sphere reject
        float br = ch.half_extents.length() * 1.15f;
        float b_proj = ro.dot(rd);
        float c_sph = ro.length_sq() - br * br;
        if (c_sph > 0.0f && b_proj > 0.0f) continue;

        // Exact Ray-vs-Convex-Polyhedron half-space intersection!
        if (!ch.geometry.faces.empty()) {
            float t_enter = 0.0f;
            float t_exit = best.distance;
            Vec3 enter_n{0, 1, 0};
            bool miss = false;

            for (const auto& f : ch.geometry.faces) {
                if (f.verts.empty()) continue;
                float d_plane = f.verts[0].dot(f.normal);
                float num = d_plane - ro.dot(f.normal);
                float denom = rd.dot(f.normal);
                if (std::abs(denom) < 1e-6f) {
                    if (num < 0.0f) { miss = true; break; }
                } else {
                    float t = num / denom;
                    if (denom < 0.0f) {
                        if (t > t_enter) { t_enter = t; enter_n = f.normal; }
                    } else {
                        t_exit = std::min(t_exit, t);
                    }
                    if (t_enter > t_exit) { miss = true; break; }
                }
            }
            if (!miss && t_enter >= 0.0f && t_enter < best.distance) {
                best.hit = true;
                best.chunk_index = i;
                best.distance = t_enter;
                best.point = local_origin + dir * t_enter;
                best.normal = ch.rot.rotate(enter_n).normalized();
            }
        }
    }
    return best;
}

uint32_t StructuralDestructionSolver::process_dynamic_collider_impacts(
    float min_trigger_speed,
    std::vector<ColliderImpulseFeedback>* out_feedback
) {
    if (chunks_.empty() || colliders_.empty()) return 0;
    uint32_t total_broken = 0;
    const float min_spd2 = min_trigger_speed * min_trigger_speed;

    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) continue;
        float spd2 = col.velocity.length_sq();
        if (spd2 < min_spd2) continue;

        float col_r = (col.type == ColliderType::BOX) ? col.pos_b.length() : col.radius;
        float spd = std::sqrt(spd2);

        int32_t hit_chunk = -1;
        float best_d2 = 1e30f;
        for (uint32_t i = 0; i < chunks_.size(); ++i) {
            const auto& ch = chunks_[i];
            if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            float sum_r = col_r + ch.half_extents.length();
            float d2 = (ch.pos - col.pos_a).length_sq();
            if (d2 < sum_r * sum_r && d2 < best_d2) {
                best_d2 = d2;
                hit_chunk = static_cast<int32_t>(i);
            }
        }

        if (hit_chunk >= 0) {
            float dmg = std::clamp((spd - min_trigger_speed) * 0.28f + 0.95f, 0.8f, 3.0f);
            float rad = std::clamp(col_r * 2.2f, 0.60f, 2.2f);
            uint32_t b = apply_impact(col.pos_a, col.velocity * 0.85f, rad, dmg);
            total_broken += b;

            if (out_feedback && col.body_instance_id != 0) {
                ColliderImpulseFeedback fb;
                fb.body_instance_id = col.body_instance_id;
                fb.impulse = -col.velocity * (col.feedback_scale * (b > 0 ? 0.45f : 0.75f));
                fb.local_point = col.pos_a;
                fb.hit_count = 1;
                out_feedback->push_back(fb);
            }
        }
    }
    return total_broken;
}

float damage_multiplier(DestructionMaterialType mat, DamageType dmg) {
    switch (dmg) {
        case DamageType::GENERIC:
            return 1.0f;
        case DamageType::EXPLOSIVE:
            switch (mat) {
                case DestructionMaterialType::GLASS:
                case DestructionMaterialType::ICE:
                case DestructionMaterialType::CRYSTAL:     return 1.65f;
                case DestructionMaterialType::WOOD:
                case DestructionMaterialType::COBBLESTONE: return 1.25f;
                case DestructionMaterialType::STEEL:       return 0.45f;
                default:                                   return 1.0f;
            }
        case DamageType::BLUNT:
            switch (mat) {
                case DestructionMaterialType::CRYSTAL:
                case DestructionMaterialType::ICE:
                case DestructionMaterialType::GLASS:       return 1.85f;
                case DestructionMaterialType::STONE:
                case DestructionMaterialType::BRICK:
                case DestructionMaterialType::COBBLESTONE:
                case DestructionMaterialType::CONCRETE:    return 1.35f;
                case DestructionMaterialType::WOOD:
                case DestructionMaterialType::TIMBER_LOG:  return 0.90f;
                case DestructionMaterialType::STEEL:       return 0.45f;
                default:                                   return 1.0f;
            }
        case DamageType::SLASH:
            switch (mat) {
                case DestructionMaterialType::WOOD:        return 1.55f;
                case DestructionMaterialType::TIMBER_LOG:  return 1.25f;
                case DestructionMaterialType::ICE:
                case DestructionMaterialType::GLASS:       return 1.20f;
                case DestructionMaterialType::CRYSTAL:     return 0.70f;
                case DestructionMaterialType::BRICK:
                case DestructionMaterialType::COBBLESTONE: return 0.22f;
                case DestructionMaterialType::STONE:
                case DestructionMaterialType::CONCRETE:
                case DestructionMaterialType::STEEL:       return 0.10f;
                default:                                   return 0.5f;
            }
        case DamageType::PIERCE:
            switch (mat) {
                case DestructionMaterialType::GLASS:
                case DestructionMaterialType::ICE:         return 1.45f;
                case DestructionMaterialType::WOOD:        return 0.85f;
                case DestructionMaterialType::TIMBER_LOG:  return 0.55f;
                case DestructionMaterialType::CRYSTAL:     return 0.95f;
                default:                                   return 0.12f;
            }
        case DamageType::FIRE:
            switch (mat) {
                case DestructionMaterialType::ICE:         return 2.25f; // Melts ice fast!
                case DestructionMaterialType::WOOD:        return 1.25f;
                case DestructionMaterialType::TIMBER_LOG:  return 1.05f;
                case DestructionMaterialType::GLASS:       return 0.65f;
                default:                                   return 0.25f;
            }
        case DamageType::FROST:
            switch (mat) {
                case DestructionMaterialType::ICE:         return 0.12f; // Frost spares ice!
                case DestructionMaterialType::GLASS:
                case DestructionMaterialType::CRYSTAL:     return 1.15f;
                case DestructionMaterialType::STONE:
                case DestructionMaterialType::BRICK:       return 0.65f;
                default:                                   return 0.45f;
            }
        case DamageType::ARCANE:
            switch (mat) {
                case DestructionMaterialType::CRYSTAL:     return 2.30f; // Shatters mana crystals!
                case DestructionMaterialType::ICE:
                case DestructionMaterialType::GLASS:       return 1.45f;
                case DestructionMaterialType::STEEL:       return 0.85f;
                default:                                   return 1.15f;
            }
    }
    return 1.0f;
}

uint32_t StructuralDestructionSolver::apply_blast(
    const Vec3& local_center,
    float radius,
    float impulse_strength,
    float damage,
    DamageType damage_type
) {
    if (chunks_.empty() || radius <= 0.001f) return 0;
    if (adjacency_dirty_) rebuild_adjacency();

    if (damage_type == DamageType::FIRE) {
        ignite_at(local_center, radius * 1.15f, std::clamp(0.45f + damage * 0.25f, 0.5f, 1.0f));
    }

    uint32_t newly_broken = 0;
    const float inv_r = 1.0f / radius;

    for (auto& b : bonds_) {
        if (b.broken) continue;
        Vec3 diff = b.contact_point - local_center;
        float dist = diff.length();
        if (dist > radius) continue;

        float falloff = 1.0f - (dist * inv_r);
        float mult = 0.5f * (damage_multiplier(chunks_[b.chunk_a].material, damage_type) +
                             damage_multiplier(chunks_[b.chunk_b].material, damage_type));
        float dmg = damage * mult * (0.45f + 0.55f * falloff);
        b.health -= dmg;
        if (b.health <= 0.0f) {
            b.health = 0.0f;
            b.broken = true;
            ++newly_broken;
            Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
            emit_bond_break_debris(b, dir * (impulse_strength * falloff * 0.55f));
        }
    }

    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        auto& ch = chunks_[i];
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;
        Vec3 diff = ch.pos - local_center;
        float dist = diff.length();
        if (dist > radius * 1.25f) continue;

        float falloff = std::max(0.0f, 1.0f - dist / (radius * 1.25f));
        Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
        Vec3 blast_v = (dir + Vec3{0, 0.35f, 0}).normalized() * (impulse_strength * falloff);

        if (ch.role == ChunkRole::VISUAL_ONLY) {
            float thresh = is_translucent_material(ch.material) ? 0.10f : 0.38f;
            if (damage * falloff >= thresh) {
                demote_chunk_to_visual_debris(i, blast_v * 1.25f, {next_rand_signed() * 12.0f, next_rand_signed() * 12.0f, next_rand_signed() * 12.0f});
                intact_ = false;
            }
            continue;
        }

        if (!(ch.flags & CHUNK_GROUNDED) && dist < radius * 0.42f && damage * falloff * falloff > 2.4f) {
            ch.health -= damage * falloff * falloff * 0.45f;
            if (ch.health <= 0.0f) {
                for (uint32_t bi : chunk_bonds_[i]) {
                    if (!bonds_[bi].broken) {
                        bonds_[bi].broken = true;
                        bonds_[bi].health = 0.0f;
                        ++newly_broken;
                    }
                }
                demote_chunk_to_visual_debris(i, blast_v, {next_rand_signed() * 10.0f, next_rand_signed() * 10.0f, next_rand_signed() * 10.0f});
                ch.flags |= CHUNK_DESTROYED;
            }
        }
    }

    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        Vec3 diff = isl.pos - local_center;
        float dist = diff.length();
        if (dist > radius * 1.45f) continue;
        float falloff = 1.0f - dist / (radius * 1.45f);
        Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
        // True physical 1/mass blast momentum: small staves/bricks fly out; 20-ton roofs stay heavy and drop down!
        float mass_factor = std::min(1.1f, 95.0f / std::max(12.0f, isl.mass));
        float up_lift = (isl.mass > 1200.0f) ? 0.0f : 0.25f;
        Vec3 push_dir = (dir + Vec3{0, up_lift, 0}).normalized();
        if (isl.mass > 1200.0f && push_dir.y > 0.0f) push_dir.y *= 0.08f; // Never launch heavy slabs skyward!
        isl.vel += push_dir * (impulse_strength * falloff * mass_factor);
        isl.ang_vel += Vec3{next_rand_signed(), next_rand_signed(), next_rand_signed()} * (falloff * 3.5f * mass_factor);
        isl.sleeping = false;
        isl.sleep_timer = 0.0f;
    }

    if (newly_broken > 0 || !intact_) {
        intact_ = false;
        graph_dirty_ = true;
        const size_t prev_island_count = islands_.size();
        analyze_structure();
        for (size_t k = prev_island_count; k < islands_.size(); ++k) {
            auto& isl = islands_[k];
            Vec3 diff = isl.pos - local_center;
            float dist = diff.length();
            if (dist > radius * 1.55f) {
                // Detached strictly due to losing ground support (gravity collapse!) -> tip gently toward missing support, NO blast pop!
                Vec3 tip_dir = (local_center - isl.pos);
                tip_dir.y = 0.0f;
                if (tip_dir.length_sq() > 1e-4f) {
                    Vec3 tilt_axis = Vec3{0, 1, 0}.cross(tip_dir.normalized());
                    isl.ang_vel += tilt_axis * 0.22f;
                }
                continue;
            }
            float falloff = std::max(0.0f, 1.0f - dist / (radius * 1.55f));
            Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
            // True physical 1/mass impulse scaling (no artificial floor that would catapult heavy concrete floors!)
            float mass_factor = std::min(1.25f, 110.0f / std::max(10.0f, isl.mass));
            float up_lift = (isl.mass > 800.0f) ? 0.0f : 0.28f;
            Vec3 push_dir = (dir + Vec3{0, up_lift, 0}).normalized();
            if (isl.mass > 800.0f && push_dir.y > 0.0f) push_dir.y *= 0.06f;
            isl.vel += push_dir * (impulse_strength * falloff * mass_factor);
            Vec3 lever = isl.pos - local_center;
            Vec3 torque_dir = lever.cross(push_dir);
            isl.ang_vel += torque_dir * (0.24f * falloff * mass_factor)
                        + Vec3{next_rand_signed(), next_rand_signed(), next_rand_signed()} * (0.8f * mass_factor);
        }
    }

    return newly_broken;
}

uint32_t StructuralDestructionSolver::apply_impact(
    const Vec3& local_point,
    const Vec3& impulse_vec,
    float radius,
    float damage,
    DamageType damage_type
) {
    float mag = impulse_vec.length();
    uint32_t broken = apply_blast(local_point, radius, mag * 0.65f, damage, damage_type);
    Vec3 dir = impulse_vec.normalized();
    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        float dist = (isl.pos - local_point).length();
        if (dist <= radius * 1.5f) {
            float falloff = 1.0f - dist / (radius * 1.5f);
            float mass_damp = std::clamp(180.0f / std::max(30.0f, isl.mass), 0.2f, 1.4f);
            isl.vel += dir * (mag * falloff * 0.55f * mass_damp);
            isl.sleeping = false;
            isl.sleep_timer = 0.0f;
        }
    }
    return broken;
}

uint32_t StructuralDestructionSolver::ignite_at(const Vec3& local_center, float radius, float intensity) {
    if (chunks_.empty() || radius <= 0.001f) return 0;
    uint32_t ignited = 0;
    const float r2 = radius * radius;
    const float clamped_i = std::clamp(intensity, 0.15f, 1.0f);
    for (auto& ch : chunks_) {
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        if (!is_flammable_material(ch.material)) continue;
        float d2 = (ch.pos - local_center).length_sq();
        if (d2 <= r2) {
            float falloff = 1.0f - std::sqrt(d2) / radius;
            float new_b = std::clamp(clamped_i * (0.55f + 0.45f * falloff), 0.25f, 1.0f);
            if (new_b > ch.burn_intensity) {
                ch.burn_intensity = new_b;
                ++ignited;
            }
        }
    }
    if (ignited > 0) {
        refresh_stats_counts();
    }
    return ignited;
}

uint32_t StructuralDestructionSolver::apply_cut(
    const Vec3& from,
    const Vec3& to,
    const Vec3& depth_vec,
    float damage,
    DamageType damage_type,
    float push_speed,
    bool split_chunks
) {
    last_cut_split_count_ = 0;
    if (chunks_.empty()) return 0;
    if (adjacency_dirty_) rebuild_adjacency();

    const bool has_depth = depth_vec.length_sq() > 1e-8f;
    if (!has_depth && (to - from).length_sq() < 1e-10f) return 0;
    const Vec3 blade[4] = {from, to, to + depth_vec, from + depth_vec};
    const int blade_pts = has_depth ? 4 : 2;
    const Vec3 push_dir = has_depth ? depth_vec.normalized() : Vec3{0, 0, 0};

    uint32_t newly_broken = 0;
    bool static_broken = false;
    std::vector<uint32_t> cut_islands;

    // Cut chunks in two where the blade passes completely through them
    const Vec3 blade_u = to - from;
    const Vec3 blade_n_raw = blade_u.cross(depth_vec);
    if (split_chunks && has_depth && blade_n_raw.length_sq() > 1e-12f) {
        const Vec3 blade_n = blade_n_raw.normalized();
        // Blade-plane coordinates (s along from->to, t along depth), both in 0..1 inside the quad
        const float uu = blade_u.dot(blade_u), uv = blade_u.dot(depth_vec), vv = depth_vec.dot(depth_vec);
        const float det = uu * vv - uv * uv;
        const float tol_s = 0.02f / std::sqrt(std::max(1e-8f, uu));
        const float tol_t = 0.02f / std::sqrt(std::max(1e-8f, vv));
        auto inside_blade = [&](const Vec3& p) {
            const Vec3 d = p - from;
            const float du = d.dot(blade_u), dv = d.dot(depth_vec);
            const float sc = (du * vv - dv * uv) / det;
            const float tc = (dv * uu - du * uv) / det;
            return sc >= -tol_s && sc <= 1.0f + tol_s && tc >= -tol_t && tc <= 1.0f + tol_t;
        };
        constexpr uint32_t kMaxSplitsPerCut = 32;
        const uint32_t chunk_count_before = static_cast<uint32_t>(chunks_.size());
        for (uint32_t ci = 0; ci < chunk_count_before && last_cut_split_count_ < kMaxSplitsPerCut && std::abs(det) > 1e-12f; ++ci) {
            {
                const auto& ch = chunks_[ci];
                if (ch.role == ChunkRole::VISUAL_ONLY) continue;
                if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;
                if (damage * damage_multiplier(ch.material, damage_type) < 1.0f) continue;
                // Bounding sphere against the blade plane first
                const float dist_c = (ch.pos - from).dot(blade_n);
                if (std::abs(dist_c) >= ch.half_extents.length()) continue;
                // The whole cross-section (every hull edge crossing the plane) must lie inside the quad
                bool crosses = false, through = true;
                for (const auto& f : ch.geometry.faces) {
                    const size_t nv = f.verts.size();
                    for (size_t k = 0; k < nv && through; ++k) {
                        const Vec3 a = ch.pos + ch.rot.rotate(f.verts[k]);
                        const Vec3 b = ch.pos + ch.rot.rotate(f.verts[(k + 1) % nv]);
                        const float da = (a - from).dot(blade_n), db = (b - from).dot(blade_n);
                        if ((da > 0.0f) == (db > 0.0f)) continue;
                        crosses = true;
                        through = inside_blade(a + (b - a) * (da / (da - db)));
                    }
                    if (!through) break;
                }
                if (!crosses || !through) continue;
            }
            const bool was_dynamic = (chunks_[ci].flags & CHUNK_DYNAMIC) != 0;
            const int32_t isl_idx = chunks_[ci].island_index;
            if (split_chunk_geometry(ci, from, blade_n, 0.08f) == UINT32_MAX) continue;
            ++last_cut_split_count_;
            if (was_dynamic && isl_idx >= 0) cut_islands.push_back(static_cast<uint32_t>(isl_idx));
            else static_broken = true;
        }
        if (last_cut_split_count_ > 0) rebuild_adjacency();
    }

    for (auto& b : bonds_) {
        if (b.broken) continue;
        const auto& ca = chunks_[b.chunk_a];
        const auto& cb = chunks_[b.chunk_b];
        if ((ca.flags | cb.flags) & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        const bool dyn_a = (ca.flags & CHUNK_DYNAMIC) != 0;
        const bool dyn_b = (cb.flags & CHUNK_DYNAMIC) != 0;
        if (dyn_a != dyn_b || (dyn_a && ca.island_index != cb.island_index)) continue;

        // Bond geometry is authored at rest; carry it along with a falling island
        Vec3 c = b.contact_point;
        Vec3 n = b.contact_normal;
        if (dyn_a) {
            Quat d = (ca.rot * ca.rest_rot.conjugate()).normalized();
            c = ca.pos + d.rotate(c - ca.rest_pos);
            n = d.rotate(n);
        }
        float patch_r = std::sqrt(std::max(1e-4f, b.contact_area) / kPiF) + 0.01f;
        if (!blade_crosses_disc(blade, blade_pts, c, n, patch_r)) continue;

        float mult = 0.5f * (damage_multiplier(ca.material, damage_type) + damage_multiplier(cb.material, damage_type));
        b.health -= damage * mult;
        if (b.health > 0.0f) continue;

        b.health = 0.0f;
        b.broken = true;
        b.contact_point = c;
        b.contact_normal = n;
        ++newly_broken;
        emit_bond_break_debris(b, push_dir * (push_speed * 0.5f));
        if (dyn_a) cut_islands.push_back(static_cast<uint32_t>(ca.island_index));
        else static_broken = true;
    }
    if (newly_broken == 0 && last_cut_split_count_ == 0) return 0;

    intact_ = false;
    const size_t prev_island_count = islands_.size();
    if (static_broken) {
        graph_dirty_ = true;
        analyze_structure();
    }
    std::sort(cut_islands.begin(), cut_islands.end());
    cut_islands.erase(std::unique(cut_islands.begin(), cut_islands.end()), cut_islands.end());
    for (uint32_t ii : cut_islands) resplit_island(ii);

    if (push_speed > 0.0f && has_depth) {
        for (size_t k = prev_island_count; k < islands_.size(); ++k) {
            auto& isl = islands_[k];
            if (!isl.alive) continue;
            float mass_factor = std::min(1.0f, 110.0f / std::max(10.0f, isl.mass));
            isl.vel += push_dir * (push_speed * mass_factor);
        }
    }
    refresh_stats_counts();
    return newly_broken;
}

uint32_t StructuralDestructionSolver::split_chunk_geometry(
    uint32_t chunk_idx,
    const Vec3& plane_point,
    const Vec3& plane_normal,
    float min_fraction
) {
    if (chunk_idx >= chunks_.size()) return UINT32_MAX;
    if (plane_normal.length_sq() < 1e-12f) return UINT32_MAX;
    {
        const auto& ch = chunks_[chunk_idx];
        if (ch.role == ChunkRole::VISUAL_ONLY) return UINT32_MAX;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return UINT32_MAX;
        if (ch.geometry.faces.size() < 4u || ch.geometry.volume <= 1e-6f) return UINT32_MAX;
    }
    if (adjacency_dirty_) rebuild_adjacency();

    // Plane in the chunk's own frame (hull vertices are stored relative to its centre of mass)
    const DestructibleChunk orig = chunks_[chunk_idx];
    const Vec3 ln = orig.rot.inv_rotate(plane_normal).normalized();
    const Vec3 lp = orig.rot.inv_rotate(plane_point - orig.pos);

    ConvexPolyhedron half[2] = {orig.geometry, orig.geometry};
    for (auto& h : half) { h.edge_dirs.clear(); h.edge_dirs_cached = false; h.bound_radius = 0.0f; }
    clip_polyhedron_halfspace(half[0], lp, ln, -1);         // keeps the negative side
    clip_polyhedron_halfspace(half[1], lp, ln * -1.0f, -1); // keeps the positive side
    finalize_convex_polyhedron(half[0]);
    finalize_convex_polyhedron(half[1]);
    if (half[0].empty() || half[1].empty()) return UINT32_MAX;
    const float vol_sum = half[0].volume + half[1].volume;
    const float min_vol = std::max(1e-5f, std::clamp(min_fraction, 0.0f, 0.5f) * vol_sum);
    if (half[0].volume < min_vol || half[1].volume < min_vol) return UINT32_MAX;

    // After finalize, `centroid` is each half's centre of mass in the original chunk frame
    const Vec3 offset[2] = {half[0].centroid, half[1].centroid};
    const bool was_grounded = (orig.flags & CHUNK_GROUNDED) != 0;
    float low[2] = {1e30f, 1e30f};
    for (int k = 0; k < 2; ++k) {
        for (const auto& v : half[k].unique_verts) {
            low[k] = std::min(low[k], (orig.rest_pos + orig.rest_rot.rotate(offset[k] + v)).y);
        }
    }
    const float lowest = std::min(low[0], low[1]);

    auto make_half = [&](int k) {
        DestructibleChunk c = orig;
        c.geometry = std::move(half[k]);
        c.geometry.centroid = orig.geometry.centroid; // keeps the mesh UV origin of the original piece
        cache_hull_edge_dirs(c.geometry);
        c.half_extents = c.geometry.half_extents;
        c.mass = std::max(0.2f, orig.mass * (c.geometry.volume / vol_sum));
        c.pos = orig.pos + orig.rot.rotate(offset[k]);
        c.rest_pos = orig.rest_pos + orig.rest_rot.rotate(offset[k]);
        c.island_local_pos = orig.island_local_pos + orig.island_local_rot.rotate(offset[k]);
        // Only a half that still reaches the original footing stays anchored
        if (was_grounded && low[k] > lowest + 0.02f) c.flags &= ~CHUNK_GROUNDED;
        return c;
    };
    DestructibleChunk kept = make_half(0);
    DestructibleChunk other = make_half(1);
    // The mesh builder places a piece at rest_pos - geometry.centroid in UV space: compensate the shift
    kept.geometry.centroid = orig.geometry.centroid + orig.rest_rot.rotate(offset[0]);
    other.geometry.centroid = orig.geometry.centroid + orig.rest_rot.rotate(offset[1]);

    const uint32_t new_idx = static_cast<uint32_t>(chunks_.size());
    chunks_[chunk_idx] = std::move(kept);
    chunks_.push_back(std::move(other));

    // Every bond goes to the half its contact patch sits on (bond geometry is authored at rest)
    const Vec3 rest_n = orig.rest_rot.rotate(ln);
    const Vec3 rest_p = orig.rest_pos + orig.rest_rot.rotate(lp);
    for (uint32_t bi : chunk_bonds_[chunk_idx]) {
        auto& b = bonds_[bi];
        if ((b.contact_point - rest_p).dot(rest_n) <= 0.0f) continue;
        if (b.chunk_a == chunk_idx) b.chunk_a = new_idx;
        if (b.chunk_b == chunk_idx) b.chunk_b = new_idx;
    }
    adjacency_dirty_ = true;

    if ((orig.flags & CHUNK_DYNAMIC) && orig.island_index >= 0 &&
        orig.island_index < static_cast<int32_t>(islands_.size())) {
        islands_[static_cast<size_t>(orig.island_index)].chunks.push_back(new_idx);
    }

    DestructionEvent ev;
    ev.type = DestructionEvent::CHUNK_SPLIT;
    ev.pos = orig.pos;
    ev.intensity = 1.0f;
    ev.material = orig.material;
    ev.island_index = orig.island_index;
    ev.chunks = {chunk_idx, new_idx};
    pending_events_.push_back(std::move(ev));
    intact_ = false;
    return new_idx;
}

uint32_t StructuralDestructionSolver::split_chunk(
    uint32_t chunk_idx,
    const Vec3& plane_point,
    const Vec3& plane_normal,
    float min_fraction
) {
    if (chunk_idx >= chunks_.size()) return UINT32_MAX;
    const bool was_dynamic = (chunks_[chunk_idx].flags & CHUNK_DYNAMIC) != 0;
    const int32_t isl_idx = chunks_[chunk_idx].island_index;
    const uint32_t new_idx = split_chunk_geometry(chunk_idx, plane_point, plane_normal, min_fraction);
    if (new_idx == UINT32_MAX) return UINT32_MAX;
    rebuild_adjacency();
    if (was_dynamic && isl_idx >= 0) {
        resplit_island(static_cast<uint32_t>(isl_idx));
    } else {
        graph_dirty_ = true;
        analyze_structure();
    }
    update_visual_riders();
    refresh_stats_counts();
    return new_idx;
}

void StructuralDestructionSolver::resplit_island(uint32_t island_idx) {
    if (island_idx >= islands_.size() || !islands_[island_idx].alive) return;
    if (adjacency_dirty_) rebuild_adjacency();

    std::vector<uint32_t> members;
    const size_t listed = islands_[island_idx].chunks.size();
    for (uint32_t ci : islands_[island_idx].chunks) {
        const auto& ch = chunks_[ci];
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        if (ch.island_index != static_cast<int32_t>(island_idx)) continue;
        members.push_back(ci);
    }

    std::vector<uint8_t> is_member(chunks_.size(), 0);
    std::vector<uint8_t> vis(chunks_.size(), 0);
    for (uint32_t ci : members) is_member[ci] = 1;

    std::vector<std::vector<uint32_t>> comps;
    for (uint32_t ci : members) {
        if (vis[ci]) continue;
        std::vector<uint32_t> sub;
        std::queue<uint32_t> q;
        vis[ci] = 1;
        q.push(ci);
        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            sub.push_back(u);
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!is_member[v] || vis[v]) continue;
                vis[v] = 1;
                q.push(v);
            }
        }
        comps.push_back(std::move(sub));
    }
    if (comps.size() == 1u && members.size() == listed) return; // Still one rigid piece

    const Vec3 parent_pos = islands_[island_idx].pos;
    const Vec3 parent_vel = islands_[island_idx].vel;
    const Vec3 parent_ang = islands_[island_idx].ang_vel;
    const Quat parent_rot = islands_[island_idx].rot;

    for (uint32_t ci : members) {
        auto& ch = chunks_[ci];
        ch.pos = parent_pos + parent_rot.rotate(ch.island_local_pos);
        ch.rot = (parent_rot * ch.island_local_rot).normalized();
        ch.flags &= ~CHUNK_DYNAMIC;
        ch.island_index = -1;
    }
    islands_[island_idx].alive = false;
    islands_[island_idx].chunks.clear();
    for (auto& hj : hinge_joints_) {
        if (hj.island_index == island_idx) hj.broken = true;
    }

    for (const auto& sub : comps) {
        const size_t before = islands_.size();
        promote_component_to_island(sub, {0, 0, 0}, {0, 0, 0});
        if (islands_.size() > before) {
            auto& ni = islands_.back();
            ni.vel = parent_vel + parent_ang.cross(ni.pos - parent_pos);
            ni.ang_vel = parent_ang;
        }
    }
}

bool StructuralDestructionSolver::release_chunk(uint32_t chunk_idx, const Vec3& initial_vel) {
    if (chunk_idx >= chunks_.size()) return false;
    if (chunks_[chunk_idx].flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return false;
    if (adjacency_dirty_) rebuild_adjacency();

    if (chunks_[chunk_idx].role == ChunkRole::VISUAL_ONLY) {
        demote_chunk_to_visual_debris(chunk_idx, initial_vel, {0, 0, 0});
        intact_ = false;
        refresh_stats_counts();
        return true;
    }

    for (uint32_t bi : chunk_bonds_[chunk_idx]) {
        bonds_[bi].broken = true;
        bonds_[bi].health = 0.0f;
    }
    intact_ = false;

    if (chunks_[chunk_idx].flags & CHUNK_DYNAMIC) {
        int32_t isl_idx = chunks_[chunk_idx].island_index;
        if (isl_idx >= 0) resplit_island(static_cast<uint32_t>(isl_idx));
    } else {
        chunks_[chunk_idx].flags &= ~(CHUNK_GROUNDED | CHUNK_INDESTRUCTIBLE);
        graph_dirty_ = true;
        analyze_structure();
    }

    int32_t now_isl = chunks_[chunk_idx].island_index;
    if (now_isl >= 0 && now_isl < static_cast<int32_t>(islands_.size())) {
        auto& isl = islands_[static_cast<uint32_t>(now_isl)];
        isl.vel += initial_vel;
        isl.sleeping = false;
        isl.sleep_timer = 0.0f;
    }
    refresh_stats_counts();
    return true;
}

bool StructuralDestructionSolver::destroy_chunk(uint32_t chunk_idx, bool spawn_debris) {
    if (chunk_idx >= chunks_.size()) return false;
    if (chunks_[chunk_idx].flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return false;
    if (adjacency_dirty_) rebuild_adjacency();

    for (uint32_t bi : chunk_bonds_[chunk_idx]) {
        bonds_[bi].broken = true;
        bonds_[bi].health = 0.0f;
    }

    const int32_t isl_idx = chunks_[chunk_idx].island_index;
    Vec3 vel{0, 0, 0}, ang{0, 0, 0};
    if (isl_idx >= 0 && isl_idx < static_cast<int32_t>(islands_.size())) {
        vel = islands_[static_cast<uint32_t>(isl_idx)].vel;
        ang = islands_[static_cast<uint32_t>(isl_idx)].ang_vel;
    }

    if (spawn_debris) {
        demote_chunk_to_visual_debris(chunk_idx, vel, ang);
    } else {
        auto& ch = chunks_[chunk_idx];
        ch.flags |= CHUNK_DEMOTED;
        ch.flags &= ~CHUNK_DYNAMIC;
        DestructionEvent removed;
        removed.type = DestructionEvent::CHUNK_REMOVED;
        removed.pos = ch.pos;
        removed.intensity = 0.0f;
        removed.material = ch.material;
        removed.chunks.push_back(chunk_idx);
        pending_events_.push_back(std::move(removed));
    }
    chunks_[chunk_idx].flags |= CHUNK_DESTROYED;
    chunks_[chunk_idx].flags &= ~(CHUNK_DYNAMIC | CHUNK_GROUNDED);
    chunks_[chunk_idx].burn_intensity = 0.0f;
    intact_ = false;

    if (isl_idx >= 0 && isl_idx < static_cast<int32_t>(islands_.size())) {
        // resplit_island filters members by island_index, so restore it for the survivors' bookkeeping
        chunks_[chunk_idx].island_index = -1;
        resplit_island(static_cast<uint32_t>(isl_idx));
        update_visual_riders();
        update_rebar_stubs();
        refresh_stats_counts();
    } else {
        chunks_[chunk_idx].island_index = -1;
        graph_dirty_ = true;
        analyze_structure();
    }
    return true;
}

ChunkSimState StructuralDestructionSolver::chunk_state(uint32_t chunk_idx) const {
    if (chunk_idx >= chunks_.size()) return ChunkSimState::DESTROYED;
    const auto& ch = chunks_[chunk_idx];
    if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return ChunkSimState::DESTROYED;
    // Visual riders mirror whatever their parent is doing
    const DestructibleChunk* body = &ch;
    if (ch.role == ChunkRole::VISUAL_ONLY && ch.parent_chunk >= 0 &&
        ch.parent_chunk < static_cast<int32_t>(chunks_.size())) {
        body = &chunks_[static_cast<uint32_t>(ch.parent_chunk)];
    }
    if (!(body->flags & CHUNK_DYNAMIC)) return ChunkSimState::STATIC;
    if (body->island_index >= 0 && body->island_index < static_cast<int32_t>(islands_.size()) &&
        islands_[static_cast<uint32_t>(body->island_index)].sleeping) {
        return ChunkSimState::SLEEPING;
    }
    return ChunkSimState::FALLING;
}

int32_t StructuralDestructionSolver::find_nearest_chunk(const Vec3& local_pos, float max_dist) const {
    int32_t best = -1;
    float best_d2 = max_dist * max_dist;
    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY || (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED))) continue;
        float d2 = (ch.pos - local_pos).length_sq();
        if (d2 < best_d2) {
            best_d2 = d2;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

// State blob layout ("XDS2"):
//   [0..3] magic, [4..7] chunk count, [8..11] bond count
//   broken-bond bitset, one burn byte per chunk, one state byte per chunk,
//   then one 20-byte pose (float pos[3] + int16 quat[4]) per rigid body, stored at its lowest chunk index.
// "XDS1" blobs (bonds + burn only) are still accepted.
namespace {
constexpr uint8_t kStateRemoved  = 0x01;
constexpr uint8_t kStateDynamic  = 0x02;
constexpr uint8_t kStateSleeping = 0x04;
constexpr uint8_t kStateGrounded = 0x08;
constexpr uint8_t kStateHasPose  = 0x10;
constexpr size_t kPoseBytes = 20u;
constexpr uint8_t kStateHasVel   = 0x20; // v3: the pose record is followed by the body velocities
constexpr size_t kVelBytes = 12u;         // int16 linear[3] (0.01 m/s steps) + int16 angular[3] (0.005 rad/s steps)
constexpr float kVelLinStep = 0.01f;
constexpr float kVelAngStep = 0.005f;
} // namespace

std::vector<uint8_t> StructuralDestructionSolver::serialize_state() const {
    const uint32_t nc = static_cast<uint32_t>(chunks_.size());
    const uint32_t nb = static_cast<uint32_t>(bonds_.size());
    const size_t bitset_bytes = (nb + 7u) / 8u;
    std::vector<uint8_t> out(12u + bitset_bytes + 2u * nc, 0u);
    out[0] = 'X'; out[1] = 'D'; out[2] = 'S'; out[3] = '3';
    std::memcpy(out.data() + 4, &nc, 4);
    std::memcpy(out.data() + 8, &nb, 4);

    uint8_t* bits = out.data() + 12;
    for (uint32_t i = 0; i < nb; ++i) {
        if (bonds_[i].broken) {
            bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
        }
    }
    uint8_t* burns = bits + bitset_bytes;
    uint8_t* states = burns + nc;
    std::vector<uint8_t> island_written(islands_.size(), 0);
    std::vector<uint32_t> pose_chunks;
    for (uint32_t i = 0; i < nc; ++i) {
        const auto& ch = chunks_[i];
        burns[i] = static_cast<uint8_t>(std::clamp(ch.burn_intensity * 255.0f, 0.0f, 255.0f));
        uint8_t st = 0;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) st |= kStateRemoved;
        if (ch.flags & CHUNK_GROUNDED) st |= kStateGrounded;
        if ((ch.flags & CHUNK_DYNAMIC) && ch.island_index >= 0 && ch.island_index < static_cast<int32_t>(islands_.size())) {
            const auto& isl = islands_[static_cast<size_t>(ch.island_index)];
            st |= kStateDynamic;
            if (isl.sleeping) st |= kStateSleeping;
            if (!island_written[static_cast<size_t>(ch.island_index)]) {
                island_written[static_cast<size_t>(ch.island_index)] = 1;
                st |= kStateHasPose;
                if (!isl.sleeping) st |= kStateHasVel;
                pose_chunks.push_back(i);
            }
        }
        states[i] = st;
    }

    auto quant = [](float v, float step) {
        return static_cast<int16_t>(std::lround(std::clamp(v / step, -32767.0f, 32767.0f)));
    };
    for (uint32_t ci : pose_chunks) {
        const auto& ch = chunks_[ci];
        const size_t at = out.size();
        const bool with_vel = (out[12u + bitset_bytes + nc + ci] & kStateHasVel) != 0;
        out.resize(at + kPoseBytes + (with_vel ? kVelBytes : 0u));
        uint8_t* dst = out.data() + at;
        const float p[3] = {ch.pos.x, ch.pos.y, ch.pos.z};
        std::memcpy(dst, p, 12);
        Quat q = ch.rot.normalized();
        const int16_t qi[4] = {
            static_cast<int16_t>(std::lround(std::clamp(q.x, -1.0f, 1.0f) * 32767.0f)),
            static_cast<int16_t>(std::lround(std::clamp(q.y, -1.0f, 1.0f) * 32767.0f)),
            static_cast<int16_t>(std::lround(std::clamp(q.z, -1.0f, 1.0f) * 32767.0f)),
            static_cast<int16_t>(std::lround(std::clamp(q.w, -1.0f, 1.0f) * 32767.0f))
        };
        std::memcpy(dst + 12, qi, 8);
        if (with_vel) {
            const auto& isl = islands_[static_cast<size_t>(ch.island_index)];
            const int16_t vi[6] = {
                quant(isl.vel.x, kVelLinStep), quant(isl.vel.y, kVelLinStep), quant(isl.vel.z, kVelLinStep),
                quant(isl.ang_vel.x, kVelAngStep), quant(isl.ang_vel.y, kVelAngStep), quant(isl.ang_vel.z, kVelAngStep)
            };
            std::memcpy(dst + kPoseBytes, vi, kVelBytes);
        }
    }
    return out;
}

bool StructuralDestructionSolver::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < 12u) return false;
    if (data[0] != 'X' || data[1] != 'D' || data[2] != 'S' || (data[3] != '1' && data[3] != '2' && data[3] != '3')) return false;
    const bool v2 = (data[3] != '1'); // v2 and later carry per-chunk state and body poses
    const bool v3 = (data[3] == '3'); // v3 adds velocities of bodies that were still moving
    uint32_t nc = 0, nb = 0;
    std::memcpy(&nc, data + 4, 4);
    std::memcpy(&nb, data + 8, 4);
    if (nc != chunks_.size() || nb != bonds_.size()) return false;
    const size_t bitset_bytes = (nb + 7u) / 8u;
    const size_t fixed_len = 12u + bitset_bytes + (v2 ? 2u : 1u) * static_cast<size_t>(nc);
    if (len < fixed_len) return false;

    const uint8_t* bits = data + 12;
    const uint8_t* burns = bits + bitset_bytes;
    const uint8_t* states = v2 ? (burns + nc) : nullptr;
    const uint8_t* poses = data + fixed_len;
    if (v2) {
        size_t pose_bytes = 0;
        for (uint32_t i = 0; i < nc; ++i) {
            if (!(states[i] & kStateHasPose)) continue;
            pose_bytes += kPoseBytes + ((v3 && (states[i] & kStateHasVel)) ? kVelBytes : 0u);
        }
        if (len < fixed_len + pose_bytes) return false;
    }

    // Reset dynamic/damaged state first so loading an earlier save in-place (quickload/rewind) works cleanly
    islands_.clear();
    hinge_joints_.clear();
    rebar_stubs_.clear();
    static_candidates_.clear();
    static_contacts_.clear();
    pair_candidates_.clear();
    pair_contacts_.clear();
    pending_events_.clear();
    pending_debris_.clear();

    for (uint32_t i = 0; i < nc; ++i) {
        auto& ch = chunks_[i];
        ch.pos = ch.rest_pos;
        ch.rot = ch.rest_rot;
        ch.island_index = -1;
        ch.island_local_pos = {0, 0, 0};
        ch.island_local_rot = {0, 0, 0, 1};
        ch.plastic_sag = 0.0f;
        ch.stress_ratio = 0.0f;
        ch.flags &= ~(CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED);
    }

    uint32_t broken_any = 0;
    for (uint32_t i = 0; i < nb; ++i) {
        bool br = (bits[i >> 3] & static_cast<uint8_t>(1u << (i & 7u))) != 0;
        bonds_[i].broken = br;
        bonds_[i].health = br ? 0.0f : 1.0f;
        bonds_[i].stress_ratio = 0.0f;
        if (br) ++broken_any;
    }
    bool changed = broken_any > 0;
    for (uint32_t i = 0; i < nc; ++i) {
        auto& ch = chunks_[i];
        ch.burn_intensity = static_cast<float>(burns[i]) / 255.0f;
        if (!v2) continue;
        const uint8_t st = states[i];
        if (st & kStateRemoved) {
            ch.flags |= CHUNK_DEMOTED | CHUNK_DESTROYED;
            changed = true;
        }
        if (st & kStateDynamic) {
            changed = true;
        }
        const bool grounded = (st & kStateGrounded) != 0;
        if (grounded != ((ch.flags & CHUNK_GROUNDED) != 0)) {
            ch.flags = grounded ? (ch.flags | CHUNK_GROUNDED) : (ch.flags & ~CHUNK_GROUNDED);
            changed = true;
        }
    }
    if (!changed) {
        intact_ = true;
        graph_dirty_ = true;
        analyze_structure();
        update_visual_riders();
        update_rebar_stubs();
        refresh_stats_counts();
        return true;
    }

    intact_ = false;
    graph_dirty_ = true;
    // Every saved rigid body must come back as a body: lift the active-island budget while rebuilding,
    // and drop the debris bursts the rebuild would otherwise replay.
    const uint32_t saved_cap = config_.max_active_physical_islands;
    const size_t debris_before = pending_debris_.size();
    config_.max_active_physical_islands = UINT32_MAX;
    analyze_structure();
    config_.max_active_physical_islands = saved_cap;
    pending_debris_.resize(std::min(pending_debris_.size(), debris_before));

    if (v2) {
        size_t pose_at = 0;
        for (uint32_t i = 0; i < nc; ++i) {
            if (!(states[i] & kStateHasPose)) continue;
            const uint8_t* src = poses + pose_at;
            const bool with_vel = v3 && (states[i] & kStateHasVel);
            pose_at += kPoseBytes + (with_vel ? kVelBytes : 0u);
            const auto& ch = chunks_[i];
            if (ch.island_index < 0 || ch.island_index >= static_cast<int32_t>(islands_.size())) continue;
            float p[3];
            int16_t qi[4];
            std::memcpy(p, src, 12);
            std::memcpy(qi, src + 12, 8);
            Vec3 saved_pos{p[0], p[1], p[2]};
            Quat saved_rot = Quat{qi[0] / 32767.0f, qi[1] / 32767.0f, qi[2] / 32767.0f, qi[3] / 32767.0f}.normalized();
            if (!saved_pos.is_finite()) continue;

            auto& isl = islands_[static_cast<size_t>(ch.island_index)];
            isl.rot = (saved_rot * ch.island_local_rot.conjugate()).normalized();
            isl.pos = saved_pos - isl.rot.rotate(ch.island_local_pos);
            isl.prev_rot = isl.rot;
            isl.prev_pos = isl.pos;
            isl.vel = {0, 0, 0};
            isl.ang_vel = {0, 0, 0};
            if (with_vel) {
                int16_t vi[6];
                std::memcpy(vi, src + kPoseBytes, kVelBytes);
                isl.vel = Vec3{vi[0] * kVelLinStep, vi[1] * kVelLinStep, vi[2] * kVelLinStep};
                isl.ang_vel = Vec3{vi[3] * kVelAngStep, vi[4] * kVelAngStep, vi[5] * kVelAngStep};
            }
            isl.sleeping = (states[i] & kStateSleeping) != 0;
            isl.sleep_timer = 0.0f;
            isl.settle_timer = -1.0f;
            for (uint32_t ci : isl.chunks) {
                auto& mc = chunks_[ci];
                mc.pos = isl.pos + isl.rot.rotate(mc.island_local_pos);
                mc.rot = (isl.rot * mc.island_local_rot).normalized();
            }
        }
        update_visual_riders();
        update_rebar_stubs();
        refresh_stats_counts();
    }
    return true;
}

uint32_t StructuralDestructionSolver::active_physical_island_count() const {
    uint32_t count = 0;
    for (const auto& isl : islands_) {
        if (isl.alive && !isl.sleeping) ++count;
    }
    return count;
}

void StructuralDestructionSolver::promote_component_to_island(
    const std::vector<uint32_t>& comp,
    const Vec3& extra_impulse,
    const Vec3& impulse_origin
) {
    if (comp.empty()) return;

    bool has_structural = false;
    float total_mass = 0.0f;
    Vec3 com{0, 0, 0};
    for (uint32_t ci : comp) {
        if (chunks_[ci].role == ChunkRole::STRUCTURAL) has_structural = true;
        total_mass += chunks_[ci].mass;
        com += chunks_[ci].pos * chunks_[ci].mass;
    }
    com = com / std::max(1e-4f, total_mass);

    const uint32_t active_now = active_physical_island_count();
    if (active_now >= config_.max_active_physical_islands && (!has_structural || comp.size() == 1)) {
        for (uint32_t ci : comp) {
            Vec3 v = extra_impulse + Vec3{next_rand_signed() * 1.8f, 0.8f, next_rand_signed() * 1.8f};
            demote_chunk_to_visual_debris(ci, v, {next_rand_signed() * 8.0f, next_rand_signed() * 8.0f, next_rand_signed() * 8.0f});
        }
        return;
    }

    DynamicIsland isl;
    isl.pos = com;
    isl.prev_pos = com;
    isl.mass = std::max(1.0f, total_mass);
    isl.inv_mass = 1.0f / isl.mass;
    isl.chunks = comp;

    // Full compound inertia tensor about the COM (exact hull inertia per chunk + parallel-axis terms),
    // then diagonalise: the island frame is the principal-axis frame, so rotated chunks (slanted
    // rafters, roof panels) and lopsided clusters tumble correctly and get a tight oriented box.
    double inertia[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t ci : comp) {
        const auto& ch = chunks_[ci];
        double il[9];
        chunk_local_inertia(ch, il);
        float rm[9];
        quat_to_mat3(ch.rot, rm);
        double tmp[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                tmp[r * 3 + c] = rm[r * 3 + 0] * il[0 * 3 + c] + rm[r * 3 + 1] * il[1 * 3 + c] + rm[r * 3 + 2] * il[2 * 3 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                inertia[r * 3 + c] += tmp[r * 3 + 0] * rm[c * 3 + 0] + tmp[r * 3 + 1] * rm[c * 3 + 1] + tmp[r * 3 + 2] * rm[c * 3 + 2];

        Vec3 r = ch.pos - com;
        const double rv[3] = {r.x, r.y, r.z};
        const double r2 = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                inertia[a * 3 + b] += static_cast<double>(ch.mass) * (((a == b) ? r2 : 0.0) - rv[a] * rv[b]);
    }
    double principal_axes[9];
    jacobi_eigen_sym3(inertia, principal_axes);
    isl.rot = quat_from_mat3(principal_axes);
    isl.prev_rot = isl.rot;

    Vec3 min_l{1e30f, 1e30f, 1e30f}, max_l{-1e30f, -1e30f, -1e30f};
    float max_r = 0.1f;
    float rest_sum = 0.0f;
    float fric_sum = 0.0f;
    auto grow = [&](const Vec3& lv) {
        min_l.x = std::min(min_l.x, lv.x); max_l.x = std::max(max_l.x, lv.x);
        min_l.y = std::min(min_l.y, lv.y); max_l.y = std::max(max_l.y, lv.y);
        min_l.z = std::min(min_l.z, lv.z); max_l.z = std::max(max_l.z, lv.z);
    };

    uint32_t island_id = static_cast<uint32_t>(islands_.size());
    for (uint32_t ci : comp) {
        auto& ch = chunks_[ci];
        ch.flags |= CHUNK_DYNAMIC;
        ch.island_index = static_cast<int32_t>(island_id);
        ch.island_local_pos = isl.rot.inv_rotate(ch.pos - com);
        ch.island_local_rot = (isl.rot.conjugate() * ch.rot).normalized();
        ch.stress_ratio = 0.0f;

        const Vec3& r = ch.island_local_pos;
        // Expand tight compound island OBB using real hull vertices
        if (!ch.geometry.unique_verts.empty()) {
            for (const auto& uv : ch.geometry.unique_verts) {
                grow(r + ch.island_local_rot.rotate(uv));
            }
        } else {
            const Vec3& he = ch.half_extents;
            for (int sx = -1; sx <= 1; sx += 2)
                for (int sy = -1; sy <= 1; sy += 2)
                    for (int sz = -1; sz <= 1; sz += 2)
                        grow(r + ch.island_local_rot.rotate({sx * he.x, sy * he.y, sz * he.z}));
        }

        float cr = r.length() + ch.half_extents.length();
        max_r = std::max(max_r, cr);

        const auto& mat = get_material(ch.material);
        rest_sum += mat.restitution;
        fric_sum += mat.friction;
    }

    isl.inv_inertia_local = {
        1.0f / std::max(0.01f, static_cast<float>(inertia[0])),
        1.0f / std::max(0.01f, static_cast<float>(inertia[4])),
        1.0f / std::max(0.01f, static_cast<float>(inertia[8]))
    };
    isl.local_half_extents = {
        std::max(0.04f, 0.5f * (max_l.x - min_l.x)),
        std::max(0.04f, 0.5f * (max_l.y - min_l.y)),
        std::max(0.04f, 0.5f * (max_l.z - min_l.z))
    };
    isl.bounding_radius = max_r;
    isl.restitution = rest_sum / static_cast<float>(comp.size());
    isl.friction = fric_sum / static_cast<float>(comp.size());

    if (extra_impulse.length_sq() > 1e-6f) {
        isl.vel = extra_impulse;
        Vec3 arm = isl.pos - impulse_origin;
        isl.ang_vel = arm.cross(extra_impulse) * 0.25f;
    } else {
        isl.ang_vel = {next_rand_signed() * 0.35f, next_rand_signed() * 0.15f, next_rand_signed() * 0.35f};
    }

    islands_.push_back(std::move(isl));

    DestructionEvent ev;
    ev.type = DestructionEvent::ISLAND_DETACHED;
    ev.pos = com;
    ev.normal = {0, 1, 0};
    ev.intensity = std::clamp(total_mass / 500.0f, 0.25f, 3.0f);
    ev.material = chunks_[comp[0]].material;
    ev.island_index = static_cast<int32_t>(island_id);
    ev.chunks = comp;
    pending_events_.push_back(std::move(ev));
}

void StructuralDestructionSolver::refresh_stats_counts() {
    uint32_t struct_c = 0, vis_c = 0, demoted_c = 0;
    for (const auto& ch : chunks_) {
        if (ch.role == ChunkRole::STRUCTURAL) ++struct_c;
        else if (ch.role == ChunkRole::VISUAL_ONLY) ++vis_c;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) ++demoted_c;
    }
    uint32_t intact_b = 0, broken_b = 0, over_b = 0;
    for (const auto& b : bonds_) {
        if (b.broken) ++broken_b;
        else {
            ++intact_b;
            if (b.stress_ratio > 1.0f) ++over_b;
        }
    }
    uint32_t active_i = 0, sleep_i = 0;
    for (const auto& isl : islands_) {
        if (!isl.alive) continue;
        if (isl.sleeping) ++sleep_i;
        else ++active_i;
    }
    uint32_t active_h = 0;
    for (const auto& hj : hinge_joints_) {
        if (!hj.broken) ++active_h;
    }
    stats_.total_chunks = static_cast<uint32_t>(chunks_.size());
    stats_.structural_chunks = struct_c;
    stats_.visual_rider_chunks = vis_c;
    stats_.intact_bonds = intact_b;
    stats_.broken_bonds = broken_b;
    stats_.overloaded_bonds = over_b;
    stats_.active_physical_islands = active_i;
    stats_.sleeping_islands = sleep_i;
    stats_.active_hinge_joints = active_h;
    uint32_t burning = 0;
    for (const auto& ch : chunks_) {
        if (!(ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) && ch.burn_intensity > 0.05f) {
            ++burning;
        }
    }
    stats_.burning_chunks = burning;
    stats_.demoted_visual_chunks = demoted_c;
    stats_.rebar_stubs = static_cast<uint32_t>(rebar_stubs_.size());
}

void StructuralDestructionSolver::analyze_structure() {
    auto t0 = Clock::now();
    if (adjacency_dirty_) rebuild_adjacency();

    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    if (n == 0) {
        graph_dirty_ = false;
        return;
    }

    // 1. BFS grounded connectivity & shortest structural path depth
    std::vector<int32_t> depth(n, -1);
    std::vector<uint8_t> grounded_reach(n, 0);
    std::queue<uint32_t> q;

    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        if (ch.flags & CHUNK_GROUNDED) {
            depth[i] = 0;
            grounded_reach[i] = 1;
            q.push(i);
        }
    }

    while (!q.empty()) {
        uint32_t u = q.front();
        q.pop();
        for (uint32_t bi : chunk_bonds_[u]) {
            const auto& b = bonds_[bi];
            if (b.broken) continue;
            uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
            const auto& cv = chunks_[v];
            if (cv.role == ChunkRole::VISUAL_ONLY) continue;
            if (cv.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            if (!grounded_reach[v]) {
                grounded_reach[v] = 1;
                depth[v] = depth[u] + 1;
                q.push(v);
            }
        }
    }

    // 2. Promote disconnected static components into Compound Rigid Body Islands
    std::vector<uint8_t> visited(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;
        if (grounded_reach[i] || visited[i]) continue;

        std::vector<uint32_t> comp;
        std::queue<uint32_t> cq;
        visited[i] = 1;
        cq.push(i);
        while (!cq.empty()) {
            uint32_t u = cq.front();
            cq.pop();
            comp.push_back(u);
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (visited[v] || grounded_reach[v]) continue;
                if (chunks_[v].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
                visited[v] = 1;
                cq.push(v);
            }
        }
        promote_component_to_island(comp, {0, 0, 0}, {0, 0, 0});
    }

    // 3. SOTA Iterative 6-DOF Force & Moment Equilibrium Solver
    if (config_.enable_stress_analysis) {
        solve_6dof_equilibrium(depth, grounded_reach);
        if (config_.enable_hinge_joints && !intact_) {
            try_create_hinged_overhangs();
        }
    }

    update_visual_riders();
    update_rebar_stubs();
    refresh_stats_counts();

    graph_dirty_ = false;
    stats_.analysis_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void StructuralDestructionSolver::try_create_hinged_overhangs() {
    // Detect heavily overloaded overhanging subgraphs (e.g. upper floor/roof corner losing support)
    // that are only held to the grounded core by a narrow set of yielding hinge bonds!
    // Promote the overhang to a live DynamicIsland tethered by compliant breakable XPBD hinges so it
    // visibly sags, tilts, and swings around the surviving hinge before snapping mid-fall!
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    if (n == 0 || hinge_joints_.size() >= 24u) return;

    // 1. Re-run BFS from grounded chunks, EXCLUDING yielding/overloaded bonds (stress > 0.68)
    //    Any static component that becomes unreachable when those yielding bonds are treated as hinges
    //    is a true overhanging cantilever ready to sag, tilt, and hinge!
    std::vector<uint8_t> safe_grounded(n, 0);
    std::queue<uint32_t> q;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        if (ch.flags & CHUNK_GROUNDED) {
            safe_grounded[i] = 1;
            q.push(i);
        }
    }

    while (!q.empty()) {
        uint32_t u = q.front();
        q.pop();
        for (uint32_t bi : chunk_bonds_[u]) {
            const auto& b = bonds_[bi];
            if (b.broken || b.stress_ratio > 0.68f) continue;
            uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
            const auto& cv = chunks_[v];
            if (cv.role == ChunkRole::VISUAL_ONLY) continue;
            if (cv.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            if (!safe_grounded[v]) {
                safe_grounded[v] = 1;
                q.push(v);
            }
        }
    }

    // 2. Group overhanging chunks that are NOT safe_grounded into connected overhang components
    std::vector<uint8_t> vis(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY || safe_grounded[i] || vis[i]) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;

        std::vector<uint32_t> comp;
        std::vector<uint32_t> bridge_bonds;
        std::queue<uint32_t> cq;
        vis[i] = 1;
        cq.push(i);
        float comp_mass = 0.0f;

        while (!cq.empty()) {
            uint32_t u = cq.front();
            cq.pop();
            comp.push_back(u);
            comp_mass += chunks_[u].mass;
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (safe_grounded[v]) {
                    bridge_bonds.push_back(bi);
                    continue;
                }
                if (vis[v] || chunks_[v].role == ChunkRole::VISUAL_ONLY) continue;
                if (chunks_[v].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
                vis[v] = 1;
                cq.push(v);
            }
        }

        // Only hinge substantial structural overhangs that actually have bridge bonds to swing around!
        if (comp.size() < 2 || comp_mass < 350.0f || bridge_bonds.empty()) continue;

        // Deduplicate bridge bonds and convert them into compliant breakable XPBD StructuralHingeJoints
        std::sort(bridge_bonds.begin(), bridge_bonds.end());
        bridge_bonds.erase(std::unique(bridge_bonds.begin(), bridge_bonds.end()), bridge_bonds.end());

        // Break the static bridge bonds so they become live dynamic hinge joints
        for (uint32_t bi : bridge_bonds) {
            bonds_[bi].broken = true;
            bonds_[bi].health = 0.0f;
        }

        const uint32_t new_island_idx = static_cast<uint32_t>(islands_.size());
        promote_component_to_island(comp, {0, 0, 0}, {0, 0, 0});
        if (new_island_idx >= islands_.size()) continue;

        const auto& isl = islands_[new_island_idx];
        uint32_t added_hinges = 0;
        for (uint32_t bi : bridge_bonds) {
            if (added_hinges >= 4u) break; // Up to 4 hinge pins per swinging floor section
            const auto& b = bonds_[bi];
            uint32_t anchor_c = safe_grounded[b.chunk_a] ? b.chunk_a : b.chunk_b;
            StructuralHingeJoint hj;
            hj.island_index = new_island_idx;
            hj.static_anchor_chunk = anchor_c;
            hj.world_anchor_static = b.contact_point;
            hj.local_anchor_island = isl.rot.inv_rotate(b.contact_point - isl.pos);
            hj.rest_island_rot = isl.rot;
            hj.max_force = std::max(120000.0f, b.max_tension * 1.45f);
            hj.max_tilt_rad = 0.44f; // ~25 deg dramatic tilt before rebar/hinge tears free!
            hj.bend_compliance = 0.0014f;
            hj.pos_compliance = 0.00003f;
            hj.health = 0.85f;
            hj.material = chunks_[anchor_c].material;
            hinge_joints_.push_back(hj);
            ++added_hinges;
        }
    }
}

void StructuralDestructionSolver::solve_hinge_joints(float h) {
    if (hinge_joints_.empty() || h <= 1e-6f) return;
    const float inv_h2 = 1.0f / (h * h);

    for (auto& hj : hinge_joints_) {
        if (hj.broken) continue;
        if (hj.island_index >= islands_.size() || hj.static_anchor_chunk >= chunks_.size()) {
            hj.broken = true;
            continue;
        }
        auto& isl = islands_[hj.island_index];
        const auto& anchor = chunks_[hj.static_anchor_chunk];
        // If island shattered/retired or static anchor itself collapsed -> break hinge!
        if (!isl.alive || (anchor.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED))) {
            hj.broken = true;
            continue;
        }

        // 1. Müller 2020 XPBD positional hinge pin constraint at world_anchor_static
        Vec3 r_world = isl.rot.rotate(hj.local_anchor_island);
        Vec3 p_isl = isl.pos + r_world;
        Vec3 delta_x = hj.world_anchor_static - p_isl;
        float err = delta_x.length();
        float applied_force = 0.0f;

        if (err > 1e-5f) {
            Vec3 n = delta_x / err;
            Vec3 r_cross_n = r_world.cross(n);
            float w = isl.inv_mass + r_cross_n.dot(world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r_cross_n));
            float alpha = hj.pos_compliance * inv_h2;
            float d_lambda = err / std::max(1e-8f, w + alpha);
            Vec3 p_corr = n * d_lambda;

            isl.pos += p_corr * isl.inv_mass;
            Vec3 d_theta = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r_world.cross(p_corr));
            if (d_theta.length_sq() > 1e-12f) {
                Quat dq{0.5f * d_theta.x, 0.5f * d_theta.y, 0.5f * d_theta.z, 0.0f};
                Quat delta_q = dq * isl.rot;
                isl.rot.x += delta_q.x; isl.rot.y += delta_q.y; isl.rot.z += delta_q.z; isl.rot.w += delta_q.w;
                isl.rot = isl.rot.normalized();
            }

            // Velocity damping along hinge pin
            isl.vel += p_corr * (isl.inv_mass / h) * 0.45f;
            applied_force = d_lambda * inv_h2;
        }

        // 2. Compliant angular bending spring (lets overhang visibly sag & tilt under gravity!)
        Quat q_err = hj.rest_island_rot * isl.rot.conjugate();
        if (q_err.w < 0.0f) { q_err.x = -q_err.x; q_err.y = -q_err.y; q_err.z = -q_err.z; q_err.w = -q_err.w; }
        Vec3 rot_axis{q_err.x, q_err.y, q_err.z};
        float sin_half = rot_axis.length();
        float tilt_rad = 2.0f * std::atan2(sin_half, std::max(1e-6f, q_err.w));

        if (sin_half > 1e-5f) {
            Vec3 axis = rot_axis / sin_half;
            float w_ang = axis.dot(world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, axis));
            float alpha_b = hj.bend_compliance * inv_h2;
            float d_lam_rot = tilt_rad / std::max(1e-8f, w_ang + alpha_b);
            Vec3 d_theta = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, axis * (d_lam_rot * 0.5f));
            if (d_theta.length_sq() > 1e-12f) {
                Quat dq{0.5f * d_theta.x, 0.5f * d_theta.y, 0.5f * d_theta.z, 0.0f};
                Quat delta_q = dq * isl.rot;
                isl.rot.x += delta_q.x; isl.rot.y += delta_q.y; isl.rot.z += delta_q.z; isl.rot.w += delta_q.w;
                isl.rot = isl.rot.normalized();
            }
        }

        // 3. Yield & mid-swing fracture when stretched past force or tilt threshold!
        float force_ratio = applied_force / std::max(1.0f, hj.max_force);
        float tilt_ratio = tilt_rad / std::max(0.08f, hj.max_tilt_rad);
        float strain = std::max(force_ratio, tilt_ratio);
        if (strain > 0.65f) {
            hj.health -= (strain - 0.55f) * 3.8f * h;
            if (hj.health <= 0.0f || tilt_rad > hj.max_tilt_rad * 1.15f) {
                hj.broken = true;
                // Snap hinge cleanly -> emit rebar/sparks/bond-break VFX!
                DestructionEvent ev;
                ev.type = DestructionEvent::BOND_BROKEN;
                ev.pos = hj.world_anchor_static;
                ev.normal = {0, 1, 0};
                ev.intensity = 1.6f;
                ev.material = hj.material;
                pending_events_.push_back(ev);
            } else if (next_rand_signed() > 0.92f) {
                DestructionEvent ev;
                ev.type = DestructionEvent::STRESS_CREAK;
                ev.pos = hj.world_anchor_static;
                ev.normal = {0, 1, 0};
                ev.intensity = strain;
                ev.material = hj.material;
                pending_events_.push_back(ev);
            }
        }
    }
}

void StructuralDestructionSolver::solve_6dof_equilibrium(
    const std::vector<int32_t>& depth,
    const std::vector<uint8_t>& grounded_reach
) {
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    const Vec3 g_vec = config_.gravity * config_.load_scale;

    for (auto& b : bonds_) {
        b.stress_ratio = 0.0f;
        b.solved_force = {0, 0, 0};
        b.solved_moment = {0, 0, 0};
    }
    for (auto& ch : chunks_) {
        if (!(ch.flags & CHUNK_DYNAMIC)) ch.stress_ratio = 0.0f;
    }

    // Collect active static non-grounded chunks ordered top-down (for fast Gauss-Seidel convergence!)
    std::vector<uint32_t> active_nodes;
    active_nodes.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (grounded_reach[i] && depth[i] > 0) {
            active_nodes.push_back(i);
        }
    }
    if (active_nodes.empty()) return;

    std::sort(active_nodes.begin(), active_nodes.end(), [&](uint32_t a, uint32_t b) {
        if (depth[a] != depth[b]) return depth[a] > depth[b];
        return chunks_[a].rest_pos.y > chunks_[b].rest_pos.y;
    });

    // Precompute true structural bond stiffness weights:
    // Load flows in proportion to actual axial/bending capacity (so stiff concrete columns &
    // reinforced slabs naturally carry the building's weight instead of brittle infill brick walls!).
    const uint32_t nb = static_cast<uint32_t>(bonds_.size());
    std::vector<float> bond_stiff_f(nb, 0.0f);
    std::vector<float> bond_stiff_m(nb, 0.0f);
    for (uint32_t bi = 0; bi < nb; ++bi) {
        const auto& b = bonds_[bi];
        if (b.broken) continue;
        if (!grounded_reach[b.chunk_a] || !grounded_reach[b.chunk_b]) continue;
        float verticality = std::abs(b.contact_normal.y);
        bond_stiff_f[bi] = std::max(1.0f, b.max_compression) * (0.25f + 1.75f * verticality);
        bond_stiff_m[bi] = std::max(1.0f, b.max_bending);
    }

    // Phase 1: Force Equilibrium Gauss-Seidel Relaxation: F_grav + sum(s_ab * f_b) = 0
    const uint32_t f_iters = std::clamp(config_.equilibrium_iterations, 8u, 32u);
    constexpr float omega_f = 0.72f;
    for (uint32_t it = 0; it < f_iters; ++it) {
        for (uint32_t u : active_nodes) {
            const auto& cu = chunks_[u];
            Vec3 res_f = g_vec * cu.mass;
            float sum_w = 0.0f;

            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken || bond_stiff_f[bi] <= 0.0f) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!grounded_reach[v]) continue;

                float sign = (b.chunk_a == u) ? 1.0f : -1.0f;
                res_f += b.solved_force * sign;

                float dir_bias = (depth[v] < depth[u]) ? 2.6f : ((depth[v] == depth[u]) ? 0.55f : 0.10f);
                sum_w += bond_stiff_f[bi] * dir_bias;
            }
            if (sum_w <= 1e-6f) continue;

            for (uint32_t bi : chunk_bonds_[u]) {
                auto& b = bonds_[bi];
                if (b.broken || bond_stiff_f[bi] <= 0.0f) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!grounded_reach[v]) continue;

                float dir_bias = (depth[v] < depth[u]) ? 2.6f : ((depth[v] == depth[u]) ? 0.55f : 0.10f);
                float share = (bond_stiff_f[bi] * dir_bias) / sum_w;
                float sign = (b.chunk_a == u) ? 1.0f : -1.0f;
                b.solved_force += res_f * (-omega_f * share * sign);
            }
        }
    }

    // Phase 2: Moment Equilibrium Relaxation using converged forces: sum(arm x f_b + m_b) = 0
    const uint32_t m_iters = std::max(6u, f_iters / 2u);
    constexpr float omega_m = 0.62f;
    for (uint32_t it = 0; it < m_iters; ++it) {
        for (uint32_t u : active_nodes) {
            const auto& cu = chunks_[u];
            Vec3 res_m{0, 0, 0};
            float sum_w = 0.0f;

            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken || bond_stiff_m[bi] <= 0.0f) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!grounded_reach[v]) continue;

                float sign = (b.chunk_a == u) ? 1.0f : -1.0f;
                Vec3 f_on_u = b.solved_force * sign;
                Vec3 arm = b.contact_point - cu.rest_pos;
                res_m += arm.cross(f_on_u) + b.solved_moment * sign;

                float dir_bias = (depth[v] < depth[u]) ? 2.2f : ((depth[v] == depth[u]) ? 0.70f : 0.15f);
                sum_w += bond_stiff_m[bi] * dir_bias;
            }
            if (sum_w <= 1e-6f) continue;

            for (uint32_t bi : chunk_bonds_[u]) {
                auto& b = bonds_[bi];
                if (b.broken || bond_stiff_m[bi] <= 0.0f) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!grounded_reach[v]) continue;

                float dir_bias = (depth[v] < depth[u]) ? 2.2f : ((depth[v] == depth[u]) ? 0.70f : 0.15f);
                float share = (bond_stiff_m[bi] * dir_bias) / sum_w;
                float sign = (b.chunk_a == u) ? 1.0f : -1.0f;
                b.solved_moment += res_m * (-omega_m * share * sign * config_.cantilever_scale);
            }
        }
    }

    // Evaluate Rankine / Mohr-Coulomb directional failure ratio per bond!
    for (uint32_t bi = 0; bi < nb; ++bi) {
        auto& b = bonds_[bi];
        if (b.broken || bond_stiff_f[bi] <= 0.0f) continue;

        // Force acting ON chunk_a from chunk_b along contact_normal (A->B):
        // Positive normal projection = B pulls A toward B => TENSION
        // Negative normal projection = B pushes A away from B => COMPRESSION
        float f_n = b.solved_force.dot(b.contact_normal);
        Vec3 f_shear_vec = b.solved_force - b.contact_normal * f_n;

        float comp = std::max(0.0f, -f_n);
        float tens = std::max(0.0f,  f_n);
        float shear = f_shear_vec.length();
        float bend = b.solved_moment.length();

        float r_comp  = comp  / std::max(1.0f, b.max_compression);
        float r_tens  = tens  / std::max(1.0f, b.max_tension);
        float r_shear = shear / std::max(1.0f, b.max_shear);
        float r_bend  = bend  / std::max(1.0f, b.max_bending);

        // Mohr-Coulomb interaction: compression stabilizes shear friction slightly, tension weakens it
        float mc_shear = std::max(0.0f, r_shear - 0.18f * r_comp + 0.25f * r_tens);
        b.stress_ratio = std::max({r_comp, r_tens, mc_shear, r_bend});

        chunks_[b.chunk_a].stress_ratio = std::max(chunks_[b.chunk_a].stress_ratio, b.stress_ratio);
        chunks_[b.chunk_b].stress_ratio = std::max(chunks_[b.chunk_b].stress_ratio, b.stress_ratio);
    }
}

void StructuralDestructionSolver::step_fire_propagation(float dt) {
    if (chunks_.empty() || dt <= 0.0f) return;
    if (adjacency_dirty_) rebuild_adjacency();

    bool any_burning = false;
    for (const auto& ch : chunks_) {
        if (ch.burn_intensity > 0.05f && !(ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED))) {
            any_burning = true;
            break;
        }
    }
    if (!any_burning) return;

    // 1. Grow active flames & spread across bonds to adjacent flammable (WOOD / TIMBER_LOG) chunks!
    for (auto& b : bonds_) {
        if (b.broken) continue;
        auto& ca = chunks_[b.chunk_a];
        auto& cb = chunks_[b.chunk_b];
        float max_b = std::max(ca.burn_intensity, cb.burn_intensity);
        if (max_b <= 0.05f) continue;

        const bool flam_a = is_flammable_material(ca.material);
        const bool flam_b = is_flammable_material(cb.material);
        const auto& mat_a = get_material(ca.material);
        const auto& mat_b = get_material(cb.material);
        if (flam_a && cb.burn_intensity > 0.25f) {
            ca.burn_intensity = std::min(1.0f, ca.burn_intensity + mat_a.fire_spread_rate * cb.burn_intensity * dt);
        }
        if (flam_b && ca.burn_intensity > 0.25f) {
            cb.burn_intensity = std::min(1.0f, cb.burn_intensity + mat_b.fire_spread_rate * ca.burn_intensity * dt);
        }

        // Fire steadily weakens wooden bonds until the burning structure groans & collapses under gravity!
        if (flam_a || flam_b) {
            float burn_rate = std::max(flam_a ? mat_a.fire_bond_burn_rate : 0.0f,
                                       flam_b ? mat_b.fire_bond_burn_rate : 0.0f);
            b.health -= max_b * burn_rate * dt;
            if (b.health <= 0.0f) {
                b.health = 0.0f;
                b.broken = true;
                intact_ = false;
                graph_dirty_ = true;
                emit_bond_break_debris(b, {0.0f, 0.85f, 0.0f});
            }
        }
    }

    // 2. Ramp active flames and emit rising glowing embers into Layer-2 debris pool
    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        auto& ch = chunks_[i];
        if (ch.burn_intensity <= 0.05f || (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED))) continue;
        if (!(ch.flags & CHUNK_DYNAMIC)) {
            ch.burn_intensity = std::min(1.0f, ch.burn_intensity + 0.16f * dt);
        } else {
            // Detached burning rubble slowly dies down after falling
            ch.burn_intensity = std::max(0.0f, ch.burn_intensity - 0.12f * dt);
        }
        if (ch.burn_intensity > 0.35f && next_rand_signed() > 0.94f) {
            DebrisSpawnRequest ember;
            ember.pos = ch.pos + Vec3{next_rand_signed() * ch.half_extents.x, ch.half_extents.y * 0.6f, next_rand_signed() * ch.half_extents.z};
            ember.vel = {next_rand_signed() * 0.9f, 2.2f + std::abs(next_rand_signed()) * 2.2f, next_rand_signed() * 0.9f};
            ember.ang_vel = {next_rand_signed() * 12.0f, next_rand_signed() * 12.0f, next_rand_signed() * 12.0f};
            ember.scale = {0.03f, 0.03f, 0.06f};
            ember.color[0] = 1.0f; ember.color[1] = 0.52f; ember.color[2] = 0.10f; ember.color[3] = 1.0f;
            ember.lifetime = 0.95f;
            ember.material = DestructionMaterialType::WOOD;
            pending_debris_.push_back(ember);
        }
    }
}

void StructuralDestructionSolver::step_stress_cascade(float dt) {
    if (!config_.enable_stress_analysis || intact_) return;

    std::vector<uint32_t> overloaded_idx;
    for (uint32_t i = 0; i < bonds_.size(); ++i) {
        if (!bonds_[i].broken && bonds_[i].stress_ratio > 1.0f) {
            overloaded_idx.push_back(i);
        }
    }
    if (overloaded_idx.empty()) return;

    std::sort(overloaded_idx.begin(), overloaded_idx.end(), [&](uint32_t a, uint32_t b) {
        return bonds_[a].stress_ratio > bonds_[b].stress_ratio;
    });

    uint32_t breaks_this_tick = 0;
    for (uint32_t bi : overloaded_idx) {
        auto& b = bonds_[bi];
        float excess = b.stress_ratio - 1.0f;
        const auto& mat = get_material(chunks_[b.chunk_a].material);

        // Ductile materials (reinforced concrete / steel) visibly yield/sag briefly before snapping!
        float yield_rate = config_.stress_cascade_rate / (1.0f + mat.ductility * 2.5f);
        b.health -= excess * yield_rate * dt;

        if (mat.ductility > 0.05f && b.health > 0.0f) {
            auto& ca = chunks_[b.chunk_a];
            auto& cb = chunks_[b.chunk_b];
            float sag_inc = std::min(0.08f, excess * mat.ductility * 0.04f * dt);
            if (!(ca.flags & CHUNK_GROUNDED)) ca.plastic_sag = std::min(0.08f, ca.plastic_sag + sag_inc);
            if (!(cb.flags & CHUNK_GROUNDED)) cb.plastic_sag = std::min(0.08f, cb.plastic_sag + sag_inc);
        }

        if (b.health <= 0.0f && breaks_this_tick < config_.max_cascade_breaks_per_tick) {
            b.health = 0.0f;
            b.broken = true;
            ++breaks_this_tick;
            emit_bond_break_debris(b, {0.0f, -0.6f, 0.0f});
            graph_dirty_ = true;
        } else if (excess > 0.12f && next_rand_signed() > 0.70f) {
            DestructionEvent ev;
            ev.type = DestructionEvent::STRESS_CREAK;
            ev.pos = b.contact_point;
            ev.normal = b.contact_normal;
            ev.intensity = std::clamp(excess, 0.2f, 2.0f);
            ev.material = chunks_[b.chunk_a].material;
            pending_events_.push_back(ev);
        }
    }
}

void StructuralDestructionSolver::update_visual_riders() {
    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        auto& ch = chunks_[i];
        if (ch.role != ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;

        if (ch.parent_chunk < 0 || ch.parent_chunk >= static_cast<int32_t>(chunks_.size())) {
            demote_chunk_to_visual_debris(i, {0, 0.5f, 0}, {2.0f, 3.0f, 1.5f});
            continue;
        }

        const auto& parent = chunks_[static_cast<uint32_t>(ch.parent_chunk)];
        if (parent.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
            demote_chunk_to_visual_debris(
                i,
                {next_rand_signed() * 2.5f, 1.2f, next_rand_signed() * 2.5f},
                {next_rand_signed() * 9.0f, next_rand_signed() * 9.0f, next_rand_signed() * 9.0f}
            );
            continue;
        }

        ch.pos = parent.pos + parent.rot.rotate(ch.rider_local_pos);
        ch.rot = (parent.rot * ch.rider_local_rot).normalized();
        ch.stress_ratio = parent.stress_ratio;

        if ((parent.flags & CHUNK_DYNAMIC) && parent.island_index >= 0 &&
            parent.island_index < static_cast<int32_t>(islands_.size())) {
            const auto& isl = islands_[static_cast<uint32_t>(parent.island_index)];
            float spd = isl.vel.length();
            if ((is_translucent_material(ch.material) && spd > 1.4f) || spd > 5.0f) {
                demote_chunk_to_visual_debris(
                    i,
                    isl.vel + Vec3{next_rand_signed() * 2.2f, 0.9f, next_rand_signed() * 2.2f},
                    isl.ang_vel + Vec3{next_rand_signed() * 11.0f, next_rand_signed() * 11.0f, next_rand_signed() * 11.0f}
                );
            }
        }
    }
}

void StructuralDestructionSolver::update_rebar_stubs() {
    for (auto& stub : rebar_stubs_) {
        if (stub.owner_chunk < 0 || stub.owner_chunk >= static_cast<int32_t>(chunks_.size())) continue;
        const auto& co = chunks_[static_cast<uint32_t>(stub.owner_chunk)];
        if (co.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
            stub.length = 0.0f;
            continue;
        }
        stub.pos = co.pos + co.rot.rotate(stub.owner_local_pos);
        stub.dir = co.rot.rotate(stub.owner_local_dir).normalized();
    }
}

void StructuralDestructionSolver::resolve_island_world_collisions(
    DynamicIsland& isl,
    float h,
    float& out_max_impulse,
    Vec3& out_hit_point
) {
    // Contacts are gathered first and their velocities solved together afterwards (a few symmetric
    // sweeps with accumulated impulses). Solving each corner once, in order, leaves a body resting on
    // several points with a residual spin/drift every substep, so it creeps and never settles.
    struct WorldContact {
        Vec3 r;
        Vec3 n;
        Vec3 col_vel;
        Vec3 ang_n;   // I^-1 (r x n)
        float fric;
        float rest;
        float vn0;
        float w_eff;
        float jn_acc;
        float jt_acc;
    };
    constexpr size_t kMaxContacts = 96;
    WorldContact contacts[kMaxContacts]; // deliberately uninitialised: every used slot is filled below
    size_t contact_count = 0;

    auto resolve_point = [&](const Vec3& pt, const Vec3& normal, float pen, float col_fric, float col_rest, const Vec3& col_vel) {
        if (pen <= 0.0f) return;
        Vec3 r = pt - isl.pos;
        Vec3 r_cross_n = r.cross(normal);
        Vec3 ang_term = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r_cross_n);
        float w_eff = isl.inv_mass + r_cross_n.dot(ang_term);
        if (w_eff <= 1e-8f) return;

        float lambda_pos = pen / w_eff;
        isl.pos += normal * (lambda_pos * isl.inv_mass);
        Vec3 d_theta = ang_term * lambda_pos;
        if (d_theta.length_sq() > 1e-12f) {
            Quat dq{0.5f * d_theta.x, 0.5f * d_theta.y, 0.5f * d_theta.z, 0.0f};
            Quat delta_q = dq * isl.rot;
            isl.rot.x += delta_q.x; isl.rot.y += delta_q.y; isl.rot.z += delta_q.z; isl.rot.w += delta_q.w;
            isl.rot = isl.rot.normalized();
        }

        if (contact_count < kMaxContacts) {
            WorldContact& c = contacts[contact_count++];
            c.r = r;
            c.n = normal;
            c.col_vel = col_vel;
            c.fric = col_fric;
            c.rest = col_rest;
        }
    };

    auto solve_contact_velocities = [&]() {
        if (contact_count == 0) return;
        // World-space inverse inertia as a matrix: the orientation is fixed for the velocity solve,
        // so every I^-1 * v below is three dot products instead of two quaternion rotations
        const Vec3 wi_x = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, {1, 0, 0});
        const Vec3 wi_y = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, {0, 1, 0});
        const Vec3 wi_z = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, {0, 0, 1});
        auto inv_inertia = [&](const Vec3& v) { return wi_x * v.x + wi_y * v.y + wi_z * v.z; };

        for (size_t k = 0; k < contact_count; ++k) {
            WorldContact& c = contacts[k];
            const Vec3 r_cross_n = c.r.cross(c.n);
            c.ang_n = inv_inertia(r_cross_n);
            c.w_eff = isl.inv_mass + r_cross_n.dot(c.ang_n);
            c.vn0 = ((isl.vel + isl.ang_vel.cross(c.r)) - c.col_vel).dot(c.n);
            c.jn_acc = 0.0f;
            c.jt_acc = 0.0f;
        }
        const float restitution = isl.restitution;
        constexpr int kSweeps = 4;
        for (int sweep = 0; sweep < kSweeps; ++sweep) {
            float max_dv = 0.0f; // largest velocity change any impulse of this sweep caused
            for (size_t step_k = 0; step_k < contact_count; ++step_k) {
                WorldContact& c = contacts[(sweep & 1) ? (contact_count - 1 - step_k) : step_k];
                if (c.w_eff <= 1e-8f) continue;

                Vec3 v_pt = (isl.vel + isl.ang_vel.cross(c.r)) - c.col_vel;
                float vn = v_pt.dot(c.n);
                float bounce = (c.vn0 < -1.2f) ? (-std::max(restitution, c.rest) * c.vn0) : 0.0f;
                float new_acc = std::max(0.0f, c.jn_acc + (bounce - vn) / c.w_eff);
                float dj = new_acc - c.jn_acc;
                c.jn_acc = new_acc;
                if (dj != 0.0f) {
                    isl.vel += c.n * (dj * isl.inv_mass);
                    isl.ang_vel += c.ang_n * dj;
                    max_dv = std::max(max_dv, std::abs(dj) * c.w_eff);
                    v_pt = (isl.vel + isl.ang_vel.cross(c.r)) - c.col_vel;
                }
                if (c.jn_acc <= 0.0f) continue;

                Vec3 vt = v_pt - c.n * v_pt.dot(c.n);
                float vt_len_sq = vt.length_sq();
                if (vt_len_sq > 1e-8f) {
                    float mu = std::sqrt(isl.friction * std::max(0.05f, c.fric));
                    float budget = mu * c.jn_acc - c.jt_acc;
                    if (budget > 0.0f) {
                        float vt_len = std::sqrt(vt_len_sq);
                        Vec3 t_dir = vt / vt_len;
                        Vec3 r_cross_t = c.r.cross(t_dir);
                        Vec3 ang_t = inv_inertia(r_cross_t);
                        float wt = isl.inv_mass + r_cross_t.dot(ang_t);
                        float j_t = std::min(vt_len / std::max(1e-6f, wt), budget);
                        c.jt_acc += j_t;
                        isl.vel -= t_dir * (j_t * isl.inv_mass);
                        isl.ang_vel -= ang_t * j_t;
                        max_dv = std::max(max_dv, j_t * wt);
                    }
                }
            }
            // Converged: another sweep would change no contact point by more than 0.01 mm/s
            if (max_dv < 1e-5f) break;
        }

        float best_j = 0.0f;
        const float roll_keep = std::clamp(1.0f - config_.resting_roll_damping, 0.0f, 1.0f);
        for (size_t k = 0; k < contact_count; ++k) {
            const WorldContact& c = contacts[k];
            // Total slam impulse across all contacting corners (so heavy falling floors shatter on touchdown!)
            out_max_impulse += c.jn_acc;
            if (c.jn_acc > best_j) {
                best_j = c.jn_acc;
                out_hit_point = isl.pos + c.r;
            }
            // Gentle resting-contact rolling resistance so rounded/irregular rocks settle cleanly
            if (c.vn0 < 0.0f && c.vn0 > -0.45f) isl.ang_vel *= roll_keep;
        }
    };

    (void)h;
    const bool has_terrain = terrain_.valid();
    bool has_plane_collider = false;
    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) { has_plane_collider = true; break; }
    }

    auto test_vertex = [&](const Vec3& pt) {
        if (has_terrain) {
            float h_y = config_.ground_y;
            Vec3 h_n{0.0f, 1.0f, 0.0f};
            terrain_.sample_or_flat(pt.x, pt.z, config_.ground_y, h_y, h_n);
            if (pt.y < h_y) {
                // Exact orthogonal penetration into the sloped terrain tangent plane: (h_y - pt.y) * n_y
                float pen = (h_y - pt.y) * std::max(0.12f, h_n.y);
                pen = std::min(pen, 0.45f);
                resolve_point(pt, h_n, pen, terrain_.friction, terrain_.restitution, {0, 0, 0});
            }
        } else if (!has_plane_collider && pt.y < config_.ground_y) {
            resolve_point(pt, {0, 1, 0}, config_.ground_y - pt.y, 0.76f, 0.07f, {0, 0, 0});
        }
        for (const auto& col : colliders_) {
            if (col.type == ColliderType::PLANE) {
                float d = pt.dot(col.pos_a) - col.radius;
                if (d < 0.0f) resolve_point(pt, col.pos_a, -d, col.friction, col.restitution, col.velocity);
            } else if (col.type == ColliderType::SPHERE) {
                Vec3 diff = pt - col.pos_a;
                float dist = diff.length();
                if (dist < col.radius && dist > 1e-5f) {
                    resolve_point(pt, diff / dist, col.radius - dist, col.friction, col.restitution, col.velocity);
                }
            } else if (col.type == ColliderType::CAPSULE) {
                Vec3 ab = col.pos_b - col.pos_a;
                float ab2 = ab.length_sq();
                float t = (ab2 > 1e-6f) ? std::clamp((pt - col.pos_a).dot(ab) / ab2, 0.0f, 1.0f) : 0.0f;
                Vec3 closest = col.pos_a + ab * t;
                Vec3 diff = pt - closest;
                float dist = diff.length();
                if (dist < col.radius && dist > 1e-5f) {
                    resolve_point(pt, diff / dist, col.radius - dist, col.friction, col.restitution, col.velocity);
                }
            } else if (col.type == ColliderType::BOX) {
                Vec3 lp = col.rot.inv_rotate(pt - col.pos_a);
                const Vec3& bhe = col.pos_b;
                if (std::abs(lp.x) < bhe.x && std::abs(lp.y) < bhe.y && std::abs(lp.z) < bhe.z) {
                    float dx = bhe.x - std::abs(lp.x);
                    float dy = bhe.y - std::abs(lp.y);
                    float dz = bhe.z - std::abs(lp.z);
                    Vec3 ln{0, lp.y >= 0 ? 1.0f : -1.0f, 0};
                    float pen = dy;
                    if (dx <= dy && dx <= dz) { ln = {lp.x >= 0 ? 1.0f : -1.0f, 0, 0}; pen = dx; }
                    else if (dz <= dx && dz <= dy) { ln = {0, 0, lp.z >= 0 ? 1.0f : -1.0f}; pen = dz; }
                    resolve_point(pt, col.rot.rotate(ln), pen, col.friction, col.restitution, col.velocity);
                }
            }
        }
    };

    for (uint32_t ci : isl.chunks) {
        const auto& ch = chunks_[ci];
        Vec3 c_pos = isl.pos + isl.rot.rotate(ch.island_local_pos);
        Quat c_rot = (isl.rot * ch.island_local_rot).normalized();

        // Use EXACT Voronoi convex hull vertices (angular facets rest naturally flat on ground!)
        if (!ch.geometry.unique_verts.empty()) {
            const size_t vc = ch.geometry.unique_verts.size();
            const size_t step_v = (vc > 16) ? 2 : 1;
            for (size_t vi = 0; vi < vc; vi += step_v) {
                test_vertex(c_pos + c_rot.rotate(ch.geometry.unique_verts[vi]));
            }
        } else {
            const Vec3& he = ch.half_extents;
            for (int sx = -1; sx <= 1; sx += 2)
                for (int sy = -1; sy <= 1; sy += 2)
                    for (int sz = -1; sz <= 1; sz += 2)
                        test_vertex(c_pos + c_rot.rotate({sx * he.x, sy * he.y, sz * he.z}));
        }
    }
    solve_contact_velocities();
}

void StructuralDestructionSolver::resolve_island_static_collisions_sat(bool rebuild_candidates, bool reuse_contacts, float frame_dt) {
    if (!config_.enable_dynamic_static_crushing || islands_.empty()) {
        static_candidates_.clear();
        static_contacts_.clear();
        static_manifold_chunk_.clear();
        return;
    }

    if (rebuild_candidates) {
        static_candidates_.clear();
        // Collect intact static physical chunks once per frame (fast flat scan for typical 100-300 chunks)
        std::vector<uint32_t> static_chunks;
        static_chunks.reserve(chunks_.size());
        for (uint32_t i = 0; i < chunks_.size(); ++i) {
            const auto& ch = chunks_[i];
            if (ch.role == ChunkRole::VISUAL_ONLY) continue;
            if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            static_chunks.push_back(i);
        }
        for (uint32_t ii = 0; ii < islands_.size() && !static_chunks.empty(); ++ii) {
            const auto& isl = islands_[ii];
            if (!isl.alive || isl.sleeping || isl.mass < 25.0f) continue;
            // How far any point of this body can travel before the candidates are rebuilt
            const float margin = 0.03f + frame_dt * (isl.vel.length() + isl.ang_vel.length() * isl.bounding_radius + 0.5f);
            const Vec3 grow{margin, margin, margin};
            for (uint32_t ci : isl.chunks) {
                const auto& dc = chunks_[ci];
                const Vec3 dp = isl.pos + isl.rot.rotate(dc.island_local_pos);
                const Quat dr = (isl.rot * dc.island_local_rot).normalized();
                const float dr_s = chunk_contact_radius(dc) + margin;
                for (uint32_t si : static_chunks) {
                    const auto& sc = chunks_[si];
                    const float sr = dr_s + chunk_contact_radius(sc);
                    if ((sc.pos - dp).length_sq() >= sr * sr) continue;
                    Vec3 n_tmp{0, 1, 0};
                    float pen_tmp = 0.0f;
                    Vec3 pt_tmp{0, 0, 0};
                    if (!sat_obb_obb(dp, dr, dc.half_extents + grow, sc.pos, sc.rot, sc.half_extents, n_tmp, pen_tmp, pt_tmp)) continue;
                    static_candidates_.push_back({ii, UINT32_MAX, ci, si});
                }
            }
        }
    }
    auto& contacts = static_contacts_;
    auto& manifold_chunk = static_manifold_chunk_;
    if (static_candidates_.empty()) {
        contacts.clear();
        manifold_chunk.clear();
        return;
    }

    if (reuse_contacts) {
        // Same contacts as the previous substep, moved along with their body
        size_t kept = 0;
        for (auto& c : contacts) {
            const auto& isl = islands_[static_cast<size_t>(c.ia)];
            if (!isl.alive || isl.sleeping) continue;
            if (chunks_[manifold_chunk[c.manifold]].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            c.ra = isl.rot.rotate(c.la);
            if ((c.lb - (isl.pos + c.ra)).dot(c.n) > 0.02f) continue; // drifted apart
            prepare_body_contact(c, islands_);
            contacts[kept++] = c;
        }
        contacts.resize(kept);
    } else {
    contacts.clear();
    manifold_chunk.clear();
    uint32_t cur_island = UINT32_MAX;
    int resolved = 0;
    for (const auto& cand : static_candidates_) {
        if (cand.ia != cur_island) { cur_island = cand.ia; resolved = 0; }
        if (resolved >= 3) continue;
        auto& isl = islands_[cand.ia];
        if (!isl.alive || isl.sleeping) continue;
        const uint32_t si = cand.cb;
        const auto& dc = chunks_[cand.ca];
        const auto& sc = chunks_[si];
        if (sc.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        {
            {
                const Vec3 dp = isl.pos + isl.rot.rotate(dc.island_local_pos);
                const Quat dr = (isl.rot * dc.island_local_rot).normalized();

                Vec3 n{0, 1, 0};
                float pen = 0.0f;
                Vec3 contact_pt{0, 0, 0};
                // sat_obb_obb returns normal from A (dynamic) -> B (static)
                if (!sat_obb_obb(dp, dr, dc.half_extents, sc.pos, sc.rot, sc.half_extents, n, pen, contact_pt)) {
                    continue;
                }
                HullPairVerts hull_verts;
                if (!refine_contact_with_hulls(dc, dp, dr, sc, sc.pos, sc.rot, n, pen, contact_pt, hull_verts)) {
                    continue;
                }

                // Push the body out of the standing chunk along -n (clamped to prevent ejection!)
                isl.pos -= n * (std::min(pen, 0.04f) * 0.72f);

                Vec3 patch[4];
                int patch_n = build_contact_patch(dc, dp, dr, sc, sc.pos, sc.rot, n, patch, hull_verts);
                if (patch_n == 0) { patch[0] = contact_pt; patch_n = 1; }
                const uint32_t manifold = static_cast<uint32_t>(manifold_chunk.size());
                manifold_chunk.push_back(si);
                for (int k = 0; k < patch_n; ++k) {
                    BodyContact c;
                    c.ia = static_cast<int32_t>(&isl - islands_.data());
                    c.ib = -1;
                    c.manifold = manifold;
                    c.ra = patch[k] - isl.pos;
                    c.rb = Vec3{0, 0, 0};
                    c.la = isl.rot.inv_rotate(c.ra);
                    c.lb = patch[k];
                    c.n = n;
                    c.rest = 0.04f;
                    c.mu = 0.6f;
                    prepare_body_contact(c, islands_);
                    contacts.push_back(c);
                }
                ++resolved;
            }
        }
    }

    } // narrowphase

    solve_body_contacts(contacts, islands_);

    // DOMINO CRUSHING: Heavy falling slab slamming into an intact lower wall/floor breaks its bonds!
    std::vector<float> manifold_impulse(manifold_chunk.size(), 0.0f);
    std::vector<int32_t> manifold_island(manifold_chunk.size(), -1);
    for (const auto& c : contacts) {
        manifold_impulse[c.manifold] += c.jn;
        manifold_island[c.manifold] = c.ia;
    }
    // The solver puts a landing impulse on whichever contact it visits first, so share each body's
    // total evenly between the standing chunks it touches (consecutive manifolds of one island)
    for (size_t m0 = 0; m0 < manifold_chunk.size();) {
        size_t m1 = m0;
        float total = 0.0f;
        while (m1 < manifold_chunk.size() && manifold_island[m1] == manifold_island[m0]) total += manifold_impulse[m1++];
        for (size_t m = m0; m < m1; ++m) manifold_impulse[m] = total / static_cast<float>(m1 - m0);
        m0 = m1;
    }
    for (size_t m = 0; m < manifold_chunk.size(); ++m) {
        const uint32_t si = manifold_chunk[m];
        const auto& sc = chunks_[si];
        if (sc.flags & (CHUNK_GROUNDED | CHUNK_INDESTRUCTIBLE)) continue;
        if (manifold_island[m] < 0) continue; // its contacts were dropped
        const float jn = manifold_impulse[m];
        float crush_thresh = (sc.material == DestructionMaterialType::CONCRETE ||
                              sc.material == DestructionMaterialType::STONE ||
                              sc.material == DestructionMaterialType::STEEL) ? 3800.0f : 1400.0f;
        if (jn <= crush_thresh) continue;
        const Vec3 body_vel = islands_[static_cast<size_t>(manifold_island[m])].vel;
        float crush_dmg = std::clamp((jn - crush_thresh) / crush_thresh, 0.35f, 2.2f);
        for (uint32_t bi : chunk_bonds_[si]) {
            auto& b = bonds_[bi];
            if (b.broken) continue;
            b.health -= crush_dmg;
            if (b.health <= 0.0f) {
                b.health = 0.0f;
                b.broken = true;
                emit_bond_break_debris(b, body_vel * 0.35f);
                graph_dirty_ = true;
            }
        }
        stats_.static_crush_hits++;
    }
}

void StructuralDestructionSolver::resolve_island_pair_collisions_sat(bool rebuild_candidates, bool reuse_contacts, float frame_dt) {
    if (!config_.enable_island_collisions || islands_.size() < 2) {
        pair_candidates_.clear();
        pair_contacts_.clear();
        return;
    }
    const size_t m = islands_.size();

    if (rebuild_candidates) {
        pair_candidates_.clear();
        // Reach of each body within the frame (see the static pass)
        std::vector<float> reach(m, 0.0f);
        for (size_t i = 0; i < m; ++i) {
            const auto& isl = islands_[i];
            if (!isl.alive || isl.sleeping) continue;
            reach[i] = frame_dt * (isl.vel.length() + isl.ang_vel.length() * isl.bounding_radius + 0.5f);
        }
        for (size_t i = 0; i < m; ++i) {
            const auto& a = islands_[i];
            if (!a.alive) continue;
            for (size_t j = i + 1; j < m; ++j) {
                const auto& b = islands_[j];
                if (!b.alive || (a.sleeping && b.sleeping)) continue;
                const float margin = 0.03f + reach[i] + reach[j];

                // Broadphase sphere reject
                const float r_sum = a.bounding_radius + b.bounding_radius + margin;
                if ((b.pos - a.pos).length_sq() >= r_sum * r_sum) continue;

                // PER-CHUNK tests (critical for hollow/non-convex compound islands like an upper story,
                // so empty room interiors NEVER phantom-eject the 2nd floor upward when debris sits below!)
                const Vec3 grow{margin, margin, margin};
                for (uint32_t ca_idx : a.chunks) {
                    const auto& ca = chunks_[ca_idx];
                    const Vec3 pa = a.pos + a.rot.rotate(ca.island_local_pos);
                    const Quat ra_q = (a.rot * ca.island_local_rot).normalized();
                    const float ra_s = chunk_contact_radius(ca) + margin;
                    for (uint32_t cb_idx : b.chunks) {
                        const auto& cb = chunks_[cb_idx];
                        const Vec3 pb = b.pos + b.rot.rotate(cb.island_local_pos);
                        const float sr = ra_s + chunk_contact_radius(cb);
                        if ((pb - pa).length_sq() >= sr * sr) continue;
                        const Quat rb_q = (b.rot * cb.island_local_rot).normalized();
                        Vec3 n_tmp{0, 1, 0};
                        float pen_tmp = 0.0f;
                        Vec3 pt_tmp{0, 0, 0};
                        if (!sat_obb_obb(pa, ra_q, ca.half_extents + grow, pb, rb_q, cb.half_extents, n_tmp, pen_tmp, pt_tmp)) continue;
                        pair_candidates_.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(j), ca_idx, cb_idx});
                    }
                }
            }
        }
    }
    auto& contacts = pair_contacts_;
    if (pair_candidates_.empty()) {
        contacts.clear();
        return;
    }

    if (reuse_contacts) {
        // Same contacts as the previous substep, moved along with their bodies
        size_t kept = 0;
        for (auto& c : contacts) {
            const auto& a = islands_[static_cast<size_t>(c.ia)];
            const auto& b = islands_[static_cast<size_t>(c.ib)];
            if (!a.alive || !b.alive || (a.sleeping && b.sleeping)) continue;
            c.ra = a.rot.rotate(c.la);
            c.rb = b.rot.rotate(c.lb);
            if (((b.pos + c.rb) - (a.pos + c.ra)).dot(c.n) > 0.02f) continue; // drifted apart
            prepare_body_contact(c, islands_);
            contacts[kept++] = c;
        }
        contacts.resize(kept);
    } else {
    contacts.clear();
    uint32_t manifold_count = 0;
    uint32_t cur_i = UINT32_MAX, cur_j = UINT32_MAX;
    int contacts_resolved = 0;
    for (const auto& cand : pair_candidates_) {
        if (cand.ia != cur_i || cand.ib != cur_j) { cur_i = cand.ia; cur_j = cand.ib; contacts_resolved = 0; }
        if (contacts_resolved >= 3) continue;
        const size_t i = cand.ia, j = cand.ib;
        auto& a = islands_[i];
        auto& b = islands_[j];
        if (!a.alive || !b.alive || (a.sleeping && b.sleeping)) continue;
        const auto& ca = chunks_[cand.ca];
        const auto& cb = chunks_[cand.cb];
        {
            {
                {
                    const Vec3 pa = a.pos + a.rot.rotate(ca.island_local_pos);
                    const Quat ra_q = (a.rot * ca.island_local_rot).normalized();
                    const Vec3 pb = b.pos + b.rot.rotate(cb.island_local_pos);
                    const Quat rb_q = (b.rot * cb.island_local_rot).normalized();
                    Vec3 n{0, 1, 0};
                    float pen = 0.0f;
                    Vec3 contact_pt{0, 0, 0};
                    if (!sat_obb_obb(pa, ra_q, ca.half_extents, pb, rb_q, cb.half_extents, n, pen, contact_pt)) {
                        continue;
                    }
                    HullPairVerts hull_verts;
                    if (!refine_contact_with_hulls(ca, pa, ra_q, cb, pb, rb_q, n, pen, contact_pt, hull_verts)) {
                        continue;
                    }

                    // Clamp per-substep depenetration so sudden overlap never catapults a heavy slab!
                    const float ima = a.sleeping ? 0.0f : a.inv_mass;
                    const float imb = b.sleeping ? 0.0f : b.inv_mass;
                    if (ima + imb <= 1e-8f) continue;
                    const float corr = (std::min(pen, 0.045f) * 0.65f) / (ima + imb);
                    a.pos -= n * (corr * ima);
                    b.pos += n * (corr * imb);

                    Vec3 patch[4];
                    int patch_n = build_contact_patch(ca, pa, ra_q, cb, pb, rb_q, n, patch, hull_verts);
                    if (patch_n == 0) { patch[0] = contact_pt; patch_n = 1; }
                    for (int k = 0; k < patch_n; ++k) {
                        BodyContact c;
                        c.ia = static_cast<int32_t>(i);
                        c.ib = static_cast<int32_t>(j);
                        c.manifold = manifold_count;
                        c.ra = patch[k] - a.pos;
                        c.rb = patch[k] - b.pos;
                        c.la = a.rot.inv_rotate(c.ra);
                        c.lb = b.rot.inv_rotate(c.rb);
                        c.n = n;
                        c.rest = 0.08f;
                        c.mu = 0.72f;
                        prepare_body_contact(c, islands_);
                        contacts.push_back(c);
                    }
                    ++manifold_count;
                    ++contacts_resolved;
                }
            }
        }
    }

    } // narrowphase

    solve_body_contacts(contacts, islands_);

    // A hard hit wakes a sleeping body (it starts moving on the next substep)
    for (const auto& c : contacts) {
        if (c.vn0 >= -0.6f) continue;
        auto& a = islands_[static_cast<size_t>(c.ia)];
        auto& b = islands_[static_cast<size_t>(c.ib)];
        a.sleeping = false; b.sleeping = false;
        a.sleep_timer = 0.0f; b.sleep_timer = 0.0f;
    }
}

void StructuralDestructionSolver::split_island_on_impact(
    uint32_t island_idx,
    const Vec3& hit_point,
    float impact_impulse
) {
    if (island_idx >= islands_.size()) return;
    auto& isl = islands_[island_idx];
    if (!isl.alive || isl.chunks.size() <= 1) return;

    // Wide structural shockwave across a slamming floor/wall (breaks brittle brickwork wider than reinforced concrete!)
    const float base_r = std::max(1.35f, isl.bounding_radius * 0.72f);
    uint32_t broken_internal = 0;

    std::vector<uint32_t> member_chunks = isl.chunks;
    Vec3 parent_vel = isl.vel;
    Vec3 parent_ang = isl.ang_vel;

    for (uint32_t ci : member_chunks) {
        chunks_[ci].pos = isl.pos + isl.rot.rotate(chunks_[ci].island_local_pos);
        chunks_[ci].rot = (isl.rot * chunks_[ci].island_local_rot).normalized();
    }

    for (uint32_t ci : member_chunks) {
        for (uint32_t bi : chunk_bonds_[ci]) {
            auto& b = bonds_[bi];
            if (b.broken) continue;
            Vec3 bp = (chunks_[b.chunk_a].pos + chunks_[b.chunk_b].pos) * 0.5f;
            bool brittle = (is_brittle_masonry_material(chunks_[b.chunk_a].material) ||
                            is_brittle_masonry_material(chunks_[b.chunk_b].material));
            float shatter_r = brittle ? (base_r * 1.35f) : base_r;
            if ((bp - hit_point).length() <= shatter_r) {
                b.broken = true;
                b.health = 0.0f;
                b.contact_point = bp;
                ++broken_internal;
                // Crumble outward & slightly down — never pop skyward!
                Vec3 out_dir = bp - hit_point;
                out_dir.y = 0.0f;
                out_dir = (out_dir.length_sq() > 1e-4f) ? out_dir.normalized() : Vec3{next_rand_signed(), 0, next_rand_signed()};
                emit_bond_break_debris(b, out_dir * 1.4f + Vec3{0, 0.35f, 0});
            }
        }
    }

    if (broken_internal == 0) return;

    DestructionEvent ev;
    ev.type = DestructionEvent::IMPACT_SHATTER;
    ev.pos = hit_point;
    ev.normal = {0, 1, 0};
    ev.intensity = std::clamp(impact_impulse / std::max(1.0f, isl.mass), 0.5f, 4.0f);
    ev.material = chunks_[member_chunks[0]].material;
    pending_events_.push_back(ev);

    isl.alive = false;
    isl.chunks.clear();
    for (uint32_t ci : member_chunks) {
        chunks_[ci].flags &= ~CHUNK_DYNAMIC;
        chunks_[ci].island_index = -1;
    }

    std::vector<uint8_t> is_member(chunks_.size(), 0);
    std::vector<uint8_t> vis(chunks_.size(), 0);
    for (uint32_t ci : member_chunks) is_member[ci] = 1;

    for (uint32_t ci : member_chunks) {
        if (vis[ci]) continue;
        std::vector<uint32_t> sub;
        std::queue<uint32_t> q;
        vis[ci] = 1;
        q.push(ci);
        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            sub.push_back(u);
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!is_member[v] || vis[v]) continue;
                vis[v] = 1;
                q.push(v);
            }
        }
        // Inherit heavy downward crushing momentum with gentle outward collapse spread (zero upward pop!)
        Vec3 sub_vel{parent_vel.x * 0.45f + next_rand_signed() * 0.75f,
                     std::min(0.25f, parent_vel.y * 0.45f),
                     parent_vel.z * 0.45f + next_rand_signed() * 0.75f};
        promote_component_to_island(sub, sub_vel, hit_point);
        if (!islands_.empty() && islands_.back().alive) {
            islands_.back().ang_vel += parent_ang * 0.4f;
        }
    }
}

void StructuralDestructionSolver::step_island_physics(float dt) {
    if (islands_.empty()) return;

    const uint32_t substeps = std::max(1u, config_.substeps);
    const float h = dt / static_cast<float>(substeps);
    const float lin_damp = std::exp(-config_.linear_damping * h);
    const float ang_damp = std::exp(-config_.angular_damping * h);

    std::vector<std::tuple<uint32_t, Vec3, float>> pending_splits;

    // Pose at the start of the frame: the sleep test below also looks at how far a body really moved.
    // A body resting on several contact points keeps a residual velocity of roughly g*h per substep
    // (contacts are resolved one after another), which alone would keep it awake forever.
    std::vector<std::pair<Vec3, Quat>> frame_start(islands_.size());
    for (size_t i = 0; i < islands_.size(); ++i) frame_start[i] = {islands_[i].pos, islands_[i].rot};

    for (uint32_t s = 0; s < substeps; ++s) {
        for (uint32_t ii = 0; ii < islands_.size(); ++ii) {
            auto& isl = islands_[ii];
            if (!isl.alive || isl.sleeping) continue;

            isl.prev_pos = isl.pos;
            isl.prev_rot = isl.rot;

            isl.vel = (isl.vel + config_.gravity * h) * lin_damp;
            isl.ang_vel = isl.ang_vel * ang_damp;

            isl.vel = clamp_vec_length(isl.vel, config_.max_linear_velocity);
            isl.ang_vel = clamp_vec_length(isl.ang_vel, config_.max_angular_velocity);

            isl.pos += isl.vel * h;

            Quat dq{0.5f * isl.ang_vel.x * h, 0.5f * isl.ang_vel.y * h, 0.5f * isl.ang_vel.z * h, 0.0f};
            Quat delta_q = dq * isl.rot;
            isl.rot.x += delta_q.x; isl.rot.y += delta_q.y; isl.rot.z += delta_q.z; isl.rot.w += delta_q.w;
            isl.rot = isl.rot.normalized();

            float max_imp = 0.0f;
            Vec3 hit_pt = isl.pos;
            resolve_island_world_collisions(isl, h, max_imp, hit_pt);

            if (isl.chunks.size() > 1 && max_imp > isl.mass * config_.impact_fracture_speed) {
                pending_splits.emplace_back(ii, hit_pt, max_imp);
            }

            if (!isl.pos.is_finite() || !isl.vel.is_finite() || !isl.rot.is_finite() || !isl.ang_vel.is_finite()) {
                isl.pos = isl.prev_pos;
                isl.rot = isl.prev_rot.normalized();
                isl.vel = {0, 0, 0};
                isl.ang_vel = {0, 0, 0};
            }
        }

        if (config_.enable_hinge_joints) {
            solve_hinge_joints(h);
        }
        resolve_island_static_collisions_sat(s == 0, (s & 1u) != 0u, dt);
        resolve_island_pair_collisions_sat(s == 0, (s & 1u) != 0u, dt);
    }

    // Crumble large heavy falling floor/wall clusters as they pancake into the lower rubble!
    for (uint32_t ii = 0; ii < islands_.size(); ++ii) {
        const auto& isl = islands_[ii];
        if (!isl.alive || isl.sleeping || isl.chunks.size() <= 4) continue;
        bool already_queued = false;
        for (const auto& [qii, _p, _i] : pending_splits) if (qii == ii) { already_queued = true; break; }
        if (already_queued) continue;
        // If a massive compound floor/wall (e.g. >12 chunks) is collapsing under gravity, internal shear/impact fractures it progressively!
        float local_gy = config_.ground_y;
        Vec3 local_gn{0.0f, 1.0f, 0.0f};
        sample_ground_surface(isl.pos.x, isl.pos.z, local_gy, local_gn);
        if (isl.age > 0.22f && ((isl.pos.y - local_gy) < isl.bounding_radius * 0.92f || isl.chunks.size() > 16)) {
            Vec3 crush_pt{isl.pos.x + next_rand_signed() * 0.4f,
                          std::max(local_gy + 0.25f, isl.pos.y - isl.local_half_extents.y * 0.75f),
                          isl.pos.z + next_rand_signed() * 0.4f};
            pending_splits.emplace_back(ii, crush_pt, isl.mass * 2.5f);
        }
    }

    for (const auto& [ii, hit_pt, imp] : pending_splits) {
        split_island_on_impact(ii, hit_pt, imp);
    }

    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        isl.age += dt;
        if (!isl.sleeping) {
            float lin_spd = isl.vel.length();
            float ang_spd = isl.ang_vel.length();
            const size_t isl_i = static_cast<size_t>(&isl - islands_.data());
            if (isl_i < frame_start.size() && dt > 1e-6f) {
                const auto& [p0, q0] = frame_start[isl_i];
                Quat dq = isl.rot * q0.conjugate();
                float half_sin = std::sqrt(dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
                lin_spd = std::min(lin_spd, (isl.pos - p0).length() / dt);
                ang_spd = std::min(ang_spd, 2.0f * std::asin(std::min(1.0f, half_sin)) / dt);
            }
            auto put_to_sleep = [&]() {
                isl.sleeping = true;
                isl.vel = {0, 0, 0};
                isl.ang_vel = {0, 0, 0};

                DestructionEvent slept;
                slept.type = DestructionEvent::ISLAND_SLEPT;
                slept.pos = isl.pos;
                slept.intensity = 0.0f;
                slept.island_index = static_cast<int32_t>(isl_i);
                slept.chunks = isl.chunks;
                if (!isl.chunks.empty()) slept.material = chunks_[isl.chunks[0]].material;
                pending_events_.push_back(std::move(slept));
            };

            if (lin_spd < config_.sleep_linear_threshold &&
                ang_spd < config_.sleep_angular_threshold) {
                isl.sleep_timer += dt;
                if (isl.sleep_timer >= config_.sleep_delay) put_to_sleep();
            } else if (lin_spd < config_.sleep_linear_threshold * 2.5f &&
                       ang_spd < config_.sleep_angular_threshold * 2.5f) {
                isl.sleep_timer = std::max(0.0f, isl.sleep_timer - dt * 1.5f);
            } else {
                isl.sleep_timer = 0.0f;
            }

            if (!isl.sleeping) {
                if (isl.settle_timer < 0.0f) {
                    isl.settle_ref_pos = isl.pos;
                    isl.settle_ref_rot = isl.rot;
                    isl.settle_timer = 0.0f;
                }
                isl.settle_timer += dt;
                if (isl.settle_timer >= config_.settle_window) {
                    Quat net = isl.rot * isl.settle_ref_rot.conjugate();
                    float net_half_sin = std::sqrt(net.x * net.x + net.y * net.y + net.z * net.z);
                    float net_angle = 2.0f * std::asin(std::min(1.0f, net_half_sin));
                    float net_move = (isl.pos - isl.settle_ref_pos).length();
                    if (net_move < 0.5f * config_.sleep_linear_threshold * config_.settle_window &&
                        net_angle < 0.5f * config_.sleep_angular_threshold * config_.settle_window) {
                        put_to_sleep();
                    }
                    isl.settle_timer = -1.0f;
                }
            }
        }

        for (uint32_t ci : isl.chunks) {
            auto& ch = chunks_[ci];
            ch.pos = isl.pos + isl.rot.rotate(ch.island_local_pos);
            ch.rot = (isl.rot * ch.island_local_rot).normalized();
        }
    }
}

void StructuralDestructionSolver::wake_islands_touched_by_colliders() {
    if (islands_.empty() || colliders_.empty()) return;
    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) continue;
        float spd2 = col.velocity.length_sq();
        if (spd2 < config_.wake_speed_threshold * config_.wake_speed_threshold) continue;

        Vec3 col_center = (col.type == ColliderType::CAPSULE) ? ((col.pos_a + col.pos_b) * 0.5f) : col.pos_a;
        float col_r = (col.type == ColliderType::BOX)
            ? col.pos_b.length()
            : ((col.type == ColliderType::CAPSULE) ? ((col.pos_b - col.pos_a).length() * 0.5f + col.radius) : col.radius);

        for (auto& isl : islands_) {
            if (!isl.alive || isl.mass > 900.0f) continue; // Heavy 1-ton+ slabs stay anchored against player kicks
            float sum_r = col_r + isl.bounding_radius + 0.06f;
            Vec3 diff = isl.pos - col_center;
            if (diff.length_sq() > sum_r * sum_r) continue;

            // Player / enemy / RigidBody3D kicks loose rubble realistically (scaled by 1/mass)!
            float kick_scale = std::clamp(110.0f / std::max(15.0f, isl.mass), 0.08f, 1.15f);
            Vec3 push_dir = (diff.length_sq() > 1e-4f) ? diff.normalized() : col.velocity.normalized();
            Vec3 target_kick = col.velocity * (0.75f * kick_scale) + push_dir * (0.45f * kick_scale);
            if (isl.sleeping || isl.vel.dot(col.velocity) < col.velocity.length_sq() * 0.4f) {
                isl.vel += target_kick * 0.32f;
                isl.vel.y = std::max(isl.vel.y, 0.35f * kick_scale);
                isl.ang_vel += Vec3{next_rand_signed(), next_rand_signed(), next_rand_signed()} * (2.6f * kick_scale);
                isl.sleeping = false;
                isl.sleep_timer = 0.0f;
            }
        }
    }
}

void StructuralDestructionSolver::step(float dt) {
    if (dt <= 0.0f || chunks_.empty()) return;
    dt = std::min(dt, 1.0f / 30.0f);
    elapsed_time_ += dt;

    auto t_start = Clock::now();
    const size_t debris_before = pending_debris_.size();
    stats_.analysis_ms = 0.0;

    step_fire_propagation(dt);
    step_stress_cascade(dt);
    if (graph_dirty_) {
        analyze_structure();
    }

    auto t_phys = Clock::now();
    wake_islands_touched_by_colliders();
    step_island_physics(dt);
    update_visual_riders();
    update_rebar_stubs();
    stats_.physics_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_phys).count();
    stats_.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

    refresh_stats_counts();
    stats_.spawned_debris_this_step = static_cast<uint32_t>(pending_debris_.size() - debris_before);
}

void StructuralDestructionSolver::export_active_colliders(std::vector<Collider>& out_colliders) const {
    for (const auto& isl : islands_) {
        if (!isl.alive || isl.sleeping) continue;
        for (uint32_t ci : isl.chunks) {
            const auto& ch = chunks_[ci];
            if (ch.role != ChunkRole::STRUCTURAL) continue;
            Collider col;
            col.type = ColliderType::BOX;
            col.pos_a = ch.pos;
            col.pos_b = ch.half_extents;
            col.rot = ch.rot;
            col.velocity = isl.vel;
            col.friction = isl.friction;
            col.restitution = isl.restitution;
            out_colliders.push_back(col);
        }
    }
}

void StructuralDestructionSolver::build_unified_chunk_mesh(
    std::vector<PackedChunkVertex>& out_verts,
    std::vector<uint32_t>& out_indices,
    float uv_scale
) const {
    out_verts.clear();
    out_indices.clear();
    out_verts.reserve(chunks_.size() * 28u);
    out_indices.reserve(chunks_.size() * 48u);

    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        const auto& ch = chunks_[i];
        bool rough = config_.displace_interior_faces && (ch.material != DestructionMaterialType::GLASS);
        float amp = (ch.material == DestructionMaterialType::WOOD || ch.material == DestructionMaterialType::TIMBER_LOG) ? 0.016f : 0.026f;
        if (!ch.geometry.faces.empty()) {
            append_polyhedron_mesh(ch.geometry, i, ch.color, uv_scale, out_verts, out_indices, rough, amp, ch.rest_pos - ch.geometry.centroid);
        } else {
            ConvexPolyhedron fallback = make_convex_box(ch.half_extents);
            finalize_convex_polyhedron(fallback);
            append_polyhedron_mesh(fallback, i, ch.color, uv_scale, out_verts, out_indices, false, 0.0f, ch.rest_pos);
        }
    }
}

void StructuralDestructionSolver::build_unified_chunk_mesh_split(
    std::vector<PackedChunkVertex>& out_opaque_verts,
    std::vector<uint32_t>& out_opaque_indices,
    std::vector<PackedChunkVertex>& out_glass_verts,
    std::vector<uint32_t>& out_glass_indices,
    float uv_scale
) const {
    out_opaque_verts.clear();
    out_opaque_indices.clear();
    out_glass_verts.clear();
    out_glass_indices.clear();

    out_opaque_verts.reserve(chunks_.size() * 28u);
    out_opaque_indices.reserve(chunks_.size() * 48u);

    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        const auto& ch = chunks_[i];
        bool is_translucent = is_translucent_material(ch.material);
        auto& dst_v = is_translucent ? out_glass_verts : out_opaque_verts;
        auto& dst_i = is_translucent ? out_glass_indices : out_opaque_indices;
        bool rough = config_.displace_interior_faces && (ch.material != DestructionMaterialType::GLASS);
        float amp = (ch.material == DestructionMaterialType::WOOD || ch.material == DestructionMaterialType::TIMBER_LOG)
            ? 0.016f
            : (is_translucent ? 0.018f : 0.026f);

        if (!ch.geometry.faces.empty()) {
            append_polyhedron_mesh(ch.geometry, i, ch.color, uv_scale, dst_v, dst_i, rough, amp, ch.rest_pos - ch.geometry.centroid);
        } else {
            ConvexPolyhedron fallback = make_convex_box(ch.half_extents);
            finalize_convex_polyhedron(fallback);
            append_polyhedron_mesh(fallback, i, ch.color, uv_scale, dst_v, dst_i, false, 0.0f, ch.rest_pos);
        }
    }
}

void StructuralDestructionSolver::collect_newly_settled_rubble(
    std::vector<SettledRubbleBox>& out_boxes,
    float min_island_mass
) {
    for (auto& isl : islands_) {
        if (!isl.alive || !isl.sleeping || isl.baked_static_collider) continue;
        isl.baked_static_collider = true;
        if (isl.mass < min_island_mass) continue;
        for (uint32_t ci : isl.chunks) {
            const auto& ch = chunks_[ci];
            if (ch.role == ChunkRole::VISUAL_ONLY || (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED))) continue;
            SettledRubbleBox rb;
            rb.chunk_index = ci;
            rb.pos = ch.pos;
            rb.rot = ch.rot;
            rb.half_extents = ch.half_extents;
            out_boxes.push_back(rb);
        }
    }
}

void StructuralDestructionSolver::pack_transform_palette_rgba32f(float* out_rgba) const {
    if (!out_rgba) return;
    const uint32_t n = static_cast<uint32_t>(chunks_.size());

    auto pack_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const auto& ch = chunks_[i];
            float* dst = out_rgba + static_cast<size_t>(i) * 16u;

            if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
                for (int k = 0; k < 16; ++k) dst[k] = 0.0f;
                dst[7] = -1000.0f;
                dst[15] = 0.0f; // visible_scale = 0
                continue;
            }

            Vec3 p = ch.pos;
            // Apply ductile plastic sag + pre-collapse high-frequency tremor on overloaded chunks!
            if (!(ch.flags & CHUNK_DYNAMIC)) {
                p.y -= ch.plastic_sag;
                if (config_.enable_stress_visual_jitter && ch.stress_ratio > 0.90f) {
                    float amp = std::min(0.018f, (ch.stress_ratio - 0.90f) * 0.025f);
                    p += hash_jitter(i, elapsed_time_, amp);
                }
            }

            float m[9];
            quat_to_mat3(ch.rot, m);
            // Texel 0: Row 0 + px
            dst[0] = m[0]; dst[1] = m[1]; dst[2]  = m[2]; dst[3]  = p.x;
            // Texel 1: Row 1 + py
            dst[4] = m[3]; dst[5] = m[4]; dst[6]  = m[5]; dst[7]  = p.y;
            // Texel 2: Row 2 + pz
            dst[8] = m[6]; dst[9] = m[7]; dst[10] = m[8]; dst[11] = p.z;
            // Texel 3: (stress_ratio, damage, material_id, visible_scale + 2*burn_intensity)
            dst[12] = (ch.flags & CHUNK_DYNAMIC) ? 0.0f : ch.stress_ratio;
            dst[13] = 1.0f - std::clamp(ch.health, 0.0f, 1.0f);
            dst[14] = static_cast<float>(ch.material);
            dst[15] = 1.0f + std::clamp(ch.burn_intensity, 0.0f, 1.0f) * 2.0f;
        }
    };

    if (jobs_ && n >= 256u) {
        jobs_->parallel_for(n, 64u, pack_range);
    } else {
        pack_range(0u, n);
    }
}

void StructuralDestructionSolver::pack_multimesh_buffer(
    float* out_floats,
    bool include_color,
    bool show_stress_tint
) const {
    if (!out_floats) return;
    const uint32_t stride = include_color ? 16u : 12u;
    const uint32_t n = static_cast<uint32_t>(chunks_.size());

    auto pack_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const auto& ch = chunks_[i];
            float* dst = out_floats + static_cast<size_t>(i) * stride;

            if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
                for (uint32_t k = 0; k < 12; ++k) dst[k] = 0.0f;
                dst[7] = -1000.0f;
                if (include_color) { dst[12] = 0.0f; dst[13] = 0.0f; dst[14] = 0.0f; dst[15] = 0.0f; }
                continue;
            }

            Vec3 p = ch.pos;
            if (!(ch.flags & CHUNK_DYNAMIC)) {
                p.y -= ch.plastic_sag;
                if (config_.enable_stress_visual_jitter && ch.stress_ratio > 0.90f) {
                    float amp = std::min(0.018f, (ch.stress_ratio - 0.90f) * 0.025f);
                    p += hash_jitter(i, elapsed_time_, amp);
                }
            }

            float m[9];
            quat_to_mat3(ch.rot, m);
            const float sx = ch.half_extents.x * 2.0f;
            const float sy = ch.half_extents.y * 2.0f;
            const float sz = ch.half_extents.z * 2.0f;

            dst[0] = m[0] * sx; dst[1] = m[1] * sy; dst[2]  = m[2] * sz; dst[3]  = p.x;
            dst[4] = m[3] * sx; dst[5] = m[4] * sy; dst[6]  = m[5] * sz; dst[7]  = p.y;
            dst[8] = m[6] * sx; dst[9] = m[7] * sy; dst[10] = m[8] * sz; dst[11] = p.z;

            if (include_color) {
                float r = ch.color[0], g = ch.color[1], b = ch.color[2], a = ch.color[3];
                if (show_stress_tint && !(ch.flags & CHUNK_DYNAMIC) && ch.role != ChunkRole::VISUAL_ONLY) {
                    float s = std::clamp(ch.stress_ratio, 0.0f, 1.3f);
                    if (s > 0.1f) {
                        float t = std::clamp((s - 0.1f) / 1.0f, 0.0f, 1.0f);
                        float tr = std::min(1.0f, t * 1.8f);
                        float tg = (t < 0.5f) ? 0.85f : std::max(0.12f, 0.85f * (1.0f - (t - 0.5f) * 1.9f));
                        float tb = 0.15f * (1.0f - t);
                        r = r * 0.35f + tr * 0.65f;
                        g = g * 0.35f + tg * 0.65f;
                        b = b * 0.35f + tb * 0.65f;
                    }
                }
                dst[12] = r; dst[13] = g; dst[14] = b; dst[15] = a;
            }
        }
    };

    if (jobs_ && n >= 256u) {
        jobs_->parallel_for(n, 64u, pack_range);
    } else {
        pack_range(0u, n);
    }
}

void StructuralDestructionSolver::drain_debris_requests(std::vector<DebrisSpawnRequest>& out) {
    out.insert(out.end(), pending_debris_.begin(), pending_debris_.end());
    pending_debris_.clear();
}

void StructuralDestructionSolver::drain_events(std::vector<DestructionEvent>& out) {
    out.insert(out.end(), pending_events_.begin(), pending_events_.end());
    pending_events_.clear();
}

namespace {

float compute_chunk_bottom_y(const DestructibleChunk& ch) {
    if (!ch.geometry.unique_verts.empty()) {
        float min_y = 1e30f;
        for (const Vec3& v : ch.geometry.unique_verts) {
            Vec3 wp = ch.pos + ch.rot.rotate(v);
            min_y = std::min(min_y, wp.y);
        }
        return min_y;
    }
    Vec3 ax = ch.rot.rotate({ch.half_extents.x, 0.0f, 0.0f});
    Vec3 ay = ch.rot.rotate({0.0f, ch.half_extents.y, 0.0f});
    Vec3 az = ch.rot.rotate({0.0f, 0.0f, ch.half_extents.z});
    return ch.pos.y - (std::abs(ax.y) + std::abs(ay.y) + std::abs(az.y));
}

} // namespace

uint32_t StructuralDestructionSolver::recompute_grounded_chunks(float ground_epsilon) {
    uint32_t grounded_count = 0;
    const float eps = std::max(0.01f, ground_epsilon);
    for (auto& ch : chunks_) {
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        float gy = config_.ground_y;
        Vec3 gn{0.0f, 1.0f, 0.0f};
        sample_ground_surface(ch.pos.x, ch.pos.z, gy, gn);
        const float min_y = compute_chunk_bottom_y(ch);
        if (min_y <= gy + eps) {
            ch.flags |= CHUNK_GROUNDED;
            ++grounded_count;
        } else {
            ch.flags &= ~CHUNK_GROUNDED;
        }
    }
    graph_dirty_ = true;
    analyze_structure();
    return grounded_count;
}

void StructuralDestructionSolver::compute_chunk_grounding_diagnostics(
    float ground_epsilon,
    std::vector<ChunkGroundingInfo>& out_info,
    const std::vector<float>* per_chunk_ground_y,
    float overhang_stress_threshold
) const {
    out_info.clear();
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    if (n == 0) return;

    const float eps = std::max(0.01f, ground_epsilon);

    // Build read-only adjacency for intact bonds so diagnostics work even before analyze_structure().
    std::vector<std::vector<uint32_t>> adj(n);
    for (const auto& b : bonds_) {
        if (b.broken) continue;
        if (b.chunk_a < n && b.chunk_b < n) {
            adj[b.chunk_a].push_back(b.chunk_b);
            adj[b.chunk_b].push_back(b.chunk_a);
        }
    }

    std::vector<float> clearances(n, 0.0f);
    std::vector<uint8_t> is_physical(n, 0);
    std::vector<uint8_t> valid_foundation(n, 0);
    std::vector<uint8_t> reachable(n, 0);
    std::queue<uint32_t> q;

    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DESTROYED | CHUNK_DEMOTED)) continue;
        is_physical[i] = 1;

        float gy = config_.ground_y;
        if (per_chunk_ground_y && i < per_chunk_ground_y->size() && std::isfinite((*per_chunk_ground_y)[i])) {
            gy = (*per_chunk_ground_y)[i];
        } else {
            Vec3 gn{0.0f, 1.0f, 0.0f};
            sample_ground_surface(ch.pos.x, ch.pos.z, gy, gn);
        }

        const float min_y = compute_chunk_bottom_y(ch);
        clearances[i] = min_y - gy;

        // A chunk is a valid grounded foundation iff it is anchored (CHUNK_GROUNDED) AND
        // its bottom actually rests on/within ground_epsilon of the terrain/floor surface.
        if ((ch.flags & CHUNK_GROUNDED) && !(ch.flags & CHUNK_DYNAMIC) && clearances[i] <= eps) {
            valid_foundation[i] = 1;
            reachable[i] = 1;
            q.push(i);
        }
    }

    while (!q.empty()) {
        uint32_t u = q.front();
        q.pop();
        for (uint32_t v : adj[u]) {
            if (!is_physical[v] || reachable[v]) continue;
            if (chunks_[v].flags & CHUNK_DYNAMIC) continue;
            reachable[v] = 1;
            q.push(v);
        }
    }

    out_info.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!is_physical[i]) continue;
        const auto& ch = chunks_[i];
        ChunkGroundingInfo info;
        info.chunk_index = i;
        info.ground_clearance = clearances[i];
        info.stress_ratio = ch.stress_ratio;

        if (valid_foundation[i]) {
            info.state = ChunkGroundingState::GROUNDED_FOUNDATION;
        } else if (!reachable[i] || (ch.flags & CHUNK_DYNAMIC) || ch.stress_ratio >= overhang_stress_threshold) {
            info.state = ChunkGroundingState::FLOATING_OVERHANG;
        } else {
            info.state = ChunkGroundingState::SUPPORTED;
        }
        out_info.push_back(info);
    }
}

void StructuralDestructionSolver::step_batch(
    JobSystem* jobs,
    StructuralDestructionSolver* const* solvers,
    size_t count,
    float dt,
    uint32_t parallel_threshold
) {
    if (!solvers || count == 0 || dt <= 0.0f) return;
    if (jobs && count >= static_cast<size_t>(std::max(2u, parallel_threshold))) {
        jobs->parallel_for(static_cast<uint32_t>(count), 1u, [&](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                if (solvers[i]) solvers[i]->step(dt);
            }
        });
    } else {
        for (size_t i = 0; i < count; ++i) {
            if (solvers[i]) solvers[i]->step(dt);
        }
    }
}

} // namespace xpbd
