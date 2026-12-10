#include "mesh_slicer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace xpbd {

namespace {

inline void make_plane_basis(const Vec3& n, Vec3& t1, Vec3& t2) {
    Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    t1 = ref.cross(n).normalized();
    t2 = n.cross(t1).normalized(); // t1 x t2 == n (right-handed)
}

inline SliceVertex lerp_vertex(const SliceVertex& a, const SliceVertex& b, float t) {
    SliceVertex r;
    r.pos = a.pos + (b.pos - a.pos) * t;
    Vec3 nn = a.normal * (1.0f - t) + b.normal * t;
    r.normal = (nn.length_sq() > 1e-10f) ? nn.normalized() : a.normal;
    r.u = a.u + (b.u - a.u) * t;
    r.v = a.v + (b.v - a.v) * t;
    return r;
}

inline void push_tri(
    std::vector<SliceVertex>& dst_v,
    std::vector<uint32_t>& dst_i,
    const SliceVertex& a,
    const SliceVertex& b,
    const SliceVertex& c
) {
    if ((b.pos - a.pos).cross(c.pos - a.pos).length_sq() < 1e-12f) return;
    uint32_t base = static_cast<uint32_t>(dst_v.size());
    dst_v.push_back(a);
    dst_v.push_back(b);
    dst_v.push_back(c);
    dst_i.push_back(base);
    dst_i.push_back(base + 1u);
    dst_i.push_back(base + 2u);
}

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;
};

inline float cross2d(const Vec2f& o, const Vec2f& a, const Vec2f& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

inline float loop_signed_area(const std::vector<Vec2f>& poly) {
    const size_t n = poly.size();
    if (n < 3u) return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Vec2f& a = poly[i];
        const Vec2f& b = poly[(i + 1u) % n];
        sum += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
    }
    return static_cast<float>(0.5 * sum);
}

inline bool point_in_tri2d(const Vec2f& p, const Vec2f& a, const Vec2f& b, const Vec2f& c) {
    const float c1 = cross2d(a, b, p);
    const float c2 = cross2d(b, c, p);
    const float c3 = cross2d(c, a, p);
    const bool has_neg = (c1 < -1e-7f) || (c2 < -1e-7f) || (c3 < -1e-7f);
    const bool has_pos = (c1 >  1e-7f) || (c2 >  1e-7f) || (c3 >  1e-7f);
    return !(has_neg && has_pos);
}

inline bool point_in_poly2d(const Vec2f& p, const std::vector<Vec2f>& poly) {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1u; i < n; j = i++) {
        const Vec2f& a = poly[i];
        const Vec2f& b = poly[j];
        if (((a.y > p.y) != (b.y > p.y)) &&
            (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-20f) + a.x)) {
            inside = !inside;
        }
    }
    return inside;
}

// Bridge a CW hole into a CCW outer polygon along a mutually visible vertex pair
void bridge_hole_into_outer(std::vector<Vec2f>& outer, const std::vector<Vec2f>& hole) {
    if (outer.size() < 3u || hole.size() < 3u) return;

    // 1. Rightmost vertex of the hole
    size_t h_idx = 0;
    for (size_t i = 1; i < hole.size(); ++i) {
        if (hole[i].x > hole[h_idx].x) h_idx = i;
    }
    const Vec2f M = hole[h_idx];

    // 2. Find closest outer vertex strictly to the right (or nearest overall fallback)
    size_t best_o = 0;
    float best_dist2 = std::numeric_limits<float>::max();
    bool found_right = false;
    for (size_t i = 0; i < outer.size(); ++i) {
        float dx = outer[i].x - M.x;
        float dy = outer[i].y - M.y;
        float d2 = dx * dx + dy * dy;
        if (dx >= -1e-5f) {
            if (!found_right || d2 < best_dist2) {
                found_right = true;
                best_dist2 = d2;
                best_o = i;
            }
        } else if (!found_right && d2 < best_dist2) {
            best_dist2 = d2;
            best_o = i;
        }
    }

    // 3. Splice hole into outer: outer[0..best_o] + hole[h_idx..end] + hole[0..h_idx] + outer[best_o..end]
    std::vector<Vec2f> merged;
    merged.reserve(outer.size() + hole.size() + 2u);
    for (size_t i = 0; i <= best_o; ++i) merged.push_back(outer[i]);
    for (size_t k = 0; k <= hole.size(); ++k) {
        merged.push_back(hole[(h_idx + k) % hole.size()]);
    }
    for (size_t i = best_o; i < outer.size(); ++i) merged.push_back(outer[i]);
    outer = std::move(merged);
}

// Robust 2D ear-clipping triangulation of a CCW simple polygon (returns index triples into `poly`)
void ear_clip_polygon_2d(const std::vector<Vec2f>& poly, std::vector<uint32_t>& out_tris) {
    const size_t n0 = poly.size();
    if (n0 < 3u) return;

    std::vector<uint32_t> idx(n0);
    for (size_t i = 0; i < n0; ++i) idx[i] = static_cast<uint32_t>(i);

    size_t guard = n0 * n0 + 16u;
    while (idx.size() > 3u && guard-- > 0) {
        const size_t m = idx.size();
        bool clipped = false;
        for (size_t i = 0; i < m; ++i) {
            const uint32_t ia = idx[(i + m - 1u) % m];
            const uint32_t ib = idx[i];
            const uint32_t ic = idx[(i + 1u) % m];
            const Vec2f& a = poly[ia];
            const Vec2f& b = poly[ib];
            const Vec2f& c = poly[ic];

            // Must be a strictly convex CCW corner
            if (cross2d(a, b, c) <= 1e-8f) continue;

            bool any_inside = false;
            for (size_t j = 0; j < m; ++j) {
                const uint32_t ip = idx[j];
                if (ip == ia || ip == ib || ip == ic) continue;
                const Vec2f& p = poly[ip];
                // Skip coincident bridge vertices
                if ((p.x - a.x) * (p.x - a.x) + (p.y - a.y) * (p.y - a.y) < 1e-10f) continue;
                if ((p.x - b.x) * (p.x - b.x) + (p.y - b.y) * (p.y - b.y) < 1e-10f) continue;
                if ((p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y) < 1e-10f) continue;
                if (point_in_tri2d(p, a, b, c)) {
                    any_inside = true;
                    break;
                }
            }
            if (any_inside) continue;

            out_tris.push_back(ia);
            out_tris.push_back(ib);
            out_tris.push_back(ic);
            idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(i));
            clipped = true;
            break;
        }

        if (!clipped) {
            // Degenerate/collinear fallback: clip the most convex remaining vertex so we never leave a hole
            size_t best_i = 0;
            float best_cross = -1e30f;
            for (size_t i = 0; i < m; ++i) {
                float cr = cross2d(poly[idx[(i + m - 1u) % m]], poly[idx[i]], poly[idx[(i + 1u) % m]]);
                if (cr > best_cross) { best_cross = cr; best_i = i; }
            }
            const uint32_t ia = idx[(best_i + m - 1u) % m];
            const uint32_t ib = idx[best_i];
            const uint32_t ic = idx[(best_i + 1u) % m];
            if (std::abs(best_cross) > 1e-10f) {
                out_tris.push_back(ia);
                out_tris.push_back(ib);
                out_tris.push_back(ic);
            }
            idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(best_i));
        }
    }

    if (idx.size() == 3u) {
        out_tris.push_back(idx[0]);
        out_tris.push_back(idx[1]);
        out_tris.push_back(idx[2]);
    }
}

struct CutSegment2D {
    Vec2f a;
    Vec2f b;
    bool used = false;
};

// Chain undirected/directed 2D cut segments into closed polygonal loops
void chain_cut_segments(std::vector<CutSegment2D>& segs, std::vector<std::vector<Vec2f>>& out_loops) {
    const float weld_eps2 = 2e-4f * 2e-4f;
    const float loose_eps2 = 4e-3f * 4e-3f;

    auto dist2 = [](const Vec2f& p, const Vec2f& q) {
        float dx = p.x - q.x, dy = p.y - q.y;
        return dx * dx + dy * dy;
    };

    for (size_t start = 0; start < segs.size(); ++start) {
        if (segs[start].used) continue;
        segs[start].used = true;

        std::vector<Vec2f> loop;
        loop.push_back(segs[start].a);
        loop.push_back(segs[start].b);

        while (true) {
            const Vec2f& tail = loop.back();
            if (loop.size() >= 3u && dist2(tail, loop.front()) <= weld_eps2) {
                loop.pop_back(); // closed cleanly
                break;
            }

            size_t best_j = segs.size();
            bool flip = false;
            float best_d2 = loose_eps2;
            for (size_t j = 0; j < segs.size(); ++j) {
                if (segs[j].used) continue;
                float da = dist2(tail, segs[j].a);
                if (da < best_d2) { best_d2 = da; best_j = j; flip = false; }
                float db = dist2(tail, segs[j].b);
                if (db < best_d2) { best_d2 = db; best_j = j; flip = true; }
            }
            if (best_j == segs.size()) break;

            segs[best_j].used = true;
            Vec2f next_pt = flip ? segs[best_j].a : segs[best_j].b;
            if (dist2(next_pt, loop.back()) > 1e-10f) {
                loop.push_back(next_pt);
            }
            if (loop.size() > segs.size() + 2u) break;
        }

        // Remove near-duplicate consecutive points
        std::vector<Vec2f> clean;
        clean.reserve(loop.size());
        for (const auto& p : loop) {
            if (clean.empty() || dist2(p, clean.back()) > 1e-9f) clean.push_back(p);
        }
        if (clean.size() >= 2u && dist2(clean.front(), clean.back()) <= 1e-9f) clean.pop_back();
        if (clean.size() >= 3u && std::abs(loop_signed_area(clean)) > 1e-7f) {
            out_loops.push_back(std::move(clean));
        }
    }
}

} // namespace

float compute_mesh_signed_volume(
    const std::vector<SliceVertex>& verts,
    const std::vector<uint32_t>& indices,
    bool godot_cw_winding
) {
    double vol6 = 0.0;
    const size_t tri_count = indices.size() / 3u;
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
        const Vec3& a = verts[i0].pos;
        const Vec3& b = verts[godot_cw_winding ? i2 : i1].pos;
        const Vec3& c = verts[godot_cw_winding ? i1 : i2].pos;
        vol6 += static_cast<double>(a.dot(b.cross(c)));
    }
    return static_cast<float>(vol6 / 6.0);
}

bool slice_triangle_mesh(
    const std::vector<SliceVertex>& verts,
    const std::vector<uint32_t>& indices,
    const Vec3& plane_pt,
    const Vec3& plane_n_in,
    SliceMeshResult& out,
    bool godot_cw_winding
) {
    out = SliceMeshResult{};
    const float nlen = plane_n_in.length();
    if (verts.size() < 3u || indices.size() < 3u || nlen < 1e-7f) return false;
    const Vec3 plane_n = plane_n_in / nlen;

    constexpr float kEps = 1e-5f;
    Vec3 t1, t2;
    make_plane_basis(plane_n, t1, t2);
    auto to_2d = [&](const Vec3& p) -> Vec2f {
        Vec3 d = p - plane_pt;
        return {d.dot(t1), d.dot(t2)};
    };
    auto from_2d = [&](const Vec2f& q) -> Vec3 {
        return plane_pt + t1 * q.x + t2 * q.y;
    };

    std::vector<CutSegment2D> cut_segs;
    const size_t tri_count = indices.size() / 3u;
    out.pos_half.exterior_verts.reserve(verts.size());
    out.pos_half.exterior_indices.reserve(indices.size());
    out.neg_half.exterior_verts.reserve(verts.size());
    out.neg_half.exterior_indices.reserve(indices.size());

    bool has_pos = false;
    bool has_neg = false;

    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;

        const SliceVertex v[3] = {verts[i0], verts[i1], verts[i2]};
        const float d[3] = {
            (v[0].pos - plane_pt).dot(plane_n),
            (v[1].pos - plane_pt).dot(plane_n),
            (v[2].pos - plane_pt).dot(plane_n)
        };
        const bool pos_v[3] = {d[0] >= -kEps, d[1] >= -kEps, d[2] >= -kEps};
        const bool neg_v[3] = {d[0] <=  kEps, d[1] <=  kEps, d[2] <=  kEps};

        if (pos_v[0] && pos_v[1] && pos_v[2]) {
            push_tri(out.pos_half.exterior_verts, out.pos_half.exterior_indices, v[0], v[1], v[2]);
            const int on_cnt = (std::abs(d[0]) <= kEps ? 1 : 0) + (std::abs(d[1]) <= kEps ? 1 : 0) + (std::abs(d[2]) <= kEps ? 1 : 0);
            if (d[0] > kEps || d[1] > kEps || d[2] > kEps) {
                has_pos = true;
                // If an edge of this positive-side triangle lies directly ON the cut plane, record it
                // so axis-aligned / repeated cuts along existing edges never leave a gap in the cap loop!
                if (on_cnt == 2) {
                    int e0 = -1, e1 = -1;
                    for (int k = 0; k < 3; ++k) {
                        if (std::abs(d[k]) <= kEps) {
                            if (e0 < 0) e0 = k; else e1 = k;
                        }
                    }
                    if (e0 >= 0 && e1 >= 0) {
                        Vec2f pa = to_2d(v[e0].pos);
                        Vec2f pb = to_2d(v[e1].pos);
                        float dx = pa.x - pb.x, dy = pa.y - pb.y;
                        if (dx * dx + dy * dy > 1e-10f) cut_segs.push_back({pa, pb, false});
                    }
                }
            }
            continue;
        }
        if (neg_v[0] && neg_v[1] && neg_v[2]) {
            push_tri(out.neg_half.exterior_verts, out.neg_half.exterior_indices, v[0], v[1], v[2]);
            if (d[0] < -kEps || d[1] < -kEps || d[2] < -kEps) has_neg = true;
            continue;
        }

        has_pos = true;
        has_neg = true;

        // Exactly 1 vertex is strictly on one side and 2 are on the other side
        int pos_cnt = (d[0] >= 0.0f ? 1 : 0) + (d[1] >= 0.0f ? 1 : 0) + (d[2] >= 0.0f ? 1 : 0);
        const bool solo_is_pos = (pos_cnt == 1);
        int solo = 0;
        for (int k = 0; k < 3; ++k) {
            if ((d[k] >= 0.0f) == solo_is_pos) { solo = k; break; }
        }
        const int a_idx = solo;
        const int b_idx = (solo + 1) % 3;
        const int c_idx = (solo + 2) % 3;

        const float tab = std::clamp(d[a_idx] / (d[a_idx] - d[b_idx]), 0.0f, 1.0f);
        const float tac = std::clamp(d[a_idx] / (d[a_idx] - d[c_idx]), 0.0f, 1.0f);
        const SliceVertex iab = lerp_vertex(v[a_idx], v[b_idx], tab);
        const SliceVertex iac = lerp_vertex(v[a_idx], v[c_idx], tac);

        if (solo_is_pos) {
            push_tri(out.pos_half.exterior_verts, out.pos_half.exterior_indices, v[a_idx], iab, iac);
            push_tri(out.neg_half.exterior_verts, out.neg_half.exterior_indices, iab, v[b_idx], v[c_idx]);
            push_tri(out.neg_half.exterior_verts, out.neg_half.exterior_indices, iab, v[c_idx], iac);
        } else {
            push_tri(out.neg_half.exterior_verts, out.neg_half.exterior_indices, v[a_idx], iab, iac);
            push_tri(out.pos_half.exterior_verts, out.pos_half.exterior_indices, iab, v[b_idx], v[c_idx]);
            push_tri(out.pos_half.exterior_verts, out.pos_half.exterior_indices, iab, v[c_idx], iac);
        }

        Vec2f p_ab = to_2d(iab.pos);
        Vec2f p_ac = to_2d(iac.pos);
        float dx = p_ab.x - p_ac.x, dy = p_ab.y - p_ac.y;
        if (dx * dx + dy * dy > 1e-10f) {
            // Consistent edge direction along cut plane
            if (solo_is_pos == godot_cw_winding) {
                cut_segs.push_back({p_ab, p_ac, false});
            } else {
                cut_segs.push_back({p_ac, p_ab, false});
            }
        }
    }

    if (!has_pos || !has_neg || cut_segs.empty()) {
        out.did_slice = false;
        return false;
    }

    // 2. Chain cut segments into closed 2D contours
    std::vector<std::vector<Vec2f>> loops;
    chain_cut_segments(cut_segs, loops);

    // 3. Classify loops into outer contours vs holes by nesting depth (even depth = outer, odd = hole)
    std::vector<int> depth(loops.size(), 0);
    std::vector<int> parent(loops.size(), -1);
    for (size_t i = 0; i < loops.size(); ++i) {
        const Vec2f& probe = loops[i][0];
        float best_parent_area = std::numeric_limits<float>::max();
        for (size_t j = 0; j < loops.size(); ++j) {
            if (i == j) continue;
            if (point_in_poly2d(probe, loops[j])) {
                depth[i]++;
                float area_j = std::abs(loop_signed_area(loops[j]));
                if (area_j < best_parent_area) {
                    best_parent_area = area_j;
                    parent[i] = static_cast<int>(j);
                }
            }
        }
    }

    // Normalize outer loops to CCW (+area) and hole loops to CW (-area)
    for (size_t i = 0; i < loops.size(); ++i) {
        float a = loop_signed_area(loops[i]);
        const bool is_hole = (depth[i] & 1) != 0;
        if ((!is_hole && a < 0.0f) || (is_hole && a > 0.0f)) {
            std::reverse(loops[i].begin(), loops[i].end());
        }
    }

    // Bridge each hole into its parent outer contour (sorted right-to-left by max X)
    for (size_t oi = 0; oi < loops.size(); ++oi) {
        if ((depth[oi] & 1) != 0) continue;
        std::vector<size_t> child_holes;
        for (size_t hi = 0; hi < loops.size(); ++hi) {
            if ((depth[hi] & 1) != 0 && parent[hi] == static_cast<int>(oi)) {
                child_holes.push_back(hi);
            }
        }
        std::sort(child_holes.begin(), child_holes.end(), [&](size_t a, size_t b) {
            float max_a = -1e30f, max_b = -1e30f;
            for (const auto& p : loops[a]) max_a = std::max(max_a, p.x);
            for (const auto& p : loops[b]) max_b = std::max(max_b, p.x);
            return max_a > max_b;
        });
        for (size_t hi : child_holes) {
            bridge_hole_into_outer(loops[oi], loops[hi]);
        }

        // 4. Ear-clip triangulate this outer contour (+ bridged holes)
        std::vector<uint32_t> tri_idx;
        ear_clip_polygon_2d(loops[oi], tri_idx);

        const size_t nt = tri_idx.size() / 3u;
        for (size_t k = 0; k < nt; ++k) {
            const Vec2f& p0 = loops[oi][tri_idx[k * 3u + 0u]];
            const Vec2f& p1 = loops[oi][tri_idx[k * 3u + 1u]];
            const Vec2f& p2 = loops[oi][tri_idx[k * 3u + 2u]];
            const float tri_area = 0.5f * std::abs(cross2d(p0, p1, p2));
            if (tri_area < 1e-9f) continue;

            const Vec3 w0 = from_2d(p0);
            const Vec3 w1 = from_2d(p1);
            const Vec3 w2 = from_2d(p2);
            const Vec3 tri_c = (w0 + w1 + w2) * (1.0f / 3.0f);
            out.neg_half.cap_centroid += tri_c * tri_area;
            out.neg_half.cap_area += tri_area;
            out.pos_half.cap_centroid += tri_c * tri_area;
            out.pos_half.cap_area += tri_area;

            // neg_half cap faces +plane_n: in (t1, t2) CCW is (p0, p1, p2), so Godot CW is (p0, p2, p1)
            SliceVertex nv0{w0, plane_n, p0.x, p0.y};
            SliceVertex nv1{w1, plane_n, p1.x, p1.y};
            SliceVertex nv2{w2, plane_n, p2.x, p2.y};
            if (godot_cw_winding) {
                push_tri(out.neg_half.cap_verts, out.neg_half.cap_indices, nv0, nv2, nv1);
            } else {
                push_tri(out.neg_half.cap_verts, out.neg_half.cap_indices, nv0, nv1, nv2);
            }

            // pos_half cap faces -plane_n: opposite winding
            SliceVertex pv0{w0, -plane_n, p0.x, p0.y};
            SliceVertex pv1{w1, -plane_n, p1.x, p1.y};
            SliceVertex pv2{w2, -plane_n, p2.x, p2.y};
            if (godot_cw_winding) {
                push_tri(out.pos_half.cap_verts, out.pos_half.cap_indices, pv0, pv1, pv2);
            } else {
                push_tri(out.pos_half.cap_verts, out.pos_half.cap_indices, pv0, pv2, pv1);
            }
        }
    }

    if (out.neg_half.cap_area > 1e-7f) {
        out.neg_half.cap_centroid = out.neg_half.cap_centroid / out.neg_half.cap_area;
        out.pos_half.cap_centroid = out.pos_half.cap_centroid / out.pos_half.cap_area;
    }

    out.pos_half.signed_volume =
        compute_mesh_signed_volume(out.pos_half.exterior_verts, out.pos_half.exterior_indices, godot_cw_winding) +
        compute_mesh_signed_volume(out.pos_half.cap_verts, out.pos_half.cap_indices, godot_cw_winding);
    out.neg_half.signed_volume =
        compute_mesh_signed_volume(out.neg_half.exterior_verts, out.neg_half.exterior_indices, godot_cw_winding) +
        compute_mesh_signed_volume(out.neg_half.cap_verts, out.neg_half.cap_indices, godot_cw_winding);

    out.did_slice = !out.pos_half.empty() && !out.neg_half.empty();
    return out.did_slice;
}

} // namespace xpbd
