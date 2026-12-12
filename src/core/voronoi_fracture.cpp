#include "voronoi_fracture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace xpbd {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kPlaneEps = 1e-5f;

inline float rand_u01(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float rand_signed(uint32_t& state) {
    return rand_u01(state) * 2.0f - 1.0f;
}

inline void make_tangent_basis(const Vec3& n, Vec3& t1, Vec3& t2) {
    Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    t1 = ref.cross(n).normalized();
    t2 = n.cross(t1).normalized();
}

float polygon_area_and_centroid(const std::vector<Vec3>& verts, const Vec3& normal, Vec3& out_centroid) {
    if (verts.size() < 3) {
        out_centroid = {0, 0, 0};
        return 0.0f;
    }
    float total_area = 0.0f;
    Vec3 weighted_c{0, 0, 0};
    const Vec3& v0 = verts[0];
    for (size_t i = 1; i + 1 < verts.size(); ++i) {
        Vec3 e1 = verts[i] - v0;
        Vec3 e2 = verts[i + 1] - v0;
        Vec3 cr = e1.cross(e2);
        float a = 0.5f * cr.dot(normal);
        if (a < 0.0f) a = -a;
        Vec3 tc = (v0 + verts[i] + verts[i + 1]) * (1.0f / 3.0f);
        weighted_c += tc * a;
        total_area += a;
    }
    if (total_area > 1e-8f) {
        out_centroid = weighted_c / total_area;
    } else {
        Vec3 avg{0, 0, 0};
        for (const auto& v : verts) avg += v;
        out_centroid = avg / static_cast<float>(verts.size());
    }
    return total_area;
}

} // namespace

ConvexPolyhedron make_convex_box(const Vec3& h) {
    ConvexPolyhedron p;
    const float x = std::max(0.01f, h.x);
    const float y = std::max(0.01f, h.y);
    const float z = std::max(0.01f, h.z);

    auto add_face = [&](Vec3 n, Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        PolyFace f;
        f.normal = n;
        f.verts = {a, b, c, d};
        f.vert_normals = {n, n, n, n};
        f.is_interior = false;
        f.neighbor_cell = -1;
        p.faces.push_back(std::move(f));
    };

    // CCW winding looking from outside
    add_face({ 1, 0, 0}, { x,-y, z}, { x,-y,-z}, { x, y,-z}, { x, y, z});
    add_face({-1, 0, 0}, {-x,-y,-z}, {-x,-y, z}, {-x, y, z}, {-x, y,-z});
    add_face({ 0, 1, 0}, {-x, y, z}, { x, y, z}, { x, y,-z}, {-x, y,-z});
    add_face({ 0,-1, 0}, {-x,-y,-z}, { x,-y,-z}, { x,-y, z}, {-x,-y, z});
    add_face({ 0, 0, 1}, {-x,-y, z}, { x,-y, z}, { x, y, z}, {-x, y, z});
    add_face({ 0, 0,-1}, { x,-y,-z}, {-x,-y,-z}, {-x, y,-z}, { x, y,-z});

    p.half_extents = {x, y, z};
    p.volume = 8.0f * x * y * z;
    return p;
}

ConvexPolyhedron make_convex_cylinder(float radius, float height, uint32_t sides) {
    ConvexPolyhedron p;
    sides = std::clamp(sides, 8u, 24u);
    radius = std::max(0.05f, radius);
    float hy = std::max(0.05f, height * 0.5f);

    std::vector<Vec3> top_ring(sides);
    std::vector<Vec3> bot_ring(sides);
    std::vector<Vec3> radial_n(sides);
    for (uint32_t i = 0; i < sides; ++i) {
        float a = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(sides);
        float c = std::cos(a);
        float s = std::sin(a);
        radial_n[i] = {c, 0.0f, s};
        top_ring[i] = {c * radius,  hy, s * radius};
        bot_ring[i] = {c * radius, -hy, s * radius};
    }

    // Side quads with smooth radial vertex normals (zero seam on intact wooden barrels!)
    for (uint32_t i = 0; i < sides; ++i) {
        uint32_t j = (i + 1u) % sides;
        PolyFace f;
        // Outward CCW: bot[i] -> top[i] -> top[j] -> bot[j] when angle increases around +Y
        // Wait: (c,0,s) goes CCW in XZ when looking from -Y, CW from +Y.
        // Cross((top[j]-bot[j]), (bot[i]-bot[j])) points outward -> check:
        // e1 = top[i] - bot[i] = (0, 2hy, 0)
        // e2 = bot[j] - bot[i] = (-s*da, 0, c*da)
        // e2 x e1 = (c*da*2hy, 0, s*da*2hy) -> OUTWARD!
        // So CCW order is bot[i], bot[j], top[j], top[i] if e1 = bot[j]-bot[i], e2 = top[i]-bot[i] -> e1 x e2 = OUTWARD!
        f.verts = {bot_ring[i], bot_ring[j], top_ring[j], top_ring[i]};
        f.vert_normals = {radial_n[i], radial_n[j], radial_n[j], radial_n[i]};
        f.normal = (radial_n[i] + radial_n[j]).normalized();
        f.is_interior = false;
        f.neighbor_cell = -1;
        p.faces.push_back(std::move(f));
    }

    // Top cap (+Y outward -> CCW from +Y is reverse angle order)
    {
        PolyFace top;
        top.normal = {0, 1, 0};
        top.is_interior = false;
        for (int i = static_cast<int>(sides) - 1; i >= 0; --i) {
            top.verts.push_back(top_ring[static_cast<size_t>(i)]);
            top.vert_normals.push_back({0, 1, 0});
        }
        p.faces.push_back(std::move(top));
    }
    // Bottom cap (-Y outward -> CCW from -Y is forward angle order)
    {
        PolyFace bot;
        bot.normal = {0, -1, 0};
        bot.is_interior = false;
        for (uint32_t i = 0; i < sides; ++i) {
            bot.verts.push_back(bot_ring[i]);
            bot.vert_normals.push_back({0, -1, 0});
        }
        p.faces.push_back(std::move(bot));
    }

    p.half_extents = {radius, hy, radius};
    p.volume = kPi * radius * radius * height;
    return p;
}

bool clip_polyhedron_halfspace(
    ConvexPolyhedron& poly,
    const Vec3& plane_pt,
    const Vec3& plane_n_in,
    int32_t neighbor_id,
    Vec3* out_cap_centroid,
    float* out_cap_area
) {
    if (poly.faces.empty()) return false;
    Vec3 plane_n = plane_n_in.normalized();
    float plane_d = plane_pt.dot(plane_n);

    // Quick classify: check if completely inside or completely outside
    bool any_inside = false;
    bool any_outside = false;
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) {
            float d = v.dot(plane_n) - plane_d;
            if (d > kPlaneEps) any_outside = true;
            if (d < -kPlaneEps) any_inside = true;
        }
    }
    if (!any_outside) return false; // Completely inside -> no clip occurred
    if (!any_inside) {
        poly.faces.clear();
        return true; // Completely clipped away
    }

    std::vector<PolyFace> new_faces;
    new_faces.reserve(poly.faces.size() + 1);
    std::vector<Vec3> cap_points;

    for (const auto& f : poly.faces) {
        const size_t n = f.verts.size();
        if (n < 3) continue;
        bool has_vn = (f.vert_normals.size() == n);

        std::vector<Vec3> out_v;
        std::vector<Vec3> out_n;
        out_v.reserve(n + 1);
        if (has_vn) out_n.reserve(n + 1);

        for (size_t i = 0; i < n; ++i) {
            size_t j = (i + 1) % n;
            const Vec3& a = f.verts[i];
            const Vec3& b = f.verts[j];
            float da = a.dot(plane_n) - plane_d;
            float db = b.dot(plane_n) - plane_d;
            bool in_a = (da <= kPlaneEps);
            bool in_b = (db <= kPlaneEps);

            if (in_a) {
                out_v.push_back(a);
                if (has_vn) out_n.push_back(f.vert_normals[i]);
            }
            if (std::abs(da) <= kPlaneEps) {
                cap_points.push_back(a);
            }
            if (in_a != in_b) {
                float denom = da - db;
                float t = (std::abs(denom) > 1e-8f) ? std::clamp(da / denom, 0.0f, 1.0f) : 0.5f;
                Vec3 ip = a + (b - a) * t;
                out_v.push_back(ip);
                if (has_vn) {
                    Vec3 inorm = (f.vert_normals[i] * (1.0f - t) + f.vert_normals[j] * t).normalized();
                    out_n.push_back(inorm);
                }
                cap_points.push_back(ip);
            }
        }

        // Deduplicate near-coincident consecutive vertices
        std::vector<Vec3> clean_v;
        std::vector<Vec3> clean_n;
        for (size_t i = 0; i < out_v.size(); ++i) {
            if (clean_v.empty() || (out_v[i] - clean_v.back()).length_sq() > 1e-9f) {
                clean_v.push_back(out_v[i]);
                if (has_vn) clean_n.push_back(out_n[i]);
            }
        }
        if (clean_v.size() >= 2 && (clean_v.front() - clean_v.back()).length_sq() <= 1e-9f) {
            clean_v.pop_back();
            if (has_vn) clean_n.pop_back();
        }

        if (clean_v.size() >= 3) {
            PolyFace nf;
            nf.verts = std::move(clean_v);
            if (has_vn) nf.vert_normals = std::move(clean_n);
            nf.normal = f.normal;
            nf.is_interior = f.is_interior;
            nf.neighbor_cell = f.neighbor_cell;
            new_faces.push_back(std::move(nf));
        }
    }

    // Build watertight cap polygon on the clipping plane via 2D monotone-chain convex hull (CCW around +plane_n)
    std::vector<Vec3> unique_cap;
    for (const auto& pt : cap_points) {
        bool dup = false;
        for (const auto& u : unique_cap) {
            if ((pt - u).length_sq() < 1e-8f) { dup = true; break; }
        }
        if (!dup) unique_cap.push_back(pt);
    }

    if (unique_cap.size() >= 3) {
        Vec3 t1, t2;
        make_tangent_basis(plane_n, t1, t2);
        struct CapP2 { float u, v; uint32_t idx; };
        std::vector<CapP2> flat;
        flat.reserve(unique_cap.size());
        for (uint32_t i = 0; i < unique_cap.size(); ++i) {
            flat.push_back({unique_cap[i].dot(t1), unique_cap[i].dot(t2), i});
        }
        std::sort(flat.begin(), flat.end(), [](const CapP2& a, const CapP2& b) {
            return (a.u < b.u) || (a.u == b.u && a.v < b.v);
        });
        auto turn2d = [](const CapP2& o, const CapP2& a, const CapP2& b) {
            return (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);
        };
        std::vector<CapP2> ring(flat.size() * 2u);
        size_t h = 0;
        for (size_t i = 0; i < flat.size(); ++i) {
            while (h >= 2 && turn2d(ring[h - 2], ring[h - 1], flat[i]) <= 1e-8f) --h;
            ring[h++] = flat[i];
        }
        for (size_t i = flat.size() - 1, lower = h + 1; i-- > 0;) {
            while (h >= lower && turn2d(ring[h - 2], ring[h - 1], flat[i]) <= 1e-8f) --h;
            ring[h++] = flat[i];
        }
        if (h >= 4u) {
            ring.resize(h - 1u);
            std::vector<Vec3> ordered_cap;
            ordered_cap.reserve(ring.size());
            for (const auto& q : ring) ordered_cap.push_back(unique_cap[q.idx]);

            Vec3 cap_c{0, 0, 0};
            float cap_a = polygon_area_and_centroid(ordered_cap, plane_n, cap_c);
            if (cap_a > 1e-7f) {
                PolyFace cap;
                cap.normal = plane_n;
                cap.verts = std::move(ordered_cap);
                cap.vert_normals.assign(cap.verts.size(), plane_n);
                cap.is_interior = true;
                cap.neighbor_cell = neighbor_id;
                new_faces.push_back(std::move(cap));
                if (out_cap_centroid) *out_cap_centroid = cap_c;
                if (out_cap_area) *out_cap_area = cap_a;
            }
        }
    }

    poly.faces = std::move(new_faces);
    return true;
}

ConvexPolyhedron make_convex_hull(const std::vector<Vec3>& points) {
    ConvexPolyhedron p;
    if (points.size() < 4u) return p;

    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    for (const auto& v : points) {
        if (!v.is_finite()) return p;
        bmin.x = std::min(bmin.x, v.x); bmax.x = std::max(bmax.x, v.x);
        bmin.y = std::min(bmin.y, v.y); bmax.y = std::max(bmax.y, v.y);
        bmin.z = std::min(bmin.z, v.z); bmax.z = std::max(bmax.z, v.z);
    }
    const float diag = (bmax - bmin).length();
    if (diag < 1e-4f) return p;
    const float eps = diag * 2e-4f;

    // 1. Reduce big clouds (render meshes) to their extreme points along a fixed direction fan
    std::vector<Vec3> cand;
    constexpr size_t kMaxHullPoints = 64u;
    if (points.size() > kMaxHullPoints) {
        constexpr uint32_t kDirs = 128u;
        std::vector<uint32_t> picked;
        picked.reserve(kDirs + 6u);
        auto pick_support = [&](const Vec3& dir) {
            uint32_t best = 0;
            float best_d = -1e30f;
            for (uint32_t i = 0; i < points.size(); ++i) {
                float d = points[i].dot(dir);
                if (d > best_d) { best_d = d; best = i; }
            }
            picked.push_back(best);
        };
        const Vec3 axes[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        for (const auto& a : axes) pick_support(a);
        const float golden = kPi * (3.0f - std::sqrt(5.0f));
        for (uint32_t k = 0; k < kDirs; ++k) {
            float y = 1.0f - 2.0f * (static_cast<float>(k) + 0.5f) / static_cast<float>(kDirs);
            float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
            float a = golden * static_cast<float>(k);
            pick_support({std::cos(a) * r, y, std::sin(a) * r});
        }
        std::sort(picked.begin(), picked.end());
        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
        for (uint32_t i : picked) cand.push_back(points[i]);
    } else {
        cand = points;
    }

    // 2. Deduplicate
    std::vector<Vec3> pts;
    pts.reserve(cand.size());
    const float merge2 = (eps * 2.0f) * (eps * 2.0f);
    for (const auto& v : cand) {
        bool dup = false;
        for (const auto& u : pts) {
            if ((v - u).length_sq() < merge2) { dup = true; break; }
        }
        if (!dup) pts.push_back(v);
        if (pts.size() >= kMaxHullPoints) break;
    }
    const size_t n = pts.size();
    if (n < 4u) return p;

    // 3. Incremental 3D convex hull (O(N * F), n <= 64): build initial tetrahedron, expand by horizon edges,
    //    then collect unique supporting planes so coplanar triangles merge cleanly into polygonal faces in step 4.
    const float min_cross = diag * diag * 1e-6f;
    uint32_t i0 = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (pts[i].x < pts[i0].x) i0 = i;
    }
    uint32_t i1 = i0;
    float best_d2 = -1.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float d2 = (pts[i] - pts[i0]).length_sq();
        if (d2 > best_d2) { best_d2 = d2; i1 = i; }
    }
    if (best_d2 < eps * eps * 4.0f) return p;

    const Vec3 line_dir = (pts[i1] - pts[i0]).normalized();
    uint32_t i2 = i0;
    best_d2 = -1.0f;
    for (uint32_t i = 0; i < n; ++i) {
        if (i == i0 || i == i1) continue;
        float d2 = (pts[i] - pts[i0]).cross(line_dir).length_sq();
        if (d2 > best_d2) { best_d2 = d2; i2 = i; }
    }
    if (best_d2 < eps * eps * 4.0f) return p;

    const Vec3 base_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized();
    const float base_d = base_n.dot(pts[i0]);
    uint32_t i3 = i0;
    float best_pd = -1.0f;
    for (uint32_t i = 0; i < n; ++i) {
        if (i == i0 || i == i1 || i == i2) continue;
        float pd = std::abs(base_n.dot(pts[i]) - base_d);
        if (pd > best_pd) { best_pd = pd; i3 = i; }
    }
    if (best_pd <= eps * 2.0f) return p; // Every point coplanar: no volume

    const Vec3 interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25f;

    struct HullTri {
        uint32_t a, b, c;
        Vec3 n;
        float d;
    };
    std::vector<HullTri> tris;
    tris.reserve(n * 2u);

    auto make_tri = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
        Vec3 nrm = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
        float len = nrm.length();
        if (len < min_cross) return false;
        nrm = nrm / len;
        float d = nrm.dot(pts[a]);
        if (nrm.dot(interior) > d) {
            std::swap(b, c);
            nrm = -nrm;
            d = -d;
        }
        tris.push_back({a, b, c, nrm, d});
        return true;
    };

    make_tri(i0, i1, i2);
    make_tri(i0, i1, i3);
    make_tri(i1, i2, i3);
    make_tri(i2, i0, i3);
    if (tris.size() < 4u) return p;

    // Expansion, Quickhull order: each round adds the point farthest outside the current hull. Near-coplanar
    // points (common in baked mesh pieces) used to make the eps-visible set non-convex: horizon edges then
    // repeated, the mesh went non-manifold and the triangle count doubled per point (an apparent hang).
    // Now the visible set grows by flood fill from the farthest face, a horizon triangle keeps its winding,
    // and when it would be degenerate or make a reflex edge with the face beyond, that face joins the
    // visible set. Distances are recomputed every round, so a vertex cut off by eps drift is picked up
    // again; a point whose cone cannot be closed is dropped (it lies within a few eps of the hull).
    // Round and size caps guarantee termination.
    const size_t max_tris = n * 4u + 16u;
    const float face_tol = eps * 0.25f;
    std::vector<uint8_t> vis, dropped(n, 0u), on_mesh(n, 0u);
    std::vector<float> dist;
    std::vector<uint32_t> stack;
    std::vector<std::pair<uint32_t, uint32_t>> horizon;
    std::vector<std::array<uint32_t, 3>> edge_key; // (u, v, tri) per directed edge, sorted for lookup
    auto opposite = [](const HullTri& t, uint32_t u, uint32_t v) {
        return (t.a != u && t.a != v) ? t.a : ((t.b != u && t.b != v) ? t.b : t.c);
    };
    auto cone_ok = [&](uint32_t u, uint32_t v, uint32_t m, uint32_t w) {
        Vec3 nrm = (pts[v] - pts[u]).cross(pts[m] - pts[u]);
        float len = nrm.length();
        if (!(len >= min_cross)) return false;
        nrm = nrm / len;
        const float d = nrm.dot(pts[u]);
        return nrm.dot(interior) < d - face_tol && nrm.dot(pts[w]) <= d + face_tol;
    };
    const size_t max_rounds = n * 4u;
    for (size_t round = 0; round < max_rounds; ++round) {
        const size_t tn = tris.size();
        uint32_t m = UINT32_MAX, best_t = 0;
        float best_dist = eps;
        std::fill(on_mesh.begin(), on_mesh.end(), 0u);
        for (const auto& t : tris) on_mesh[t.a] = on_mesh[t.b] = on_mesh[t.c] = 1u;
        for (uint32_t q = 0; q < n; ++q) {
            if (dropped[q] || on_mesh[q]) continue; // a current vertex again would pinch the mesh
            for (uint32_t t = 0; t < tn; ++t) {
                float dq = tris[t].n.dot(pts[q]) - tris[t].d;
                if (dq > best_dist) { best_dist = dq; m = q; best_t = t; }
            }
        }
        if (m == UINT32_MAX) break; // every point inside: done

        dist.resize(tn);
        for (uint32_t t = 0; t < tn; ++t) dist[t] = tris[t].n.dot(pts[m]) - tris[t].d;
        edge_key.clear();
        for (uint32_t t = 0; t < tn; ++t) {
            edge_key.push_back({tris[t].a, tris[t].b, t});
            edge_key.push_back({tris[t].b, tris[t].c, t});
            edge_key.push_back({tris[t].c, tris[t].a, t});
        }
        std::sort(edge_key.begin(), edge_key.end());
        auto across = [&](uint32_t u, uint32_t v) -> int64_t { // face on the other side of directed edge u->v
            std::array<uint32_t, 3> key{v, u, 0u};
            auto it = std::lower_bound(edge_key.begin(), edge_key.end(), key);
            return (it != edge_key.end() && (*it)[0] == v && (*it)[1] == u) ? static_cast<int64_t>((*it)[2]) : -1;
        };

        vis.assign(tn, 0u);
        vis[best_t] = 1u;
        stack.assign(1, best_t);
        while (!stack.empty()) {
            uint32_t t = stack.back();
            stack.pop_back();
            const uint32_t e[3][2] = {{tris[t].a, tris[t].b}, {tris[t].b, tris[t].c}, {tris[t].c, tris[t].a}};
            for (const auto& ed : e) {
                int64_t o = across(ed[0], ed[1]);
                if (o >= 0 && !vis[o] && dist[o] > face_tol) { vis[o] = 1u; stack.push_back(static_cast<uint32_t>(o)); }
            }
        }

        bool ok = false;
        for (size_t grow = 0; grow <= tn; ++grow) {
            horizon.clear();
            bool grew = false, broken = false;
            for (uint32_t t = 0; t < tn && !broken; ++t) {
                if (!vis[t]) continue;
                const uint32_t e[3][2] = {{tris[t].a, tris[t].b}, {tris[t].b, tris[t].c}, {tris[t].c, tris[t].a}};
                for (const auto& ed : e) {
                    int64_t o = across(ed[0], ed[1]);
                    if (o < 0) { broken = true; break; } // open mesh: should not happen, bail out safely
                    if (vis[o]) continue;
                    if (cone_ok(ed[0], ed[1], m, opposite(tris[o], ed[0], ed[1]))) {
                        horizon.emplace_back(ed[0], ed[1]);
                    } else {
                        vis[o] = 1u;
                        grew = true;
                    }
                }
            }
            if (broken) break;
            if (grew) continue;
            // The horizon must be one simple loop (the region is a disc), else the cone would not close
            if (horizon.size() < 3u) break;
            std::sort(horizon.begin(), horizon.end());
            bool simple = true;
            for (size_t h = 1; h < horizon.size(); ++h) {
                if (horizon[h].first == horizon[h - 1].first) { simple = false; break; }
            }
            if (simple) {
                auto next_of = [&](uint32_t u) -> int64_t {
                    auto it = std::lower_bound(horizon.begin(), horizon.end(), std::make_pair(u, 0u));
                    return (it != horizon.end() && it->first == u) ? static_cast<int64_t>(it->second) : -1;
                };
                uint32_t cur = horizon[0].first;
                size_t steps = 0;
                do {
                    int64_t nx = next_of(cur);
                    if (nx < 0) { simple = false; break; }
                    cur = static_cast<uint32_t>(nx);
                } while (cur != horizon[0].first && ++steps < horizon.size());
                simple = simple && cur == horizon[0].first && steps + 1u == horizon.size();
            }
            ok = simple;
            break;
        }
        if (!ok) {
            dropped[m] = 1u; // within a few eps of the hull: leave it out rather than break the mesh
            continue;
        }

        size_t keep = 0;
        for (size_t t = 0; t < tn; ++t) {
            if (!vis[t]) tris[keep++] = tris[t];
        }
        tris.resize(keep);
        for (const auto& h : horizon) {
            Vec3 nrm = ((pts[h.second] - pts[h.first]).cross(pts[m] - pts[h.first])).normalized();
            tris.push_back({h.first, h.second, m, nrm, nrm.dot(pts[h.first])});
        }
        if (tris.size() > max_tris) return p; // cannot happen for a closed manifold hull; termination guard
    }

    struct HullPlane { Vec3 n; float d; };
    std::vector<HullPlane> planes;
    planes.reserve(tris.size());
    for (const auto& t : tris) {
        bool known = false;
        for (const auto& q : planes) {
            if (q.n.dot(t.n) > 0.9995f && std::abs(q.d - t.d) < eps * 4.0f) { known = true; break; }
        }
        if (!known) planes.push_back({t.n, t.d});
    }
    if (planes.size() < 4u) return p;

    // 4. One polygon per plane: 2D convex hull of the coplanar points, CCW seen from outside
    for (const auto& pl : planes) {
        Vec3 t1 = (std::abs(pl.n.x) < 0.8f) ? Vec3{1, 0, 0}.cross(pl.n) : Vec3{0, 1, 0}.cross(pl.n);
        t1 = t1.normalized();
        Vec3 t2 = pl.n.cross(t1);

        struct P2 { float u, v; uint32_t idx; };
        std::vector<P2> flat;
        for (uint32_t m = 0; m < n; ++m) {
            if (std::abs(pl.n.dot(pts[m]) - pl.d) <= eps * 4.0f) {
                flat.push_back({pts[m].dot(t1), pts[m].dot(t2), m});
            }
        }
        if (flat.size() < 3u) continue;
        std::sort(flat.begin(), flat.end(), [](const P2& a, const P2& b) {
            return (a.u < b.u) || (a.u == b.u && a.v < b.v);
        });
        auto turn = [](const P2& o, const P2& a, const P2& b) {
            return (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);
        };
        const float area_eps = eps * diag * 0.05f;
        std::vector<P2> ring(flat.size() * 2u);
        size_t h = 0;
        for (size_t m = 0; m < flat.size(); ++m) {
            while (h >= 2 && turn(ring[h - 2], ring[h - 1], flat[m]) <= area_eps) --h;
            ring[h++] = flat[m];
        }
        for (size_t m = flat.size() - 1, lower = h + 1; m-- > 0;) {
            while (h >= lower && turn(ring[h - 2], ring[h - 1], flat[m]) <= area_eps) --h;
            ring[h++] = flat[m];
        }
        if (h < 4u) continue; // closed ring repeats the first point
        ring.resize(h - 1u);

        PolyFace f;
        f.normal = pl.n;
        f.is_interior = false;
        f.neighbor_cell = -1;
        for (const auto& q : ring) {
            f.verts.push_back(pts[q.idx]);
            f.vert_normals.push_back(pl.n);
        }
        p.faces.push_back(std::move(f));
    }
    if (p.faces.size() < 4u) p.faces.clear();
    return p;
}

void finalize_convex_polyhedron(ConvexPolyhedron& poly) {
    poly.unique_verts.clear();
    poly.volume = 0.0f;
    poly.centroid = {0, 0, 0};
    if (poly.faces.empty()) return;

    // 1. Collect deduplicated hull vertices & rough reference origin inside the convex hull
    Vec3 ref{0, 0, 0};
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) {
            bool dup = false;
            for (const auto& u : poly.unique_verts) {
                if ((v - u).length_sq() < 1e-6f) { dup = true; break; }
            }
            if (!dup) {
                poly.unique_verts.push_back(v);
                ref += v;
            }
        }
    }
    if (poly.unique_verts.size() < 4) {
        poly.faces.clear();
        poly.unique_verts.clear();
        return;
    }
    ref = ref / static_cast<float>(poly.unique_verts.size());

    // 2. Exact signed tetrahedral volume & center of mass
    float vol_sum = 0.0f;
    Vec3 com_sum{0, 0, 0};
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        Vec3 a = f.verts[0] - ref;
        for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
            Vec3 b = f.verts[i] - ref;
            Vec3 c = f.verts[i + 1] - ref;
            float tv = std::abs(a.dot(b.cross(c))) * (1.0f / 6.0f);
            Vec3 tc = ref + (a + b + c) * 0.25f;
            vol_sum += tv;
            com_sum += tc * tv;
        }
    }

    if (vol_sum < 1e-6f) {
        poly.faces.clear();
        poly.unique_verts.clear();
        return;
    }

    poly.volume = vol_sum;
    poly.centroid = com_sum / vol_sum;

    // 3. Recenter all faces & unique hull vertices around exact COM + compute tight local half_extents
    Vec3 min_pt{1e30f, 1e30f, 1e30f};
    Vec3 max_pt{-1e30f, -1e30f, -1e30f};
    for (auto& f : poly.faces) {
        for (auto& v : f.verts) {
            v -= poly.centroid;
            min_pt.x = std::min(min_pt.x, v.x); max_pt.x = std::max(max_pt.x, v.x);
            min_pt.y = std::min(min_pt.y, v.y); max_pt.y = std::max(max_pt.y, v.y);
            min_pt.z = std::min(min_pt.z, v.z); max_pt.z = std::max(max_pt.z, v.z);
        }
    }
    for (auto& u : poly.unique_verts) {
        u -= poly.centroid;
    }

    poly.half_extents = {
        std::max(0.015f, 0.5f * (max_pt.x - min_pt.x)),
        std::max(0.015f, 0.5f * (max_pt.y - min_pt.y)),
        std::max(0.015f, 0.5f * (max_pt.z - min_pt.z))
    };
}

VoronoiFractureResult fracture_convex_voronoi(
    const ConvexPolyhedron& base_shape,
    uint32_t cell_count,
    FracturePattern pattern,
    uint32_t rng_seed,
    const Vec3& focus_point
) {
    VoronoiFractureResult result;
    if (base_shape.faces.empty()) return result;

    cell_count = std::clamp(cell_count, 1u, 64u);
    if (cell_count == 1u) {
        ConvexPolyhedron single = base_shape;
        finalize_convex_polyhedron(single);
        if (!single.empty()) result.cells.push_back(std::move(single));
        return result;
    }

    // Compute bounds of base_shape
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    for (const auto& f : base_shape.faces) {
        for (const auto& v : f.verts) {
            bmin.x = std::min(bmin.x, v.x); bmax.x = std::max(bmax.x, v.x);
            bmin.y = std::min(bmin.y, v.y); bmax.y = std::max(bmax.y, v.y);
            bmin.z = std::min(bmin.z, v.z); bmax.z = std::max(bmax.z, v.z);
        }
    }
    Vec3 bcenter = (bmin + bmax) * 0.5f;
    Vec3 bhe = (bmax - bmin) * 0.5f;

    // Generate well-spaced Voronoi seeds according to FracturePattern
    uint32_t rng = rng_seed ? rng_seed : 0xC0FFEE11u;
    std::vector<Vec3> seeds;
    seeds.reserve(cell_count);

    // Anisotropic metric scale: stretching along Y makes Voronoi cells tall slender splinters/staves!
    Vec3 metric_scale{1.0f, 1.0f, 1.0f};
    if (pattern == FracturePattern::WOOD_SPLINTER) {
        metric_scale = {1.0f, 0.22f, 1.0f}; // Vertical wood grain!
    }

    if (pattern == FracturePattern::RADIAL_SHARDS) {
        // Spiderweb radial seeds around focus_point (ideal for glass panes & crater impacts!)
        seeds.push_back(focus_point);
        uint32_t rem = cell_count - 1u;
        uint32_t rings = (rem >= 10u) ? 2u : 1u;
        for (uint32_t r = 0; r < rings; ++r) {
            uint32_t ring_n = (rings == 1u) ? rem : ((r == 0u) ? (rem / 2u) : (rem - rem / 2u));
            float rad_frac = (r == 0u) ? 0.36f : 0.78f;
            for (uint32_t k = 0; k < ring_n; ++k) {
                float ang = (2.0f * kPi * (static_cast<float>(k) + 0.35f * rand_signed(rng))) / static_cast<float>(std::max(1u, ring_n));
                float rf = rad_frac * (0.82f + 0.32f * rand_u01(rng));
                Vec3 s = focus_point + Vec3{
                    std::cos(ang) * bhe.x * rf,
                    std::sin(ang) * bhe.y * rf,
                    rand_signed(rng) * bhe.z * 0.35f
                };
                seeds.push_back(s);
            }
        }
    } else if (pattern == FracturePattern::WOOD_SPLINTER) {
        // Stratified angular + slight vertical splits so barrel staves / wood planks look unmistakably woody!
        uint32_t layers = (cell_count >= 12u) ? 2u : 1u;
        uint32_t per_layer = std::max(3u, cell_count / layers);
        for (uint32_t l = 0; l < layers; ++l) {
            float y = (layers == 1u)
                ? bcenter.y + rand_signed(rng) * bhe.y * 0.2f
                : bmin.y + ((static_cast<float>(l) + 0.5f) / static_cast<float>(layers)) * (bmax.y - bmin.y) + rand_signed(rng) * bhe.y * 0.15f;
            for (uint32_t k = 0; k < per_layer && seeds.size() < cell_count; ++k) {
                float ang = (2.0f * kPi * static_cast<float>(k)) / static_cast<float>(per_layer) + rand_signed(rng) * 0.14f;
                float r = 0.52f + 0.25f * rand_u01(rng);
                seeds.push_back({bcenter.x + std::cos(ang) * bhe.x * r, y, bcenter.z + std::sin(ang) * bhe.z * r});
            }
        }
        while (seeds.size() < cell_count) {
            seeds.push_back({
                bcenter.x + rand_signed(rng) * bhe.x * 0.85f,
                bcenter.y + rand_signed(rng) * bhe.y * 0.85f,
                bcenter.z + rand_signed(rng) * bhe.z * 0.85f
            });
        }
    } else {
        // Stratified jittered grid (avoids degenerate ultra-thin slivers while staying organically jagged!)
        // Choose grid dims proportional to box aspect ratio so flat walls split along X/Y, pillars along Y!
        float sx = std::max(0.05f, bhe.x);
        float sy = std::max(0.05f, bhe.y);
        float sz = std::max(0.05f, bhe.z);
        float prod = sx * sy * sz;
        float k_scale = std::cbrt(static_cast<float>(cell_count) / std::max(1e-6f, prod));
        uint32_t nx = std::max(1u, static_cast<uint32_t>(std::round(sx * k_scale)));
        uint32_t ny = std::max(1u, static_cast<uint32_t>(std::round(sy * k_scale)));
        uint32_t nz = std::max(1u, static_cast<uint32_t>(std::round(sz * k_scale)));
        while (nx * ny * nz < cell_count) {
            if (sx / nx >= sy / ny && sx / nx >= sz / nz) ++nx;
            else if (sy / ny >= sz / nz) ++ny;
            else ++nz;
        }
        for (uint32_t ix = 0; ix < nx && seeds.size() < cell_count; ++ix) {
            for (uint32_t iy = 0; iy < ny && seeds.size() < cell_count; ++iy) {
                for (uint32_t iz = 0; iz < nz && seeds.size() < cell_count; ++iz) {
                    float fx = (static_cast<float>(ix) + 0.5f + 0.36f * rand_signed(rng)) / static_cast<float>(nx);
                    float fy = (static_cast<float>(iy) + 0.5f + 0.36f * rand_signed(rng)) / static_cast<float>(ny);
                    float fz = (static_cast<float>(iz) + 0.5f + 0.36f * rand_signed(rng)) / static_cast<float>(nz);
                    seeds.push_back({
                        bmin.x + std::clamp(fx, 0.04f, 0.96f) * (bmax.x - bmin.x),
                        bmin.y + std::clamp(fy, 0.04f, 0.96f) * (bmax.y - bmin.y),
                        bmin.z + std::clamp(fz, 0.04f, 0.96f) * (bmax.z - bmin.z)
                    });
                }
            }
        }
    }

    const uint32_t sc = static_cast<uint32_t>(seeds.size());
    std::vector<ConvexPolyhedron> raw_cells(sc);
    std::vector<int32_t> seed_to_valid(sc, -1);

    // Clip each cell against all other seeds sorted by nearest distance first (fast early rejection!)
    std::vector<uint32_t> order(sc);
    for (uint32_t i = 0; i < sc; ++i) order[i] = i;

    for (uint32_t i = 0; i < sc; ++i) {
        ConvexPolyhedron cell = base_shape;
        const Vec3& si = seeds[i];

        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            Vec3 da = seeds[a] - si;
            Vec3 db = seeds[b] - si;
            return da.length_sq() < db.length_sq();
        });

        for (uint32_t j : order) {
            if (j == i || cell.empty()) continue;
            Vec3 diff = seeds[j] - si;
            if (diff.length_sq() < 1e-8f) continue;

            // Apply anisotropic metric normal (tilts bisectors for fibrous wood fracture!)
            Vec3 scaled_n{
                diff.x * metric_scale.x * metric_scale.x,
                diff.y * metric_scale.y * metric_scale.y,
                diff.z * metric_scale.z * metric_scale.z
            };
            Vec3 mid = (si + seeds[j]) * 0.5f;
            clip_polyhedron_halfspace(cell, mid, scaled_n, static_cast<int32_t>(j));
        }

        if (!cell.empty()) {
            raw_cells[i] = std::move(cell);
        }
    }

    // Extract exact shared Voronoi face bonds BEFORE recentering (using surviving faces' neighbor_cell tags!)
    struct PairKey {
        uint32_t a, b;
        bool operator<(const PairKey& o) const { return (a != o.a) ? (a < o.a) : (b < o.b); }
    };
    std::map<PairKey, VoronoiAdjacency> bond_map;

    for (uint32_t i = 0; i < sc; ++i) {
        if (raw_cells[i].empty()) continue;
        // Finalize (computes exact volume/COM & filters degenerate cells)
        ConvexPolyhedron test_copy = raw_cells[i];
        finalize_convex_polyhedron(test_copy);
        if (test_copy.empty()) continue;

        seed_to_valid[i] = static_cast<int32_t>(result.cells.size());
        result.cells.push_back(std::move(test_copy));
    }

    for (uint32_t i = 0; i < sc; ++i) {
        int32_t va = seed_to_valid[i];
        if (va < 0) continue;
        for (const auto& f : raw_cells[i].faces) {
            if (!f.is_interior || f.neighbor_cell < 0) continue;
            uint32_t j = static_cast<uint32_t>(f.neighbor_cell);
            if (j >= sc) continue;
            int32_t vb = seed_to_valid[j];
            if (vb < 0 || va == vb) continue;

            uint32_t lo = static_cast<uint32_t>(std::min(va, vb));
            uint32_t hi = static_cast<uint32_t>(std::max(va, vb));
            PairKey pk{lo, hi};
            if (bond_map.find(pk) != bond_map.end()) continue;

            Vec3 fc{0, 0, 0};
            float area = polygon_area_and_centroid(f.verts, f.normal, fc);
            if (area > 1e-4f) {
                VoronoiAdjacency adj;
                adj.cell_a = lo;
                adj.cell_b = hi;
                adj.contact_point = fc;
                adj.contact_normal = (va < vb) ? f.normal.normalized() : (-f.normal).normalized();
                adj.contact_area = area;
                bond_map[pk] = adj;
            }
        }
    }

    result.bonds.reserve(bond_map.size());
    for (auto& kv : bond_map) {
        result.bonds.push_back(kv.second);
    }

    return result;
}

namespace {

// Deterministic 3D scalar noise [-1, 1] evaluated at world-rest position so adjacent Voronoi cells
// share identical displaced fracture relief (interlocking seamlessly with zero gaps!)
inline float hash31(float x, float y, float z) {
    float h = std::sin(x * 12.9898f + y * 78.233f + z * 37.719f) * 43758.5453f;
    return (h - std::floor(h)) * 2.0f - 1.0f;
}

inline Vec3 canonical_normal_dir(const Vec3& n) {
    if (n.x > 1e-4f) return n;
    if (n.x < -1e-4f) return -n;
    if (n.y > 1e-4f) return n;
    if (n.y < -1e-4f) return -n;
    return (n.z >= 0.0f) ? n : -n;
}

inline Vec3 rough_interior_offset(const Vec3& world_rest_p, const Vec3& face_n, float amp) {
    Vec3 cn = canonical_normal_dir(face_n);
    // Multi-frequency deterministic rock ridge displacement along canonical face normal
    float n1 = std::sin(world_rest_p.x * 9.5f + world_rest_p.y * 7.3f + world_rest_p.z * 8.1f);
    float n2 = std::cos(world_rest_p.x * 19.2f - world_rest_p.y * 15.7f + world_rest_p.z * 13.4f);
    float n3 = hash31(std::round(world_rest_p.x * 50.0f), std::round(world_rest_p.y * 50.0f), std::round(world_rest_p.z * 50.0f));
    float d = (0.48f * n1 + 0.32f * n2 + 0.20f * n3) * amp;
    return cn * d;
}

} // namespace

void append_polyhedron_mesh(
    const ConvexPolyhedron& poly,
    uint32_t chunk_id,
    const float base_color[4],
    float uv_scale,
    std::vector<PackedChunkVertex>& out_verts,
    std::vector<uint32_t>& out_indices,
    bool displace_interior,
    float interior_roughness_amp,
    const Vec3& world_rest_offset
) {
    auto emit_cw_tri = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2,
                           const Vec3& n0, const Vec3& n1, const Vec3& n2,
                           const Vec3& t1, const Vec3& t2,
                           bool is_interior, const Vec3& outward_ref) {
        // Compute Godot CW triangle order: (v2 - v0) x (v1 - v0) aligns with outward_ref
        bool is_ccw = (p1 - p0).cross(p2 - p0).dot(outward_ref) >= 0.0f;
        Vec3 vp[3] = {p0, is_ccw ? p2 : p1, is_ccw ? p1 : p2};
        Vec3 vn[3] = {n0, is_ccw ? n2 : n1, is_ccw ? n1 : n2};
        uint32_t bv = static_cast<uint32_t>(out_verts.size());
        for (int k = 0; k < 3; ++k) {
            PackedChunkVertex pv;
            pv.pos = vp[k];
            pv.normal = vn[k];
            Vec3 rest_p = vp[k] + poly.centroid + world_rest_offset;
            pv.u = rest_p.dot(t1) * uv_scale;
            pv.v = rest_p.dot(t2) * uv_scale;
            pv.chunk_id = chunk_id;
            pv.is_interior = is_interior ? 1.0f : 0.0f;
            for (int c = 0; c < 4; ++c) pv.color[c] = base_color[c];
            out_verts.push_back(pv);
        }
        out_indices.push_back(bv);
        out_indices.push_back(bv + 1u);
        out_indices.push_back(bv + 2u);
    };

    for (const auto& f : poly.faces) {
        const size_t n = f.verts.size();
        if (n < 3) continue;

        Vec3 t1, t2;
        make_tangent_basis(f.normal, t1, t2);
        bool has_vn = (f.vert_normals.size() == n);

        // SOTA Rough Craggy Interior Fracture Relief (subdivided centroid + displaced midpoints,
        // keeping outer boundary vertices EXACT so exterior faces stay 100% seamless!)
        if (f.is_interior && displace_interior && interior_roughness_amp > 1e-4f) {
            Vec3 center{0, 0, 0};
            for (const auto& v : f.verts) center += v;
            center = center / static_cast<float>(n);

            // Clamp displacement to <= 22% of face span AND <= 12% of chunk thickness along f.normal
            // so thin planks/slabs never poke through their opposite side or leave pinholes!
            float min_edge_r = 1e30f;
            for (const auto& v : f.verts) min_edge_r = std::min(min_edge_r, (v - center).length());
            float thickness = 1e30f;
            if (!poly.unique_verts.empty()) {
                float pmin = 1e30f, pmax = -1e30f;
                for (const auto& uv : poly.unique_verts) {
                    float pr = uv.dot(f.normal);
                    pmin = std::min(pmin, pr);
                    pmax = std::max(pmax, pr);
                }
                thickness = std::max(0.0f, pmax - pmin);
            }
            float safe_amp = std::min({interior_roughness_amp, min_edge_r * 0.24f, thickness * 0.12f});
            if (min_edge_r >= 0.02f && safe_amp >= 1e-3f) {
                Vec3 center_world = center + poly.centroid + world_rest_offset;
                Vec3 center_disp = center + rough_interior_offset(center_world, f.normal, safe_amp);

                for (size_t i = 0; i < n; ++i) {
                    const Vec3& a = f.verts[i];
                    const Vec3& b = f.verts[(i + 1) % n];
                    Vec3 mid = (a + b) * 0.5f;
                    // Midpoint sits slightly inset toward center before displacement so exterior silhouette remains crisp!
                    Vec3 inner_mid = mid * 0.72f + center * 0.28f;
                    Vec3 mid_disp = inner_mid + rough_interior_offset(inner_mid + poly.centroid + world_rest_offset, f.normal, safe_amp * 0.75f);

                    // Emit 3 crisp faceted rocky triangles per polygon edge (never skip slivers: fall back to f.normal)
                    auto faceted_tri = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2) {
                        Vec3 fn = (p1 - p0).cross(p2 - p0);
                        if (fn.length_sq() < 1e-10f) {
                            fn = f.normal;
                        } else {
                            fn = fn.normalized();
                            if (fn.dot(f.normal) < 0.0f) fn = -fn;
                        }
                        emit_cw_tri(p0, p1, p2, fn, fn, fn, t1, t2, true, f.normal);
                    };
                    faceted_tri(a, b, mid_disp);
                    faceted_tri(a, mid_disp, center_disp);
                    faceted_tri(mid_disp, b, center_disp);
                }
                continue;
            }
        }

        // Standard clean exterior (or low-end flat interior) fan
        uint32_t base_v = static_cast<uint32_t>(out_verts.size());
        for (size_t i = 0; i < n; ++i) {
            PackedChunkVertex pv;
            pv.pos = f.verts[i];
            pv.normal = has_vn ? f.vert_normals[i] : f.normal;
            Vec3 rest_p = f.verts[i] + poly.centroid + world_rest_offset;
            pv.u = rest_p.dot(t1) * uv_scale;
            pv.v = rest_p.dot(t2) * uv_scale;
            pv.chunk_id = chunk_id;
            pv.is_interior = f.is_interior ? 1.0f : 0.0f;
            for (int c = 0; c < 4; ++c) pv.color[c] = base_color[c];
            out_verts.push_back(pv);
        }

        Vec3 e1 = f.verts[1] - f.verts[0];
        Vec3 e2 = f.verts[2] - f.verts[0];
        bool is_ccw = e1.cross(e2).dot(f.normal) >= 0.0f;
        for (size_t i = 1; i + 1 < n; ++i) {
            out_indices.push_back(base_v);
            if (is_ccw) {
                out_indices.push_back(base_v + static_cast<uint32_t>(i + 1));
                out_indices.push_back(base_v + static_cast<uint32_t>(i));
            } else {
                out_indices.push_back(base_v + static_cast<uint32_t>(i));
                out_indices.push_back(base_v + static_cast<uint32_t>(i + 1));
            }
        }
    }
}

ConvexPolyhedron make_jagged_debris_polyhedron(uint32_t rng_seed) {
    ConvexPolyhedron base = make_convex_box({0.55f, 0.55f, 0.55f});
    uint32_t rng = rng_seed ? rng_seed : 777u;
    // Clip 10 random tilted planes to sculpt a crisp angular fractured rubble chunk (great for GPU debris!)
    for (int i = 0; i < 10; ++i) {
        Vec3 n{rand_signed(rng), rand_signed(rng), rand_signed(rng)};
        if (n.length_sq() < 1e-4f) continue;
        n = n.normalized();
        float d = 0.36f + 0.16f * rand_u01(rng);
        clip_polyhedron_halfspace(base, n * d, n, -1);
    }
    finalize_convex_polyhedron(base);
    return base;
}

} // namespace xpbd
