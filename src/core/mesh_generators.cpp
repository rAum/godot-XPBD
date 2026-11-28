#include "mesh_generators.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace xpbd {

namespace {

inline uint64_t edge_id(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(std::min(a, b)) << 32) | static_cast<uint64_t>(std::max(a, b));
}

struct QuantizedKey {
    int64_t x, y, z;
    bool operator==(const QuantizedKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct QuantizedKeyHash {
    size_t operator()(const QuantizedKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull ^
                     static_cast<uint64_t>(k.y) * 19349663ull ^
                     static_cast<uint64_t>(k.z) * 83492791ull;
        return static_cast<size_t>(h);
    }
};

} // namespace

GeneratedMesh build_cloth_grid(
    XPBDSolver& solver,
    uint32_t cols,
    uint32_t rows,
    float width,
    float height,
    const Vec3& origin,
    bool vertical,
    bool pin_top_corners,
    bool pin_top_edge,
    float stretch_compliance,
    float bend_compliance,
    float break_strain
) {
    solver.clear();
    GeneratedMesh out;
    cols = std::max(cols, 2u);
    rows = std::max(rows, 2u);

    const uint32_t vcount = cols * rows;
    solver.particles().reserve(vcount);
    out.uvs.reserve(vcount * 2);

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            float u = static_cast<float>(c) / static_cast<float>(cols - 1);
            float v = static_cast<float>(r) / static_cast<float>(rows - 1);
            Vec3 p = vertical
                ? Vec3{origin.x + (u - 0.5f) * width, origin.y - v * height, origin.z}
                : Vec3{origin.x + (u - 0.5f) * width, origin.y, origin.z + (v - 0.5f) * height};

            bool pinned = false;
            if (r == 0) {
                if (pin_top_edge) pinned = true;
                else if (pin_top_corners && (c == 0 || c == cols - 1)) pinned = true;
            }

            float inv_m = pinned ? 0.0f : 1.0f;
            uint32_t idx = solver.particles().add_particle(p, inv_m);
            if (pinned) {
                solver.add_pin_constraint(idx, p, 0.0f);
            }
            out.uvs.push_back(u);
            out.uvs.push_back(v);
        }
    }

    auto vid = [cols](uint32_t r, uint32_t c) { return r * cols + c; };

    out.indices.reserve((rows - 1) * (cols - 1) * 6);
    for (uint32_t r = 0; r < rows - 1; ++r) {
        for (uint32_t c = 0; c < cols - 1; ++c) {
            uint32_t i00 = vid(r, c);
            uint32_t i10 = vid(r, c + 1);
            uint32_t i01 = vid(r + 1, c);
            uint32_t i11 = vid(r + 1, c + 1);

            out.indices.push_back(i00);
            out.indices.push_back(i10);
            out.indices.push_back(i01);

            out.indices.push_back(i10);
            out.indices.push_back(i11);
            out.indices.push_back(i01);
        }
    }

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            uint32_t i0 = vid(r, c);
            if (c + 1 < cols) {
                solver.add_distance_constraint(i0, vid(r, c + 1), stretch_compliance, break_strain);
            }
            if (r + 1 < rows) {
                solver.add_distance_constraint(i0, vid(r + 1, c), stretch_compliance, break_strain);
            }
            if (c + 1 < cols && r + 1 < rows) {
                solver.add_distance_constraint(i0, vid(r + 1, c + 1), stretch_compliance * 1.5f, break_strain);
                solver.add_distance_constraint(vid(r, c + 1), vid(r + 1, c), stretch_compliance * 1.5f, break_strain);
            }
        }
    }

    if (bend_compliance >= 0.0f) {
        for (uint32_t r = 0; r < rows - 1; ++r) {
            for (uint32_t c = 0; c < cols - 1; ++c) {
                solver.add_bending_constraint(vid(r, c + 1), vid(r + 1, c), vid(r, c), vid(r + 1, c + 1), bend_compliance);
                if (c + 2 < cols) {
                    solver.add_bending_constraint(vid(r, c + 1), vid(r + 1, c + 1), vid(r, c), vid(r, c + 2), bend_compliance);
                }
                if (r + 2 < rows) {
                    solver.add_bending_constraint(vid(r + 1, c), vid(r + 1, c + 1), vid(r, c), vid(r + 2, c), bend_compliance);
                }
            }
        }
    }

    solver.set_triangles(out.indices);
    solver.build_color_batches();
    return out;
}

ResolvedClothVertexColors resolve_cloth_vertex_colors(
    const float* red_channel,
    const float* green_channel,
    uint32_t vertex_count
) {
    ResolvedClothVertexColors out;
    if (!red_channel || !green_channel || vertex_count == 0) return out;

    float min_r = 1.0f;
    float max_r = 0.0f;
    float min_g = 1.0f;
    float max_g = 0.0f;
    for (uint32_t i = 0; i < vertex_count; ++i) {
        float r = std::clamp(red_channel[i], 0.0f, 1.0f);
        float g = std::clamp(green_channel[i], 0.0f, 1.0f);
        min_r = std::min(min_r, r);
        max_r = std::max(max_r, r);
        min_g = std::min(min_g, g);
        max_g = std::max(max_g, g);
    }

    // Distinguish true Red pins from a default white (1,1,1) canvas painted with red (1,0,0)
    const bool has_red_pins = (max_r > 0.5f) && (min_r < 0.5f || max_g <= 0.005f);
    // Red-only on a black (0,0,0) canvas: R marks pins, G was left 0 everywhere as unused default.
    const bool red_only_black_canvas = (has_red_pins && max_g <= 0.005f);
    // Uniform white (1,1,1) default vertex colors from a 3D exporter with zero actual painting:
    const bool uniform_unpainted_white = (min_g >= 0.995f && min_r >= 0.995f);
    // Green channel carries real constraint info whenever any vertex has G < 1.0 (not Red-only black canvas).
    const bool has_green_constraint = (!red_only_black_canvas && min_g < 0.995f);

    out.pin_weights.resize(vertex_count, 0.0f);
    out.tether_weights.resize(vertex_count, 1.0f);

    if (uniform_unpainted_white) {
        // Exported default white vertex colors carry no cloth paint -> treat as unpainted
        out.has_explicit_painting = false;
        return out;
    }

    out.has_explicit_painting = has_red_pins || has_green_constraint;

    for (uint32_t i = 0; i < vertex_count; ++i) {
        float r = std::clamp(red_channel[i], 0.0f, 1.0f);
        float g = std::clamp(green_channel[i], 0.0f, 1.0f);

        if (red_only_black_canvas) {
            out.pin_weights[i] = (r > 0.5f) ? 1.0f : 0.0f;
            out.tether_weights[i] = 1.0f - r;
        } else {
            // Respect Green channel directly even when NO Red vertices were painted!
            // G <= 0.005 (zero slack) also pins the particle (inv_mass = 0) so colliders never push belt/waist off hips.
            bool pinned = (has_red_pins && r > 0.5f) || (g <= 0.005f);
            out.pin_weights[i] = pinned ? 1.0f : 0.0f;
            out.tether_weights[i] = pinned ? 0.0f : g;
        }
    }

    return out;
}

ImportedMeshResult import_arbitrary_cloth_mesh(
    XPBDSolver& solver,
    const Vec3* render_vertices,
    uint32_t render_vertex_count,
    const uint32_t* triangle_indices,
    uint32_t index_count,
    const float* pin_weights,
    float auto_pin_top_band,
    float stretch_compliance,
    float bend_compliance,
    float break_strain,
    float weld_epsilon
) {
    solver.clear();
    ImportedMeshResult res;
    if (!render_vertices || render_vertex_count == 0 || !triangle_indices || index_count < 3) {
        return res;
    }

    // 1. Spatial quantization welding: merges duplicate render vertices across UV seams / split normals
    const float inv_eps = 1.0f / std::max(weld_epsilon, 1e-6f);
    std::unordered_map<QuantizedKey, uint32_t, QuantizedKeyHash> weld_map;
    weld_map.reserve(render_vertex_count);

    res.render_to_particle.resize(render_vertex_count, 0u);
    std::vector<uint8_t> particle_pinned;
    particle_pinned.reserve(render_vertex_count);

    float min_y = 1e30f, max_y = -1e30f;
    for (uint32_t v = 0; v < render_vertex_count; ++v) {
        Vec3 p = render_vertices[v];
        if (!p.is_finite()) p = {0, 0, 0};
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);

        QuantizedKey key{
            static_cast<int64_t>(std::llround(p.x * inv_eps)),
            static_cast<int64_t>(std::llround(p.y * inv_eps)),
            static_cast<int64_t>(std::llround(p.z * inv_eps))
        };
        auto it = weld_map.find(key);
        uint32_t pid = 0;
        if (it == weld_map.end()) {
            pid = solver.particles().add_particle(p, 1.0f);
            weld_map.emplace(key, pid);
            particle_pinned.push_back(0u);
        } else {
            pid = it->second;
        }
        res.render_to_particle[v] = pid;
        if (pin_weights && pin_weights[v] > 0.5f) {
            particle_pinned[pid] = 1u;
        }
    }

    res.welded_particle_count = solver.particles().count;

    // 2. Apply explicit vertex-color pins, or fall back to top-Y band pinning
    uint32_t pinned_count = 0;
    for (uint32_t p = 0; p < res.welded_particle_count; ++p) {
        if (particle_pinned[p]) {
            solver.particles().inv_mass[p] = 0.0f;
            solver.add_pin_constraint(p, solver.particles().get_pos(p), 0.0f);
            pinned_count++;
        }
    }

    if (pinned_count == 0 && auto_pin_top_band > 0.0f && max_y > min_y + 1e-4f) {
        float y_thresh = max_y - (max_y - min_y) * std::clamp(auto_pin_top_band, 0.005f, 0.5f);
        for (uint32_t p = 0; p < res.welded_particle_count; ++p) {
            if (solver.particles().pos_y[p] >= y_thresh) {
                solver.particles().inv_mass[p] = 0.0f;
                solver.add_pin_constraint(p, solver.particles().get_pos(p), 0.0f);
                pinned_count++;
            }
        }
    }
    res.pinned_particle_count = pinned_count;

    // 3. Remap triangles to welded particle space, extract structural edges + shared-edge bending!
    struct EdgeAdjacency {
        uint32_t v0 = 0;
        uint32_t v1 = 0;
        uint32_t opp0 = UINT32_MAX;
        uint32_t opp1 = UINT32_MAX;
    };
    std::unordered_map<uint64_t, EdgeAdjacency> edges;
    const uint32_t tri_count = index_count / 3;
    edges.reserve(tri_count * 2);
    res.physics_triangles.reserve(index_count);

    auto register_edge = [&](uint32_t a, uint32_t b, uint32_t opp) {
        if (a == b) return;
        uint64_t k = edge_id(a, b);
        auto it = edges.find(k);
        if (it == edges.end()) {
            edges.emplace(k, EdgeAdjacency{std::min(a, b), std::max(a, b), opp, UINT32_MAX});
        } else if (it->second.opp1 == UINT32_MAX && it->second.opp0 != opp) {
            it->second.opp1 = opp;
        }
    };

    for (uint32_t t = 0; t < tri_count; ++t) {
        uint32_t rv0 = triangle_indices[t * 3 + 0];
        uint32_t rv1 = triangle_indices[t * 3 + 1];
        uint32_t rv2 = triangle_indices[t * 3 + 2];
        if (rv0 >= render_vertex_count || rv1 >= render_vertex_count || rv2 >= render_vertex_count) continue;

        uint32_t p0 = res.render_to_particle[rv0];
        uint32_t p1 = res.render_to_particle[rv1];
        uint32_t p2 = res.render_to_particle[rv2];
        if (p0 == p1 || p1 == p2 || p2 == p0) continue; // Skip degenerate zero-area triangles safely

        res.physics_triangles.push_back(p0);
        res.physics_triangles.push_back(p1);
        res.physics_triangles.push_back(p2);

        register_edge(p0, p1, p2);
        register_edge(p1, p2, p0);
        register_edge(p2, p0, p1);
    }

    for (const auto& kv : edges) {
        const EdgeAdjacency& e = kv.second;
        solver.add_distance_constraint(e.v0, e.v1, stretch_compliance, break_strain);
        res.structural_edge_count++;

        if (bend_compliance >= 0.0f && e.opp0 != UINT32_MAX && e.opp1 != UINT32_MAX) {
            solver.add_bending_constraint(e.v0, e.v1, e.opp0, e.opp1, bend_compliance);
            res.bending_edge_count++;
        }
    }

    solver.set_triangles(res.physics_triangles);
    solver.build_color_batches();
    return res;
}

void build_rope_chain(
    XPBDSolver& solver,
    uint32_t segments,
    const Vec3& start,
    const Vec3& end,
    bool pin_start,
    bool pin_end,
    float stretch_compliance,
    float bend_compliance
) {
    solver.clear();
    segments = std::max(segments, 2u);
    const uint32_t count = segments + 1;
    solver.particles().reserve(count);

    for (uint32_t i = 0; i < count; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(segments);
        Vec3 p = start + (end - start) * t;
        bool pinned = (i == 0 && pin_start) || (i == segments && pin_end);
        uint32_t idx = solver.particles().add_particle(p, pinned ? 0.0f : 1.0f);
        if (pinned) {
            solver.add_pin_constraint(idx, p, 0.0f);
        }
    }

    for (uint32_t i = 0; i < segments; ++i) {
        solver.add_distance_constraint(i, i + 1, stretch_compliance, 0.0f);
    }
    if (bend_compliance >= 0.0f) {
        for (uint32_t i = 0; i + 2 < count; ++i) {
            solver.add_distance_constraint(i, i + 2, bend_compliance, 0.0f);
        }
    }

    solver.build_color_batches();
}

GeneratedMesh build_destructible_tet_box(
    XPBDSolver& solver,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    const Vec3& origin,
    const Vec3& size,
    float edge_compliance,
    float volume_compliance,
    float break_strain
) {
    solver.clear();
    GeneratedMesh out;
    nx = std::max(nx, 1u);
    ny = std::max(ny, 1u);
    nz = std::max(nz, 1u);

    const uint32_t vx = nx + 1;
    const uint32_t vy = ny + 1;
    const uint32_t vz = nz + 1;
    const uint32_t vcount = vx * vy * vz;

    solver.particles().reserve(vcount);
    out.uvs.reserve(vcount * 2);

    auto vid = [vx, vy](uint32_t x, uint32_t y, uint32_t z) {
        return (z * vy + y) * vx + x;
    };

    for (uint32_t z = 0; z < vz; ++z) {
        for (uint32_t y = 0; y < vy; ++y) {
            for (uint32_t x = 0; x < vx; ++x) {
                float fx = static_cast<float>(x) / static_cast<float>(nx);
                float fy = static_cast<float>(y) / static_cast<float>(ny);
                float fz = static_cast<float>(z) / static_cast<float>(nz);
                Vec3 p{
                    origin.x + (fx - 0.5f) * size.x,
                    origin.y + fy * size.y,
                    origin.z + (fz - 0.5f) * size.z
                };
                solver.particles().add_particle(p, 1.0f);
                out.uvs.push_back(fx);
                out.uvs.push_back(fy);
            }
        }
    }

    std::unordered_set<uint64_t> added_edges;
    auto add_unique_edge = [&](uint32_t a, uint32_t b) {
        uint64_t key = edge_id(a, b);
        if (added_edges.insert(key).second) {
            solver.add_distance_constraint(a, b, edge_compliance, break_strain);
        }
    };

    auto add_tet = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        Vec3 p0 = solver.particles().get_pos(a);
        Vec3 p1 = solver.particles().get_pos(b);
        Vec3 p2 = solver.particles().get_pos(c);
        Vec3 p3 = solver.particles().get_pos(d);
        if ((p1 - p0).cross(p2 - p0).dot(p3 - p0) < 0.0f) {
            std::swap(b, c);
        }
        solver.add_volume_constraint(a, b, c, d, volume_compliance);
        add_unique_edge(a, b);
        add_unique_edge(a, c);
        add_unique_edge(a, d);
        add_unique_edge(b, c);
        add_unique_edge(b, d);
        add_unique_edge(c, d);
    };

    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            for (uint32_t x = 0; x < nx; ++x) {
                uint32_t p000 = vid(x,     y,     z);
                uint32_t p100 = vid(x + 1, y,     z);
                uint32_t p010 = vid(x,     y + 1, z);
                uint32_t p110 = vid(x + 1, y + 1, z);
                uint32_t p001 = vid(x,     y,     z + 1);
                uint32_t p101 = vid(x + 1, y,     z + 1);
                uint32_t p011 = vid(x,     y + 1, z + 1);
                uint32_t p111 = vid(x + 1, y + 1, z + 1);

                if (((x + y + z) & 1u) == 0u) {
                    add_tet(p000, p100, p110, p101);
                    add_tet(p000, p110, p010, p011);
                    add_tet(p000, p001, p101, p011);
                    add_tet(p111, p110, p101, p011);
                    add_tet(p000, p110, p101, p011);
                } else {
                    add_tet(p100, p110, p010, p111);
                    add_tet(p000, p100, p010, p001);
                    add_tet(p100, p101, p001, p111);
                    add_tet(p010, p011, p001, p111);
                    add_tet(p100, p010, p001, p111);
                }
            }
        }
    }

    // Godot 4 uses clockwise (CW) front-face winding when viewed from outside.
    auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        out.indices.push_back(a); out.indices.push_back(c); out.indices.push_back(b);
        out.indices.push_back(a); out.indices.push_back(d); out.indices.push_back(c);
    };

    for (uint32_t y = 0; y < ny; ++y) {
        for (uint32_t x = 0; x < nx; ++x) {
            emit_quad(vid(x, y, 0), vid(x, y + 1, 0), vid(x + 1, y + 1, 0), vid(x + 1, y, 0));
            emit_quad(vid(x, y, nz), vid(x + 1, y, nz), vid(x + 1, y + 1, nz), vid(x, y + 1, nz));
        }
    }
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t x = 0; x < nx; ++x) {
            emit_quad(vid(x, 0, z), vid(x + 1, 0, z), vid(x + 1, 0, z + 1), vid(x, 0, z + 1));
            emit_quad(vid(x, ny, z), vid(x, ny, z + 1), vid(x + 1, ny, z + 1), vid(x + 1, ny, z));
        }
    }
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            emit_quad(vid(0, y, z), vid(0, y, z + 1), vid(0, y + 1, z + 1), vid(0, y + 1, z));
            emit_quad(vid(nx, y, z), vid(nx, y + 1, z), vid(nx, y + 1, z + 1), vid(nx, y, z + 1));
        }
    }

    solver.set_triangles(out.indices);
    solver.build_color_batches();
    return out;
}

GeneratedMesh build_pressure_icosphere(
    XPBDSolver& solver,
    uint32_t subdivisions,
    float radius,
    const Vec3& center,
    float stretch_compliance,
    float bend_compliance,
    float break_strain
) {
    solver.clear();
    GeneratedMesh out;
    subdivisions = std::clamp(subdivisions, 1u, 4u);
    radius = std::max(radius, 0.05f);

    const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<Vec3> verts = {
        {-1,  phi, 0}, { 1,  phi, 0}, {-1, -phi, 0}, { 1, -phi, 0},
        { 0, -1,  phi}, { 0,  1,  phi}, { 0, -1, -phi}, { 0,  1, -phi},
        { phi, 0, -1}, { phi, 0,  1}, {-phi, 0, -1}, {-phi, 0,  1}
    };
    for (auto& v : verts) v = v.normalized();

    // Base icosahedron faces (initially CCW; converted to Godot CW outward below)
    std::vector<uint32_t> tris = {
        0,11,5,  0,5,1,   0,1,7,   0,7,10,  0,10,11,
        1,5,9,   5,11,4,  11,10,2, 10,7,6,  7,1,8,
        3,9,4,   3,4,2,   3,2,6,   3,6,8,   3,8,9,
        4,9,5,   2,4,11,  6,2,10,  8,6,7,   9,8,1
    };

    for (uint32_t s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> midpoint_cache;
        midpoint_cache.reserve(tris.size());
        auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
            uint64_t key = edge_id(a, b);
            auto it = midpoint_cache.find(key);
            if (it != midpoint_cache.end()) return it->second;
            uint32_t idx = static_cast<uint32_t>(verts.size());
            verts.push_back((verts[a] + verts[b]).normalized());
            midpoint_cache.emplace(key, idx);
            return idx;
        };

        std::vector<uint32_t> next_tris;
        next_tris.reserve(tris.size() * 4);
        for (size_t t = 0; t < tris.size(); t += 3) {
            uint32_t a = tris[t + 0];
            uint32_t b = tris[t + 1];
            uint32_t c = tris[t + 2];
            uint32_t ab = get_mid(a, b);
            uint32_t bc = get_mid(b, c);
            uint32_t ca = get_mid(c, a);
            next_tris.insert(next_tris.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        tris.swap(next_tris);
    }

    // Ensure Godot 4 CW outward winding on every triangle: (p2 - p0) x (p1 - p0) points outward (+dir)
    for (size_t t = 0; t < tris.size(); t += 3) {
        Vec3 p0 = verts[tris[t + 0]];
        Vec3 p1 = verts[tris[t + 1]];
        Vec3 p2 = verts[tris[t + 2]];
        Vec3 outward = (p2 - p0).cross(p1 - p0);
        if (outward.dot(p0 + p1 + p2) < 0.0f) {
            std::swap(tris[t + 1], tris[t + 2]);
        }
    }

    const uint32_t vcount = static_cast<uint32_t>(verts.size());
    solver.particles().reserve(vcount);
    out.uvs.reserve(vcount * 2);
    constexpr float kInvTwoPi = 1.0f / 6.28318530717958647692f;
    constexpr float kInvPi = 1.0f / 3.14159265358979323846f;
    for (const Vec3& d : verts) {
        solver.particles().add_particle(center + d * radius, 1.0f);
        float u = 0.5f + std::atan2(d.z, d.x) * kInvTwoPi;
        float v = 0.5f - std::asin(std::clamp(d.y, -1.0f, 1.0f)) * kInvPi;
        out.uvs.push_back(u);
        out.uvs.push_back(v);
    }

    struct EdgeAdj { uint32_t v0, v1, opp0, opp1; };
    std::unordered_map<uint64_t, EdgeAdj> edges;
    edges.reserve(tris.size());
    auto reg_edge = [&](uint32_t a, uint32_t b, uint32_t opp) {
        uint64_t k = edge_id(a, b);
        auto it = edges.find(k);
        if (it == edges.end()) {
            edges.emplace(k, EdgeAdj{std::min(a, b), std::max(a, b), opp, UINT32_MAX});
        } else if (it->second.opp1 == UINT32_MAX && it->second.opp0 != opp) {
            it->second.opp1 = opp;
        }
    };

    for (size_t t = 0; t < tris.size(); t += 3) {
        uint32_t a = tris[t + 0], b = tris[t + 1], c = tris[t + 2];
        reg_edge(a, b, c);
        reg_edge(b, c, a);
        reg_edge(c, a, b);
    }

    for (const auto& kv : edges) {
        const EdgeAdj& e = kv.second;
        solver.add_distance_constraint(e.v0, e.v1, stretch_compliance, break_strain);
        if (bend_compliance >= 0.0f && e.opp0 != UINT32_MAX && e.opp1 != UINT32_MAX) {
            solver.add_bending_constraint(e.v0, e.v1, e.opp0, e.opp1, bend_compliance);
        }
    }

    out.indices = std::move(tris);
    solver.set_triangles(out.indices);
    solver.recompute_rest_enclosed_volume();
    solver.build_color_batches();
    return out;
}

GeneratedMesh build_neohookean_tet_box(
    XPBDSolver& solver,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    const Vec3& origin,
    const Vec3& size,
    float youngs_modulus,
    float poisson_ratio,
    float plastic_yield,
    float plastic_rate
) {
    solver.clear();
    GeneratedMesh out;
    nx = std::max(nx, 1u);
    ny = std::max(ny, 1u);
    nz = std::max(nz, 1u);

    const uint32_t vx = nx + 1;
    const uint32_t vy = ny + 1;
    const uint32_t vz = nz + 1;
    const uint32_t vcount = vx * vy * vz;
    solver.particles().reserve(vcount);
    out.uvs.reserve(vcount * 2);

    auto vid = [vx, vy](uint32_t x, uint32_t y, uint32_t z) {
        return (z * vy + y) * vx + x;
    };

    for (uint32_t z = 0; z < vz; ++z) {
        for (uint32_t y = 0; y < vy; ++y) {
            for (uint32_t x = 0; x < vx; ++x) {
                float fx = static_cast<float>(x) / static_cast<float>(nx);
                float fy = static_cast<float>(y) / static_cast<float>(ny);
                float fz = static_cast<float>(z) / static_cast<float>(nz);
                Vec3 p{
                    origin.x + (fx - 0.5f) * size.x,
                    origin.y + fy * size.y,
                    origin.z + (fz - 0.5f) * size.z
                };
                solver.particles().add_particle(p, 1.0f);
                out.uvs.push_back(fx);
                out.uvs.push_back(fy);
            }
        }
    }

    auto add_nh_tet = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        solver.add_neohookean_constraint(a, b, c, d, youngs_modulus, poisson_ratio, plastic_yield, plastic_rate);
    };

    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            for (uint32_t x = 0; x < nx; ++x) {
                uint32_t p000 = vid(x,     y,     z);
                uint32_t p100 = vid(x + 1, y,     z);
                uint32_t p010 = vid(x,     y + 1, z);
                uint32_t p110 = vid(x + 1, y + 1, z);
                uint32_t p001 = vid(x,     y,     z + 1);
                uint32_t p101 = vid(x + 1, y,     z + 1);
                uint32_t p011 = vid(x,     y + 1, z + 1);
                uint32_t p111 = vid(x + 1, y + 1, z + 1);

                if (((x + y + z) & 1u) == 0u) {
                    add_nh_tet(p000, p100, p110, p101);
                    add_nh_tet(p000, p110, p010, p011);
                    add_nh_tet(p000, p001, p101, p011);
                    add_nh_tet(p111, p110, p101, p011);
                    add_nh_tet(p000, p110, p101, p011);
                } else {
                    add_nh_tet(p100, p110, p010, p111);
                    add_nh_tet(p000, p100, p010, p001);
                    add_nh_tet(p100, p101, p001, p111);
                    add_nh_tet(p010, p011, p001, p111);
                    add_nh_tet(p100, p010, p001, p111);
                }
            }
        }
    }

    auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        out.indices.push_back(a); out.indices.push_back(c); out.indices.push_back(b);
        out.indices.push_back(a); out.indices.push_back(d); out.indices.push_back(c);
    };

    for (uint32_t y = 0; y < ny; ++y) {
        for (uint32_t x = 0; x < nx; ++x) {
            emit_quad(vid(x, y, 0), vid(x, y + 1, 0), vid(x + 1, y + 1, 0), vid(x + 1, y, 0));
            emit_quad(vid(x, y, nz), vid(x + 1, y, nz), vid(x + 1, y + 1, nz), vid(x, y + 1, nz));
        }
    }
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t x = 0; x < nx; ++x) {
            emit_quad(vid(x, 0, z), vid(x + 1, 0, z), vid(x + 1, 0, z + 1), vid(x, 0, z + 1));
            emit_quad(vid(x, ny, z), vid(x, ny, z + 1), vid(x + 1, ny, z + 1), vid(x + 1, ny, z));
        }
    }
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            emit_quad(vid(0, y, z), vid(0, y, z + 1), vid(0, y + 1, z + 1), vid(0, y + 1, z));
            emit_quad(vid(nx, y, z), vid(nx, y + 1, z), vid(nx, y + 1, z + 1), vid(nx, y, z + 1));
        }
    }

    solver.set_triangles(out.indices);
    solver.build_color_batches();
    return out;
}

CageEmbedding build_embedded_neohookean_cage(
    XPBDSolver& solver,
    const Vec3* render_vertices,
    uint32_t render_vertex_count,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    float padding,
    float youngs_modulus,
    float poisson_ratio,
    float plastic_yield,
    float plastic_rate
) {
    CageEmbedding emb;
    if (!render_vertices || render_vertex_count == 0) return emb;

    AABB box;
    for (uint32_t i = 0; i < render_vertex_count; ++i) box.expand(render_vertices[i]);
    Vec3 pad{std::max(0.01f, padding), std::max(0.01f, padding), std::max(0.01f, padding)};
    Vec3 min_p = box.min_pt - pad;
    Vec3 max_p = box.max_pt + pad;
    Vec3 sz = max_p - min_p;
    Vec3 origin{(min_p.x + max_p.x) * 0.5f, min_p.y, (min_p.z + max_p.z) * 0.5f};

    build_neohookean_tet_box(
        solver, nx, ny, nz, origin, sz,
        youngs_modulus, poisson_ratio, plastic_yield, plastic_rate
    );

    // Bind each high-res render vertex to the enclosing tetrahedron using exact barycentric coordinates
    const auto& pts = solver.particles();
    const auto& tets = solver.neohookean_constraints();
    emb.bindings.resize(render_vertex_count);

    for (uint32_t rv = 0; rv < render_vertex_count; ++rv) {
        const Vec3 p = render_vertices[rv];
        float best_err = 1e30f;
        CageBinding best;

        for (const auto& nh : tets) {
            Vec3 p0 = pts.get_pos(nh.i0);
            Vec3 d = p - p0;
            const float* Q = nh.inv_dm;
            // b = D_m^{-1} * (p - p0)
            float w1 = Q[0] * d.x + Q[3] * d.y + Q[6] * d.z;
            float w2 = Q[1] * d.x + Q[4] * d.y + Q[7] * d.z;
            float w3 = Q[2] * d.x + Q[5] * d.y + Q[8] * d.z;
            float w0 = 1.0f - (w1 + w2 + w3);

            float min_w = std::min(std::min(w0, w1), std::min(w2, w3));
            float max_w = std::max(std::max(w0, w1), std::max(w2, w3));
            float err = std::max(0.0f, -min_w) + std::max(0.0f, max_w - 1.0f);
            if (err < best_err) {
                best_err = err;
                best.tet_v[0] = nh.i0; best.tet_v[1] = nh.i1;
                best.tet_v[2] = nh.i2; best.tet_v[3] = nh.i3;
                best.w[0] = w0; best.w[1] = w1; best.w[2] = w2; best.w[3] = w3;
                if (err <= 1e-5f) break;
            }
        }
        emb.bindings[rv] = best;
    }

    return emb;
}

void evaluate_cage_embedding(
    const CageEmbedding& embedding,
    const ParticleSystemSoA& cage_particles,
    ParticleSystemSoA& out_render_particles,
    JobSystem* jobs
) {
    const uint32_t n = static_cast<uint32_t>(embedding.bindings.size());
    if (n == 0 || cage_particles.count == 0) return;
    if (out_render_particles.count != n) {
        out_render_particles.resize(n);
    }

    const float* __restrict cx = cage_particles.pos_x.data();
    const float* __restrict cy = cage_particles.pos_y.data();
    const float* __restrict cz = cage_particles.pos_z.data();
    float* __restrict ox = out_render_particles.pos_x.data();
    float* __restrict oy = out_render_particles.pos_y.data();
    float* __restrict oz = out_render_particles.pos_z.data();
    const CageBinding* bindings = embedding.bindings.data();

    auto eval_range = [=](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const CageBinding& b = bindings[i];
            const uint32_t v0 = b.tet_v[0], v1 = b.tet_v[1], v2 = b.tet_v[2], v3 = b.tet_v[3];
            ox[i] = cx[v0] * b.w[0] + cx[v1] * b.w[1] + cx[v2] * b.w[2] + cx[v3] * b.w[3];
            oy[i] = cy[v0] * b.w[0] + cy[v1] * b.w[1] + cy[v2] * b.w[2] + cy[v3] * b.w[3];
            oz[i] = cz[v0] * b.w[0] + cz[v1] * b.w[1] + cz[v2] * b.w[2] + cz[v3] * b.w[3];
        }
    };

    if (jobs && n >= 2048) {
        jobs->parallel_for(n, 1024, eval_range);
    } else {
        eval_range(0, n);
    }
}

} // namespace xpbd
