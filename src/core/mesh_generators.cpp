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

} // namespace xpbd
