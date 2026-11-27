#include "core/graph_coloring.hpp"
#include "core/job_system.hpp"
#include "core/mesh_generators.hpp"
#include "core/pbf_fluid_solver.hpp"
#include "core/spatial_hash.hpp"
#include "core/vertex_packer.hpp"
#include "core/xpbd_solver.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

using namespace xpbd;

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_failures++;                                                           \
        }                                                                           \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                                                \
    do {                                                                                           \
        double _va = (a), _vb = (b);                                                               \
        if (std::abs(_va - _vb) > (tol)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.6f, expected %.6f, tol %.6f)\n",          \
                         __FILE__, __LINE__, (msg), _va, _vb, (double)(tol));                      \
            g_failures++;                                                                          \
        }                                                                                          \
    } while (0)

static Vec3 decode_oct_u16(uint16_t ux, uint16_t uy) {
    float ox = static_cast<float>(ux) / 65535.0f;
    float oy = static_cast<float>(uy) / 65535.0f;
    float fx = ox * 2.0f - 1.0f;
    float fy = oy * 2.0f - 1.0f;
    Vec3 n{fx, fy, 1.0f - std::abs(fx) - std::abs(fy)};
    float t = std::clamp(-n.z, 0.0f, 1.0f);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return n.normalized();
}

static void test_graph_coloring_disjointness() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    build_cloth_grid(solver, 24, 24, 2.0f, 2.0f, {0, 2, 0}, true, true, false, 0.0001f, 0.01f);

    // Every distance batch MUST have zero shared particles (guarantees race-free parallel Gauss-Seidel!)
    for (const auto& batch : solver.distance_batches()) {
        std::unordered_set<uint32_t> used;
        for (uint32_t k = 0; k < batch.count; ++k) {
            const auto& c = solver.distance_constraints()[batch.offset + k];
            EXPECT_TRUE(used.insert(c.i0).second, "Duplicate particle i0 in same distance color batch");
            EXPECT_TRUE(used.insert(c.i1).second, "Duplicate particle i1 in same distance color batch");
        }
    }
    EXPECT_TRUE(solver.distance_batches().size() <= 16, "Cloth grid distance batches should stay compact");

    // Fast opposite-edge bending (Steam Deck default) writes only (i2, i3), cutting batches ~3x!
    for (const auto& batch : solver.bending_batches()) {
        std::unordered_set<uint32_t> used;
        for (uint32_t k = 0; k < batch.count; ++k) {
            const auto& b = solver.bending_constraints()[batch.offset + k];
            EXPECT_TRUE(used.insert(b.i2).second, "Duplicate particle i2 in opposite-edge bending batch");
            EXPECT_TRUE(used.insert(b.i3).second, "Duplicate particle i3 in opposite-edge bending batch");
        }
    }
    EXPECT_TRUE(solver.bending_batches().size() <= 10, "Opposite-edge bending coloring stays ultra-compact");

    // Also verify full 4-vertex coloring when dihedral bending is enabled
    solver.config().use_dihedral_bending = true;
    solver.build_color_batches();
    for (const auto& batch : solver.bending_batches()) {
        std::unordered_set<uint32_t> used;
        for (uint32_t k = 0; k < batch.count; ++k) {
            const auto& b = solver.bending_constraints()[batch.offset + k];
            EXPECT_TRUE(used.insert(b.i0).second, "Duplicate particle i0 in dihedral bending batch");
            EXPECT_TRUE(used.insert(b.i1).second, "Duplicate particle i1 in dihedral bending batch");
            EXPECT_TRUE(used.insert(b.i2).second, "Duplicate particle i2 in dihedral bending batch");
            EXPECT_TRUE(used.insert(b.i3).second, "Duplicate particle i3 in dihedral bending batch");
        }
    }
    std::printf("[PASS] test_graph_coloring_disjointness (%zu dist batches, %zu dihedral bend batches)\n",
                solver.distance_batches().size(), solver.bending_batches().size());
}

static void test_distance_constraint_convergence_and_rope() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 8;
    solver.config().iterations = 1;
    build_rope_chain(solver, 16, {0, 4, 0}, {3.2f, 4, 0}, true, false, 0.0f, 0.01f);

    float min_end_y = 100.0f;
    for (int f = 0; f < 180; ++f) {
        solver.step(1.0f / 60.0f);
        min_end_y = std::min(min_end_y, solver.particles().get_pos(16).y);
    }

    // Check pinned start stayed exact and total rope length stays very close to rest length (3.2m)
    Vec3 p0 = solver.particles().get_pos(0);
    EXPECT_NEAR(p0.x, 0.0f, 1e-4f, "Pinned start X unchanged");
    EXPECT_NEAR(p0.y, 4.0f, 1e-4f, "Pinned start Y unchanged");

    float total_len = 0.0f;
    for (uint32_t i = 0; i < 16; ++i) {
        total_len += (solver.particles().get_pos(i + 1) - solver.particles().get_pos(i)).length();
    }
    EXPECT_NEAR(total_len, 3.2f, 0.08f, "Inextensible XPBD rope preserves length under gravity");
    EXPECT_TRUE(min_end_y < 1.2f, "Free end of rope swings down near full 3.2m drop under gravity");
    std::printf("[PASS] test_distance_constraint_convergence_and_rope (len=%.4fm, min_y=%.3fm)\n", total_len, min_end_y);
}

static void test_colliders_and_tearing() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().enable_tearing = true;
    solver.config().particle_radius = 0.02f;

    build_cloth_grid(solver, 12, 12, 2.0f, 2.0f, {0, 3.0f, 0}, false, false, false, 0.0001f, 0.01f, 0.35f);

    Collider floor_plane;
    floor_plane.type = ColliderType::PLANE;
    floor_plane.pos_a = {0, 1, 0};
    floor_plane.radius = 0.0f;
    floor_plane.friction = 0.4f;

    Collider sphere;
    sphere.type = ColliderType::SPHERE;
    sphere.pos_a = {0, 1.0f, 0};
    sphere.radius = 0.6f;
    solver.set_colliders({floor_plane, sphere});

    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }

    for (uint32_t i = 0; i < solver.particles().count; ++i) {
        Vec3 p = solver.particles().get_pos(i);
        EXPECT_TRUE(p.y >= -0.01f, "Cloth particle must not penetrate floor plane");
        float d_sphere = (p - sphere.pos_a).length();
        EXPECT_TRUE(d_sphere >= sphere.radius - 0.01f, "Cloth particle must not penetrate sphere collider");
    }

    // Now test interactive sphere tearing + degenerate index packing
    uint32_t torn = solver.tear_constraints_in_sphere({0, 1.6f, 0}, 0.8f);
    EXPECT_TRUE(torn > 0, "Sphere tear should break constraints");
    EXPECT_TRUE(solver.consume_topology_dirty(), "Topology dirty flag should be set after tear");

    std::vector<uint8_t> idx_bytes(solver.triangles().size() * sizeof(uint32_t));
    pack_active_index_buffer(solver.triangles(), solver.triangle_active(), false, idx_bytes.data());
    uint32_t degenerate_tris = 0;
    const auto* idx32 = reinterpret_cast<const uint32_t*>(idx_bytes.data());
    for (size_t t = 0; t < solver.triangles().size() / 3; ++t) {
        if (idx32[t * 3] == 0 && idx32[t * 3 + 1] == 0 && idx32[t * 3 + 2] == 0) degenerate_tris++;
    }
    EXPECT_TRUE(degenerate_tris > 0, "Broken triangles should pack as degenerate (0,0,0) in index buffer");
    std::printf("[PASS] test_colliders_and_tearing (torn=%u, pruned_tris=%u)\n", torn, degenerate_tris);
}

static void test_destructible_tet_volume() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().iterations = 2;
    solver.config().enable_tearing = true;

    build_destructible_tet_box(solver, 3, 3, 3, {0, 1.5f, 0}, {1.0f, 1.0f, 1.0f}, 0.0005f, 0.0002f, 0.4f);

    Collider floor_plane;
    floor_plane.type = ColliderType::PLANE;
    floor_plane.pos_a = {0, 1, 0};
    floor_plane.radius = 0.0f;
    solver.set_colliders({floor_plane});

    for (int f = 0; f < 60; ++f) {
        solver.step(1.0f / 60.0f);
    }

    AABB box = solver.compute_aabb();
    float height = box.max_pt.y - box.min_pt.y;
    EXPECT_TRUE(height > 0.65f && height < 1.35f, "Tetrahedral volume constraints prevent box collapse on floor");

    // Verify Godot CW front-face winding produces strictly outward smooth normals on top face
    AlignedVector<float> nx, ny, nz;
    compute_smooth_normals(solver.particles(), solver.triangles(), solver.triangle_active(), nx, ny, nz, &jobs);
    uint32_t top_center = (1u * 4u + 3u) * 4u + 1u; // (x=1, y=3, z=1) on top face
    EXPECT_TRUE(ny[top_center] > 0.7f, "Top face smooth normal points strictly outward (+Y) for Godot CW winding");

    uint32_t blasted = solver.tear_constraints_in_sphere({0, 0.5f, 0}, 0.5f);
    EXPECT_TRUE(blasted > 0, "Blast breaks tetrahedral box constraints");
    std::printf("[PASS] test_destructible_tet_volume (settled height=%.3fm, blasted=%u)\n", height, blasted);
}

static void test_spatial_hash_and_pbf_fluid() {
    JobSystem jobs(4);
    PBFFluidSolver fluid(&jobs);
    fluid.config().substeps = 2;
    fluid.config().solver_iterations = 3;
    fluid.config().smoothing_radius = 0.16f;
    fluid.config().bounds_min = {-1.0f, 0.0f, -1.0f};
    fluid.config().bounds_max = {1.0f, 2.0f, 1.0f};
    fluid.init_dam_break(8, 8, 8, {-0.8f, 0.1f, -0.4f}, 0.08f);

    EXPECT_TRUE(fluid.particles().count == 512, "Dam break creates 8x8x8 = 512 particles");

    for (int f = 0; f < 45; ++f) {
        fluid.step(1.0f / 60.0f);
    }

    bool all_finite = true;
    bool all_in_bounds = true;
    float max_x = -10.0f;
    for (uint32_t i = 0; i < fluid.particles().count; ++i) {
        Vec3 p = fluid.particles().get_pos(i);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) all_finite = false;
        if (p.x < -1.001f || p.x > 1.001f || p.y < -0.001f || p.y > 2.001f || p.z < -1.001f || p.z > 1.001f) {
            all_in_bounds = false;
        }
        max_x = std::max(max_x, p.x);
    }
    EXPECT_TRUE(all_finite, "All PBF fluid particle positions remain finite");
    EXPECT_TRUE(all_in_bounds, "All PBF fluid particles stay inside container bounds");
    EXPECT_TRUE(max_x > -0.1f, "Dam break spreads horizontally across tank");

    std::vector<float> mm(fluid.particles().count * 16);
    fluid.pack_multimesh_buffer(mm.data(), 0.04f, true);
    EXPECT_NEAR(mm[0], 0.04f, 1e-6f, "MultiMesh scale packed correctly");
    std::printf("[PASS] test_spatial_hash_and_pbf_fluid (spread max_x=%.3fm)\n", max_x);
}

static void test_octahedral_normal_and_vertex_packing() {
    const Vec3 dirs[] = {
        {0, 1, 0}, {0, -1, 0}, {1, 0, 0}, {-1, 0, 0},
        {0, 0, 1}, {0, 0, -1},
        Vec3{0.35f, 0.72f, -0.60f}.normalized(),
        Vec3{-0.55f, -0.45f, -0.70f}.normalized()
    };
    for (const Vec3& d : dirs) {
        uint16_t ux = 0, uy = 0;
        encode_octahedral_normal_u16(d.x, d.y, d.z, ux, uy);
        Vec3 dec = decode_oct_u16(ux, uy);
        float dot = d.dot(dec);
        EXPECT_TRUE(dot > 0.9999f, "Godot 4 octahedral uint16 normal encode/decode roundtrip accurate");
    }

    // Test Godot 4 split vertex_data buffer packing
    ParticleSystemSoA pts;
    pts.add_particle({1.25f, 2.5f, -3.75f}, 1.0f);
    pts.add_particle({-0.5f, 0.0f, 4.0f}, 1.0f);

    AlignedVector<float> nx{0.0f, 1.0f}, ny{1.0f, 0.0f}, nz{0.0f, 0.0f};
    MeshVertexLayout layout;
    layout.vertex_count = 2;
    layout.vertex_stride = 12;
    layout.normal_tangent_stride = 4;
    layout.pos_offset = 0;
    layout.normal_offset = 24;
    layout.total_vertex_bytes = 32;
    layout.normal_is_octahedral_u16 = true;

    std::vector<uint8_t> buf(32, 0);
    pack_rendering_server_vertex_buffer(pts, nx, ny, nz, layout, buf.data());

    float p0[3];
    std::memcpy(p0, buf.data(), 12);
    EXPECT_NEAR(p0[0], 1.25f, 1e-6f, "Packed pos0.x");
    EXPECT_NEAR(p0[1], 2.5f, 1e-6f, "Packed pos0.y");
    EXPECT_NEAR(p0[2], -3.75f, 1e-6f, "Packed pos0.z");

    uint16_t n0[2];
    std::memcpy(n0, buf.data() + 24, 4);
    Vec3 dec0 = decode_oct_u16(n0[0], n0[1]);
    EXPECT_TRUE(dec0.dot({0, 1, 0}) > 0.9999f, "Packed normal0 matches (0,1,0)");

    std::printf("[PASS] test_octahedral_normal_and_vertex_packing\n");
}

int main() {
    std::printf("=== Running XPBD Core Unit Tests ===\n");
    test_graph_coloring_disjointness();
    test_distance_constraint_convergence_and_rope();
    test_colliders_and_tearing();
    test_destructible_tet_volume();
    test_spatial_hash_and_pbf_fluid();
    test_octahedral_normal_and_vertex_packing();

    if (g_failures == 0) {
        std::printf("\nALL TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d TEST(S) FAILED!\n", g_failures);
    return 1;
}
