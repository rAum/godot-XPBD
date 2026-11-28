#include "core/debris_pool.hpp"
#include "core/job_system.hpp"
#include "core/structural_destruction.hpp"
#include "core/voronoi_fracture.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace xpbd;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void test_3d_voronoi_volume_conservation_and_dual_faces() {
    ConvexPolyhedron box = make_convex_box({1.0f, 0.5f, 0.25f}); // volume = 2 * 1 * 0.5 = 1.0 m^3
    VoronoiFractureResult vf = fracture_convex_voronoi(box, 16, FracturePattern::ISOTROPIC, 42u);

    CHECK(vf.cells.size() >= 12u);
    CHECK(vf.bonds.size() >= 14u);

    float vol_sum = 0.0f;
    uint32_t interior_faces = 0;
    uint32_t exterior_faces = 0;
    for (const auto& cell : vf.cells) {
        CHECK(cell.volume > 0.0f);
        CHECK(cell.unique_verts.size() >= 4u);
        vol_sum += cell.volume;
        for (const auto& f : cell.faces) {
            if (f.is_interior) ++interior_faces;
            else ++exterior_faces;
        }
    }
    // Exact half-space Voronoi clipping must conserve 100% of original solid volume!
    CHECK(std::abs(vol_sum - 1.0f) < 0.02f);
    CHECK(interior_faces > 20u);
    CHECK(exterior_faces > 10u);

    std::printf("[PASS] test_3d_voronoi_volume_conservation_and_dual_faces (cells=%zu, bonds=%zu, vol=%.4f/1.0000, ext=%u, int=%u)\n",
                vf.cells.size(), vf.bonds.size(), vol_sum, exterior_faces, interior_faces);
}

static void test_wooden_barrel_voronoi_and_visual_riders() {
    StructuralDestructionSolver solver;
    solver.build_wooden_barrel({0, 0, 0}, 0.36f, 0.96f, 14);

    CHECK(solver.is_intact());
    uint32_t visual_riders = 0;
    uint32_t physical_chunks = 0;
    for (const auto& ch : solver.chunks()) {
        CHECK(!ch.geometry.faces.empty());
        if (ch.role == ChunkRole::VISUAL_ONLY) ++visual_riders;
        else ++physical_chunks;
    }
    CHECK(visual_riders == 20u);  // 2 forged-iron bands x 10 segments
    CHECK(physical_chunks >= 10u);
    CHECK(solver.islands().empty());

    // Build single-draw-call unified Voronoi mesh & GPU palette texture
    std::vector<PackedChunkVertex> verts;
    std::vector<uint32_t> indices;
    solver.build_unified_chunk_mesh(verts, indices);
    CHECK(verts.size() > 200u);
    CHECK(indices.size() >= verts.size());

    std::vector<float> palette(solver.chunks().size() * 16u, 0.0f);
    solver.pack_transform_palette_rgba32f(palette.data());
    for (float v : palette) CHECK(std::isfinite(v));

    uint32_t broken = solver.apply_blast({0.0f, 0.48f, 0.0f}, 0.95f, 8.5f, 2.2f);
    CHECK(broken >= 8u);
    CHECK(!solver.is_intact());

    std::vector<DebrisSpawnRequest> debris;
    solver.drain_debris_requests(debris);
    CHECK(debris.size() >= 30u);

    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }

    uint32_t alive_islands = 0;
    for (const auto& isl : solver.islands()) {
        if (!isl.alive) continue;
        ++alive_islands;
        CHECK(isl.pos.is_finite());
        CHECK(isl.rot.is_finite());
        CHECK(isl.pos.y >= -0.25f);
    }
    CHECK(alive_islands >= 4u);

    std::printf("[PASS] test_wooden_barrel_voronoi_and_visual_riders (broken=%u, islands=%u, visual_debris=%zu, verts=%zu)\n",
                broken, alive_islands, debris.size(), verts.size());
}

static void test_wooden_crate_convex_raycast_and_collider_impact() {
    StructuralDestructionSolver solver;
    solver.build_wooden_crate({0, 0, 0}, {0.95f, 0.95f, 0.95f});
    CHECK(solver.is_intact());

    RaycastChunkHit hit = solver.raycast({0.0f, 0.5f, 4.0f}, {0.0f, 0.0f, -1.0f}, 20.0f);
    CHECK(hit.hit);
    CHECK(hit.distance > 3.0f && hit.distance < 4.0f);
    CHECK(hit.normal.z > 0.7f);

    Collider cannonball;
    cannonball.type = ColliderType::SPHERE;
    cannonball.pos_a = {0.0f, 0.5f, 0.35f};
    cannonball.radius = 0.28f;
    cannonball.velocity = {0.0f, 0.0f, -13.0f};
    cannonball.body_instance_id = 42u;
    solver.set_colliders({cannonball});

    std::vector<ColliderImpulseFeedback> fb;
    uint32_t broken = solver.process_dynamic_collider_impacts(4.5f, &fb);
    CHECK(broken >= 3u);
    CHECK(!solver.is_intact());
    CHECK(!fb.empty());

    std::printf("[PASS] test_wooden_crate_convex_raycast_and_collider_impact (ray_dist=%.2f, impact_broken=%u, feedback=%zu)\n",
                hit.distance, broken, fb.size());
}

static void test_voronoi_brick_wall_partial_breach() {
    StructuralDestructionSolver solver;
    solver.build_brick_wall({0, 0, 0}, 8, 6, 0.55f, 0.28f, 0.26f);

    // 6-DOF equilibrium must keep intact Voronoi masonry wall stable!
    CHECK(solver.stats().overloaded_bonds == 0u);

    // Punch organic irregular breach hole through center of wall
    uint32_t broken = solver.apply_blast({0.0f, 0.85f, 0.0f}, 0.95f, 7.5f, 2.2f);
    CHECK(broken > 0u);

    for (int f = 0; f < 60; ++f) {
        solver.step(1.0f / 60.0f);
    }

    uint32_t still_static = 0;
    uint32_t dynamic_or_demoted = 0;
    for (const auto& ch : solver.chunks()) {
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) ++dynamic_or_demoted;
        else ++still_static;
    }
    CHECK(still_static >= 10u);
    CHECK(dynamic_or_demoted >= 3u);

    std::printf("[PASS] test_voronoi_brick_wall_partial_breach (static=%u, breached=%u, islands=%zu)\n",
                still_static, dynamic_or_demoted, solver.islands().size());
}

static void test_two_story_voronoi_building_6dof_collapse_and_rebar() {
    StructuralDestructionSolver solver;
    solver.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

    CHECK(solver.is_intact());
    CHECK(solver.chunks().size() >= 150u); // High-res Voronoi architectural building!
    CHECK(solver.stats().overloaded_bonds == 0u);
    CHECK(solver.islands().empty());

    for (int f = 0; f < 10; ++f) solver.step(1.0f / 60.0f);
    CHECK(solver.islands().empty());

    // Knock out 3 ground-floor concrete corner columns -> triggers 6-DOF collapse + rebar + glass shatter!
    solver.apply_blast({-2.36f, 1.1f, -1.96f}, 1.75f, 7.5f, 2.8f);
    solver.apply_blast({ 2.36f, 1.1f, -1.96f}, 1.75f, 7.5f, 2.8f);
    solver.apply_blast({-2.36f, 1.1f,  1.96f}, 1.75f, 7.5f, 2.8f);

    std::vector<DebrisSpawnRequest> total_debris;
    std::vector<DestructionEvent> total_events;

    for (int f = 0; f < 150; ++f) {
        solver.step(1.0f / 60.0f);
        solver.drain_debris_requests(total_debris);
        solver.drain_events(total_events);
        // Critical realism check: heavy building upper-floor islands must NEVER pop upward above roof height!
        for (const auto& isl : solver.islands()) {
            if (!isl.alive || isl.mass < 2500.0f) continue;
            CHECK(isl.pos.y <= 5.6f);
            CHECK(isl.vel.y <= 2.2f);
        }
    }

    CHECK(!solver.is_intact());
    CHECK(solver.stats().broken_bonds >= 40u);
    CHECK(!solver.islands().empty());
    CHECK(solver.rebar_stubs().size() >= 6u); // Exposed bent steel rebar rods spawned!
    CHECK(total_debris.size() >= 120u);

    for (const auto& isl : solver.islands()) {
        if (!isl.alive) continue;
        CHECK(isl.pos.is_finite());
        CHECK(isl.rot.is_finite());
    }

    std::printf("[PASS] test_two_story_voronoi_building_6dof_collapse_and_rebar (chunks=%zu, broken=%u, islands=%zu, rebar=%zu, visual_debris=%zu)\n",
                solver.chunks().size(), solver.stats().broken_bonds, solver.islands().size(),
                solver.rebar_stubs().size(), total_debris.size());
}

static void test_steamdeck_budget_overflow_spillover() {
    StructuralDestructionSolver solver;
    solver.config().max_active_physical_islands = 6;
    solver.build_brick_wall({0, 0, 0}, 10, 6, 0.50f, 0.26f, 0.24f);

    solver.apply_blast({0.0f, 0.8f, 0.0f}, 3.2f, 11.0f, 2.5f);
    solver.step(1.0f / 60.0f);

    std::vector<DebrisSpawnRequest> debris;
    solver.drain_debris_requests(debris);

    CHECK(solver.stats().demoted_visual_chunks > 6u);
    CHECK(debris.size() > 50u);

    std::printf("[PASS] test_steamdeck_budget_overflow_spillover (active_islands=%u, demoted_to_visual=%u, debris_reqs=%zu)\n",
                solver.stats().active_physical_islands, solver.stats().demoted_visual_chunks, debris.size());
}

static void test_debris_pool_ring_buffer_and_lifecycle() {
    JobSystem jobs(2);
    DebrisPoolSolver pool(&jobs);
    pool.init(128);

    for (int i = 0; i < 160; ++i) {
        DebrisSpawnRequest req;
        req.pos = {0.0f, 1.5f + 0.01f * i, 0.0f};
        req.vel = {1.5f, 2.0f, -1.0f};
        req.ang_vel = {6.0f, -4.0f, 3.0f};
        req.scale = {0.12f, 0.08f, 0.16f};
        req.lifetime = 0.6f;
        pool.spawn(req);
    }

    std::vector<DebrisPoolSolver::SlotUpdate> gpu_updates;
    pool.drain_gpu_spawn_updates(gpu_updates);
    CHECK(gpu_updates.size() == 160u);

    for (int f = 0; f < 20; ++f) pool.step(1.0f / 60.0f);
    CHECK(pool.stats().active_count == 128u);

    for (int f = 0; f < 40; ++f) pool.step(1.0f / 60.0f);
    CHECK(pool.stats().active_count == 0u);

    std::printf("[PASS] test_debris_pool_ring_buffer_and_lifecycle (capacity=%u, spawned=%llu)\n",
                pool.capacity(), static_cast<unsigned long long>(pool.stats().total_spawned));
}

int main() {
    test_3d_voronoi_volume_conservation_and_dual_faces();
    test_wooden_barrel_voronoi_and_visual_riders();
    test_wooden_crate_convex_raycast_and_collider_impact();
    test_voronoi_brick_wall_partial_breach();
    test_two_story_voronoi_building_6dof_collapse_and_rebar();
    test_steamdeck_budget_overflow_spillover();
    test_debris_pool_ring_buffer_and_lifecycle();
    std::printf("ALL SOTA STRUCTURAL DESTRUCTION TESTS PASSED!\n");
    return 0;
}
