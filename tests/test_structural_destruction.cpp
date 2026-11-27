#include "core/debris_pool.hpp"
#include "core/job_system.hpp"
#include "core/structural_destruction.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace xpbd;

// Always-active assertion macro (never stripped by Release -DNDEBUG builds!)
#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static void test_wooden_barrel_physical_and_visual_riders() {
    StructuralDestructionSolver solver;
    solver.build_wooden_barrel({0, 0, 0}, 0.36f, 0.96f, 10);

    CHECK(solver.is_intact());
    uint32_t visual_riders = 0;
    uint32_t physical_chunks = 0;
    for (const auto& ch : solver.chunks()) {
        if (ch.role == ChunkRole::VISUAL_ONLY) ++visual_riders;
        else ++physical_chunks;
    }
    CHECK(visual_riders == 20u);  // 10 staves x 2 visual-only iron hoops
    CHECK(physical_chunks == 14u); // 10 physical staves + 2 bottom + 2 top lids
    CHECK(solver.islands().empty());

    // Blast center of barrel -> physical staves/lids fly out as rigid islands + hoops/splinters become Layer-2 visual debris!
    uint32_t broken = solver.apply_blast({0.0f, 0.48f, 0.0f}, 0.85f, 8.5f, 2.0f);
    CHECK(broken >= 8u);
    CHECK(!solver.is_intact());

    std::vector<DebrisSpawnRequest> debris;
    solver.drain_debris_requests(debris);
    CHECK(debris.size() >= 30u); // Bond-break wood splinters + visual-only iron hoops

    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }

    // Physical barrel staves & top lid must detach into real rigid islands and stay finite above ground
    uint32_t alive_islands = 0;
    for (const auto& isl : solver.islands()) {
        if (!isl.alive) continue;
        ++alive_islands;
        CHECK(isl.pos.is_finite());
        CHECK(isl.rot.is_finite());
        CHECK(isl.pos.y >= -0.25f);
    }
    CHECK(alive_islands >= 4u);

    // Verify MultiMesh packing produces finite floats
    std::vector<float> mm(solver.chunks().size() * 16u, 0.0f);
    solver.pack_multimesh_buffer(mm.data(), true, true);
    for (float v : mm) CHECK(std::isfinite(v));

    std::printf("[PASS] test_wooden_barrel_physical_and_visual_riders (broken=%u, physical_islands=%u, visual_debris=%zu)\n",
                broken, alive_islands, debris.size());
}

static void test_brick_wall_partial_breach() {
    StructuralDestructionSolver solver;
    solver.build_brick_wall({0, 0, 0}, 8, 6, 0.55f, 0.28f, 0.26f);

    // Intact wall must be structurally stable under 1G
    CHECK(solver.stats().overloaded_bonds == 0u);

    // Punch a localized hole through the center of the wall
    uint32_t broken = solver.apply_blast({0.0f, 0.85f, 0.0f}, 0.85f, 7.0f, 1.9f);
    CHECK(broken > 0u);

    for (int f = 0; f < 60; ++f) {
        solver.step(1.0f / 60.0f);
    }

    // Both intact grounded portions AND detached physical bricks must coexist (partial destruction!)
    uint32_t still_static = 0;
    uint32_t dynamic_or_demoted = 0;
    for (const auto& ch : solver.chunks()) {
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) ++dynamic_or_demoted;
        else ++still_static;
    }
    CHECK(still_static >= 15u);
    CHECK(dynamic_or_demoted >= 3u);

    std::printf("[PASS] test_brick_wall_partial_breach (static=%u, breached=%u, islands=%zu)\n",
                still_static, dynamic_or_demoted, solver.islands().size());
}

static void test_two_story_building_structural_load_collapse() {
    StructuralDestructionSolver solver;
    solver.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

    // Intact 2-story building must be structurally sound under 1G!
    CHECK(solver.is_intact());
    CHECK(solver.stats().overloaded_bonds == 0u);
    CHECK(solver.islands().empty());

    for (int f = 0; f < 10; ++f) solver.step(1.0f / 60.0f);
    CHECK(solver.islands().empty());

    // Knock out 3 of the 4 ground-floor corner columns to overload the upper floors
    solver.apply_blast({-2.36f, 1.1f, -1.96f}, 1.5f, 6.0f, 2.4f);
    solver.apply_blast({ 2.36f, 1.1f, -1.96f}, 1.5f, 6.0f, 2.4f);
    solver.apply_blast({-2.36f, 1.1f,  1.96f}, 1.5f, 6.0f, 2.4f);

    std::vector<DebrisSpawnRequest> total_debris;
    std::vector<DestructionEvent> total_events;

    for (int f = 0; f < 150; ++f) {
        solver.step(1.0f / 60.0f);
        solver.drain_debris_requests(total_debris);
        solver.drain_events(total_events);
    }

    CHECK(!solver.is_intact());
    CHECK(solver.stats().broken_bonds >= 20u);
    CHECK(!solver.islands().empty());
    CHECK(total_debris.size() >= 80u);

    // Check two-way collider export works for active islands
    std::vector<Collider> active_cols;
    solver.export_active_colliders(active_cols);
    for (const auto& c : active_cols) {
        CHECK(c.pos_a.is_finite());
    }

    for (const auto& isl : solver.islands()) {
        if (!isl.alive) continue;
        CHECK(isl.pos.is_finite());
        CHECK(isl.rot.is_finite());
    }

    std::printf("[PASS] test_two_story_building_structural_load_collapse (broken_bonds=%u, islands=%zu, visual_debris=%zu, events=%zu)\n",
                solver.stats().broken_bonds, solver.islands().size(), total_debris.size(), total_events.size());
}

static void test_steamdeck_budget_overflow_spillover() {
    StructuralDestructionSolver solver;
    solver.config().max_active_physical_islands = 6; // Tight cap to verify overflow spillover!
    solver.build_brick_wall({0, 0, 0}, 10, 6, 0.50f, 0.26f, 0.24f);

    // Massive blast shattering most of the wall at once
    solver.apply_blast({0.0f, 0.8f, 0.0f}, 3.2f, 11.0f, 2.4f);
    solver.step(1.0f / 60.0f);

    std::vector<DebrisSpawnRequest> debris;
    solver.drain_debris_requests(debris);

    // Physical islands stay capped while excess chunks spill cleanly into Layer-2 visual debris!
    CHECK(solver.stats().active_physical_islands <= 12u); // Structural priority allowed, non-structural spilled
    CHECK(solver.stats().demoted_visual_chunks > 10u);
    CHECK(debris.size() > 50u);

    std::printf("[PASS] test_steamdeck_budget_overflow_spillover (active_islands=%u, demoted_to_visual=%u, debris_reqs=%zu)\n",
                solver.stats().active_physical_islands, solver.stats().demoted_visual_chunks, debris.size());
}

static void test_debris_pool_ring_buffer_and_lifecycle() {
    JobSystem jobs(2);
    DebrisPoolSolver pool(&jobs);
    pool.init(128);

    // Spawn 160 items into 128-slot ring buffer (tests wraparound!)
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

    // Step 20 frames -> active and bouncing on ground_y = 0
    for (int f = 0; f < 20; ++f) pool.step(1.0f / 60.0f);
    CHECK(pool.stats().active_count == 128u);

    std::vector<float> mm(pool.capacity() * 16u, 0.0f);
    pool.pack_multimesh_buffer(mm.data(), true);
    for (float v : mm) CHECK(std::isfinite(v));

    // Step past lifetime -> all slots expire cleanly
    for (int f = 0; f < 40; ++f) pool.step(1.0f / 60.0f);
    CHECK(pool.stats().active_count == 0u);

    std::printf("[PASS] test_debris_pool_ring_buffer_and_lifecycle (capacity=%u, spawned=%llu)\n",
                pool.capacity(), static_cast<unsigned long long>(pool.stats().total_spawned));
}

static void test_wooden_crate_raycast_and_collider_impact() {
    StructuralDestructionSolver solver;
    solver.build_wooden_crate({0, 0, 0}, {0.95f, 0.95f, 0.95f});
    CHECK(solver.is_intact());

    // Exact 3D OBB raycast straight at the crate front face
    RaycastChunkHit hit = solver.raycast({0.0f, 0.5f, 4.0f}, {0.0f, 0.0f, -1.0f}, 20.0f);
    CHECK(hit.hit);
    CHECK(hit.distance > 3.0f && hit.distance < 4.0f);
    CHECK(hit.normal.z > 0.8f);

    // Fast moving sphere collider (e.g. cannonball) smashing into the intact crate
    Collider cannonball;
    cannonball.type = ColliderType::SPHERE;
    cannonball.pos_a = {0.0f, 0.5f, 0.40f};
    cannonball.radius = 0.25f;
    cannonball.velocity = {0.0f, 0.0f, -12.0f};
    cannonball.body_instance_id = 42u;
    solver.set_colliders({cannonball});

    std::vector<ColliderImpulseFeedback> fb;
    uint32_t broken = solver.process_dynamic_collider_impacts(4.5f, &fb);
    CHECK(broken >= 3u);
    CHECK(!solver.is_intact());
    CHECK(!fb.empty());

    std::printf("[PASS] test_wooden_crate_raycast_and_collider_impact (ray_dist=%.2f, impact_broken=%u, feedback=%zu)\n",
                hit.distance, broken, fb.size());
}

int main() {
    test_wooden_barrel_physical_and_visual_riders();
    test_wooden_crate_raycast_and_collider_impact();
    test_brick_wall_partial_breach();
    test_two_story_building_structural_load_collapse();
    test_steamdeck_budget_overflow_spillover();
    test_debris_pool_ring_buffer_and_lifecycle();
    std::printf("ALL STRUCTURAL DESTRUCTION TESTS PASSED!\n");
    return 0;
}
