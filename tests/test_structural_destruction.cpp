#include "core/debris_pool.hpp"
#include "core/job_system.hpp"
#include "core/mesh_fracture_sdf.hpp"
#include "core/structural_destruction.hpp"
#include "core/voronoi_fracture.hpp"

#include <algorithm>
#include <chrono>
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

static void test_scalability_quality_tiers_and_rough_interiors() {
    StructuralDestructionSolver low, med, high;
    low.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::LOW_END));
    med.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED));
    high.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::HIGH_ULTRA));

    low.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);
    med.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);
    high.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

    // Every quality tier must start 100% stable under 6-DOF equilibrium!
    CHECK(low.stats().overloaded_bonds == 0u);
    CHECK(med.stats().overloaded_bonds == 0u);
    CHECK(high.stats().overloaded_bonds == 0u);

    // Low-end must have strictly fewer Voronoi chunks than Balanced, and Balanced <= High!
    CHECK(low.chunks().size() < med.chunks().size());
    CHECK(med.chunks().size() < high.chunks().size());
    CHECK(!low.config().displace_interior_faces);
    CHECK(!low.config().enable_hinge_joints);
    CHECK(!low.config().enable_dynamic_static_crushing);
    CHECK(!low.config().enable_rebar_spawning);
    CHECK(med.config().displace_interior_faces);
    CHECK(high.config().enable_hinge_joints);

    // Verify dual-surface split (opaque + glass) and rough displaced interior triangles
    std::vector<PackedChunkVertex> lo_op, lo_gl, hi_op, hi_gl;
    std::vector<uint32_t> lo_oi, lo_gi, hi_oi, hi_gi;
    low.build_unified_chunk_mesh_split(lo_op, lo_oi, lo_gl, lo_gi);
    high.build_unified_chunk_mesh_split(hi_op, hi_oi, hi_gl, hi_gi);

    CHECK(!lo_op.empty() && !lo_gl.empty());
    CHECK(!hi_op.empty() && !hi_gl.empty());
    // Displaced rough interiors + denser Voronoi produces dramatically richer geometry on High vs Low!
    CHECK(hi_oi.size() > lo_oi.size() * 2u);
    for (const auto& v : hi_op) {
        CHECK(v.pos.is_finite());
        CHECK(v.normal.is_finite());
    }

    // Verify LOW_END does not spawn rebar on concrete blasts
    low.apply_blast({-2.36f, 1.1f, 1.96f}, 1.8f, 7.5f, 2.8f);
    for (int f = 0; f < 30; ++f) low.step(1.0f / 60.0f);
    CHECK(low.rebar_stubs().empty());
    CHECK(low.hinge_joints().empty());

    std::printf("[PASS] test_scalability_quality_tiers_and_rough_interiors (chunks L/M/H=%zu/%zu/%zu, tris L/H=%zu/%zu, glass_tris=%zu)\n",
                low.chunks().size(), med.chunks().size(), high.chunks().size(),
                lo_oi.size() / 3u, hi_oi.size() / 3u, hi_gi.size() / 3u);
}

static void test_xpbd_structural_hinges_domino_crushing_and_walkable_rubble() {
    // Part A: Cantilevered overhang hinge joint creation + sagging/snapping stability on 2-story building
    StructuralDestructionSolver bldg;
    bldg.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED));
    bldg.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

    // Knock out 3 ground columns so upper floor/roof hangs cantilevered off the last surviving rear corner!
    bldg.apply_blast({-2.36f, 1.1f,  1.96f}, 1.85f, 7.2f, 3.0f);
    bldg.apply_blast({ 2.36f, 1.1f,  1.96f}, 1.85f, 7.2f, 3.0f);
    bldg.apply_blast({-2.36f, 1.1f, -1.96f}, 1.85f, 7.2f, 3.0f);

    uint32_t peak_hinges = bldg.stats().active_hinge_joints;
    uint32_t total_settled_boxes = 0;
    for (int f = 0; f < 180; ++f) {
        bldg.step(1.0f / 60.0f);
        peak_hinges = std::max(peak_hinges, bldg.stats().active_hinge_joints);
        for (const auto& isl : bldg.islands()) {
            if (!isl.alive) continue;
            CHECK(isl.pos.is_finite());
            CHECK(isl.rot.is_finite());
            if (isl.mass >= 2500.0f) {
                CHECK(isl.pos.y <= 5.6f);
                CHECK(isl.vel.y <= 2.4f);
            }
        }
        std::vector<StructuralDestructionSolver::SettledRubbleBox> boxes;
        bldg.collect_newly_settled_rubble(boxes, 65.0f);
        total_settled_boxes += static_cast<uint32_t>(boxes.size());
    }
    CHECK(peak_hinges > 0u);

    // Part B: Direct Dynamic-vs-Static Domino Crushing test!
    // Drop a heavy ungrounded concrete slab onto a grounded brick wall below.
    StructuralDestructionSolver domino;
    domino.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED));
    domino.build_brick_wall({0, 0, 0}, 6, 4, 0.55f, 0.28f, 0.26f);
    uint32_t initial_wall_bonds = domino.stats().intact_bonds;
    const uint32_t wall_chunk_count = static_cast<uint32_t>(domino.chunks().size());

    // Add a heavy ungrounded concrete slab suspended 1.4 m above the brick wall
    ConvexPolyhedron slab = make_convex_box({1.2f, 0.22f, 0.7f});
    domino.add_voronoi_element(slab, {0.0f, 2.45f, 0.0f}, 4, FracturePattern::ISOTROPIC,
                               DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL,
                               0.05f, 1.4f, 991u, 777u);
    domino.analyze_structure(); // Detaches ungrounded heavy slab immediately into a falling DynamicIsland!

    for (int f = 0; f < 160; ++f) {
        domino.step(1.0f / 60.0f);
        std::vector<StructuralDestructionSolver::SettledRubbleBox> boxes;
        domino.collect_newly_settled_rubble(boxes, 50.0f);
        total_settled_boxes += static_cast<uint32_t>(boxes.size());
    }

    CHECK(domino.stats().static_crush_hits > 0u);
    // Count the wall's own joints only (the slab brings internal bonds of its own)
    uint32_t intact_wall_bonds = 0;
    for (const auto& b : domino.bonds()) {
        if (!b.broken && b.chunk_a < wall_chunk_count && b.chunk_b < wall_chunk_count) ++intact_wall_bonds;
    }
    CHECK(intact_wall_bonds < initial_wall_bonds);
    CHECK(total_settled_boxes > 0u);

    std::printf("[PASS] test_xpbd_structural_hinges_domino_crushing_and_walkable_rubble (peak_hinges=%u, crush_hits=%u, broken_wall_bonds=%u, baked_rubble=%u)\n",
                peak_hinges, domino.stats().static_crush_hits,
                initial_wall_bonds - intact_wall_bonds, total_settled_boxes);
}

static void test_fantasy_materials_watchtower_and_crush_query() {
    // 1. Verify distinct semi-realistic fantasy material properties
    const auto stone   = DestructionMaterial::preset(DestructionMaterialType::STONE);
    const auto cobble  = DestructionMaterial::preset(DestructionMaterialType::COBBLESTONE);
    const auto timber  = DestructionMaterial::preset(DestructionMaterialType::TIMBER_LOG);
    const auto ice     = DestructionMaterial::preset(DestructionMaterialType::ICE);
    const auto crystal = DestructionMaterial::preset(DestructionMaterialType::CRYSTAL);

    CHECK(stone.compressive_strength > 3000000.0f && stone.density > 2500.0f);
    CHECK(cobble.tensile_strength < stone.tensile_strength); // Weak crumbly lime mortar!
    CHECK(timber.ductility > 0.20f);                         // Heavy timber sags before splintering!
    CHECK(ice.friction < 0.10f && is_translucent_material(DestructionMaterialType::ICE));
    CHECK(crystal.restitution > 0.35f && is_translucent_material(DestructionMaterialType::CRYSTAL));

    // 2. Verify custom material override persists & affects solver physics
    StructuralDestructionSolver tower;
    DestructionMaterial mithril = DestructionMaterial::preset(DestructionMaterialType::STEEL);
    mithril.density = 3200.0f; // Half weight of steel, same strength!
    tower.set_material(DestructionMaterialType::STEEL, mithril);
    CHECK(std::abs(tower.get_material(DestructionMaterialType::STEEL).density - 3200.0f) < 1.0f);

    // 3. Build Fantasy Stone + Cobblestone + Timber + Ice + Crystal Watchtower
    tower.config().apply_quality(DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED));
    tower.build_fantasy_watchtower({0, 0, 0});
    CHECK(tower.is_intact());
    CHECK(tower.stats().overloaded_bonds == 0u);

    std::vector<PackedChunkVertex> ov, gv;
    std::vector<uint32_t> oi, gi;
    tower.build_unified_chunk_mesh_split(ov, oi, gv, gi);
    CHECK(!ov.empty() && !gv.empty()); // Opaque stone/cobble/timber + translucent ice/crystal!

    // Blast front stone buttresses -> triggers timber/cobblestone collapse & crystal/ice shatter!
    tower.apply_blast({-0.95f, 1.05f, 0.85f}, 1.75f, 8.2f, 2.8f);
    tower.apply_blast({ 0.95f, 1.05f, 0.85f}, 1.75f, 8.2f, 2.8f);

    float max_crush_damage = 0.0f;
    for (int f = 0; f < 120; ++f) {
        tower.step(1.0f / 60.0f);
        // Probe an enemy/player standing under the falling tower archway!
        ImpactMomentumQuery q = tower.query_impact_at_point({0.0f, 1.1f, 0.1f}, 0.95f);
        if (q.hit) {
            max_crush_damage = std::max(max_crush_damage, q.damage_hint);
        }
        for (const auto& isl : tower.islands()) {
            if (!isl.alive) continue;
            CHECK(isl.pos.is_finite());
            CHECK(isl.rot.is_finite());
        }
    }
    CHECK(!tower.is_intact());
    CHECK(tower.stats().broken_bonds >= 25u);
    CHECK(max_crush_damage > 5.0f);

    std::printf("[PASS] test_fantasy_materials_watchtower_and_crush_query (chunks=%zu, opaque_tris=%zu, translucent_tris=%zu, broken=%u, peak_crush_dmg=%.1f)\n",
                tower.chunks().size(), oi.size() / 3u, gi.size() / 3u, tower.stats().broken_bonds, max_crush_damage);
}

static void test_damage_types_fire_collapse_rubble_kick_and_serialization() {
    // 1. Verify semi-realistic fantasy damage multipliers
    CHECK(damage_multiplier(DestructionMaterialType::WOOD, DamageType::SLASH) >
          damage_multiplier(DestructionMaterialType::STONE, DamageType::SLASH) * 5.0f);
    CHECK(damage_multiplier(DestructionMaterialType::ICE, DamageType::FIRE) > 2.0f);
    CHECK(damage_multiplier(DestructionMaterialType::CRYSTAL, DamageType::ARCANE) > 2.0f);
    CHECK(damage_multiplier(DestructionMaterialType::ICE, DamageType::FROST) < 0.25f);

    // 2. Fire ignition & spreading burn-collapse on a wooden crate!
    StructuralDestructionSolver fire_crate;
    fire_crate.build_wooden_crate({0, 0, 0}, {0.95f, 0.95f, 0.95f});
    uint32_t ignited = fire_crate.ignite_at({0.0f, 0.5f, 0.0f}, 0.7f, 0.9f);
    CHECK(ignited > 0u);
    CHECK(fire_crate.needs_simulation());
    for (int f = 0; f < 180; ++f) {
        fire_crate.step(1.0f / 60.0f);
    }
    CHECK(!fire_crate.is_intact());
    CHECK(fire_crate.stats().broken_bonds >= 4u);

    // 3. Two-way loose rubble kicking by a walking CharacterBody3D capsule!
    StructuralDestructionSolver kick_barrel;
    kick_barrel.build_wooden_barrel({0, 0, 0}, 0.36f, 0.96f, 12);
    kick_barrel.apply_blast({0.0f, 0.5f, 0.0f}, 0.85f, 4.5f, 2.2f, DamageType::EXPLOSIVE);
    for (int f = 0; f < 90; ++f) kick_barrel.step(1.0f / 60.0f);

    // Find an alive loose wood stave island and walk a CharacterBody3D capsule straight through it!
    int target_isl = -1;
    for (size_t i = 0; i < kick_barrel.islands().size(); ++i) {
        if (kick_barrel.islands()[i].alive && kick_barrel.islands()[i].mass < 200.0f) {
            target_isl = static_cast<int>(i);
            break;
        }
    }
    CHECK(target_isl >= 0);
    Vec3 isl_p = kick_barrel.islands()[static_cast<size_t>(target_isl)].pos;
    Collider player_cap;
    player_cap.type = ColliderType::CAPSULE;
    player_cap.pos_a = {isl_p.x, 0.25f, isl_p.z};
    player_cap.pos_b = {isl_p.x, 1.35f, isl_p.z};
    player_cap.radius = 0.45f;
    player_cap.velocity = {3.2f, 0.0f, 0.0f};
    kick_barrel.set_colliders({player_cap});
    kick_barrel.step(1.0f / 60.0f);
    CHECK(!kick_barrel.islands()[static_cast<size_t>(target_isl)].sleeping);
    CHECK(kick_barrel.islands()[static_cast<size_t>(target_isl)].vel.x > 0.25f);

    // 4. Compact binary Save/Load & Multiplayer delta state serialization round-trip!
    StructuralDestructionSolver wall_src, wall_dst;
    wall_src.build_brick_wall({0, 0, 0}, 8, 6, 0.55f, 0.28f, 0.26f);
    wall_dst.build_brick_wall({0, 0, 0}, 8, 6, 0.55f, 0.28f, 0.26f);
    wall_src.apply_blast({0.0f, 0.85f, 0.0f}, 1.0f, 7.5f, 2.4f, DamageType::BLUNT);
    std::vector<uint8_t> delta = wall_src.serialize_state();
    CHECK(delta.size() > 16u && delta.size() < 400u); // every body still moving adds 32 bytes (pose + velocity)
    CHECK(wall_dst.deserialize_state(delta.data(), delta.size()));
    CHECK(!wall_dst.is_intact());
    CHECK(wall_dst.stats().broken_bonds == wall_src.stats().broken_bonds);

    // 5. Attachment socket nearest-chunk lookup
    CHECK(wall_dst.find_nearest_chunk({-1.8f, 0.8f, 0.0f}, 2.0f) >= 0);

    std::printf("[PASS] test_damage_types_fire_collapse_rubble_kick_and_serialization (fire_broken=%u, kicked_vx=%.2f, delta_bytes=%zu, restored_broken=%u)\n",
                fire_crate.stats().broken_bonds,
                kick_barrel.islands()[static_cast<size_t>(target_isl)].vel.x,
                delta.size(), wall_dst.stats().broken_bonds);
}

static void test_sdf_arbitrary_mesh_slicing_crater_carving_and_disk_baking() {
    // 1. Build a hollow curved Torus ring (archway-style non-convex artist mesh!)
    constexpr int kMajor = 24, kMinor = 12;
    constexpr float kR = 0.85f, kr = 0.24f;
    constexpr float kPi = 3.14159265358979323846f;
    std::vector<ArtistTriVertex> torus_v;
    std::vector<uint32_t> torus_i;
    for (int i = 0; i < kMajor; ++i) {
        float u = (2.0f * kPi * i) / kMajor;
        float cu = std::cos(u), su = std::sin(u);
        for (int j = 0; j < kMinor; ++j) {
            float v = (2.0f * kPi * j) / kMinor;
            float cv = std::cos(v), sv = std::sin(v);
            float rr = kR + kr * cv;
            ArtistTriVertex av;
            av.pos = {rr * cu, rr * su, kr * sv};
            av.normal = Vec3{cv * cu, cv * su, sv}.normalized();
            av.u = static_cast<float>(i) / kMajor;
            av.v = static_cast<float>(j) / kMinor;
            av.is_interior = 0.0f;
            torus_v.push_back(av);
        }
    }
    for (int i = 0; i < kMajor; ++i) {
        int ni = (i + 1) % kMajor;
        for (int j = 0; j < kMinor; ++j) {
            int nj = (j + 1) % kMinor;
            uint32_t a = i * kMinor + j, b = ni * kMinor + j, c = ni * kMinor + nj, d = i * kMinor + nj;
            torus_i.push_back(a); torus_i.push_back(c); torus_i.push_back(b);
            torus_i.push_back(a); torus_i.push_back(d); torus_i.push_back(c);
        }
    }

    // Exact signed tetrahedron volume of torus = 2 * pi^2 * R * r^2
    MeshMassProperties mp = compute_mesh_volume_and_centroid(torus_v, torus_i);
    float analytic_vol = 2.0f * kPi * kPi * kR * kr * kr;
    CHECK(std::abs(mp.volume - analytic_vol) / analytic_vol < 0.08f);

    // 2. Build MeshSDF on hollow torus -> verify hole center is OUTSIDE (>0) & ring core is INSIDE (<0)
    MeshSDF sdf;
    sdf.build_from_mesh(torus_v, torus_i, 22u, 0.12f);
    CHECK(sdf.valid());
    CHECK(sdf.sample({0.0f, 0.0f, 0.0f}) > 0.35f);   // Empty hole center is strictly OUTSIDE!
    CHECK(sdf.sample({kR, 0.0f, 0.0f}) < -0.10f);    // Solid ring center is strictly INSIDE!

    auto seeds = sdf.generate_sdf_guided_seeds(12u, FracturePattern::ISOTROPIC, 77u);
    CHECK(seeds.size() == 12u);
    for (const auto& s : seeds) {
        CHECK(sdf.sample(s) <= 0.02f); // ZERO ghost seeds in empty hole!
    }

    // 3. Slice arbitrary curved torus mesh with SDF-guided Voronoi (preserving exterior UVs + interior caps!)
    ArbitraryMeshFractureResult sliced = slice_arbitrary_mesh_voronoi(torus_v, torus_i, 10u, FracturePattern::ISOTROPIC, true, 0.018f, 42u, 20u);
    CHECK(sliced.cells.size() >= 8u);
    CHECK(sliced.bonds.size() >= 8u);
    uint32_t ext_verts = 0, int_verts = 0;
    for (const auto& cell : sliced.cells) {
        CHECK(cell.volume > 0.0f);
        CHECK(!cell.verts.empty() && !cell.indices.empty());
        for (const auto& v : cell.verts) {
            CHECK(v.pos.is_finite() && v.normal.is_finite());
            if (v.is_interior > 0.5f) ++int_verts;
            else ++ext_verts;
        }
    }
    CHECK(ext_verts > 100u && int_verts > 40u);

    // 4. Live Volumetric CSG SDF Crater Carving + Surface Nets Extraction!
    MeshSDF rock_sdf;
    rock_sdf.build_ellipsoid_sdf({0.85f, 0.75f, 0.80f}, 24u, 0.14f);
    float vol_before = rock_sdf.estimate_solid_volume();
    std::vector<Vec3> carved_pts;
    uint32_t carved = rock_sdf.carve_crater({0.35f, 0.20f, 0.55f}, 0.52f, 0.12f, &carved_pts);
    float vol_after = rock_sdf.estimate_solid_volume();
    CHECK(carved >= 15u);
    CHECK(vol_after < vol_before * 0.96f);

    std::vector<PackedChunkVertex> sn_v;
    std::vector<uint32_t> sn_i;
    const float col[4] = {0.5f, 0.5f, 0.5f, 1.0f};
    rock_sdf.extract_surface_mesh(0u, col, 0.9f, sn_v, sn_i);
    CHECK(sn_v.size() > 200u && sn_i.size() > 400u);
    uint32_t crater_interior_v = 0;
    for (const auto& pv : sn_v) {
        CHECK(pv.pos.is_finite() && pv.normal.is_finite());
        if (pv.is_interior > 0.5f) ++crater_interior_v;
    }
    CHECK(crater_interior_v >= 12u); // Newly carved crater walls automatically tagged interior!

    // 5. Offline Binary Disk Baking (.xpbd_dest) Round-Trip & <1 ms Load Speed!
    StructuralDestructionSolver tower_src, tower_loaded;
    tower_src.build_fantasy_watchtower({0, 0, 0});
    std::vector<PackedChunkVertex> ov, gv;
    std::vector<uint32_t> oi, gi;
    tower_src.build_unified_chunk_mesh_split(ov, oi, gv, gi);

    BakedDestructionAsset baked = BakedDestructionAsset::capture_from_solver(tower_src, ov, oi, gv, gi);
    std::vector<uint8_t> bin = baked.serialize_binary();
    CHECK(bin.size() > 2048u);

    auto t0 = std::chrono::steady_clock::now();
    BakedDestructionAsset loaded;
    CHECK(BakedDestructionAsset::deserialize_binary(bin.data(), bin.size(), loaded));
    CHECK(loaded.restore_into_solver(tower_loaded));
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    CHECK(tower_loaded.chunks().size() == tower_src.chunks().size());
    CHECK(tower_loaded.bonds().size() == tower_src.bonds().size());
    CHECK(loaded.format_version == 2u);
    CHECK(loaded.opaque_verts.size() == ov.size());
    CHECK(loaded.glass_verts.size() == gv.size());
    CHECK(tower_loaded.stats().overloaded_bonds == 0u);

    // 5b. Verify legacy "XPBDEST1" files still load and auto-upgrade to contact-based bonds!
    std::vector<uint8_t> legacy_bin = bin;
    legacy_bin[7] = '1';
    BakedDestructionAsset legacy_loaded;
    StructuralDestructionSolver tower_legacy;
    CHECK(BakedDestructionAsset::deserialize_binary(legacy_bin.data(), legacy_bin.size(), legacy_loaded));
    CHECK(legacy_loaded.format_version == 1u);
    CHECK(legacy_loaded.restore_into_solver(tower_legacy));
    CHECK(tower_legacy.chunks().size() == tower_src.chunks().size());
    CHECK(!tower_legacy.bonds().empty());

    std::printf("[PASS] test_sdf_arbitrary_mesh_slicing_crater_carving_and_disk_baking (torus_vol=%.3f/%.3f, sliced_cells=%zu, crater_vox=%u, sn_tris=%zu, bake_KB=%.1f, load_ms=%.3f)\n",
                mp.volume, analytic_vol, sliced.cells.size(), carved, sn_i.size() / 3u,
                static_cast<double>(bin.size()) / 1024.0, load_ms);
}

static void test_sdf_cut_in_half_flood_fill_and_idle_motion_skip() {
    // 1. Build a tall carvable stone pillar SDF and carve straight across its waist (y = 0)
    MeshSDF pillar;
    pillar.build_box_sdf({0.42f, 1.10f, 0.42f}, 24u, 0.14f);
    float vol_initial = pillar.estimate_solid_volume();

    // Carve two overlapping horizontal craters cleanly severing the upper half from the grounded base!
    uint32_t c1 = pillar.carve_crater({-0.25f, 0.0f, 0.0f}, 0.56f, 0.04f, nullptr);
    uint32_t c2 = pillar.carve_crater({ 0.25f, 0.0f, 0.0f}, 0.56f, 0.04f, nullptr);
    CHECK(c1 + c2 > 40u);

    std::vector<MeshSDF::DetachedComponent> detached;
    uint32_t split_count = pillar.extract_disconnected_components(detached, 8u, nullptr);
    CHECK(split_count >= 1u);
    CHECK(!detached.empty());
    CHECK(detached[0].centroid.y > 0.20f); // Upper severed half!
    CHECK(detached[0].volume > 0.05f);
    CHECK(pillar.estimate_solid_volume() > 0.05f); // Grounded base still remains!
    CHECK(pillar.estimate_solid_volume() + detached[0].volume < vol_initial);

    // Verify detached half extracts a watertight Surface Nets mesh with craggy interior cut face!
    std::vector<PackedChunkVertex> det_v;
    std::vector<uint32_t> det_i;
    const float col[4] = {0.5f, 0.5f, 0.5f, 1.0f};
    detached[0].sdf.extract_surface_mesh(1u, col, 0.9f, det_v, det_i);
    CHECK(det_v.size() > 60u && det_i.size() > 120u);
    uint32_t cut_interior = 0;
    for (const auto& pv : det_v) {
        if (pv.is_interior > 0.5f) ++cut_interior;
    }
    CHECK(cut_interior >= 6u);

    // 2. Spawn the severed upper half as a real falling DynamicIsland in StructuralDestructionSolver
    StructuralDestructionSolver solver;
    solver.config().ground_y = 0.0f;
    solver.config().sleep_delay = 0.20f;
    CHECK(!solver.has_active_motion());

    Vec3 base_pos{0.0f, 1.10f, 0.0f};
    solver.add_chunk(base_pos, Quat{}, {0.42f, 0.40f, 0.42f}, DestructionMaterialType::STONE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED, -1);
    Vec3 start_pos = base_pos + detached[0].centroid;
    uint32_t cid = solver.spawn_detached_dynamic_chunk(
        start_pos,
        detached[0].half_extents,
        detached[0].volume,
        detached[0].hull_verts,
        DestructionMaterialType::STONE,
        {2.6f, 0.4f, 0.0f}, // hard shove: contact with the standing base now has friction, a nudge would just leave it resting on top
        {1.2f, 0.0f, 0.6f}
    );
    CHECK(cid == 1u);
    CHECK(solver.has_active_motion());

    // Step until it falls to ground_y and sleeps cleanly -> has_active_motion() drops back to false!
    int settle_frames = 0;
    for (int f = 1; f <= 360; ++f) {
        solver.step(1.0f / 60.0f);
        if (!solver.has_active_motion()) {
            settle_frames = f;
            break;
        }
    }
    const auto& fallen = solver.chunks()[cid];
    CHECK(fallen.pos.y < start_pos.y - 0.55f);
    CHECK(fallen.pos.y >= -0.05f);
    CHECK(!solver.has_active_motion()); // Zero idle GPU palette uploads once settled!

    std::printf("[PASS] test_sdf_cut_in_half_flood_fill_and_idle_motion_skip (split=%u, top_vol=%.3f, det_tris=%zu, start_y=%.2f->end_y=%.2f, settle_frames=%d, idle_motion=%d)\n",
                split_count, detached[0].volume, det_i.size() / 3u, start_pos.y, fallen.pos.y, settle_frames, solver.has_active_motion() ? 1 : 0);
}

static void test_sloped_mountain_terrain_rubble_rolling() {
    // Build a steep ~38 degree mountainside sloping down +X into a flat valley floor at y = 0
    TerrainHeightfield mountain;
    mountain.width = 41;
    mountain.depth = 17;
    mountain.origin_x = -6.0f;
    mountain.origin_z = -8.0f;
    mountain.cell_size_x = 1.0f; // covers x in [-6, 34]
    mountain.cell_size_z = 1.0f; // covers z in [-8,  8]
    mountain.friction = 0.42f;
    mountain.restitution = 0.14f;
    mountain.heights.resize(static_cast<size_t>(mountain.width) * mountain.depth);

    const float slope = 0.78f; // ~38 degrees: tan(38 deg) = 0.781 > friction -> guarantees vigorous downhill roll!
    for (uint32_t iz = 0; iz < mountain.depth; ++iz) {
        for (uint32_t ix = 0; ix < mountain.width; ++ix) {
            float x = mountain.origin_x + static_cast<float>(ix) * mountain.cell_size_x;
            mountain.heights[static_cast<size_t>(iz) * mountain.width + ix] = std::max(0.0f, 12.0f - slope * x);
        }
    }

    // 1. Verify analytic height & outward surface normal interpolation
    float hy = 0.0f;
    Vec3 hn{0, 1, 0};
    CHECK(mountain.sample(2.5f, 0.25f, hy, hn, false));
    CHECK(std::abs(hy - (12.0f - slope * 2.5f)) < 1e-4f);
    Vec3 expected_n = Vec3{slope, 1.0f, 0.0f}.normalized();
    CHECK(std::abs(hn.x - expected_n.x) < 1e-3f && std::abs(hn.y - expected_n.y) < 1e-3f && std::abs(hn.z) < 1e-3f);

    CHECK(mountain.sample(25.0f, 0.0f, hy, hn, false));
    CHECK(std::abs(hy) < 1e-4f && hn.y > 0.999f); // Flat valley floor!

    // 2. Drop fractured Voronoi rubble chunks near the upper slope and watch them tumble downhill!
    StructuralDestructionSolver solver;
    solver.set_terrain_heightfield(mountain);
    CHECK(solver.has_terrain_heightfield());

    ConvexPolyhedron boulder = make_convex_box({0.34f, 0.30f, 0.32f});
    VoronoiFractureResult vf = fracture_convex_voronoi(boulder, 6, FracturePattern::ISOTROPIC, 777u);
    CHECK(vf.cells.size() >= 4u);

    float start_y = 0.0f;
    Vec3 start_n{0, 1, 0};
    mountain.sample(1.0f, 0.0f, start_y, start_n, true);

    std::vector<uint32_t> spawned_ids;
    for (size_t i = 0; i < std::min<size_t>(4u, vf.cells.size()); ++i) {
        Vec3 sp{1.0f + static_cast<float>(i) * 0.35f, start_y + 0.55f, (static_cast<float>(i) - 1.5f) * 0.45f};
        uint32_t cid = solver.spawn_detached_dynamic_chunk(
            sp, vf.cells[i].half_extents, vf.cells[i].volume, vf.cells[i].unique_verts,
            DestructionMaterialType::STONE, {0.4f, 0.0f, 0.0f}, {0.0f, 0.0f, -0.5f}
        );
        spawned_ids.push_back(cid);
    }

    float max_ang_speed = 0.0f;
    float max_penetration = 0.0f;
    for (int f = 0; f < 260; ++f) {
        solver.step(1.0f / 60.0f);
        for (const auto& isl : solver.islands()) {
            if (!isl.alive) continue;
            max_ang_speed = std::max(max_ang_speed, isl.ang_vel.length());
            float gy = 0.0f;
            Vec3 gn{0, 1, 0};
            mountain.sample_or_flat(isl.pos.x, isl.pos.z, 0.0f, gy, gn);
            max_penetration = std::max(max_penetration, gy - isl.pos.y);
        }
    }

    float avg_x = 0.0f;
    float avg_y = 0.0f;
    for (uint32_t cid : spawned_ids) {
        const auto& ch = solver.chunks()[cid];
        CHECK(ch.pos.is_finite());
        avg_x += ch.pos.x;
        avg_y += ch.pos.y;
    }
    avg_x /= static_cast<float>(spawned_ids.size());
    avg_y /= static_cast<float>(spawned_ids.size());

    // Rubble must have rolled significantly downhill (+X, lower Y), picked up rolling spin, and never tunneled through terrain!
    CHECK(avg_x > 7.5f);
    CHECK(avg_y < start_y - 4.0f);
    CHECK(max_ang_speed > 2.0f);
    CHECK(max_penetration < 0.35f);

    // 3. Also verify Layer-2 DebrisPoolSolver visual chips roll down the same mountain slope!
    DebrisPoolSolver debris;
    debris.init(64u);
    debris.set_terrain_heightfield(mountain);
    for (int i = 0; i < 8; ++i) {
        DebrisSpawnRequest req;
        req.pos = {1.0f, start_y + 0.4f, static_cast<float>(i - 4) * 0.25f};
        req.vel = {0.2f, 0.0f, 0.0f};
        req.scale = {0.1f, 0.08f, 0.1f};
        req.lifetime = 8.0f;
        req.friction = 0.35f;
        debris.spawn(req);
    }
    for (int f = 0; f < 180; ++f) debris.step(1.0f / 60.0f);
    float debris_avg_x = 0.0f;
    for (int i = 0; i < 8; ++i) debris_avg_x += debris.items()[static_cast<size_t>(i)].pos.x;
    debris_avg_x /= 8.0f;
    CHECK(debris_avg_x > 5.0f);

    std::printf("[PASS] test_sloped_mountain_terrain_rubble_rolling (rubble x=1.5->%.2f, y=%.2f->%.2f, max_spin=%.2f rad/s, debris_x=%.2f)\n",
                avg_x, start_y, avg_y, max_ang_speed, debris_avg_x);
}

static void test_multi_structure_parallel_batch_stepping_24_buildings() {
    constexpr size_t kNumBuildings = 24;
    JobSystem jobs(4);

    std::vector<std::unique_ptr<StructuralDestructionSolver>> serial_set;
    std::vector<std::unique_ptr<StructuralDestructionSolver>> parallel_set;
    serial_set.reserve(kNumBuildings);
    parallel_set.reserve(kNumBuildings);

    std::vector<StructuralDestructionSolver*> serial_ptrs(kNumBuildings);
    std::vector<StructuralDestructionSolver*> parallel_ptrs(kNumBuildings);

    for (size_t i = 0; i < kNumBuildings; ++i) {
        auto s1 = std::make_unique<StructuralDestructionSolver>(nullptr);
        auto s2 = std::make_unique<StructuralDestructionSolver>(&jobs);
        auto q = DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED);
        s1->config().apply_quality(q);
        s2->config().apply_quality(q);

        s1->build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);
        s2->build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

        // Trigger simultaneous collapse across all 24 buildings on the exact same frame!
        s1->apply_blast({-2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
        s1->apply_blast({ 2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
        s1->apply_blast({-2.36f, 1.1f,  1.96f}, 1.75f, 7.2f, 2.8f);

        s2->apply_blast({-2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
        s2->apply_blast({ 2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
        s2->apply_blast({-2.36f, 1.1f,  1.96f}, 1.75f, 7.2f, 2.8f);

        serial_ptrs[i] = s1.get();
        parallel_ptrs[i] = s2.get();
        serial_set.push_back(std::move(s1));
        parallel_set.push_back(std::move(s2));
    }

    // Prepare per-structure palette buffers to ALSO test re-entrant JobSystem safety
    // (pack_transform_palette_rgba32f internally invokes jobs_->parallel_for when chunks >= 256!)
    std::vector<std::vector<float>> palettes(kNumBuildings);
    for (size_t i = 0; i < kNumBuildings; ++i) {
        palettes[i].resize(parallel_ptrs[i]->chunks().size() * 16u, 0.0f);
    }

    auto t_ser0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 30; ++f) {
        StructuralDestructionSolver::step_batch(nullptr, serial_ptrs.data(), kNumBuildings, 1.0f / 60.0f, 4u);
    }
    double serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ser0).count();

    auto t_par0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 30; ++f) {
        StructuralDestructionSolver::step_batch(&jobs, parallel_ptrs.data(), kNumBuildings, 1.0f / 60.0f, 4u);
        // Exercise nested re-entrant parallel_for on the same JobSystem!
        jobs.parallel_for(static_cast<uint32_t>(kNumBuildings), 1u, [&](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                parallel_ptrs[i]->pack_transform_palette_rgba32f(palettes[i].data());
            }
        });
    }
    double parallel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_par0).count();

    // Verify 100% deterministic parity between serial and parallel multi-structure stepping!
    float max_pos_diff = 0.0f;
    for (size_t i = 0; i < kNumBuildings; ++i) {
        CHECK(serial_ptrs[i]->chunks().size() == parallel_ptrs[i]->chunks().size());
        CHECK(serial_ptrs[i]->stats().broken_bonds == parallel_ptrs[i]->stats().broken_bonds);
        CHECK(serial_ptrs[i]->stats().active_physical_islands == parallel_ptrs[i]->stats().active_physical_islands);
        for (size_t c = 0; c < serial_ptrs[i]->chunks().size(); ++c) {
            float d = (serial_ptrs[i]->chunks()[c].pos - parallel_ptrs[i]->chunks()[c].pos).length();
            max_pos_diff = std::max(max_pos_diff, d);
        }
        for (float v : palettes[i]) CHECK(std::isfinite(v));
    }
    CHECK(max_pos_diff < 1e-4f);

    std::printf("[PASS] test_multi_structure_parallel_batch_stepping_24_buildings (24 bldgs x 30f: serial=%.2fms, parallel_4T=%.2fms, speedup=%.2fx, max_diff=%.6f)\n",
                serial_ms, parallel_ms, serial_ms / std::max(0.01, parallel_ms), max_pos_diff);
}

static void test_foundation_vs_floating_overhang_grounding_diagnostics() {
    // 1. Structure with grounded foundation, supported upper block, and disconnected floating overhang
    StructuralDestructionSolver solver;
    solver.config().ground_y = 0.0f;

    uint32_t base_l = solver.add_chunk({-1.0f, 0.5f, 0.0f}, Quat{}, {0.5f, 0.5f, 0.5f},
                                       DestructionMaterialType::STONE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    uint32_t base_r = solver.add_chunk({ 1.0f, 0.5f, 0.0f}, Quat{}, {0.5f, 0.5f, 0.5f},
                                       DestructionMaterialType::STONE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    uint32_t upper_l = solver.add_chunk({-1.0f, 1.5f, 0.0f}, Quat{}, {0.5f, 0.5f, 0.5f},
                                        DestructionMaterialType::STONE, ChunkRole::STRUCTURAL, CHUNK_NONE);
    uint32_t floating = solver.add_chunk({ 3.0f, 2.2f, 0.0f}, Quat{}, {0.5f, 0.5f, 0.5f},
                                         DestructionMaterialType::STONE, ChunkRole::STRUCTURAL, CHUNK_NONE);
    solver.add_bond(base_l, upper_l, {-1.0f, 1.0f, 0.0f}, {0, 1, 0}, 1.0f);

    std::vector<ChunkGroundingInfo> diag;
    solver.compute_chunk_grounding_diagnostics(0.12f, diag);
    CHECK(diag.size() == 4u);
    CHECK(diag[base_l].state == ChunkGroundingState::GROUNDED_FOUNDATION); // Green
    CHECK(diag[base_r].state == ChunkGroundingState::GROUNDED_FOUNDATION); // Green
    CHECK(diag[upper_l].state == ChunkGroundingState::SUPPORTED);          // Neutral
    CHECK(diag[floating].state == ChunkGroundingState::FLOATING_OVERHANG); // Red
    CHECK(diag[floating].ground_clearance > 1.5f);

    // 2. Place structure half-way off a cliff edge (x <= 0 plateau at y = 0, x > 0 drops to y = -5)
    TerrainHeightfield cliff;
    cliff.width = 9;
    cliff.depth = 5;
    cliff.origin_x = -4.0f;
    cliff.origin_z = -2.0f;
    cliff.cell_size_x = 1.0f;
    cliff.cell_size_z = 1.0f;
    cliff.heights.resize(static_cast<size_t>(cliff.width) * cliff.depth);
    for (uint32_t iz = 0; iz < cliff.depth; ++iz) {
        for (uint32_t ix = 0; ix < cliff.width; ++ix) {
            float x = cliff.origin_x + static_cast<float>(ix);
            cliff.heights[static_cast<size_t>(iz) * cliff.width + ix] = (x <= 0.0f) ? 0.0f : -5.0f;
        }
    }
    solver.set_terrain_heightfield(cliff);
    solver.compute_chunk_grounding_diagnostics(0.12f, diag);

    // Left foundation stays GREEN on the cliff plateau; right foundation hanging over the cliff turns RED!
    CHECK(diag[base_l].state == ChunkGroundingState::GROUNDED_FOUNDATION);
    CHECK(diag[upper_l].state == ChunkGroundingState::SUPPORTED);
    CHECK(diag[base_r].state == ChunkGroundingState::FLOATING_OVERHANG);
    CHECK(diag[base_r].ground_clearance > 4.5f);
    CHECK(diag[floating].state == ChunkGroundingState::FLOATING_OVERHANG);

    // 3. Re-ground against the cliff terrain -> only base_l remains CHUNK_GROUNDED
    uint32_t regrounded = solver.recompute_grounded_chunks(0.12f);
    CHECK(regrounded == 1u);
    CHECK((solver.chunks()[base_l].flags & CHUNK_GROUNDED) != 0u);
    CHECK((solver.chunks()[base_r].flags & CHUNK_GROUNDED) == 0u);

    std::printf("[PASS] test_foundation_vs_floating_overhang_grounding_diagnostics (cliff grounded=%u, base_r_clearance=%.2fm)\n",
                regrounded, diag[base_r].ground_clearance);
}

static bool event_has_chunk(const std::vector<DestructionEvent>& evs, DestructionEvent::Type type, uint32_t chunk) {
    for (const auto& ev : evs) {
        if (ev.type != type) continue;
        for (uint32_t c : ev.chunks) if (c == chunk) return true;
    }
    return false;
}

// Vertical post of axis-aligned 0.2 x 0.4 x 0.2 m segments, bottom one grounded
static void build_post(StructuralDestructionSolver& solver, DestructionMaterialType mat, uint32_t segments) {
    for (uint32_t i = 0; i < segments; ++i) {
        solver.add_chunk({0.0f, 0.2f + 0.4f * static_cast<float>(i), 0.0f}, Quat{}, {0.1f, 0.2f, 0.1f}, mat,
                         ChunkRole::STRUCTURAL, (i == 0) ? CHUNK_GROUNDED : CHUNK_NONE);
    }
    solver.auto_generate_bonds(0.02f, 1.0f);
    solver.analyze_structure();
}

static void test_cpu_chunk_state_release_destroy_and_island_events() {
    StructuralDestructionSolver solver;
    build_post(solver, DestructionMaterialType::WOOD, 5);
    CHECK(solver.bonds().size() == 4u);
    CHECK(solver.is_intact());
    for (uint32_t i = 0; i < 5; ++i) CHECK(solver.chunk_state(i) == ChunkSimState::STATIC);

    // Release the top segment: it alone becomes a falling rigid body, reported with its chunk id
    CHECK(solver.release_chunk(4, {1.5f, 0.0f, 0.0f}));
    CHECK(solver.chunk_state(4) == ChunkSimState::FALLING);
    CHECK(solver.chunk_state(3) == ChunkSimState::STATIC);
    std::vector<DestructionEvent> evs;
    solver.drain_events(evs);
    CHECK(event_has_chunk(evs, DestructionEvent::ISLAND_DETACHED, 4));
    CHECK(!event_has_chunk(evs, DestructionEvent::ISLAND_DETACHED, 3));

    bool slept = false;
    int sleep_frame = -1;
    for (int f = 0; f < 600 && !slept; ++f) {
        solver.step(1.0f / 60.0f);
        evs.clear();
        solver.drain_events(evs);
        if (event_has_chunk(evs, DestructionEvent::ISLAND_SLEPT, 4)) { slept = true; sleep_frame = f; }
    }
    CHECK(slept);
    CHECK(solver.chunk_state(4) == ChunkSimState::SLEEPING);
    CHECK(solver.chunks()[4].pos.y < 0.6f);

    // Destroy the middle segment: reported as removed, and the segment above loses support
    CHECK(solver.destroy_chunk(2, true));
    CHECK(solver.chunk_state(2) == ChunkSimState::DESTROYED);
    CHECK(solver.chunk_state(3) == ChunkSimState::FALLING);
    CHECK(solver.chunk_state(1) == ChunkSimState::STATIC);
    evs.clear();
    solver.drain_events(evs);
    CHECK(event_has_chunk(evs, DestructionEvent::CHUNK_REMOVED, 2));
    CHECK(event_has_chunk(evs, DestructionEvent::ISLAND_DETACHED, 3));
    CHECK(!solver.destroy_chunk(2, true));
    CHECK(!solver.release_chunk(2));

    // Releasing a grounded chunk frees it too
    CHECK(solver.release_chunk(0));
    CHECK(solver.chunk_state(0) != ChunkSimState::STATIC);

    std::printf("[PASS] test_cpu_chunk_state_release_destroy_and_island_events (sleep_frame=%d)\n", sleep_frame);
}

static void test_blade_cut_severs_only_crossed_bonds() {
    // Wood post: a horizontal blade between segment 2 and 3 breaks exactly that joint
    StructuralDestructionSolver solver;
    build_post(solver, DestructionMaterialType::WOOD, 5);

    // A swing that passes beside the post touches nothing
    CHECK(solver.apply_cut({1.0f, 1.2f, -0.5f}, {1.0f, 1.2f, 0.5f}, {0.5f, 0.0f, 0.0f}) == 0u);
    // A swing through the middle of a segment (not through a joint) breaks nothing either
    CHECK(solver.apply_cut({-0.5f, 1.0f, -0.5f}, {-0.5f, 1.0f, 0.5f}, {1.0f, 0.0f, 0.0f}) == 0u);
    CHECK(solver.is_intact());

    uint32_t cut = solver.apply_cut({-0.5f, 1.2f, -0.5f}, {-0.5f, 1.2f, 0.5f}, {1.0f, 0.0f, 0.0f}, 1.25f, DamageType::SLASH, 1.0f);
    CHECK(cut == 1u);
    CHECK(solver.chunk_state(2) == ChunkSimState::STATIC);
    CHECK(solver.chunk_state(3) == ChunkSimState::FALLING);
    CHECK(solver.chunk_state(4) == ChunkSimState::FALLING);
    CHECK(solver.chunks()[3].island_index == solver.chunks()[4].island_index);

    // Cut the falling piece again in mid-air: the blade follows the moved joint and splits the island
    for (int f = 0; f < 6; ++f) solver.step(1.0f / 60.0f);
    const auto& c3 = solver.chunks()[3];
    const auto& c4 = solver.chunks()[4];
    Vec3 joint = (c3.pos + c4.pos) * 0.5f;
    Vec3 axis = (c4.pos - c3.pos).normalized();
    Vec3 side = axis.cross({0, 0, 1}).normalized();
    Vec3 across = axis.cross(side).normalized();
    uint32_t cut2 = solver.apply_cut(joint - side * 0.5f - across * 0.5f, joint - side * 0.5f + across * 0.5f, side * 1.0f);
    CHECK(cut2 == 1u);
    CHECK(solver.chunks()[3].island_index != solver.chunks()[4].island_index);
    CHECK(solver.chunk_state(3) == ChunkSimState::FALLING);
    CHECK(solver.chunk_state(4) == ChunkSimState::FALLING);

    // The same sabre swing barely scratches stone (SLASH multiplier 0.10): bond damaged, not broken
    StructuralDestructionSolver stone;
    build_post(stone, DestructionMaterialType::STONE, 5);
    CHECK(stone.apply_cut({-0.5f, 1.2f, -0.5f}, {-0.5f, 1.2f, 0.5f}, {1.0f, 0.0f, 0.0f}) == 0u);
    CHECK(stone.is_intact());
    float min_health = 1.0f;
    for (const auto& b : stone.bonds()) min_health = std::min(min_health, b.health);
    CHECK(min_health < 0.95f && min_health > 0.5f);

    std::printf("[PASS] test_blade_cut_severs_only_crossed_bonds (static_cut=%u, midair_cut=%u, stone_health=%.2f)\n", cut, cut2, min_health);
}

static void test_rotated_and_convex_chunks_contact_bonds_and_rolling() {
    // Slanted 45 degree rafter resting on a wall plate. Its axis-aligned bounds also swallow a block
    // that sits under the rafter without touching it: contact-based bonding must skip that one.
    StructuralDestructionSolver solver;
    uint32_t plate = solver.add_chunk({0.0f, 0.1f, 0.0f}, Quat{}, {0.3f, 0.1f, 0.3f}, DestructionMaterialType::TIMBER_LOG,
                                      ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    Quat tilt = Quat::from_axis_angle({0, 0, 1}, 0.78539816f);
    // Rafter is 2.0 m long, 0.1 m thick; its lower end rests on the plate top (y = 0.2)
    Vec3 rafter_axis = tilt.rotate({1, 0, 0});
    Vec3 rafter_center = Vec3{0.0f, 0.24f, 0.0f} + rafter_axis * 0.95f;
    uint32_t rafter = solver.add_chunk(rafter_center, tilt, {1.0f, 0.05f, 0.1f}, DestructionMaterialType::TIMBER_LOG);
    // Loose block under the high end of the rafter: inside the rafter's AABB, 0.5 m below its surface
    uint32_t block = solver.add_chunk({1.2f, 0.25f, 0.0f}, Quat{}, {0.15f, 0.25f, 0.15f}, DestructionMaterialType::TIMBER_LOG,
                                      ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    solver.auto_generate_bonds(0.06f, 1.0f);

    bool plate_rafter = false, rafter_block = false;
    for (const auto& b : solver.bonds()) {
        uint32_t lo = std::min(b.chunk_a, b.chunk_b), hi = std::max(b.chunk_a, b.chunk_b);
        if (lo == std::min(plate, rafter) && hi == std::max(plate, rafter)) plate_rafter = true;
        if (lo == std::min(rafter, block) && hi == std::max(rafter, block)) rafter_block = true;
    }
    CHECK(plate_rafter);
    CHECK(!rafter_block);

    // Convex chunk from points: a slanted plank given only as corner points gets a tight oriented frame
    std::vector<Vec3> plank_pts;
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                plank_pts.push_back(Vec3{3.0f, 2.0f, 0.0f} + tilt.rotate({sx * 1.0f, sy * 0.05f, sz * 0.15f}));
    uint32_t plank = solver.add_convex_chunk(plank_pts, DestructionMaterialType::WOOD);
    CHECK(plank != UINT32_MAX);
    const auto& pc = solver.chunks()[plank];
    CHECK(std::abs(pc.geometry.volume - 2.0f * 0.1f * 0.3f) < 0.002f);
    CHECK((pc.rest_pos - Vec3{3.0f, 2.0f, 0.0f}).length() < 0.01f);
    float he_min = std::min({pc.half_extents.x, pc.half_extents.y, pc.half_extents.z});
    float he_max = std::max({pc.half_extents.x, pc.half_extents.y, pc.half_extents.z});
    CHECK(std::abs(he_min - 0.05f) < 0.005f); // tight box, not the 0.74 m fat AABB of a slanted plank
    CHECK(std::abs(he_max - 1.0f) < 0.01f);
    CHECK(solver.add_convex_chunk({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}, DestructionMaterialType::WOOD) == UINT32_MAX);

    // A wheel built from its rim points rolls; the same push on a box of equal size just skids to a stop
    auto run_push = [](bool wheel) {
        StructuralDestructionSolver s;
        s.config().resting_roll_damping = 0.0f;
        uint32_t id;
        if (wheel) {
            std::vector<Vec3> rim;
            for (int k = 0; k < 24; ++k) {
                float a = 6.2831853f * static_cast<float>(k) / 24.0f;
                rim.push_back({0.4f * std::cos(a), 0.4f + 0.4f * std::sin(a), -0.08f});
                rim.push_back({0.4f * std::cos(a), 0.4f + 0.4f * std::sin(a), 0.08f});
            }
            id = s.add_convex_chunk(rim, DestructionMaterialType::WOOD);
        } else {
            id = s.add_chunk({0.0f, 0.4f, 0.0f}, Quat{}, {0.4f, 0.4f, 0.08f}, DestructionMaterialType::WOOD);
        }
        CHECK(id != UINT32_MAX);
        s.analyze_structure();
        s.release_chunk(id, {3.0f, 0.0f, 0.0f});
        float max_spin = 0.0f;
        for (int f = 0; f < 180; ++f) {
            s.step(1.0f / 60.0f);
            int32_t ii = s.chunks()[id].island_index;
            if (ii >= 0) max_spin = std::max(max_spin, std::abs(s.islands()[static_cast<uint32_t>(ii)].ang_vel.z));
        }
        return std::make_pair(s.chunks()[id].pos.x, max_spin);
    };
    auto [wheel_x, wheel_spin] = run_push(true);
    auto [box_x, box_spin] = run_push(false);
    CHECK(wheel_x > box_x + 0.5f);
    CHECK(wheel_spin > 2.0f);

    std::printf("[PASS] test_rotated_and_convex_chunks_contact_bonds_and_rolling (bonds=%zu, wheel_x=%.2f spin=%.1f, box_x=%.2f spin=%.1f)\n",
                solver.bonds().size(), wheel_x, wheel_spin, box_x, box_spin);
}

static void test_body_contact_uses_convex_hull_not_bounding_box() {
    // A diamond (octahedron, r = 0.5) falls past a fixed block that sits in the corner of the diamond's
    // bounding box but outside its hull (|x| + |z| = 0.6 at the nearest block edge): it must not be deflected
    StructuralDestructionSolver solver;
    uint32_t diamond = solver.add_convex_chunk(
        {{0.5f, 3.0f, 0.0f}, {-0.5f, 3.0f, 0.0f}, {0.0f, 3.5f, 0.0f}, {0.0f, 2.5f, 0.0f}, {0.0f, 3.0f, 0.5f}, {0.0f, 3.0f, -0.5f}},
        DestructionMaterialType::STONE);
    CHECK(diamond != UINT32_MAX);
    solver.add_chunk({0.55f, 1.5f, 0.55f}, Quat{}, {0.25f, 0.25f, 0.25f}, DestructionMaterialType::STONE,
                     ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    solver.analyze_structure();
    solver.release_chunk(diamond, {0.0f, 0.0f, 0.0f});
    float drift = -1.0f;
    for (int f = 0; f < 240; ++f) {
        solver.step(1.0f / 60.0f);
        const Vec3& p = solver.chunks()[diamond].pos;
        if (p.y < 0.9f) { drift = std::sqrt(p.x * p.x + p.z * p.z); break; }
    }
    CHECK(drift >= 0.0f);
    CHECK(drift < 0.02f);

    // Moved under the block's edge line the hulls do meet, and the diamond is stopped or pushed aside
    StructuralDestructionSolver hit;
    uint32_t d2 = hit.add_convex_chunk(
        {{0.5f, 3.0f, 0.0f}, {-0.5f, 3.0f, 0.0f}, {0.0f, 3.5f, 0.0f}, {0.0f, 2.5f, 0.0f}, {0.0f, 3.0f, 0.5f}, {0.0f, 3.0f, -0.5f}},
        DestructionMaterialType::STONE);
    hit.add_chunk({0.45f, 1.5f, 0.0f}, Quat{}, {0.25f, 0.25f, 0.25f}, DestructionMaterialType::STONE,
                  ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    hit.analyze_structure();
    hit.release_chunk(d2, {0.0f, 0.0f, 0.0f});
    float hit_drift = 0.0f;
    for (int f = 0; f < 240; ++f) {
        hit.step(1.0f / 60.0f);
        const Vec3& p = hit.chunks()[d2].pos;
        hit_drift = std::max(hit_drift, std::sqrt(p.x * p.x + p.z * p.z));
        if (p.y < 0.9f) break;
    }
    CHECK(hit_drift > 0.05f);

    std::printf("[PASS] test_body_contact_uses_convex_hull_not_bounding_box (miss_drift=%.4f, hit_drift=%.2f)\n", drift, hit_drift);
}

static void test_split_chunk_along_cut() {
    // 1. Direct split of a tall grounded post: the stub stays, the top becomes its own falling chunk
    StructuralDestructionSolver post;
    uint32_t p0 = post.add_chunk({0.0f, 1.0f, 0.0f}, Quat{}, {0.15f, 1.0f, 0.15f}, DestructionMaterialType::WOOD,
                                 ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    post.analyze_structure();
    const float vol0 = post.chunks()[p0].geometry.volume;
    const float mass0 = post.chunks()[p0].mass;
    CHECK(post.split_chunk(p0, {0.0f, 5.0f, 0.0f}, {0, 1, 0}) == UINT32_MAX);   // plane misses
    CHECK(post.split_chunk(p0, {0.0f, 1.99f, 0.0f}, {0, 1, 0}) == UINT32_MAX);  // sliver refused
    CHECK(post.chunks().size() == 1u);
    uint32_t p1 = post.split_chunk(p0, {0.0f, 1.2f, 0.0f}, {0, 1, 0});
    CHECK(p1 == 1u);
    const auto& stub = post.chunks()[p0];
    const auto& top = post.chunks()[p1];
    CHECK(std::abs(stub.geometry.volume - 0.3f * 1.2f * 0.3f) < 0.002f);
    CHECK(std::abs(top.geometry.volume - 0.3f * 0.8f * 0.3f) < 0.002f);
    CHECK(std::abs(stub.geometry.volume + top.geometry.volume - vol0) < 0.002f);
    CHECK(std::abs(stub.mass + top.mass - mass0) < 0.01f * mass0);
    CHECK(std::abs(stub.rest_pos.y - 0.6f) < 0.01f);
    CHECK(std::abs(top.rest_pos.y - 1.6f) < 0.01f);
    CHECK(std::abs(stub.half_extents.y - 0.6f) < 0.01f && std::abs(top.half_extents.y - 0.4f) < 0.01f);
    CHECK(post.chunk_state(p0) == ChunkSimState::STATIC);
    CHECK(post.chunk_state(p1) != ChunkSimState::STATIC);
    CHECK((post.chunks()[p0].flags & CHUNK_GROUNDED) != 0);
    CHECK((post.chunks()[p1].flags & CHUNK_GROUNDED) == 0);
    std::vector<DestructionEvent> events;
    post.drain_events(events);
    bool split_event = false;
    for (const auto& e : events) {
        if (e.type == DestructionEvent::CHUNK_SPLIT && e.chunks.size() == 2u && e.chunks[0] == p0 && e.chunks[1] == p1) split_event = true;
    }
    CHECK(split_event);
    for (int f = 0; f < 120; ++f) post.step(1.0f / 60.0f);
    CHECK(post.chunks()[p1].pos.is_finite());
    CHECK(post.chunk_state(p0) == ChunkSimState::STATIC);

    // 2. Blade through the middle piece of a beam. Wood is cut in two (the half on the anchored side
    //    stays, the rest falls together with the free end); stone is not; a blade that only goes
    //    part of the way through does not split either.
    auto build_beam = [](StructuralDestructionSolver& s, DestructionMaterialType mat) {
        for (int i = 0; i < 3; ++i) {
            s.add_chunk({0.5f + 1.0f * i, 2.0f, 0.0f}, Quat{}, {0.5f, 0.1f, 0.1f}, mat, ChunkRole::STRUCTURAL,
                        i == 0 ? CHUNK_GROUNDED : CHUNK_NONE);
        }
        s.auto_generate_bonds(0.06f, 1.0f);
        s.analyze_structure();
    };
    const Vec3 from{1.5f, 2.4f, -0.4f}, to{1.5f, 2.4f, 0.4f}, down{0.0f, -0.8f, 0.0f};

    StructuralDestructionSolver wood;
    build_beam(wood, DestructionMaterialType::WOOD);
    CHECK(wood.apply_cut(from, to, {0.0f, -0.35f, 0.0f}, 1.25f, DamageType::SLASH, 0.0f, true) == 0u); // only nicks the top
    CHECK(wood.last_cut_split_count() == 0u && wood.chunks().size() == 3u);
    CHECK(wood.apply_cut(from, to, down, 1.25f, DamageType::SLASH, 0.0f, false) == 0u);                // splitting not asked for
    CHECK(wood.chunks().size() == 3u);
    CHECK(wood.apply_cut(from, to, down, 1.25f, DamageType::SLASH, 0.5f, true) == 0u);                 // no joint crossed...
    CHECK(wood.last_cut_split_count() == 1u && wood.chunks().size() == 4u);                             // ...but the piece is cut
    const uint32_t half_a = 1u, half_b = 3u;
    const uint32_t anchored = (wood.chunks()[half_a].rest_pos.x < wood.chunks()[half_b].rest_pos.x) ? half_a : half_b;
    const uint32_t loose = (anchored == half_a) ? half_b : half_a;
    CHECK(std::abs(wood.chunks()[anchored].rest_pos.x - 1.25f) < 0.01f);
    CHECK(std::abs(wood.chunks()[loose].rest_pos.x - 1.75f) < 0.01f);
    CHECK(wood.chunk_state(0) == ChunkSimState::STATIC);
    CHECK(wood.chunk_state(anchored) == ChunkSimState::STATIC);
    CHECK(wood.chunk_state(loose) == ChunkSimState::FALLING);
    CHECK(wood.chunk_state(2) == ChunkSimState::FALLING);
    CHECK(wood.chunks()[loose].island_index == wood.chunks()[2].island_index); // still one piece with the free end
    for (int f = 0; f < 90; ++f) wood.step(1.0f / 60.0f);
    CHECK(wood.chunks()[loose].pos.y < 1.0f);
    CHECK(wood.chunk_state(anchored) == ChunkSimState::STATIC);

    StructuralDestructionSolver stone;
    build_beam(stone, DestructionMaterialType::STONE);
    stone.apply_cut(from, to, down, 1.25f, DamageType::SLASH, 0.0f, true);
    CHECK(stone.last_cut_split_count() == 0u && stone.chunks().size() == 3u);

    // 3. A plank already in the air is cut into two separate falling bodies that keep its motion
    StructuralDestructionSolver air;
    uint32_t plank = air.add_chunk({0.0f, 6.0f, 0.0f}, Quat{}, {0.8f, 0.05f, 0.2f}, DestructionMaterialType::WOOD);
    air.analyze_structure();
    air.release_chunk(plank, {1.5f, 0.0f, 0.0f});
    for (int f = 0; f < 20; ++f) air.step(1.0f / 60.0f);
    const Vec3 c = air.chunks()[plank].pos;
    const Vec3 vel_before = air.islands()[static_cast<size_t>(air.chunks()[plank].island_index)].vel;
    air.apply_cut(c + Vec3{0.0f, 0.5f, -0.6f}, c + Vec3{0.0f, 0.5f, 0.6f}, {0.0f, -1.0f, 0.0f}, 1.25f, DamageType::SLASH, 0.0f, true);
    CHECK(air.last_cut_split_count() == 1u && air.chunks().size() == 2u);
    const int32_t ia = air.chunks()[0].island_index, ib = air.chunks()[1].island_index;
    CHECK(ia >= 0 && ib >= 0 && ia != ib);
    CHECK((air.islands()[static_cast<size_t>(ia)].vel - vel_before).length() < 0.3f);
    CHECK((air.islands()[static_cast<size_t>(ib)].vel - vel_before).length() < 0.3f);
    CHECK(std::abs(air.chunks()[0].half_extents.x - 0.4f) < 0.05f && std::abs(air.chunks()[1].half_extents.x - 0.4f) < 0.05f);
    int sleep_frame = -1;
    for (int f = 0; f < 600; ++f) {
        air.step(1.0f / 60.0f);
        if (air.chunk_state(0) == ChunkSimState::SLEEPING && air.chunk_state(1) == ChunkSimState::SLEEPING) { sleep_frame = f; break; }
    }
    CHECK(sleep_frame >= 0);

    std::printf("[PASS] test_split_chunk_along_cut (post_vols=%.3f+%.3f, beam_chunks=%zu, air_sleep_frame=%d)\n",
                stub.geometry.volume, top.geometry.volume, wood.chunks().size(), sleep_frame);
}

static void test_resting_pieces_settle_and_sleep() {
    // Severed post segments (one may end up balanced on the other) and a tipped-over wheel with zero
    // rolling resistance must all come to rest and report it, instead of creeping / wobbling forever
    StructuralDestructionSolver solver;
    build_post(solver, DestructionMaterialType::WOOD, 5);
    CHECK(solver.apply_cut({-0.5f, 1.2f, -0.5f}, {-0.5f, 1.2f, 0.5f}, {1.0f, 0.0f, 0.0f}, 1.25f, DamageType::SLASH, 1.0f) == 1u);
    int post_frames = -1;
    for (int f = 0; f < 900; ++f) {
        solver.step(1.0f / 60.0f);
        if (solver.chunk_state(3) == ChunkSimState::SLEEPING && solver.chunk_state(4) == ChunkSimState::SLEEPING) { post_frames = f; break; }
    }
    CHECK(post_frames >= 0);
    CHECK(solver.stats().active_physical_islands == 0u);

    StructuralDestructionSolver ws;
    ws.config().resting_roll_damping = 0.0f;
    std::vector<Vec3> rim;
    for (int k = 0; k < 24; ++k) {
        float a = 6.2831853f * static_cast<float>(k) / 24.0f;
        rim.push_back({0.4f * std::cos(a), 0.4f + 0.4f * std::sin(a), -0.08f});
        rim.push_back({0.4f * std::cos(a), 0.4f + 0.4f * std::sin(a), 0.08f});
    }
    uint32_t wheel = ws.add_convex_chunk(rim, DestructionMaterialType::WOOD);
    ws.analyze_structure();
    ws.release_chunk(wheel, {3.0f, 0.0f, 0.0f});
    int wheel_frames = -1;
    for (int f = 0; f < 900; ++f) {
        ws.step(1.0f / 60.0f);
        if (ws.chunk_state(wheel) == ChunkSimState::SLEEPING) { wheel_frames = f; break; }
    }
    CHECK(wheel_frames >= 0);

    std::printf("[PASS] test_resting_pieces_settle_and_sleep (post_frames=%d, wheel_frames=%d)\n", post_frames, wheel_frames);
}

static void test_state_roundtrip_restores_removed_chunks_and_rubble_poses() {
    StructuralDestructionSolver src;
    build_post(src, DestructionMaterialType::WOOD, 5);
    src.apply_cut({-0.5f, 1.2f, -0.5f}, {-0.5f, 1.2f, 0.5f}, {1.0f, 0.0f, 0.0f}, 1.25f, DamageType::SLASH, 1.0f);
    for (int f = 0; f < 900; ++f) src.step(1.0f / 60.0f);
    CHECK(src.destroy_chunk(1, false)); // chunk 2 above it starts falling
    for (int f = 0; f < 20; ++f) src.step(1.0f / 60.0f);
    CHECK(src.chunk_state(3) == ChunkSimState::SLEEPING);
    CHECK(src.chunk_state(2) == ChunkSimState::FALLING);

    std::vector<uint8_t> blob = src.serialize_state();
    StructuralDestructionSolver dst;
    build_post(dst, DestructionMaterialType::WOOD, 5);
    CHECK(dst.deserialize_state(blob.data(), blob.size()));

    float max_pos_err = 0.0f;
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK(dst.chunk_state(i) == src.chunk_state(i));
        if (src.chunk_state(i) == ChunkSimState::DESTROYED) continue;
        max_pos_err = std::max(max_pos_err, (dst.chunks()[i].pos - src.chunks()[i].pos).length());
        Vec3 up_src = src.chunks()[i].rot.rotate({0, 1, 0});
        Vec3 up_dst = dst.chunks()[i].rot.rotate({0, 1, 0});
        CHECK(up_src.dot(up_dst) > 0.999f);
    }
    CHECK(max_pos_err < 0.01f);
    CHECK(dst.stats().broken_bonds == src.stats().broken_bonds);
    std::vector<DebrisSpawnRequest> debris;
    dst.drain_debris_requests(debris);
    CHECK(debris.empty()); // loading must not replay debris bursts

    // The body that was still falling (chunk 2) resumes with its velocity, so both copies stay in step
    const auto& src_isl = src.islands()[static_cast<size_t>(src.chunks()[2].island_index)];
    const auto& dst_isl = dst.islands()[static_cast<size_t>(dst.chunks()[2].island_index)];
    CHECK(src_isl.vel.length() > 1.0f);
    CHECK((dst_isl.vel - src_isl.vel).length() < 0.02f);
    CHECK((dst_isl.ang_vel - src_isl.ang_vel).length() < 0.01f);
    for (int f = 0; f < 6; ++f) { src.step(1.0f / 60.0f); dst.step(1.0f / 60.0f); }
    CHECK((dst.chunks()[2].pos - src.chunks()[2].pos).length() < 0.02f);

    // Truncated and foreign blobs are rejected; the old bonds-only format still loads
    CHECK(!dst.deserialize_state(blob.data(), blob.size() - 1));
    std::vector<uint8_t> bad = blob;
    bad[3] = '9';
    CHECK(!dst.deserialize_state(bad.data(), bad.size()));
    StructuralDestructionSolver legacy;
    build_post(legacy, DestructionMaterialType::WOOD, 5);
    std::vector<uint8_t> v1 = {'X', 'D', 'S', '1', 5, 0, 0, 0, 4, 0, 0, 0, 0x04, 0, 0, 0, 0, 0};
    CHECK(legacy.deserialize_state(v1.data(), v1.size()));
    CHECK(legacy.stats().broken_bonds == 1u);
    CHECK(legacy.chunk_state(3) == ChunkSimState::FALLING);

    std::printf("[PASS] test_state_roundtrip_restores_removed_chunks_and_rubble_poses (bytes=%zu, max_pos_err=%.4f)\n", blob.size(), max_pos_err);
}

static void test_wake_threshold_and_fire_rate_parameters() {
    // A slow passer-by wakes settled rubble by default, but not once the wake threshold is raised
    auto passer_by_wakes = [](float wake_threshold) {
        StructuralDestructionSolver s;
        s.config().wake_speed_threshold = wake_threshold;
        uint32_t id = s.add_chunk({0.0f, 0.15f, 0.0f}, Quat{}, {0.15f, 0.15f, 0.15f}, DestructionMaterialType::WOOD);
        s.analyze_structure();
        s.release_chunk(id);
        for (int f = 0; f < 240; ++f) s.step(1.0f / 60.0f);
        CHECK(s.chunk_state(id) == ChunkSimState::SLEEPING);
        Collider walker;
        walker.type = ColliderType::SPHERE;
        walker.radius = 0.4f;
        walker.pos_a = {0.6f, 0.4f, 0.0f}; // inside the wake radius, but not overlapping the crate
        walker.velocity = {0.0f, 0.0f, 1.0f};
        s.set_colliders({walker});
        s.step(1.0f / 60.0f);
        return s.chunk_state(id) == ChunkSimState::FALLING;
    };
    CHECK(passer_by_wakes(0.2f));
    CHECK(!passer_by_wakes(2.0f));

    // Fire pacing is a material parameter: zero bond burn rate keeps a burning post standing
    auto burned_bonds = [](float bond_burn_rate) {
        StructuralDestructionSolver s;
        DestructionMaterial wood = DestructionMaterial::preset(DestructionMaterialType::WOOD);
        wood.fire_bond_burn_rate = bond_burn_rate;
        s.set_material(DestructionMaterialType::WOOD, wood);
        build_post(s, DestructionMaterialType::WOOD, 5);
        s.ignite_at({0.0f, 1.0f, 0.0f}, 2.0f, 1.0f);
        for (int f = 0; f < 240; ++f) s.step(1.0f / 60.0f);
        return s.stats().broken_bonds;
    };
    uint32_t default_burn = burned_bonds(0.58f);
    uint32_t no_burn = burned_bonds(0.0f);
    CHECK(default_burn > 0u);
    CHECK(no_burn == 0u);

    std::printf("[PASS] test_wake_threshold_and_fire_rate_parameters (burned_default=%u, burned_zero_rate=%u)\n", default_burn, no_burn);
}

static void test_inplace_quickload_and_incremental_convex_hull() {
    // 1. In-place quickload: serialize intact -> collapse & destroy -> deserialize intact onto the SAME solver
    StructuralDestructionSolver s;
    for (int i = 0; i < 4; ++i) {
        s.add_chunk({0.0f, 0.25f + 0.5f * i, 0.0f}, Quat{}, {0.25f, 0.25f, 0.25f},
                    DestructionMaterialType::WOOD, ChunkRole::STRUCTURAL,
                    i == 0 ? CHUNK_GROUNDED : CHUNK_NONE);
    }
    s.auto_generate_bonds(0.06f, 1.0f);
    s.analyze_structure();
    CHECK(s.is_intact());
    const std::vector<uint8_t> intact_blob = s.serialize_state();

    // Damage, release, destroy, and step so chunks fall and an island is live
    CHECK(s.destroy_chunk(3, false));
    CHECK(s.release_chunk(2, {2.0f, 0.5f, 0.0f}));
    for (int f = 0; f < 30; ++f) s.step(1.0f / 60.0f);
    CHECK(!s.is_intact());
    CHECK(s.chunk_state(3) == ChunkSimState::DESTROYED);
    CHECK(s.chunk_state(2) == ChunkSimState::FALLING);
    const std::vector<uint8_t> mid_blob = s.serialize_state();
    const Vec3 mid_pos_2 = s.chunks()[2].pos;

    // Quickload back to intact in-place
    CHECK(s.deserialize_state(intact_blob.data(), intact_blob.size()));
    CHECK(s.is_intact());
    CHECK(s.islands().empty());
    for (uint32_t i = 0; i < 4u; ++i) {
        CHECK(s.chunk_state(i) == ChunkSimState::STATIC);
        CHECK((s.chunks()[i].pos - s.chunks()[i].rest_pos).length() < 1e-4f);
    }
    for (const auto& b : s.bonds()) {
        CHECK(!b.broken);
        CHECK(std::abs(b.health - 1.0f) < 1e-4f);
    }

    // Quickload forward again to the mid-collapse snapshot in-place
    CHECK(s.deserialize_state(mid_blob.data(), mid_blob.size()));
    CHECK(!s.is_intact());
    CHECK(s.chunk_state(3) == ChunkSimState::DESTROYED);
    CHECK(s.chunk_state(2) == ChunkSimState::FALLING);
    CHECK((s.chunks()[2].pos - mid_pos_2).length() < 0.01f);

    // 2. Incremental 3D convex hull on a 64-point Fibonacci sphere (exact volume & outward normals)
    std::vector<Vec3> sphere_pts;
    sphere_pts.reserve(64);
    constexpr float kTestPi = 3.14159265358979323846f;
    const float golden = kTestPi * (3.0f - std::sqrt(5.0f));
    for (uint32_t k = 0; k < 64u; ++k) {
        float y = 1.0f - 2.0f * (static_cast<float>(k) + 0.5f) / 64.0f;
        float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
        float a = golden * static_cast<float>(k);
        sphere_pts.push_back({std::cos(a) * r, y, std::sin(a) * r});
    }
    ConvexPolyhedron hull = make_convex_hull(sphere_pts);
    finalize_convex_polyhedron(hull);
    CHECK(!hull.empty());
    CHECK(hull.faces.size() >= 60u);
    const float exact_unit_sphere_vol = (4.0f / 3.0f) * kTestPi;
    CHECK(hull.volume > exact_unit_sphere_vol * 0.80f && hull.volume <= exact_unit_sphere_vol * 1.01f);
    for (const auto& f : hull.faces) {
        CHECK(f.verts.size() >= 3u);
        // Every face normal must point outward from the centre
        CHECK(f.normal.dot(f.verts[0]) > 0.5f);
    }

    std::printf("[PASS] test_inplace_quickload_and_incremental_convex_hull (sphere_faces=%zu, vol=%.3f)\n",
                hull.faces.size(), hull.volume);
}

int main() {
    test_3d_voronoi_volume_conservation_and_dual_faces();
    test_wooden_barrel_voronoi_and_visual_riders();
    test_wooden_crate_convex_raycast_and_collider_impact();
    test_voronoi_brick_wall_partial_breach();
    test_two_story_voronoi_building_6dof_collapse_and_rebar();
    test_steamdeck_budget_overflow_spillover();
    test_debris_pool_ring_buffer_and_lifecycle();
    test_scalability_quality_tiers_and_rough_interiors();
    test_xpbd_structural_hinges_domino_crushing_and_walkable_rubble();
    test_fantasy_materials_watchtower_and_crush_query();
    test_damage_types_fire_collapse_rubble_kick_and_serialization();
    test_sdf_arbitrary_mesh_slicing_crater_carving_and_disk_baking();
    test_sdf_cut_in_half_flood_fill_and_idle_motion_skip();
    test_sloped_mountain_terrain_rubble_rolling();
    test_multi_structure_parallel_batch_stepping_24_buildings();
    test_foundation_vs_floating_overhang_grounding_diagnostics();
    test_cpu_chunk_state_release_destroy_and_island_events();
    test_blade_cut_severs_only_crossed_bonds();
    test_rotated_and_convex_chunks_contact_bonds_and_rolling();
    test_wake_threshold_and_fire_rate_parameters();
    test_resting_pieces_settle_and_sleep();
    test_state_roundtrip_restores_removed_chunks_and_rubble_poses();
    test_body_contact_uses_convex_hull_not_bounding_box();
    test_split_chunk_along_cut();
    test_inplace_quickload_and_incremental_convex_hull();
    std::printf("ALL SOTA STRUCTURAL DESTRUCTION TESTS PASSED!\n");
    return 0;
}
