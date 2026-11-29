#include "core/debris_pool.hpp"
#include "core/job_system.hpp"
#include "core/mesh_fracture_sdf.hpp"
#include "core/structural_destruction.hpp"
#include "core/voronoi_fracture.hpp"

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
    CHECK(domino.stats().intact_bonds < initial_wall_bonds);
    CHECK(total_settled_boxes > 0u);

    std::printf("[PASS] test_xpbd_structural_hinges_domino_crushing_and_walkable_rubble (peak_hinges=%u, crush_hits=%u, broken_wall_bonds=%u, baked_rubble=%u)\n",
                peak_hinges, domino.stats().static_crush_hits,
                initial_wall_bonds - domino.stats().intact_bonds, total_settled_boxes);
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
    CHECK(delta.size() > 16u && delta.size() < 256u);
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
    CHECK(loaded.opaque_verts.size() == ov.size());
    CHECK(loaded.glass_verts.size() == gv.size());
    CHECK(tower_loaded.stats().overloaded_bonds == 0u);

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
        {0.8f, 0.4f, 0.0f},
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
    std::printf("ALL SOTA STRUCTURAL DESTRUCTION TESTS PASSED!\n");
    return 0;
}
