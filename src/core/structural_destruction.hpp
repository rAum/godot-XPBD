#pragma once

#include "job_system.hpp"
#include "voronoi_fracture.hpp"
#include "xpbd_types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// SOTA 3-Layer Hybrid Physical + Visual-Only Structural Destruction Engine
//
// Upgrades over classic block destruction:
//   1. Exact 3D Half-Space Convex Voronoi Polyhedra (irregular jagged rubble,
//      anisotropic wood splinters/staves, radial spiderweb glass shards, smooth
//      zero-seam exterior normals + rough fractured interior cores)
//   2. Iterative 6-DOF Primal-Dual Force & Moment Equilibrium Solver
//      (true compression arches, cantilevers, Rankine/Mohr-Coulomb fracture,
//      and ductile plastic yield for steel/rebar)
//   3. Exact Convex-Hull Vertex World Contact + 3D SAT OBB-vs-OBB Island
//      Stacking + Impact-Driven Sub-Fracture + Protruding Rebar Events
//   4. Single-Draw-Call GPU Transform-Palette Export (16 floats/chunk RGBAF
//      texture driving a unified ArrayMesh of all unique Voronoi polyhedra)
//   5. Hybrid Layer-2 GPU Visual Debris + Layer-3 Visual-Only Riders +
//      Steam Deck active-island budget spillover!
// -----------------------------------------------------------------------------

enum class ChunkRole : uint8_t {
    STRUCTURAL      = 0, // Load-bearing column/beam/wall/slab (highest physical priority)
    PHYSICAL_DEBRIS = 1, // Medium physical chunk (barrel stave, masonry chunk, crate board)
    VISUAL_ONLY     = 2  // Cosmetic rider (window glass, barrel iron hoop, roof trim) -> Layer 2 on detach
};

enum class DestructionMaterialType : uint8_t {
    WOOD        = 0, // Oak planks/staves: light, splintery, modest ductility
    BRICK       = 1, // Clay brick & mortar: crisp masonry fracture, weak mortar tension
    CONCRETE    = 2, // Reinforced concrete: heavy compression + exposed bent rebar stubs
    STEEL       = 3, // Forged iron/steel: huge strength, high plastic ductility, spark bursts
    GLASS       = 4, // Architectural glass: translucent Fresnel, radial spiderweb shards
    STONE       = 5, // Ashlar castle stone / granite: ultra-high compression, massive crushing weight
    TIMBER_LOG  = 6, // Heavy medieval timber beams: dense oak, ductile sagging/hinging before snap
    ICE         = 7, // Enchanted/glacial ice: translucent frosty Fresnel, ultra-low friction (slides!)
    CRYSTAL     = 8, // Arcane mana crystal: glowing translucent Fresnel, bouncy explosive shatter
    COBBLESTONE = 9, // Rustic fieldstone & weak lime mortar: dramatic cascading ruin avalanches
    COUNT       = 10
};

inline bool is_translucent_material(DestructionMaterialType t) {
    return t == DestructionMaterialType::GLASS ||
           t == DestructionMaterialType::ICE ||
           t == DestructionMaterialType::CRYSTAL;
}

inline bool is_brittle_masonry_material(DestructionMaterialType t) {
    return t == DestructionMaterialType::BRICK ||
           t == DestructionMaterialType::COBBLESTONE ||
           t == DestructionMaterialType::ICE ||
           t == DestructionMaterialType::CRYSTAL;
}

inline bool is_flammable_material(DestructionMaterialType t) {
    return t == DestructionMaterialType::WOOD ||
           t == DestructionMaterialType::TIMBER_LOG;
}

// Fantasy & Action Damage Types -> realistic per-material resistance/vulnerability multipliers!
enum class DamageType : uint8_t {
    GENERIC   = 0,
    BLUNT     = 1, // Warhammers, boulders, rams -> crushes stone/brick/ice/crystal
    SLASH     = 2, // Swords, axes -> cleaves wood/timber/ice, glances off stone/steel
    PIERCE    = 3, // Arrows, spears -> chips wood/glass/ice, bounces off masonry
    FIRE      = 4, // Fireballs, torches -> ignites wood/timber, melts ice rapidly
    FROST     = 5, // Ice spells -> chills/shatters glass, spares ice
    EXPLOSIVE = 6, // Bombs, cannonballs, siege blasts -> strong broad demolition
    ARCANE    = 7  // Magic bolts -> shatters mana crystal & weakens masonry
};

float damage_multiplier(DestructionMaterialType mat, DamageType dmg);

struct DestructionMaterial {
    DestructionMaterialType type = DestructionMaterialType::CONCRETE;
    float density = 2200.0f;               // kg/m^3
    float compressive_strength = 520000.0f; // N/m^2
    float tensile_strength = 65000.0f;      // N/m^2
    float shear_strength = 140000.0f;       // N/m^2
    float bending_strength = 160000.0f;     // N*m / m^2
    float ductility = 0.0f;                 // 0 = brittle (brick/glass/ice/crystal), >0 = plastic sag before snap
    float restitution = 0.12f;
    float friction = 0.65f;
    float color[4] = {0.62f, 0.60f, 0.56f, 1.0f};
    uint8_t debris_burst_count = 6;
    // Fire pacing (only meaningful on flammable materials):
    float fire_spread_rate = 0.42f;     // burn_intensity/s gained from a burning neighbour across an intact bond
    float fire_bond_burn_rate = 0.58f;  // bond health/s lost at full burn intensity

    static DestructionMaterial preset(DestructionMaterialType t) {
        DestructionMaterial m;
        m.type = t;
        switch (t) {
            case DestructionMaterialType::WOOD:
                m.density = 620.0f;
                m.compressive_strength = 420000.0f;
                m.tensile_strength = 340000.0f;
                m.shear_strength = 220000.0f;
                m.bending_strength = 320000.0f;
                m.ductility = 0.18f;
                m.restitution = 0.22f;
                m.friction = 0.58f;
                m.color[0] = 0.56f; m.color[1] = 0.36f; m.color[2] = 0.20f; m.color[3] = 1.0f;
                m.debris_burst_count = 7;
                break;
            case DestructionMaterialType::BRICK:
                m.density = 1800.0f;
                m.compressive_strength = 1350000.0f;
                m.tensile_strength = 180000.0f;
                m.shear_strength = 420000.0f;
                m.bending_strength = 460000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.09f;
                m.friction = 0.76f;
                m.color[0] = 0.66f; m.color[1] = 0.29f; m.color[2] = 0.21f; m.color[3] = 1.0f;
                m.debris_burst_count = 6;
                break;
            case DestructionMaterialType::CONCRETE:
                m.density = 2400.0f;
                m.compressive_strength = 2200000.0f;
                m.tensile_strength = 340000.0f;
                m.shear_strength = 680000.0f;
                m.bending_strength = 780000.0f;
                m.ductility = 0.12f; // Reinforced rebar gives brief crack/sag before snap
                m.restitution = 0.07f;
                m.friction = 0.78f;
                m.color[0] = 0.62f; m.color[1] = 0.62f; m.color[2] = 0.63f; m.color[3] = 1.0f;
                m.debris_burst_count = 8;
                break;
            case DestructionMaterialType::STEEL:
                m.density = 7600.0f;
                m.compressive_strength = 4800000.0f;
                m.tensile_strength = 4200000.0f;
                m.shear_strength = 3000000.0f;
                m.bending_strength = 3600000.0f;
                m.ductility = 0.45f;
                m.restitution = 0.26f;
                m.friction = 0.45f;
                m.color[0] = 0.26f; m.color[1] = 0.29f; m.color[2] = 0.34f; m.color[3] = 1.0f;
                m.debris_burst_count = 4;
                break;
            case DestructionMaterialType::GLASS:
                m.density = 2500.0f;
                m.compressive_strength = 120000.0f;
                m.tensile_strength = 18000.0f;
                m.shear_strength = 24000.0f;
                m.bending_strength = 18000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.15f;
                m.friction = 0.40f;
                m.color[0] = 0.56f; m.color[1] = 0.80f; m.color[2] = 0.92f; m.color[3] = 0.68f;
                m.debris_burst_count = 10;
                break;
            case DestructionMaterialType::STONE:
                // Heavy chiselled castle granite/ashlar: massive compression load-bearing, crushes timber/cobble below!
                m.density = 2650.0f;
                m.compressive_strength = 3400000.0f;
                m.tensile_strength = 210000.0f;
                m.shear_strength = 540000.0f;
                m.bending_strength = 520000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.08f;
                m.friction = 0.82f;
                m.color[0] = 0.49f; m.color[1] = 0.48f; m.color[2] = 0.45f; m.color[3] = 1.0f;
                m.debris_burst_count = 7;
                break;
            case DestructionMaterialType::TIMBER_LOG:
                // Heavy medieval oak beams: tough, ductile creaking & sagging before splintering!
                m.density = 780.0f;
                m.compressive_strength = 580000.0f;
                m.tensile_strength = 480000.0f;
                m.shear_strength = 300000.0f;
                m.bending_strength = 460000.0f;
                m.ductility = 0.28f;
                m.restitution = 0.18f;
                m.friction = 0.64f;
                m.color[0] = 0.36f; m.color[1] = 0.23f; m.color[2] = 0.13f; m.color[3] = 1.0f;
                m.debris_burst_count = 8;
                break;
            case DestructionMaterialType::ICE:
                // Glacial/enchanted ice: translucent cyan Fresnel, ultra-slippery sliding rubble, brittle shatter!
                m.density = 920.0f;
                m.compressive_strength = 360000.0f;
                m.tensile_strength = 95000.0f;
                m.shear_strength = 120000.0f;
                m.bending_strength = 110000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.22f;
                m.friction = 0.06f; // Broken ice chunks genuinely slide across the ground!
                m.color[0] = 0.68f; m.color[1] = 0.90f; m.color[2] = 1.00f; m.color[3] = 0.78f;
                m.debris_burst_count = 11;
                break;
            case DestructionMaterialType::CRYSTAL:
                // Arcane mana crystal: glowing translucent amethyst, hard until cracked then explosive bouncy shatter!
                m.density = 2600.0f;
                m.compressive_strength = 950000.0f;
                m.tensile_strength = 140000.0f;
                m.shear_strength = 200000.0f;
                m.bending_strength = 180000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.42f; // Bouncy crystalline shards!
                m.friction = 0.28f;
                m.color[0] = 0.72f; m.color[1] = 0.34f; m.color[2] = 0.98f; m.color[3] = 0.85f;
                m.debris_burst_count = 12;
                break;
            case DestructionMaterialType::COBBLESTONE:
            case DestructionMaterialType::COUNT:
                // Rustic fieldstone + crumbly weak lime mortar: fun cascading fantasy ruin avalanches!
                m.density = 2250.0f;
                m.compressive_strength = 1850000.0f;
                m.tensile_strength = 115000.0f;
                m.shear_strength = 290000.0f;
                m.bending_strength = 280000.0f;
                m.ductility = 0.0f;
                m.restitution = 0.10f;
                m.friction = 0.80f;
                m.color[0] = 0.55f; m.color[1] = 0.51f; m.color[2] = 0.44f; m.color[3] = 1.0f;
                m.debris_burst_count = 8;
                break;
        }
        return m;
    }
};

enum ChunkFlags : uint16_t {
    CHUNK_NONE           = 0,
    CHUNK_GROUNDED       = 1 << 0,
    CHUNK_INDESTRUCTIBLE = 1 << 1,
    CHUNK_DYNAMIC        = 1 << 2,
    CHUNK_DEMOTED        = 1 << 3,
    CHUNK_DESTROYED      = 1 << 4
};

// Coarse per-chunk simulation state for gameplay code (CPU readback, no GPU palette polling needed)
enum class ChunkSimState : uint8_t {
    STATIC    = 0, // Still part of the standing structure
    FALLING   = 1, // Member of an awake rigid island
    SLEEPING  = 2, // Member of a settled (sleeping) rigid island
    DESTROYED = 3  // Demoted to visual debris or destroyed outright (no longer rendered/simulated)
};

// Classification used by the Editor 3D Gizmo and placement diagnostics:
// Green = grounded foundation resting on terrain/floor
// Neutral = upper structural chunk safely supported via intact bonds to a grounded foundation
// Red = floating/disconnected chunk, foundation hovering off a ledge/cliff, or overloaded cantilever overhang
enum class ChunkGroundingState : uint8_t {
    GROUNDED_FOUNDATION = 0,
    SUPPORTED           = 1,
    FLOATING_OVERHANG   = 2
};

struct ChunkGroundingInfo {
    uint32_t chunk_index = 0;
    ChunkGroundingState state = ChunkGroundingState::SUPPORTED;
    float ground_clearance = 0.0f; // chunk_min_y - terrain_y (<= epsilon means resting on ground)
    float stress_ratio = 0.0f;
};

struct DestructibleChunk {
    Vec3 rest_pos{0, 0, 0};
    Quat rest_rot{0, 0, 0, 1};
    Vec3 half_extents{0.25f, 0.25f, 0.25f};

    // Exact 3D Voronoi convex polyhedron geometry (local COM space)
    ConvexPolyhedron geometry;

    // Live simulation transform (identical to rest while static/intact)
    Vec3 pos{0, 0, 0};
    Quat rot{0, 0, 0, 1};

    float mass = 50.0f;
    float health = 1.0f;
    float stress_ratio = 0.0f;
    float plastic_sag = 0.0f;   // Ductile sag (meters) on yielding concrete/steel/timber before snap!
    float burn_intensity = 0.0f;// 0..1 active fire/ember intensity on flammable chunks (WOOD/TIMBER_LOG)
    uint32_t cluster_id = 0;    // Hierarchical parent architectural element (e.g. Wall 2, Column 1)

    ChunkRole role = ChunkRole::STRUCTURAL;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
    uint16_t flags = CHUNK_NONE;

    int32_t parent_chunk = -1; // For VISUAL_ONLY riders
    Vec3 rider_local_pos{0, 0, 0};
    Quat rider_local_rot{0, 0, 0, 1};

    int32_t island_index = -1;
    Vec3 island_local_pos{0, 0, 0};
    Quat island_local_rot{0, 0, 0, 1};

    float color[4] = {0.6f, 0.6f, 0.6f, 1.0f};
};

struct StructuralBond {
    uint32_t chunk_a = 0;
    uint32_t chunk_b = 0;
    Vec3 contact_point{0, 0, 0};
    Vec3 contact_normal{0, 1, 0}; // Unit vector A -> B
    float contact_area = 0.25f;

    float health = 1.0f;
    float stress_ratio = 0.0f;

    // Converged 6-DOF internal reaction force & moment solved by equilibrium solver
    Vec3 solved_force{0, 0, 0};
    Vec3 solved_moment{0, 0, 0};

    float max_compression = 250000.0f;
    float max_tension = 50000.0f;
    float max_shear = 120000.0f;
    float max_bending = 160000.0f;
    bool broken = false;
};

struct DynamicIsland {
    Vec3 pos{0, 0, 0};
    Vec3 prev_pos{0, 0, 0};
    Vec3 vel{0, 0, 0};

    Quat rot{0, 0, 0, 1};
    Quat prev_rot{0, 0, 0, 1};
    Vec3 ang_vel{0, 0, 0};

    float mass = 100.0f;
    float inv_mass = 0.01f;
    Vec3 inv_inertia_local{1.0f, 1.0f, 1.0f};
    Vec3 local_half_extents{0.5f, 0.5f, 0.5f}; // Tight island OBB for SAT island-vs-island stacking!
    float bounding_radius = 0.5f;
    float restitution = 0.10f;
    float friction = 0.72f;

    bool sleeping = false;
    bool baked_static_collider = false; // True once settled chunks are registered in PhysicsServer3D
    float sleep_timer = 0.0f;
    float age = 0.0f;
    bool alive = true;

    // "Going nowhere" window: a body that wobbles in place (stacked on other rubble, rocking on an edge)
    // never drops below the velocity thresholds, so it is also put to sleep when its net displacement
    // over a whole window stays negligible.
    Vec3 settle_ref_pos{0, 0, 0};
    Quat settle_ref_rot{0, 0, 0, 1};
    float settle_timer = -1.0f; // < 0: reference pose not captured yet

    std::vector<uint32_t> chunks;
};

// One contact point between a falling body and another body or the standing structure (solver internal)
struct DestructionBodyContact {
    int32_t ia = -1;            // dynamic island A
    int32_t ib = -1;            // dynamic island B, or -1 when B is the standing structure
    uint32_t manifold = 0;      // contacts of one chunk pair share a manifold id
    Vec3 ra, rb, n, t1, t2;     // n points from A to B
    Vec3 la, lb;                // anchors in each body's frame (lb: solver-space point for the structure)
    Vec3 ang_an, ang_bn, ang_at1, ang_bt1, ang_at2, ang_bt2;
    float inv_ma = 0.0f, inv_mb = 0.0f;
    float wn = 0.0f, wt1 = 0.0f, wt2 = 0.0f;
    float vn0 = 0.0f, rest = 0.0f, mu = 0.6f;
    float jn = 0.0f, jt1 = 0.0f, jt2 = 0.0f;
};

// Compliant Breakable XPBD Structural Hinge Joint:
// Tethers a partially-supported overhanging DynamicIsland to a surviving static anchor chunk
// so roofs/floors visibly sag, tilt, and bend rebar around the hinge before snapping mid-swing!
struct StructuralHingeJoint {
    uint32_t island_index = 0;
    uint32_t static_anchor_chunk = 0;
    Vec3 local_anchor_island{0, 0, 0};  // Anchor point in island local COM frame
    Vec3 world_anchor_static{0, 0, 0};  // Anchor point in structure space
    Quat rest_island_rot{0, 0, 0, 1};   // Reference orientation for compliant bending resistance
    float pos_compliance = 0.00002f;
    float bend_compliance = 0.0012f;    // Allows visible elastic/plastic sagging tilt under weight
    float max_force = 450000.0f;
    float max_tilt_rad = 0.52f;         // ~30 deg plastic rebar snap limit
    float health = 1.0f;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
    bool broken = false;
};

// Layer 2 Visual-Only Debris emission event
struct DebrisSpawnRequest {
    Vec3 pos{0, 0, 0};
    Vec3 vel{0, 0, 0};
    Quat rot{0, 0, 0, 1};
    Vec3 ang_vel{0, 0, 0};
    Vec3 scale{0.1f, 0.06f, 0.14f};
    float color[4] = {0.6f, 0.5f, 0.4f, 1.0f};
    float lifetime = 5.0f;
    float restitution = 0.25f;
    float friction = 0.60f;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
};

// Exposed bent rebar rod spawned when reinforced concrete structural bonds fracture
struct RebarStub {
    Vec3 pos{0, 0, 0};
    Vec3 dir{0, 1, 0};
    float length = 0.28f;
    int32_t owner_chunk = -1; // Follows owner chunk transform (or hides if owner demoted)
    Vec3 owner_local_pos{0, 0, 0};
    Vec3 owner_local_dir{0, 1, 0};
};

// Gameplay / Audio / Volumetric Dust VFX event
struct DestructionEvent {
    enum Type : uint8_t {
        BOND_BROKEN = 0,
        STRESS_CREAK = 1,
        ISLAND_DETACHED = 2, // `chunks` = members of the new rigid island `island_index`
        IMPACT_SHATTER = 3,
        ISLAND_SLEPT = 4,    // `chunks` = members of island `island_index` that just came to rest
        CHUNK_REMOVED = 5,    // `chunks` = single chunk demoted to visual debris / destroyed
        CHUNK_SPLIT = 6      // chunks = {original chunk (kept half), new chunk (other half)}
    };
    Type type = BOND_BROKEN;
    Vec3 pos{0, 0, 0};
    Vec3 normal{0, 1, 0};
    float intensity = 1.0f;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
    int32_t island_index = -1;
    std::vector<uint32_t> chunks;
};

struct RaycastChunkHit {
    bool hit = false;
    uint32_t chunk_index = 0;
    float distance = 1e30f;
    Vec3 point{0, 0, 0};
    Vec3 normal{0, 1, 0};
};

// Gameplay crush/impact query result for CharacterBody3D players & enemies!
struct ImpactMomentumQuery {
    bool hit = false;
    float speed = 0.0f;
    float mass = 0.0f;
    float momentum = 0.0f;     // kg * m/s
    float damage_hint = 0.0f;  // Normalized gameplay damage hint (0..100+)
    DestructionMaterialType material = DestructionMaterialType::STONE;
    Vec3 velocity{0, 0, 0};
};

struct StructuralDestructionConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    uint32_t substeps = 4;
    uint32_t equilibrium_iterations = 18;      // 6-DOF Primal-Dual force/moment relaxation iterations
    uint32_t max_active_physical_islands = 88; // Steam Deck safety cap; overflow demotes to visual debris!
    uint32_t max_cascade_breaks_per_tick = 6;
    float voronoi_detail_scale = 0.85f;        // Scalability knob: 0.55 (Low) / 0.85 (Steam Deck) / 1.15 (High)
    float stress_cascade_rate = 5.5f;          // Crisp progressive weight collapse (~0.25-0.45s groaning then failure!)
    float load_scale = 1.0f;
    float cantilever_scale = 1.0f;
    float impact_fracture_speed = 1.65f;       // Heavy masonry/concrete compound islands crumble on ground/rubble slam!
    float linear_damping = 0.16f;
    float angular_damping = 0.36f;
    float max_linear_velocity = 28.0f;
    float max_angular_velocity = 22.0f;
    float sleep_linear_threshold = 0.08f;
    float sleep_angular_threshold = 0.12f;
    float sleep_delay = 0.45f;
    float settle_window = 1.5f;                // Seconds of negligible net movement after which a wobbling body sleeps
    float wake_speed_threshold = 0.2f;         // Colliders slower than this never wake / kick resting rubble
    float resting_roll_damping = 0.06f;        // Angular velocity lost per resting contact point (0 = round hulls roll freely)
    bool displace_interior_faces = true;       // Rough jagged rocky/splintered interior Voronoi surfaces
    bool enable_hinge_joints = true;           // Compliant breakable XPBD hinges for sagging/tipping overhangs
    bool enable_dynamic_static_crushing = true;// Falling islands collide with & crush intact static chunks below!
    bool enable_island_collisions = true;
    bool enable_stress_analysis = true;
    bool enable_stress_visual_jitter = true;
    bool enable_rebar_spawning = true;
    float ground_y = 0.0f;

    void apply_quality(const DestructionQualitySettings& q) {
        voronoi_detail_scale = q.voronoi_detail_scale;
        displace_interior_faces = q.displace_interior_faces;
        enable_hinge_joints = q.enable_hinge_joints;
        enable_dynamic_static_crushing = q.enable_dynamic_static_crushing;
        enable_rebar_spawning = q.enable_rebar_spawning;
        equilibrium_iterations = q.equilibrium_iterations;
        max_active_physical_islands = q.max_active_physical_islands;
    }
};

struct StructuralDestructionStats {
    uint32_t total_chunks = 0;
    uint32_t structural_chunks = 0;
    uint32_t visual_rider_chunks = 0;
    uint32_t intact_bonds = 0;
    uint32_t broken_bonds = 0;
    uint32_t overloaded_bonds = 0;
    uint32_t active_physical_islands = 0;
    uint32_t sleeping_islands = 0;
    uint32_t active_hinge_joints = 0;
    uint32_t static_crush_hits = 0;
    uint32_t burning_chunks = 0;
    uint32_t demoted_visual_chunks = 0;
    uint32_t rebar_stubs = 0;
    uint32_t spawned_debris_this_step = 0;
    double analysis_ms = 0.0;
    double physics_ms = 0.0;
    double total_ms = 0.0;
};

class StructuralDestructionSolver {
public:
    explicit StructuralDestructionSolver(JobSystem* jobs = nullptr) : jobs_(jobs) {
        reset_materials();
    }

    void reset_materials() {
        for (size_t i = 0; i < materials_.size(); ++i) {
            materials_[i] = DestructionMaterial::preset(static_cast<DestructionMaterialType>(i));
        }
    }

    void set_material(DestructionMaterialType type, const DestructionMaterial& mat) {
        size_t idx = static_cast<size_t>(type);
        if (idx < materials_.size()) {
            materials_[idx] = mat;
            materials_[idx].type = type;
        }
    }

    const DestructionMaterial& get_material(DestructionMaterialType type) const {
        size_t idx = static_cast<size_t>(type);
        if (idx >= materials_.size()) idx = static_cast<size_t>(DestructionMaterialType::CONCRETE);
        return materials_[idx];
    }

    void clear();

    uint32_t add_chunk(
        const Vec3& pos,
        const Quat& rot,
        const Vec3& half_extents,
        DestructionMaterialType material,
        ChunkRole role = ChunkRole::STRUCTURAL,
        uint16_t flags = CHUNK_NONE,
        int32_t parent_chunk = -1
    );

    uint32_t add_poly_chunk(
        const ConvexPolyhedron& finalized_poly,
        const Vec3& world_offset,
        const Quat& rot,
        DestructionMaterialType material,
        ChunkRole role = ChunkRole::STRUCTURAL,
        uint16_t flags = CHUNK_NONE,
        int32_t parent_chunk = -1,
        uint32_t cluster_id = 0
    );

    // Chunk from an arbitrary point cloud (structure space). The convex hull drives rendering, raycasts,
    // ground contact and inertia; the chunk frame is fitted to the hull's principal axes so slanted
    // rafters / roof panels get a tight oriented box instead of a fat axis-aligned one.
    // Returns UINT32_MAX when the points do not span a volume.
    uint32_t add_convex_chunk(
        const std::vector<Vec3>& points,
        DestructionMaterialType material,
        ChunkRole role = ChunkRole::STRUCTURAL,
        uint16_t flags = CHUNK_NONE,
        int32_t parent_chunk = -1,
        uint32_t cluster_id = 0
    );

    // Spawn a detached falling dynamic chunk immediately (used by live SDF cut-in-half splitting!)
    uint32_t spawn_detached_dynamic_chunk(
        const Vec3& local_pos,
        const Vec3& half_extents,
        float volume,
        const std::vector<Vec3>& hull_verts,
        DestructionMaterialType material,
        const Vec3& initial_vel = {0, 0, 0},
        const Vec3& initial_ang_vel = {0, 0, 0}
    );

    // Fracture a convex base shape into exact 3D Voronoi chunks + internal bonds in one call!
    std::vector<uint32_t> add_voronoi_element(
        const ConvexPolyhedron& base_shape,
        const Vec3& world_offset,
        uint32_t cell_count,
        FracturePattern pattern,
        DestructionMaterialType material,
        ChunkRole role,
        float ground_y_threshold,
        float bond_strength_scale = 1.0f,
        uint32_t rng_seed = 1337u,
        uint32_t cluster_id = 0,
        float bond_health = 1.0f,
        const Quat& rot = Quat{} // Orientation of base_shape (cells, bonds and wood grain follow it)
    );

    uint32_t add_bond(
        uint32_t chunk_a,
        uint32_t chunk_b,
        const Vec3& contact_point,
        const Vec3& contact_normal,
        float contact_area,
        float strength_scale = 1.0f
    );

    uint32_t auto_generate_bonds(float gap_tolerance = 0.06f, float strength_scale = 1.0f);

    // SOTA 3D Voronoi Procedural Presets!
    void build_wooden_barrel(const Vec3& origin = {0, 0, 0}, float radius = 0.36f, float height = 0.96f, uint32_t staves = 14);
    void build_wooden_crate(const Vec3& origin = {0, 0, 0}, const Vec3& size = {0.95f, 0.95f, 0.95f});
    void build_brick_wall(const Vec3& origin = {0, 0, 0}, uint32_t cols = 8, uint32_t rows = 6, float brick_w = 0.55f, float brick_h = 0.28f, float brick_d = 0.26f);
    void build_multi_story_building(
        const Vec3& origin = {0, 0, 0},
        uint32_t floors = 2,
        float width = 5.2f,
        float depth = 4.4f,
        float floor_height = 2.4f
    );
    // Medieval Fantasy Stone + Cobblestone + Heavy Timber + Ice/Arcane Crystal Watchtower!
    void build_fantasy_watchtower(const Vec3& origin = {0, 0, 0});

    // Exact 3D ray-vs-convex-polyhedron intersection across all visible Voronoi chunks
    RaycastChunkHit raycast(const Vec3& local_origin, const Vec3& local_dir, float max_dist = 100.0f) const;

    // Query active falling debris momentum/crush hazard around a player or enemy capsule position
    ImpactMomentumQuery query_impact_at_point(const Vec3& local_pos, float radius = 0.65f) const;

    // Damage & Demolition API (with Fantasy Damage Types & Fire Ignition!)
    uint32_t apply_blast(
        const Vec3& local_center,
        float radius,
        float impulse_strength,
        float damage = 1.6f,
        DamageType damage_type = DamageType::EXPLOSIVE
    );
    uint32_t apply_impact(
        const Vec3& local_point,
        const Vec3& impulse_vec,
        float radius,
        float damage = 1.25f,
        DamageType damage_type = DamageType::BLUNT
    );
    uint32_t ignite_at(const Vec3& local_center, float radius, float intensity = 0.85f);

    // Blade cut: damages every bond whose contact patch is crossed by the blade.
    // The blade is the quad (from, to, to + depth_vec, from + depth_vec); with a zero depth_vec it is
    // just the segment from->to. Works on the standing structure and on already-falling islands.
    // Each crossed bond loses `damage * damage_multiplier(material, damage_type)` health.
    // `push_speed` (m/s) nudges freshly severed pieces along depth_vec. Returns newly broken bonds.
    uint32_t apply_cut(
        const Vec3& from,
        const Vec3& to,
        const Vec3& depth_vec,
        float damage = 1.25f,
        DamageType damage_type = DamageType::SLASH,
        float push_speed = 0.0f,
        bool split_chunks = false
    );
    // With `split_chunks`, apply_cut also cuts chunks in two: every chunk the blade quad passes
    // completely through (its whole cross-section lies inside the quad) is split along the blade
    // plane, provided `damage * damage_multiplier` reaches 1 (one swing splits wood, not stone).
    // Number of chunks the most recent apply_cut split.
    uint32_t last_cut_split_count() const { return last_cut_split_count_; }

    // Split one chunk in two along a plane (solver-local space). The chunk keeps the half on the
    // negative side of `plane_normal`; the other half becomes a new chunk whose index is returned
    // (UINT32_MAX if the plane misses the chunk or a half would be smaller than `min_fraction` of it).
    // Bonds go to the half they touch, the halves are not bonded to each other, and whatever is left
    // unsupported starts to fall. Emits CHUNK_SPLIT. The chunk count grows, so a unified chunk mesh
    // and its transform palette must be rebuilt afterwards.
    uint32_t split_chunk(uint32_t chunk_idx, const Vec3& plane_point, const Vec3& plane_normal, float min_fraction = 0.08f);

    // Detach one chunk from everything it is bonded to and let it fall as its own rigid body.
    bool release_chunk(uint32_t chunk_idx, const Vec3& initial_vel = {0, 0, 0});
    // Remove one chunk outright (optionally bursting into Layer-2 visual debris); neighbours re-analyze.
    bool destroy_chunk(uint32_t chunk_idx, bool spawn_debris = true);

    ChunkSimState chunk_state(uint32_t chunk_idx) const;

    // Nearest non-destroyed chunk for gameplay attachment sockets (torches, chests, banners)
    int32_t find_nearest_chunk(const Vec3& local_pos, float max_dist = 2.0f) const;

    // Compact binary delta serialization for Save/Load & Multiplayer replication (v3 "XDS3").
    // Stores broken bonds, burn, removed chunks, grounded flags, one pose per rigid body, and
    // linear/angular velocities of bodies still moving. Safe to apply onto either a fresh or live structure.
    std::vector<uint8_t> serialize_state() const;
    bool deserialize_state(const uint8_t* data, size_t len);

    uint32_t process_dynamic_collider_impacts(
        float min_trigger_speed = 4.5f,
        std::vector<ColliderImpulseFeedback>* out_feedback = nullptr
    );

    void analyze_structure();
    void step(float dt);

    void export_active_colliders(std::vector<Collider>& out_colliders) const;

    // Build ONE unified renderable mesh containing all unique jagged 3D Voronoi polyhedra!
    void build_unified_chunk_mesh(
        std::vector<PackedChunkVertex>& out_verts,
        std::vector<uint32_t>& out_indices,
        float uv_scale = 0.85f
    ) const;

    // Dual-surface builder: separates opaque masonry/wood/concrete/steel from translucent GLASS shards!
    void build_unified_chunk_mesh_split(
        std::vector<PackedChunkVertex>& out_opaque_verts,
        std::vector<uint32_t>& out_opaque_indices,
        std::vector<PackedChunkVertex>& out_glass_verts,
        std::vector<uint32_t>& out_glass_indices,
        float uv_scale = 0.85f
    ) const;

    // Drain newly sleeping heavy physical chunks for PhysicsServer3D walkable cover colliders
    struct SettledRubbleBox {
        uint32_t chunk_index = 0;
        Vec3 pos{0, 0, 0};
        Quat rot{0, 0, 0, 1};
        Vec3 half_extents{0.25f, 0.25f, 0.25f};
    };
    void collect_newly_settled_rubble(std::vector<SettledRubbleBox>& out_boxes, float min_island_mass = 65.0f);

    // Pack 4 x chunk_count RGBAF transform+stress palette texture (16 floats/chunk) for 1-draw-call GPU shader!
    void pack_transform_palette_rgba32f(float* out_rgba) const;

    // Legacy MultiMesh buffer packer (still supported for fallback/benchmarking)
    void pack_multimesh_buffer(float* out_floats, bool include_color = true, bool show_stress_tint = false) const;

    void set_colliders(const std::vector<Collider>& colliders) { colliders_ = colliders; }

    // Sloped / mountain terrain heightfield collisions (replaces flat ground_y when valid!)
    void set_terrain_heightfield(const TerrainHeightfield& hf) { terrain_ = hf; }
    void clear_terrain_heightfield() { terrain_.clear(); }
    bool has_terrain_heightfield() const { return terrain_.valid(); }
    const TerrainHeightfield& terrain_heightfield() const { return terrain_; }
    void sample_ground_surface(float x, float z, float& out_y, Vec3& out_normal) const {
        terrain_.sample_or_flat(x, z, config_.ground_y, out_y, out_normal);
    }

    // Recompute CHUNK_GROUNDED flags against active terrain heightfield (or flat ground_y) and re-analyze.
    // Returns number of grounded foundation chunks.
    uint32_t recompute_grounded_chunks(float ground_epsilon = 0.12f);

    // Classify every physical chunk as GROUNDED_FOUNDATION (green), SUPPORTED (neutral), or FLOATING_OVERHANG (red).
    // Optional per-chunk ground height override (e.g. live Godot editor raycasts beneath each chunk).
    void compute_chunk_grounding_diagnostics(
        float ground_epsilon,
        std::vector<ChunkGroundingInfo>& out_info,
        const std::vector<float>* per_chunk_ground_y = nullptr,
        float overhang_stress_threshold = 0.72f
    ) const;

    // Multi-structure parallel batch stepping via shared JobSystem (for 20+ simultaneous building collapses).
    static void step_batch(
        JobSystem* jobs,
        StructuralDestructionSolver* const* solvers,
        size_t count,
        float dt,
        uint32_t parallel_threshold = 4u
    );

    bool is_intact() const { return intact_; }
    bool needs_simulation() const { return !intact_ || stats_.burning_chunks > 0u; }
    bool has_active_motion() const {
        return graph_dirty_ ||
               stats_.active_physical_islands > 0u ||
               stats_.burning_chunks > 0u ||
               stats_.active_hinge_joints > 0u ||
               stats_.overloaded_bonds > 0u;
    }
    StructuralDestructionConfig& config() { return config_; }
    const StructuralDestructionConfig& config() const { return config_; }
    const StructuralDestructionStats& stats() const { return stats_; }

    const std::vector<DestructibleChunk>& chunks() const { return chunks_; }
    std::vector<DestructibleChunk>& chunks() { return chunks_; }
    const std::vector<StructuralBond>& bonds() const { return bonds_; }
    const std::vector<DynamicIsland>& islands() const { return islands_; }
    const std::vector<StructuralHingeJoint>& hinge_joints() const { return hinge_joints_; }
    const std::vector<RebarStub>& rebar_stubs() const { return rebar_stubs_; }

    void drain_debris_requests(std::vector<DebrisSpawnRequest>& out);
    void drain_events(std::vector<DestructionEvent>& out);
    const std::vector<DestructionEvent>& peek_events() const { return pending_events_; }

private:
    void rebuild_adjacency();
    void update_visual_riders();
    void update_rebar_stubs();
    void refresh_stats_counts();
    void solve_6dof_equilibrium(const std::vector<int32_t>& depth, const std::vector<uint8_t>& grounded_reach);
    void step_fire_propagation(float dt);
    void step_stress_cascade(float dt);
    void try_create_hinged_overhangs();
    void solve_hinge_joints(float h);
    void promote_component_to_island(const std::vector<uint32_t>& comp, const Vec3& extra_impulse, const Vec3& impulse_origin);
    void demote_chunk_to_visual_debris(uint32_t chunk_idx, const Vec3& vel, const Vec3& ang_vel);
    void emit_bond_break_debris(const StructuralBond& b, const Vec3& blast_vel);
    void wake_islands_touched_by_colliders();
    void step_island_physics(float dt);
    void resolve_island_world_collisions(DynamicIsland& isl, float h, float& out_max_impulse, Vec3& out_hit_point);
    // `rebuild_candidates` (first substep of a frame) refreshes the list of chunk pairs close enough
    // to touch within `frame_dt`; the remaining substeps only retest those.
    // `reuse_contacts` (every other substep) skips the narrowphase and solves the contacts of the
    // previous substep again, carried along with their bodies.
    void resolve_island_static_collisions_sat(bool rebuild_candidates, bool reuse_contacts, float frame_dt);
    void resolve_island_pair_collisions_sat(bool rebuild_candidates, bool reuse_contacts, float frame_dt);
    std::vector<DestructionBodyContact> pair_contacts_;
    std::vector<DestructionBodyContact> static_contacts_;
    std::vector<uint32_t> static_manifold_chunk_; // standing chunk each static manifold touches
    // Geometry + bookkeeping half of split_chunk (no re-analysis). Returns the new chunk or UINT32_MAX.
    uint32_t split_chunk_geometry(uint32_t chunk_idx, const Vec3& plane_point, const Vec3& plane_normal, float min_fraction);
    uint32_t last_cut_split_count_ = 0;
    struct ChunkPairCandidate { uint32_t ia, ib, ca, cb; };
    std::vector<ChunkPairCandidate> pair_candidates_;
    std::vector<ChunkPairCandidate> static_candidates_;
    void split_island_on_impact(uint32_t island_idx, const Vec3& hit_point, float impact_impulse);
    // Re-derive rigid bodies for an island after bonds inside it broke or members were removed.
    void resplit_island(uint32_t island_idx);
    uint32_t active_physical_island_count() const;
    float next_rand_signed();

    JobSystem* jobs_ = nullptr;
    StructuralDestructionConfig config_;
    StructuralDestructionStats stats_;
    std::array<DestructionMaterial, static_cast<size_t>(DestructionMaterialType::COUNT)> materials_{};

    std::vector<DestructibleChunk> chunks_;
    std::vector<StructuralBond> bonds_;
    std::vector<std::vector<uint32_t>> chunk_bonds_;
    std::vector<DynamicIsland> islands_;
    std::vector<StructuralHingeJoint> hinge_joints_;
    std::vector<RebarStub> rebar_stubs_;
    std::vector<Collider> colliders_;
    TerrainHeightfield terrain_;

    std::vector<DebrisSpawnRequest> pending_debris_;
    std::vector<DestructionEvent> pending_events_;

    bool intact_ = true;
    bool graph_dirty_ = false;
    bool adjacency_dirty_ = true;
    float elapsed_time_ = 0.0f;
    uint32_t rng_state_ = 0xA341316Cu;
};

} // namespace xpbd
