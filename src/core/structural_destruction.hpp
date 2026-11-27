#pragma once

#include "job_system.hpp"
#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Hybrid Physical + Visual-Only Structural Destruction Engine
//
// Combines three tiers tuned for Steam Deck 60/90 FPS:
//   Layer 1 (Physical Structural): Load-bearing chunks in a connectivity &
//           top-down load-flow / cantilever stress graph. Detached clusters
//           promote into Compound Rigid Body Islands (XPBD-RB style) that tip,
//           collide, and shatter on heavy ground/wall impact.
//   Layer 2 (Visual Ballistic Debris): Small/overflow chunks & bond-break chips
//           emitted as DebrisSpawnRequest events for a pooled GPU/CPU MultiMesh
//           debris system (zero inter-debris collision).
//   Layer 3 (Visual-Only Riders): Cosmetic trim, window panes, barrel hoops,
//           and roof shingles attached to a parent structural chunk with zero
//           physics cost until their parent detaches or breaks.
// -----------------------------------------------------------------------------

enum class ChunkRole : uint8_t {
    STRUCTURAL      = 0, // Load-bearing column/beam/wall/slab (highest physical priority)
    PHYSICAL_DEBRIS = 1, // Medium physical chunk (barrel stave, brick, crate board)
    VISUAL_ONLY     = 2  // Cosmetic rider (window glass, barrel iron hoop, roof trim) -> Layer 2 on detach
};

enum class DestructionMaterialType : uint8_t {
    WOOD     = 0,
    BRICK    = 1,
    CONCRETE = 2,
    STEEL    = 3,
    GLASS    = 4
};

struct DestructionMaterial {
    DestructionMaterialType type = DestructionMaterialType::CONCRETE;
    float density = 2200.0f;            // kg/m^3
    float compressive_strength = 45000.0f; // N/m^2 effective game-tuned structural limit
    float tensile_strength = 6000.0f;      // N/m^2
    float shear_strength = 14000.0f;       // N/m^2
    float bending_strength = 18000.0f;     // N*m / m^2 cantilever torque resistance
    float restitution = 0.12f;
    float friction = 0.65f;
    float color[4] = {0.62f, 0.60f, 0.56f, 1.0f};
    uint8_t debris_burst_count = 6;     // Layer 2 visual chips per broken bond

    static DestructionMaterial preset(DestructionMaterialType t) {
        DestructionMaterial m;
        m.type = t;
        switch (t) {
            case DestructionMaterialType::WOOD:
                m.density = 620.0f;
                m.compressive_strength = 160000.0f;
                m.tensile_strength = 130000.0f;
                m.shear_strength = 85000.0f;
                m.bending_strength = 120000.0f;
                m.restitution = 0.22f;
                m.friction = 0.58f;
                m.color[0] = 0.58f; m.color[1] = 0.38f; m.color[2] = 0.21f; m.color[3] = 1.0f;
                m.debris_burst_count = 7;
                break;
            case DestructionMaterialType::BRICK:
                m.density = 1800.0f;
                m.compressive_strength = 320000.0f;
                m.tensile_strength = 35000.0f;
                m.shear_strength = 85000.0f;
                m.bending_strength = 95000.0f;
                m.restitution = 0.10f;
                m.friction = 0.72f;
                m.color[0] = 0.68f; m.color[1] = 0.30f; m.color[2] = 0.22f; m.color[3] = 1.0f;
                m.debris_burst_count = 6;
                break;
            case DestructionMaterialType::CONCRETE:
                m.density = 2400.0f;
                m.compressive_strength = 520000.0f;
                m.tensile_strength = 65000.0f;
                m.shear_strength = 140000.0f;
                m.bending_strength = 160000.0f;
                m.restitution = 0.08f;
                m.friction = 0.74f;
                m.color[0] = 0.56f; m.color[1] = 0.57f; m.color[2] = 0.59f; m.color[3] = 1.0f;
                m.debris_burst_count = 8;
                break;
            case DestructionMaterialType::STEEL:
                m.density = 7600.0f;
                m.compressive_strength = 1400000.0f;
                m.tensile_strength = 1200000.0f;
                m.shear_strength = 850000.0f;
                m.bending_strength = 1050000.0f;
                m.restitution = 0.28f;
                m.friction = 0.45f;
                m.color[0] = 0.30f; m.color[1] = 0.33f; m.color[2] = 0.37f; m.color[3] = 1.0f;
                m.debris_burst_count = 4;
                break;
            case DestructionMaterialType::GLASS:
                m.density = 2500.0f;
                m.compressive_strength = 40000.0f;
                m.tensile_strength = 6000.0f;
                m.shear_strength = 8000.0f;
                m.bending_strength = 6000.0f;
                m.restitution = 0.15f;
                m.friction = 0.40f;
                m.color[0] = 0.55f; m.color[1] = 0.78f; m.color[2] = 0.88f; m.color[3] = 0.75f;
                m.debris_burst_count = 12;
                break;
        }
        return m;
    }
};

enum ChunkFlags : uint16_t {
    CHUNK_NONE          = 0,
    CHUNK_GROUNDED      = 1 << 0, // Foundation / anchored to world
    CHUNK_INDESTRUCTIBLE= 1 << 1, // Cannot be detached or destroyed
    CHUNK_DYNAMIC       = 1 << 2, // Currently part of a moving DynamicIsland
    CHUNK_DEMOTED       = 1 << 3, // Demoted to Layer 2 visual debris (no longer rendered in structure MM)
    CHUNK_DESTROYED     = 1 << 4  // Vaporized/shattered into visual debris directly
};

struct DestructibleChunk {
    Vec3 rest_pos{0, 0, 0};
    Quat rest_rot{0, 0, 0, 1};
    Vec3 half_extents{0.25f, 0.25f, 0.25f};

    // Live simulation transform (identical to rest while static/intact)
    Vec3 pos{0, 0, 0};
    Quat rot{0, 0, 0, 1};

    float mass = 50.0f;
    float health = 1.0f;        // 1 = intact, <= 0 = shattered directly into visual debris
    float stress_ratio = 0.0f;  // Max stress ratio across incident bonds (0..2+, for visual stress tint/shake)

    ChunkRole role = ChunkRole::STRUCTURAL;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
    uint16_t flags = CHUNK_NONE;

    int32_t parent_chunk = -1;  // For VISUAL_ONLY riders: follows this parent chunk with 0 physics cost!
    Vec3 rider_local_pos{0, 0, 0};
    Quat rider_local_rot{0, 0, 0, 1};

    int32_t island_index = -1;  // Index into active DynamicIsland array when CHUNK_DYNAMIC
    Vec3 island_local_pos{0, 0, 0};
    Quat island_local_rot{0, 0, 0, 1};

    float color[4] = {0.6f, 0.6f, 0.6f, 1.0f};
};

struct StructuralBond {
    uint32_t chunk_a = 0;
    uint32_t chunk_b = 0;
    Vec3 contact_point{0, 0, 0};
    Vec3 contact_normal{0, 1, 0}; // Unit vector from A -> B
    float contact_area = 0.25f;

    float health = 1.0f;          // 1 = intact, <= 0 = snapped
    float stress_ratio = 0.0f;    // Current static load / limit ratio (>1.0 => overloading)

    float max_compression = 25000.0f;
    float max_tension = 5000.0f;
    float max_shear = 12000.0f;
    float max_bending = 16000.0f;
    bool broken = false;
};

struct DynamicIsland {
    Vec3 pos{0, 0, 0};            // World/node-local center of mass
    Vec3 prev_pos{0, 0, 0};
    Vec3 vel{0, 0, 0};

    Quat rot{0, 0, 0, 1};
    Quat prev_rot{0, 0, 0, 1};
    Vec3 ang_vel{0, 0, 0};

    float mass = 100.0f;
    float inv_mass = 0.01f;
    Vec3 inv_inertia_local{1.0f, 1.0f, 1.0f};
    float bounding_radius = 0.5f;
    float restitution = 0.12f;
    float friction = 0.65f;

    bool sleeping = false;
    float sleep_timer = 0.0f;
    float age = 0.0f;
    bool alive = true;

    std::vector<uint32_t> chunks; // Member chunk indices (1 = single rigid chunk, >1 = compound cluster!)
};

// Layer 2 Visual-Only Debris emission event (consumed by DebrisPoolSolver / XPBDDebrisPool3D)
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

// Event emitted when a bond snaps or is heavily stressed (for audio/dust/VFX hooks in Godot)
struct DestructionEvent {
    enum Type : uint8_t {
        BOND_BROKEN = 0,
        STRESS_CREAK = 1,
        ISLAND_DETACHED = 2,
        IMPACT_SHATTER = 3
    };
    Type type = BOND_BROKEN;
    Vec3 pos{0, 0, 0};
    Vec3 normal{0, 1, 0};
    float intensity = 1.0f;
    DestructionMaterialType material = DestructionMaterialType::CONCRETE;
};

struct StructuralDestructionConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    uint32_t substeps = 4;
    uint32_t max_active_physical_islands = 96; // Steam Deck safety cap; overflow demotes to visual debris!
    uint32_t max_cascade_breaks_per_tick = 3;  // Amortizes chain-reaction collapse across frames
    float stress_cascade_rate = 2.8f;          // Health/sec drained per unit of (stress_ratio - 1.0)
    float load_scale = 1.0f;                   // Multiplier on gravity load for tuning realism vs drama
    float cantilever_scale = 1.0f;             // Multiplier on overhang bending torque
    float impact_fracture_speed = 4.2f;        // Min island impact speed (m/s) to split compound islands
    float linear_damping = 0.18f;
    float angular_damping = 0.40f;
    float max_linear_velocity = 28.0f;
    float max_angular_velocity = 22.0f;
    float sleep_linear_threshold = 0.08f;
    float sleep_angular_threshold = 0.12f;
    float sleep_delay = 0.45f;
    bool enable_island_collisions = true;
    bool enable_stress_analysis = true;
    bool enable_stress_visual_jitter = true;
    float ground_y = 0.0f;                     // Fallback floor plane Y if no explicit plane collider exists
};

struct RaycastChunkHit {
    bool hit = false;
    uint32_t chunk_index = 0;
    float distance = 1e30f;
    Vec3 point{0, 0, 0};
    Vec3 normal{0, 1, 0};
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
    uint32_t demoted_visual_chunks = 0;
    uint32_t spawned_debris_this_step = 0;
    double analysis_ms = 0.0;
    double physics_ms = 0.0;
    double total_ms = 0.0;
};

class StructuralDestructionSolver {
public:
    explicit StructuralDestructionSolver(JobSystem* jobs = nullptr) : jobs_(jobs) {}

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

    uint32_t add_bond(
        uint32_t chunk_a,
        uint32_t chunk_b,
        const Vec3& contact_point,
        const Vec3& contact_normal,
        float contact_area,
        float strength_scale = 1.0f
    );

    // Automatically detects adjacent physical chunks via OBB proximity + shared face area
    // and generates StructuralBonds. Also links any VISUAL_ONLY chunk with parent_chunk < 0
    // to its nearest physical neighbor.
    uint32_t auto_generate_bonds(float gap_tolerance = 0.06f, float strength_scale = 1.0f);

    // Procedural presets (ready for barrels, crates, partial brick walls, and multi-story buildings!)
    void build_wooden_barrel(const Vec3& origin = {0, 0, 0}, float radius = 0.36f, float height = 0.96f, uint32_t staves = 10);
    void build_wooden_crate(const Vec3& origin = {0, 0, 0}, const Vec3& size = {0.95f, 0.95f, 0.95f});
    void build_brick_wall(const Vec3& origin = {0, 0, 0}, uint32_t cols = 8, uint32_t rows = 6, float brick_w = 0.55f, float brick_h = 0.28f, float brick_d = 0.26f);
    void build_multi_story_building(
        const Vec3& origin = {0, 0, 0},
        uint32_t floors = 2,
        float width = 5.2f,
        float depth = 4.4f,
        float floor_height = 2.4f
    );

    // Exact 3D ray-vs-OBB hit query across all visible chunks
    RaycastChunkHit raycast(const Vec3& local_origin, const Vec3& local_dir, float max_dist = 100.0f) const;

    // Damage & Demolition API (returns number of bonds broken)
    uint32_t apply_blast(const Vec3& local_center, float radius, float impulse_strength, float damage = 1.6f);
    uint32_t apply_impact(const Vec3& local_point, const Vec3& impulse_vec, float radius, float damage = 1.25f);

    // Check fast moving world colliders (e.g. cannonballs / RigidBody3Ds) hitting intact/static chunks
    uint32_t process_dynamic_collider_impacts(
        float min_trigger_speed = 4.5f,
        std::vector<ColliderImpulseFeedback>* out_feedback = nullptr
    );

    // Force immediate connectivity & structural load pass (automatically called on dirty graph during step)
    void analyze_structure();

    // Advance cascading stress failure + compound island rigid body physics
    void step(float dt);

    // Export active physical islands as OBB colliders for two-way XPBDWorld3D coupling
    void export_active_colliders(std::vector<Collider>& out_colliders) const;

    // Pack all live visible chunks into Godot 4 MultiMesh 3D+COLOR buffer (16 floats/instance)
    // Demoted/destroyed chunks are packed with zero-scale matrices (1 draw call, zero realloc).
    void pack_multimesh_buffer(float* out_floats, bool include_color = true, bool show_stress_tint = false) const;

    void set_colliders(const std::vector<Collider>& colliders) { colliders_ = colliders; }

    bool is_intact() const { return intact_; }
    StructuralDestructionConfig& config() { return config_; }
    const StructuralDestructionConfig& config() const { return config_; }
    const StructuralDestructionStats& stats() const { return stats_; }

    const std::vector<DestructibleChunk>& chunks() const { return chunks_; }
    std::vector<DestructibleChunk>& chunks() { return chunks_; }
    const std::vector<StructuralBond>& bonds() const { return bonds_; }
    const std::vector<DynamicIsland>& islands() const { return islands_; }

    // Drain Layer 2 visual debris requests & destruction events produced since last step/blast
    void drain_debris_requests(std::vector<DebrisSpawnRequest>& out);
    void drain_events(std::vector<DestructionEvent>& out);

private:
    void rebuild_adjacency();
    void update_visual_riders();
    void run_load_flow_analysis(const std::vector<int32_t>& depth, const std::vector<uint8_t>& grounded_reach);
    void step_stress_cascade(float dt);
    void promote_component_to_island(const std::vector<uint32_t>& comp, const Vec3& extra_impulse, const Vec3& impulse_origin);
    void demote_chunk_to_visual_debris(uint32_t chunk_idx, const Vec3& vel, const Vec3& ang_vel);
    void emit_bond_break_debris(const StructuralBond& b, const Vec3& blast_vel);
    void step_island_physics(float dt);
    void resolve_island_world_collisions(DynamicIsland& isl, float h, float& out_max_impulse, Vec3& out_hit_point);
    void resolve_island_pair_collisions();
    void split_island_on_impact(uint32_t island_idx, const Vec3& hit_point, float impact_impulse);
    uint32_t active_physical_island_count() const;
    float next_rand_signed();

    JobSystem* jobs_ = nullptr;
    StructuralDestructionConfig config_;
    StructuralDestructionStats stats_;

    std::vector<DestructibleChunk> chunks_;
    std::vector<StructuralBond> bonds_;
    std::vector<std::vector<uint32_t>> chunk_bonds_; // Adjacency: chunk idx -> bond indices
    std::vector<DynamicIsland> islands_;
    std::vector<Collider> colliders_;

    std::vector<DebrisSpawnRequest> pending_debris_;
    std::vector<DestructionEvent> pending_events_;

    bool intact_ = true;
    bool graph_dirty_ = false;
    bool adjacency_dirty_ = true;
    float elapsed_time_ = 0.0f;
    uint32_t rng_state_ = 0xA341316Cu;
};

} // namespace xpbd
