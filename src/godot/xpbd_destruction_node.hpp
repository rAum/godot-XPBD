#pragma once

#include "../core/debris_pool.hpp"
#include "../core/mesh_fracture_sdf.hpp"
#include "../core/structural_destruction.hpp"
#include "../gpu/rd_debris_compute.hpp"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/image.hpp>
#include <godot_cpp/classes/image_texture.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/texture2d.hpp>
#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/color.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/node_path.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector4.hpp>

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// XPBDDebrisPool3D: Shared Layer-2 Visual-Only 3D Debris Pool
//
// Serves all barrels, brick walls, and buildings in a level through a SINGLE
// MultiMesh draw call (GPU Compute Zero-Readback RD primary, CPU MT fallback).
// -----------------------------------------------------------------------------
class XPBDDebrisPool3D : public godot::Node3D {
    GDCLASS(XPBDDebrisPool3D, godot::Node3D)

public:
    enum BackendMode {
        BACKEND_GPU_COMPUTE = 0,
        BACKEND_CPU_MULTITHREADED = 1
    };

    XPBDDebrisPool3D() = default;
    ~XPBDDebrisPool3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void reset_pool();
    void clear_debris();

    // C++ batch spawn (in world space; automatically converted to pool-local space)
    void enqueue_world_debris(
        const godot::Transform3D& src_to_world,
        const std::vector<DebrisSpawnRequest>& local_requests
    );

    // GDScript-friendly helper for explosions / custom props
    void spawn_burst(
        const godot::Vector3& world_pos,
        const godot::Vector3& normal,
        int count,
        float speed_min,
        float speed_max,
        const godot::Vector3& scale_vec,
        const godot::Color& color,
        float lifetime = 4.5f
    );

    godot::Dictionary get_stats() const;

    void set_backend(int mode);
    int get_backend() const { return static_cast<int>(backend_); }

    void set_capacity(int cap) { capacity_ = std::clamp(cap, 64, 16384); }
    int get_capacity() const { return capacity_; }

    void set_ground_y(float y) { ground_y_ = y; }
    float get_ground_y() const { return ground_y_; }

    void set_debris_mesh(const godot::Ref<godot::Mesh>& mesh) { debris_mesh_ = mesh; }
    godot::Ref<godot::Mesh> get_debris_mesh() const { return debris_mesh_; }

    void set_material(const godot::Ref<godot::Material>& mat) { material_ = mat; }
    godot::Ref<godot::Material> get_material() const { return material_; }

    static XPBDDebrisPool3D* find_pool(godot::Node* from_node);

    // Internal render-thread callbacks
    void _rt_init_gpu(uint64_t gen);
    void _rt_step_gpu(uint64_t gen, float dt);
    void _rt_clear_gpu(uint64_t gen);
    void _rt_cleanup_gpu();

protected:
    static void _bind_methods();

private:
    struct GpuStepSnapshot {
        DebrisPoolConfig config;
        std::vector<DebrisPoolSolver::SlotUpdate> spawns;
        std::vector<Collider> colliders;
    };

    void setup_multimesh(uint32_t count);
    void free_rendering_resources();

    BackendMode backend_ = BACKEND_GPU_COMPUTE;
    int capacity_ = 2048;
    float ground_y_ = 0.0f;

    godot::Ref<godot::Mesh> debris_mesh_;
    godot::Ref<godot::Material> material_;
    godot::RID multimesh_rid_;
    godot::RID instance_rid_;

    std::unique_ptr<DebrisPoolSolver> cpu_solver_;
    godot::PackedFloat32Array cpu_mm_buffer_;
    std::vector<Collider> local_colliders_;

    RDDebrisCompute gpu_compute_;
    bool gpu_active_ = false;
    std::atomic<uint64_t> gpu_generation_{0};
    std::mutex rt_mutex_;
    godot::RID rt_init_mm_rid_;
    uint32_t rt_init_capacity_ = 0;
    GpuStepSnapshot rt_step_snap_;
    uint32_t rng_state_ = 0x5B2E9173u;
};

// -----------------------------------------------------------------------------
// XPBDDestructibleStructure3D: Hybrid Physical + Visual-Only Structure Node
//
// Scales cleanly from small barrels/crates to partial or full multi-story
// buildings with event-driven structural load & cantilever collapse analysis,
// single-draw-call MultiMesh chunk rendering, Tier-0 intact mesh swapping,
// and automatic Layer-2 visual debris spillover!
// -----------------------------------------------------------------------------
class XPBDDestructibleStructure3D : public godot::Node3D {
    GDCLASS(XPBDDestructibleStructure3D, godot::Node3D)

public:
    enum StructurePreset {
        PRESET_WOODEN_BARREL = 0,
        PRESET_BRICK_WALL = 1,
        PRESET_TWO_STORY_BUILDING = 2,
        PRESET_CUSTOM = 3,
        PRESET_WOODEN_CRATE = 4,
        PRESET_FANTASY_WATCHTOWER = 5
    };

    enum MaterialType {
        MAT_WOOD = 0,
        MAT_BRICK = 1,
        MAT_CONCRETE = 2,
        MAT_STEEL = 3,
        MAT_GLASS = 4,
        MAT_STONE = 5,
        MAT_TIMBER_LOG = 6,
        MAT_ICE = 7,
        MAT_CRYSTAL = 8,
        MAT_COBBLESTONE = 9
    };

    enum DamageKind {
        DMG_GENERIC = 0,
        DMG_BLUNT = 1,
        DMG_SLASH = 2,
        DMG_PIERCE = 3,
        DMG_FIRE = 4,
        DMG_FROST = 5,
        DMG_EXPLOSIVE = 6,
        DMG_ARCANE = 7
    };

    enum QualityOverride {
        QUALITY_AUTO_FROM_WORLD = 0,
        QUALITY_LOW_END = 1,
        QUALITY_BALANCED = 2,
        QUALITY_HIGH_ULTRA = 3
    };

    XPBDDestructibleStructure3D() = default;
    ~XPBDDestructibleStructure3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void rebuild_structure();

    // Custom structure authoring (for Blender Cell Fracture / modular GLTF scenes)
    int add_chunk(
        const godot::Vector3& local_pos,
        const godot::Vector3& half_extents,
        int material_type = 2,
        int chunk_role = 0,
        bool grounded = false,
        int parent_chunk = -1
    );
    int build_bonds_auto(float gap_tolerance = 0.06f, float strength_scale = 1.0f);
    int import_chunks_from_node(
        godot::Node3D* source_root,
        int default_material = 2,
        float ground_epsilon = 0.08f,
        float gap_tolerance = 0.06f,
        float strength_scale = 1.0f
    );
    // True pre-fractured Blender Cell Fracture / GLTF mesh import (multi-surface exterior/interior + exact signed volume!)
    int import_prefractured_scene(
        godot::Node3D* source_root,
        int default_material = 5,
        float ground_epsilon = 0.10f,
        float gap_tolerance = 0.08f,
        float strength_scale = 1.15f
    );
    // SOTA SDF-Guided Arbitrary Artist Mesh Voronoi Baker (slices curved/hollow .glb meshes preserving exterior UVs!)
    int bake_mesh_node(
        godot::Node3D* source_root,
        int cells_per_mesh = 10,
        int default_material = 5,
        int fracture_pattern = 0,
        float ground_epsilon = 0.10f,
        float gap_tolerance = 0.08f,
        float strength_scale = 1.15f
    );

    // Offline Binary Disk Baking (.xpbd_dest) for <1 ms zero-hitch runtime loading!
    bool bake_to_file(const godot::String& file_path) const;
    bool load_baked_file(const godot::String& file_path);

    // Real-Time Volumetric SDF Crater Carving (carve arbitrary jagged holes out of solid stone/ice/crystal!)
    void build_sdf_carvable_rock(const godot::Vector3& radii = godot::Vector3(0.95f, 0.80f, 0.85f), int material_type = MAT_STONE);
    int carve_sdf_crater(const godot::Vector3& world_center, float radius = 0.45f, float noise_amp = 0.14f);

    // Exact 3D OBB raycast in world space -> Dictionary {hit, chunk_index, distance, position, normal, role, material}
    godot::Dictionary raycast_world(
        const godot::Vector3& world_origin,
        const godot::Vector3& world_dir,
        float max_dist = 100.0f
    ) const;

    // Gameplay crush/impact query for CharacterBody3D players & enemies!
    // Returns {hit, speed, mass, momentum, damage_hint, material, velocity}
    godot::Dictionary query_impact_at_point(
        const godot::Vector3& world_pos,
        float radius = 0.65f
    ) const;

    // Semi-realistic fantasy/custom material tuning API (persists across rebuild_structure!)
    void set_material_properties(int material_type, const godot::Dictionary& props);
    godot::Dictionary get_material_properties(int material_type) const;
    void reset_material_overrides();

    // Demolition & gameplay interaction API (with fantasy DamageKind & Fire Ignition!)
    int apply_blast(
        const godot::Vector3& world_center,
        float radius,
        float impulse_strength,
        float damage = 1.6f,
        int damage_type = DMG_EXPLOSIVE
    );
    int apply_impact(
        const godot::Vector3& world_point,
        const godot::Vector3& world_impulse,
        float radius = 0.75f,
        float damage = 1.25f,
        int damage_type = DMG_BLUNT
    );
    int ignite_at(const godot::Vector3& world_center, float radius = 1.1f, float intensity = 0.85f);

    // Gameplay attachment sockets (torches, chests, banners, traps ride intact/falling chunks & emit attachment_detached!)
    int attach_node_to_chunk(godot::Node3D* node, const godot::Vector3& world_anchor_pos);
    void detach_node(godot::Node3D* node);
    void clear_attachments();

    // Save/Load & Multiplayer compact binary delta state!
    godot::PackedByteArray serialize_destruction_state() const;
    bool apply_destruction_state(const godot::PackedByteArray& state);

    bool is_intact() const { return solver_ ? solver_->is_intact() : true; }
    godot::Dictionary get_stats() const;

    void set_preset(int p);
    int get_preset() const { return static_cast<int>(preset_); }

    void set_quality_override(int q);
    int get_quality_override() const { return static_cast<int>(quality_override_); }

    void set_enable_walkable_rubble(bool e) { walkable_rubble_override_ = e; }
    bool get_enable_walkable_rubble() const { return walkable_rubble_override_; }

    void set_enable_godot_physics_colliders(bool e);
    bool get_enable_godot_physics_colliders() const { return enable_godot_physics_colliders_; }

    void set_enable_active_kinematic_bodies(bool e) { enable_active_kinematic_bodies_ = e; }
    bool get_enable_active_kinematic_bodies() const { return enable_active_kinematic_bodies_; }

    void set_collision_layer(uint32_t layer);
    uint32_t get_collision_layer() const { return collision_layer_; }

    void set_collision_mask(uint32_t mask);
    uint32_t get_collision_mask() const { return collision_mask_; }

    void set_max_baked_rubble_shapes(int count) { max_baked_rubble_shapes_ = std::clamp(count, 8, 256); }
    int get_max_baked_rubble_shapes() const { return max_baked_rubble_shapes_; }

    void set_preview_in_editor(bool p);
    bool get_preview_in_editor() const { return preview_in_editor_; }

    void set_custom_albedo_texture(const godot::Ref<godot::Texture2D>& tex);
    godot::Ref<godot::Texture2D> get_custom_albedo_texture() const { return custom_albedo_texture_; }

    void set_custom_normal_texture(const godot::Ref<godot::Texture2D>& tex);
    godot::Ref<godot::Texture2D> get_custom_normal_texture() const { return custom_normal_texture_; }

    void set_baked_asset_path(const godot::String& p);
    godot::String get_baked_asset_path() const { return baked_asset_path_; }

    void set_building_floors(int f) { building_floors_ = std::clamp(f, 1, 3); }
    int get_building_floors() const { return building_floors_; }

    void set_building_size(const godot::Vector3& sz) {
        building_size_ = godot::Vector3(std::max(3.6f, sz.x), std::max(2.0f, sz.y), std::max(3.2f, sz.z));
    }
    godot::Vector3 get_building_size() const { return building_size_; }

    void set_wall_grid(const godot::Vector2i& grid) {
        wall_grid_ = godot::Vector2i(std::clamp(grid.x, 3, 16), std::clamp(grid.y, 2, 12));
    }
    godot::Vector2i get_wall_grid() const { return wall_grid_; }

    void set_barrel_radius(float r) { barrel_radius_ = std::clamp(r, 0.2f, 1.0f); }
    float get_barrel_radius() const { return barrel_radius_; }
    void set_barrel_height(float h) { barrel_height_ = std::clamp(h, 0.45f, 2.0f); }
    float get_barrel_height() const { return barrel_height_; }

    void set_enable_stress_analysis(bool e) {
        enable_stress_analysis_ = e;
        if (solver_) solver_->config().enable_stress_analysis = e;
    }
    bool get_enable_stress_analysis() const { return enable_stress_analysis_; }

    void set_show_stress_overlay(bool s);
    bool get_show_stress_overlay() const { return show_stress_overlay_; }

    void set_load_scale(float s) {
        load_scale_ = std::clamp(s, 0.2f, 4.0f);
        if (solver_) solver_->config().load_scale = load_scale_;
    }
    float get_load_scale() const { return load_scale_; }

    void set_export_colliders_to_world(bool e) { export_colliders_to_world_ = e; }
    bool get_export_colliders_to_world() const { return export_colliders_to_world_; }

    void set_auto_collider_impacts(bool e) { auto_collider_impacts_ = e; }
    bool get_auto_collider_impacts() const { return auto_collider_impacts_; }

    void set_impact_trigger_speed(float s) { impact_trigger_speed_ = std::max(1.0f, s); }
    float get_impact_trigger_speed() const { return impact_trigger_speed_; }

    void set_intact_node_path(const godot::NodePath& p) { intact_node_path_ = p; }
    godot::NodePath get_intact_node_path() const { return intact_node_path_; }

    void set_debris_pool_path(const godot::NodePath& p) { debris_pool_path_ = p; }
    godot::NodePath get_debris_pool_path() const { return debris_pool_path_; }

    void set_chunk_mesh(const godot::Ref<godot::Mesh>& m) { chunk_mesh_ = m; }
    godot::Ref<godot::Mesh> get_chunk_mesh() const { return chunk_mesh_; }

    void set_material(const godot::Ref<godot::Material>& m) { material_ = m; }
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    void apply_quality_to_solver();
    void apply_material_overrides_to_solver();
    void setup_voronoi_mesh_and_palette();
    void apply_custom_texture_uniforms();
    godot::RID create_chunk_physics_shape(const DestructibleChunk& ch) const;
    void setup_static_physics_body();
    void sync_godot_physics_colliders();
    void update_attached_nodes();
    void mark_navigation_dirty(const godot::Vector3& world_pos, float extent);
    void flush_navigation_dirty(float dt);
    void update_palette_texture();
    void update_rebar_multimesh();
    void record_scorch_spot(const godot::Vector3& local_center, float radius);
    void upload_scorch_uniforms();
    void bake_newly_settled_rubble();
    void sync_visuals_and_debris();
    void update_intact_visibility();
    void free_rendering_resources();
    XPBDDebrisPool3D* resolve_debris_pool();

    StructurePreset preset_ = PRESET_TWO_STORY_BUILDING;
    QualityOverride quality_override_ = QUALITY_AUTO_FROM_WORLD;
    DestructionQualityTier active_quality_tier_ = DestructionQualityTier::BALANCED;
    bool walkable_rubble_override_ = true;
    bool enable_walkable_rubble_ = true;
    bool use_convex_physics_shapes_ = true;
    bool enable_godot_physics_colliders_ = true;
    bool enable_active_kinematic_bodies_ = true;
    bool preview_in_editor_ = true;
    int max_baked_rubble_shapes_ = 96;
    uint32_t max_kinematic_physics_bodies_ = 16;
    uint32_t collision_layer_ = 1;
    uint32_t collision_mask_ = 1;
    int building_floors_ = 2;
    godot::Vector3 building_size_{5.2f, 2.4f, 4.4f}; // width, floor_height, depth
    godot::Vector2i wall_grid_{8, 6};
    float barrel_radius_ = 0.36f;
    float barrel_height_ = 0.96f;

    bool enable_stress_analysis_ = true;
    bool show_stress_overlay_ = false;
    bool export_colliders_to_world_ = true;
    bool auto_collider_impacts_ = true;
    float impact_trigger_speed_ = 4.5f;
    float load_scale_ = 1.0f;
    bool was_intact_ = true;

    godot::NodePath intact_node_path_;
    godot::NodePath debris_pool_path_;
    godot::Ref<godot::Mesh> chunk_mesh_;
    godot::Ref<godot::Material> material_;

    // Dual-surface unified Voronoi ArrayMesh (Surface 0: opaque PBR, Surface 1: translucent glass)
    godot::Ref<godot::ArrayMesh> unified_mesh_;
    godot::Ref<godot::ShaderMaterial> voronoi_shader_mat_;
    godot::Ref<godot::ShaderMaterial> glass_shader_mat_;
    godot::Ref<godot::Image> palette_image_;
    godot::Ref<godot::ImageTexture> palette_texture_;
    godot::PackedByteArray palette_bytes_;
    godot::RID instance_rid_;

    // Radial blast scorch ring buffer (uploaded to voronoi_shader_mat_ on blasts)
    godot::Vector4 scorch_spots_[4];
    uint32_t scorch_cursor_ = 0;

    // Native Godot PhysicsServer3D Breachable Static Structure Body (instant walkable holes + RayCast3D!)
    godot::RID static_body_rid_;
    std::vector<godot::RID> static_shape_rids_;
    std::vector<int32_t> static_chunk_shape_idx_;  // chunk_id -> shape_idx in static_body_rid_ (-1 if none)
    std::vector<uint8_t> static_chunk_disabled_;
    uint32_t active_static_shapes_ = 0;

    // Native Godot PhysicsServer3D Active Falling Island Kinematic Bodies (pushes/crushes players & RigidBodies mid-fall!)
    struct KinematicIslandSlot {
        godot::RID body_rid;
        godot::RID shape_rid;
        bool active = false;
    };
    std::vector<KinematicIslandSlot> kinematic_slots_;
    uint32_t active_kinematic_bodies_ = 0;

    // Walkable settled rubble PhysicsServer3D static cover body + FIFO-recycled shapes
    godot::RID rubble_body_rid_;
    std::vector<godot::RID> rubble_shape_rids_;
    size_t rubble_fifo_cursor_ = 0;
    std::vector<StructuralDestructionSolver::SettledRubbleBox> scratch_settled_rubble_;

    // Optional artist PBR textures & pre-fractured artist geometry cache
    godot::Ref<godot::Texture2D> custom_albedo_texture_;
    godot::Ref<godot::Texture2D> custom_normal_texture_;
    godot::String baked_asset_path_;
    bool use_prefractured_artist_mesh_ = false;
    std::vector<PackedChunkVertex> artist_opaque_verts_;
    std::vector<uint32_t> artist_opaque_indices_;
    std::vector<PackedChunkVertex> artist_glass_verts_;
    std::vector<uint32_t> artist_glass_indices_;

    // Optional live volumetric SDF crater-carving field
    MeshSDF live_sdf_;
    bool sdf_carvable_mode_ = false;
    uint32_t sdf_carved_voxels_total_ = 0;

    // Gameplay socket attachments (torches, chests, banners, doors attached to chunks)
    struct ChunkAttachment {
        uint64_t node_id = 0;
        uint32_t chunk_index = 0;
        godot::Transform3D local_offset;
        bool detached_notified = false;
    };
    std::vector<ChunkAttachment> attachments_;

    // Throttled spatial audio coalescer (prevents voice starvation during massive collapses!)
    std::array<float, static_cast<size_t>(DestructionMaterialType::COUNT)> audio_cooldown_{};
    uint32_t emitted_audio_cues_ = 0;

    // Debounced AI navigation dirty AABB tracker (for NavigationRegion3D rebaking)
    bool nav_dirty_ = false;
    godot::AABB nav_dirty_aabb_;
    float nav_emit_timer_ = 0.0f;

    // Per-node custom material overrides (persists across rebuild_structure)
    std::array<bool, static_cast<size_t>(DestructionMaterialType::COUNT)> has_material_override_{};
    std::array<DestructionMaterial, static_cast<size_t>(DestructionMaterialType::COUNT)> material_overrides_{};

    // Exposed bent steel rebar rods MultiMesh (spawned on fractured concrete)
    godot::Ref<godot::Mesh> rebar_rod_mesh_;
    godot::RID rebar_mm_rid_;
    godot::RID rebar_inst_rid_;
    godot::PackedFloat32Array rebar_mm_buffer_;

    std::unique_ptr<StructuralDestructionSolver> solver_;
    std::vector<Collider> local_colliders_;
    std::vector<Collider> exported_colliders_;
    std::vector<ColliderImpulseFeedback> collider_feedback_;
    std::vector<DebrisSpawnRequest> scratch_debris_;
    std::vector<DestructionEvent> scratch_events_;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDDebrisPool3D::BackendMode);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::StructurePreset);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::MaterialType);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::DamageKind);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::QualityOverride);
