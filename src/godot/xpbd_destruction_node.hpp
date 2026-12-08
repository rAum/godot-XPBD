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
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector2.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector4.hpp>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace xpbd {

class XPBDWorld3D;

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

    void set_terrain_heightfield_data(
        const godot::Vector2& origin_xz,
        const godot::Vector2& cell_size,
        int width,
        int depth,
        const godot::PackedFloat32Array& heights,
        float friction = 0.72f,
        float restitution = 0.08f
    );
    void clear_terrain_heightfield();
    bool has_terrain_heightfield() const { return local_terrain_.valid(); }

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
        TerrainHeightfield terrain_update;
        bool has_terrain_update = false;
        bool clear_terrain = false;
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
    TerrainHeightfield local_terrain_;
    bool manual_terrain_ = false;
    bool gpu_terrain_dirty_ = false;
    bool gpu_terrain_clear_ = false;
    uint64_t synced_world_terrain_version_ = 0;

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

    enum FeatureToggle {
        FEATURE_AUTO = 0,
        FEATURE_DISABLED = 1,
        FEATURE_ENABLED = 2
    };

    // Per-chunk simulation state returned by get_chunk_state() / get_chunk_states()
    enum ChunkState {
        CHUNK_STATE_STATIC = 0,    // Standing with the structure
        CHUNK_STATE_FALLING = 1,   // In an awake rigid body
        CHUNK_STATE_SLEEPING = 2,  // In a rigid body that came to rest
        CHUNK_STATE_DESTROYED = 3  // Demoted to visual debris / destroyed
    };

    XPBDDestructibleStructure3D() = default;
    ~XPBDDestructibleStructure3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;
    void _notification(int p_what);

    // Multi-structure parallel stepping hooks invoked by XPBDWorld3D
    void on_world_detached() { registered_world_ = nullptr; }
    void mark_stepped_by_world() { stepped_by_world_ = true; }
    bool prepare_parallel_step(float dt, XPBDWorld3D* world);
    void execute_parallel_step(float dt);
    void commit_parallel_step(XPBDWorld3D* world);
    void append_physics_body_rids(godot::TypedArray<godot::RID>& out_rids) const;

    void rebuild_structure();

    // Custom structure authoring (for Blender Cell Fracture / modular GLTF scenes)
    int add_chunk(
        const godot::Vector3& local_pos,
        const godot::Vector3& half_extents,
        int material_type = 2,
        int chunk_role = 0,
        bool grounded = false,
        int parent_chunk = -1,
        const godot::Quaternion& local_rotation = godot::Quaternion()
    );
    // Chunk from a structure-local point cloud: its convex hull is used for rendering, raycasts,
    // ground contact and inertia. Returns -1 when the points do not span a volume.
    int add_convex_chunk(
        const godot::PackedVector3Array& local_points,
        int material_type = 2,
        int chunk_role = 0,
        bool grounded = false,
        int parent_chunk = -1
    );
    // Manual bond between two chunks (call commit_chunks() or build_bonds_auto() afterwards). Returns -1 on failure.
    int add_bond(
        int chunk_a,
        int chunk_b,
        const godot::Vector3& local_contact_point,
        float contact_area = 0.25f,
        float strength_scale = 1.0f
    );
    // Finish manual authoring without generating automatic bonds: analyse + build render/physics resources.
    void commit_chunks();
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

    // Real-Time Volumetric SDF Crater Carving (with Live Concave Collision & Cut-in-Half Splitting!)
    void build_sdf_carvable_rock(const godot::Vector3& radii = godot::Vector3(0.95f, 0.80f, 0.85f), int material_type = MAT_STONE);
    void build_sdf_carvable_box(const godot::Vector3& half_extents = godot::Vector3(0.65f, 1.35f, 0.65f), int material_type = MAT_STONE);
    int carve_sdf_crater(const godot::Vector3& world_center, float radius = 0.45f, float noise_amp = 0.14f);

    // Apply a full Dictionary tuning profile (used by XPBDDestructionTuningProfile .tres resources!)
    void apply_tuning_profile(const godot::Dictionary& profile);
    // Auto-detect local ground_y via downward PhysicsDirectSpaceState3D raycast (for hills & elevated floors!)
    float detect_ground_y(float max_ray_dist = 20.0f);

    // Sloped / mountain terrain heightfield collision API (for rubble rolling down steep hills!)
    bool sample_terrain_heightfield(
        float radius = -1.0f,
        int grid_resolution = -1,
        float max_ray_height = 25.0f,
        float max_ray_depth = 60.0f
    );
    void set_terrain_heightfield_data(
        const godot::Vector2& origin_xz,
        const godot::Vector2& cell_size,
        int width,
        int depth,
        const godot::PackedFloat32Array& heights,
        float friction = 0.72f,
        float restitution = 0.08f
    );
    void clear_terrain_heightfield();
    bool has_terrain_heightfield() const;
    godot::Dictionary sample_terrain_height(const godot::Vector3& local_pos) const;
    godot::Dictionary get_terrain_preview_grid(int max_res = 25) const;

    // Grounded foundation (green) vs. floating overhang (red) diagnostics for Editor 3D Gizmo & placement!
    int recompute_grounded_chunks(float ground_epsilon = -1.0f, bool raycast_scene_floor = true);
    godot::Dictionary get_chunk_grounding_diagnostics(float ground_epsilon = -1.0f, bool raycast_scene_floor = true) const;

    // Shader material getters so custom GDScript effects can animate uniforms directly
    godot::Ref<godot::ShaderMaterial> get_opaque_shader_material() const { return voronoi_shader_mat_; }
    godot::Ref<godot::ShaderMaterial> get_glass_shader_material() const { return glass_shader_mat_; }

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
    // Blade cut along the quad (from, to, to + depth, from + depth): only bonds the blade crosses are hit.
    int apply_cut(
        const godot::Vector3& world_from,
        const godot::Vector3& world_to,
        const godot::Vector3& world_depth = godot::Vector3(),
        float damage = 1.25f,
        int damage_type = DMG_SLASH,
        float push_speed = 0.0f,
        bool split_chunks = false
    );
    // Cut one chunk in two along a world-space plane. Returns the id of the new chunk (the half on the
    // positive side of the normal), or -1 if nothing was split.
    int split_chunk(int chunk_id, const godot::Vector3& world_plane_point, const godot::Vector3& world_plane_normal);
    bool release_chunk(int chunk_id, const godot::Vector3& world_velocity = godot::Vector3());
    bool destroy_chunk(int chunk_id, bool spawn_debris = true);

    // CPU chunk state readback (no GPU palette polling needed)
    int get_chunk_count() const { return solver_ ? static_cast<int>(solver_->chunks().size()) : 0; }
    godot::TypedArray<godot::Transform3D> get_chunk_transforms(bool world_space = false) const;
    godot::PackedInt32Array get_chunk_states() const;
    godot::Transform3D get_chunk_transform(int chunk_id, bool world_space = false) const;
    int get_chunk_state(int chunk_id) const;
    int get_chunk_island(int chunk_id) const;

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

    void set_custom_orm_texture(const godot::Ref<godot::Texture2D>& tex);
    godot::Ref<godot::Texture2D> get_custom_orm_texture() const { return custom_orm_texture_; }

    void set_custom_interior_albedo_texture(const godot::Ref<godot::Texture2D>& tex);
    godot::Ref<godot::Texture2D> get_custom_interior_albedo_texture() const { return custom_interior_albedo_texture_; }

    void set_glass_material(const godot::Ref<godot::Material>& m) { glass_material_ = m; }
    godot::Ref<godot::Material> get_glass_material() const { return glass_material_; }

    // Full Visual Appearance Configurability
    void set_mesh_uv_scale(float s) { mesh_uv_scale_ = std::clamp(s, 0.05f, 16.0f); }
    float get_mesh_uv_scale() const { return mesh_uv_scale_; }

    void set_shader_uv_scale(float s);
    float get_shader_uv_scale() const { return shader_uv_scale_; }

    void set_albedo_tint(const godot::Color& c);
    godot::Color get_albedo_tint() const { return albedo_tint_; }

    void set_interior_tint(const godot::Color& c);
    godot::Color get_interior_tint() const { return interior_tint_; }

    void set_roughness_scale(float s);
    float get_roughness_scale() const { return roughness_scale_; }

    void set_metallic_override(float m);
    float get_metallic_override() const { return metallic_override_; }

    void set_interior_bump_strength(float s);
    float get_interior_bump_strength() const { return interior_bump_strength_; }

    void set_scorch_strength(float s);
    float get_scorch_strength() const { return scorch_strength_; }

    void set_scorch_color(const godot::Color& c);
    godot::Color get_scorch_color() const { return scorch_color_; }

    void set_crack_threshold(float t);
    float get_crack_threshold() const { return crack_threshold_; }

    void set_crack_intensity(float i);
    float get_crack_intensity() const { return crack_intensity_; }

    void set_fire_color_core(const godot::Color& c);
    godot::Color get_fire_color_core() const { return fire_color_core_; }

    void set_fire_color_edge(const godot::Color& c);
    godot::Color get_fire_color_edge() const { return fire_color_edge_; }

    void set_fire_emission_strength(float s);
    float get_fire_emission_strength() const { return fire_emission_strength_; }

    void set_glass_tint(const godot::Color& c);
    godot::Color get_glass_tint() const { return glass_tint_; }

    void set_glass_emission_tint(const godot::Color& c);
    godot::Color get_glass_emission_tint() const { return glass_emission_tint_; }

    void set_glass_fresnel_power(float p);
    float get_glass_fresnel_power() const { return glass_fresnel_power_; }

    void set_glass_alpha_scale(float a);
    float get_glass_alpha_scale() const { return glass_alpha_scale_; }

    void set_glass_roughness_override(float r);
    float get_glass_roughness_override() const { return glass_roughness_override_; }

    // Solver Tradeoffs, Ground Height & Distance LOD
    void set_ground_y(float y);
    float get_ground_y() const { return ground_y_; }

    void set_auto_detect_ground_y(bool a) { auto_detect_ground_y_ = a; }
    bool get_auto_detect_ground_y() const { return auto_detect_ground_y_; }

    void set_enable_terrain_collision(bool e);
    bool get_enable_terrain_collision() const { return enable_terrain_collision_; }

    void set_terrain_sample_radius(float r) { terrain_sample_radius_ = std::clamp(r, 2.0f, 128.0f); }
    float get_terrain_sample_radius() const { return terrain_sample_radius_; }

    void set_terrain_grid_resolution(int res) { terrain_grid_resolution_ = std::clamp(res, 5, 97); }
    int get_terrain_grid_resolution() const { return terrain_grid_resolution_; }

    void set_terrain_collision_mask(uint32_t mask) { terrain_collision_mask_ = mask; }
    uint32_t get_terrain_collision_mask() const { return terrain_collision_mask_; }

    void set_terrain_friction(float f);
    float get_terrain_friction() const { return terrain_friction_; }

    void set_terrain_restitution(float r);
    float get_terrain_restitution() const { return terrain_restitution_; }

    void set_show_foundation_gizmo(bool show);
    bool get_show_foundation_gizmo() const { return show_foundation_gizmo_; }

    void set_foundation_ground_epsilon(float eps);
    float get_foundation_ground_epsilon() const { return foundation_ground_epsilon_; }

    void set_solver_substeps(int s);
    int get_solver_substeps() const { return solver_substeps_; }

    void set_solver_equilibrium_iterations(int it);
    int get_solver_equilibrium_iterations() const { return solver_equilibrium_iterations_; }

    void set_solver_max_active_islands(int cap);
    int get_solver_max_active_islands() const { return solver_max_active_islands_; }

    void set_voronoi_detail_scale(float s);
    float get_voronoi_detail_scale() const { return voronoi_detail_scale_; }

    void set_stress_cascade_rate(float r);
    float get_stress_cascade_rate() const { return stress_cascade_rate_; }

    void set_impact_fracture_speed(float s);
    float get_impact_fracture_speed() const { return impact_fracture_speed_; }

    void set_sleep_delay(float d);
    float get_sleep_delay() const { return sleep_delay_; }

    void set_interior_displacement_mode(int m);
    int get_interior_displacement_mode() const { return static_cast<int>(interior_displacement_mode_); }

    void set_hinge_joints_mode(int m);
    int get_hinge_joints_mode() const { return static_cast<int>(hinge_joints_mode_); }

    void set_static_crushing_mode(int m);
    int get_static_crushing_mode() const { return static_cast<int>(static_crushing_mode_); }

    void set_rebar_spawning_mode(int m);
    int get_rebar_spawning_mode() const { return static_cast<int>(rebar_spawning_mode_); }

    void set_lod_distance_low(float d) { lod_distance_low_ = std::max(0.0f, d); }
    float get_lod_distance_low() const { return lod_distance_low_; }

    void set_lod_distance_sleep(float d) { lod_distance_sleep_ = std::max(0.0f, d); }
    float get_lod_distance_sleep() const { return lod_distance_sleep_; }

    void set_sdf_concave_collision(bool e) { sdf_concave_collision_ = e; }
    bool get_sdf_concave_collision() const { return sdf_concave_collision_; }

    void set_sdf_auto_split_disconnected(bool e) { sdf_auto_split_disconnected_ = e; }
    bool get_sdf_auto_split_disconnected() const { return sdf_auto_split_disconnected_; }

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

    // Colliders slower than this never wake / kick resting rubble (independent of impact_trigger_speed)
    void set_wake_trigger_speed(float s) {
        wake_trigger_speed_ = std::max(0.0f, s);
        if (solver_) solver_->config().wake_speed_threshold = wake_trigger_speed_;
    }
    float get_wake_trigger_speed() const { return wake_trigger_speed_; }

    // Spin lost per resting contact (0 lets wheels / round hulls roll freely)
    void set_rolling_resistance(float r) {
        rolling_resistance_ = std::clamp(r, 0.0f, 1.0f);
        if (solver_) solver_->config().resting_roll_damping = rolling_resistance_;
    }
    float get_rolling_resistance() const { return rolling_resistance_; }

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
    void apply_visual_uniforms();
    godot::AABB compute_tight_local_aabb() const;
    void update_mesh_aabb(bool force = false);
    void reallocate_palette_if_needed();
    void update_distance_lod();
    void rebuild_sdf_mesh_and_collider(bool is_translucent);
    void sync_sdf_physics_collider();
    godot::RID create_chunk_physics_shape(const DestructibleChunk& ch) const;
    void setup_static_physics_body();
    void sync_godot_physics_colliders();
    void update_attached_nodes();
    void mark_navigation_dirty(const godot::Vector3& world_pos, float extent);
    void flush_navigation_dirty(float dt);
    void update_palette_texture(bool already_packed = false);
    void sync_world_terrain_if_needed(XPBDWorld3D* world);
    void register_with_world();
    void unregister_from_world();
    void update_rebar_multimesh();
    void record_scorch_spot(const godot::Vector3& local_center, float radius);
    void upload_scorch_uniforms();
    void bake_newly_settled_rubble();
    void sync_visuals_and_debris();
    void update_intact_visibility();
    void free_rendering_resources();
    // The chunk count grew (a chunk was split): incrementally update static physics shapes & swap mesh/palette
    void rebuild_after_chunk_split(uint32_t prev_chunk_count);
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
    float wake_trigger_speed_ = 0.2f;
    float rolling_resistance_ = 0.06f;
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

    // Optional artist PBR textures, full look uniforms & pre-fractured artist geometry cache
    godot::Ref<godot::Texture2D> custom_albedo_texture_;
    godot::Ref<godot::Texture2D> custom_normal_texture_;
    godot::Ref<godot::Texture2D> custom_orm_texture_;
    godot::Ref<godot::Texture2D> custom_interior_albedo_texture_;
    godot::Ref<godot::Material> glass_material_;
    float mesh_uv_scale_ = 0.85f;
    float shader_uv_scale_ = 1.0f;
    godot::Color albedo_tint_{1.0f, 1.0f, 1.0f, 1.0f};
    godot::Color interior_tint_{1.0f, 1.0f, 1.0f, 1.0f};
    float roughness_scale_ = 1.0f;
    float metallic_override_ = -1.0f;
    float interior_bump_strength_ = 0.52f;
    float scorch_strength_ = 0.78f;
    godot::Color scorch_color_{0.07f, 0.06f, 0.055f, 1.0f};
    float crack_threshold_ = 0.72f;
    float crack_intensity_ = 0.88f;
    godot::Color fire_color_core_{1.0f, 0.52f, 0.05f, 1.0f};
    godot::Color fire_color_edge_{0.95f, 0.10f, 0.01f, 1.0f};
    float fire_emission_strength_ = 2.1f;
    godot::Color glass_tint_{1.0f, 1.0f, 1.0f, 1.0f};
    godot::Color glass_emission_tint_{1.0f, 1.0f, 1.0f, 1.0f};
    float glass_fresnel_power_ = 2.5f;
    float glass_alpha_scale_ = 1.0f;
    float glass_roughness_override_ = -1.0f;

    // Fine-grained solver tradeoff overrides & Distance LOD
    float ground_y_ = 0.0f;
    bool auto_detect_ground_y_ = false;
    bool enable_terrain_collision_ = false;
    float terrain_sample_radius_ = 18.0f;
    int terrain_grid_resolution_ = 33;
    uint32_t terrain_collision_mask_ = 1;
    float terrain_friction_ = 0.72f;
    float terrain_restitution_ = 0.08f;
    bool show_foundation_gizmo_ = true;
    float foundation_ground_epsilon_ = 0.12f;

    TerrainHeightfield local_terrain_;
    bool manual_local_terrain_ = false;
    uint64_t synced_world_terrain_version_ = 0;

    // Parallel multi-structure stepping state (managed by XPBDWorld3D)
    XPBDWorld3D* registered_world_ = nullptr;
    bool stepped_by_world_ = false;
    uint32_t parallel_hit_broken_ = 0;
    bool parallel_stepped_solver_ = false;
    bool parallel_palette_dirty_ = false;
    bool parallel_palette_packed_ = false;
    int solver_substeps_ = 0;               // 0 = Auto from tier
    int solver_equilibrium_iterations_ = 0; // 0 = Auto from tier
    int solver_max_active_islands_ = 0;     // 0 = Auto from tier
    float voronoi_detail_scale_ = 0.0f;     // 0 = Auto from tier
    float stress_cascade_rate_ = 5.5f;
    float impact_fracture_speed_ = 1.65f;
    float sleep_delay_ = 0.45f;
    FeatureToggle interior_displacement_mode_ = FEATURE_AUTO;
    FeatureToggle hinge_joints_mode_ = FEATURE_AUTO;
    FeatureToggle static_crushing_mode_ = FEATURE_AUTO;
    FeatureToggle rebar_spawning_mode_ = FEATURE_AUTO;
    float lod_distance_low_ = 45.0f;
    float lod_distance_sleep_ = 95.0f;
    uint32_t lod_frame_counter_ = 0;
    bool lod_low_active_ = false;
    bool lod_culled_ = false;

    // Dirty GPU palette & dynamic tight AABB tracking
    bool palette_dirty_ = true;
    uint64_t palette_uploads_ = 0;
    godot::AABB cached_mesh_aabb_;

    godot::String baked_asset_path_;
    bool use_prefractured_artist_mesh_ = false;
    std::vector<PackedChunkVertex> artist_opaque_verts_;
    std::vector<uint32_t> artist_opaque_indices_;
    std::vector<PackedChunkVertex> artist_glass_verts_;
    std::vector<uint32_t> artist_glass_indices_;

    // Optional live volumetric SDF crater-carving field + concave collision + cut-in-half detached chunks
    MeshSDF live_sdf_;
    bool sdf_carvable_mode_ = false;
    bool sdf_concave_collision_ = true;
    bool sdf_auto_split_disconnected_ = true;
    uint32_t sdf_carved_voxels_total_ = 0;
    uint32_t sdf_split_chunks_total_ = 0;
    std::vector<PackedChunkVertex> sdf_detached_opaque_verts_;
    std::vector<uint32_t> sdf_detached_opaque_indices_;
    std::vector<PackedChunkVertex> sdf_detached_glass_verts_;
    std::vector<uint32_t> sdf_detached_glass_indices_;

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
    std::vector<float> scratch_palette_floats_;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDDebrisPool3D::BackendMode);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::StructurePreset);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::MaterialType);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::DamageKind);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::QualityOverride);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::FeatureToggle);
VARIANT_ENUM_CAST(xpbd::XPBDDestructibleStructure3D::ChunkState);
