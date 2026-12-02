#pragma once

#include "../core/job_system.hpp"
#include "../core/xpbd_types.hpp"

#include <godot_cpp/classes/collision_shape3d.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/string_name.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/vector2.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <memory>
#include <vector>

namespace xpbd {

class XPBDDestructibleStructure3D;

// Central XPBD simulation coordinator node.
// Owns the Steam Deck core-budget-aware JobSystem, manual + auto-synced Godot CollisionShape3D
// colliders (with OBB rotation, substep interpolation & two-way RigidBody3D impulse feedback),
// performance tier profile (Steam Deck 60/90 FPS vs Desktop), and live profiling telemetry.
class XPBDWorld3D : public godot::Node3D {
    GDCLASS(XPBDWorld3D, godot::Node3D)

public:
    enum ProfilePreset {
        PROFILE_STEAM_DECK_60FPS = 0,
        PROFILE_STEAM_DECK_90FPS = 1,
        PROFILE_DESKTOP_HIGH = 2
    };

    XPBDWorld3D();
    ~XPBDWorld3D() override;

    void _ready() override;
    void _physics_process(double delta) override;
    void _process(double delta) override;

    // Performance profile & threading
    void set_performance_profile(int preset);
    int get_performance_profile() const { return static_cast<int>(profile_.tier); }
    const PerformanceProfile& profile() const { return profile_; }

    void set_worker_threads(int count);
    int get_worker_threads() const;

    void set_gravity(const godot::Vector3& g) { gravity_ = {g.x, g.y, g.z}; }
    godot::Vector3 get_gravity() const { return {gravity_.x, gravity_.y, gravity_.z}; }

    void set_wind(const godot::Vector3& w) { wind_ = {w.x, w.y, w.z}; }
    godot::Vector3 get_wind() const { return {wind_.x, wind_.y, wind_.z}; }

    // Automatic Godot CollisionShape3D / PhysicsBody3D syncing
    void set_auto_sync_group(const godot::StringName& group_name) { auto_sync_group_ = group_name; }
    godot::StringName get_auto_sync_group() const { return auto_sync_group_; }
    void set_two_way_coupling_enabled(bool enabled) { two_way_coupling_ = enabled; }
    bool get_two_way_coupling_enabled() const { return two_way_coupling_; }

    int scan_group_colliders(const godot::StringName& group_name = godot::StringName());
    void register_collision_shape(godot::CollisionShape3D* shape, float friction = 0.3f, bool enable_two_way = true, float strength = 1.0f);
    void set_shape_collider_strength(godot::CollisionShape3D* shape, float strength);
    void unregister_collision_shape(godot::CollisionShape3D* shape);
    void clear_synced_shapes() { synced_shapes_.clear(); }

    // Manual analytical colliders
    void clear_colliders() { manual_colliders_.clear(); combined_colliders_.clear(); }
    int add_plane_collider(const godot::Vector3& normal, float offset, float friction = 0.35f);
    int add_sphere_collider(const godot::Vector3& center, float radius, float friction = 0.25f);
    int add_capsule_collider(const godot::Vector3& point_a, const godot::Vector3& point_b, float radius, float friction = 0.25f);
    int add_box_collider(const godot::Vector3& center, const godot::Vector3& half_extents, float friction = 0.3f);
    int add_ellipsoid_collider(
        const godot::Vector3& center,
        const godot::Vector3& radii,
        const godot::Quaternion& rotation = godot::Quaternion(),
        float friction = 0.25f,
        float strength = 1.0f
    );
    void update_sphere_collider(int index, const godot::Vector3& center, float radius);
    void set_collider_strength(int index, float strength);
    int get_collider_count() const { return static_cast<int>(combined_colliders_.size()); }
    int get_synced_shape_count() const { return static_cast<int>(synced_shapes_.size()); }

    const std::vector<Collider>& colliders() const { return combined_colliders_; }
    JobSystem* job_system() const { return jobs_.get(); }

    // World-level sloped/mountain terrain heightfield (manually uploaded, raycast-sampled, or auto-synced from HeightMapShape3D)
    bool sample_terrain_heightfield(
        const godot::Vector3& center = godot::Vector3(),
        float radius = 64.0f,
        int grid_resolution = 65,
        float max_ray_height = 60.0f,
        float max_ray_depth = 120.0f,
        uint32_t collision_mask = 1,
        float friction = 0.72f,
        float restitution = 0.08f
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
    bool has_terrain_heightfield() const { return world_terrain_.valid(); }
    const TerrainHeightfield& terrain_heightfield() const { return world_terrain_; }
    uint64_t terrain_version() const { return world_terrain_version_; }

    // Transform a world-space heightfield into a node's local space (handles translation, rotation, scale)
    static void transform_terrain_to_local(
        const godot::Transform3D& node_to_world,
        const TerrainHeightfield& world_hf,
        TerrainHeightfield& out_local
    );

    // Multi-structure parallel stepping via JobSystem (when multiple buildings collapse on the same frame)
    void set_parallel_structure_stepping(bool enabled) { parallel_structure_stepping_ = enabled; }
    bool get_parallel_structure_stepping() const { return parallel_structure_stepping_; }
    void set_parallel_structure_threshold(int threshold) { parallel_structure_threshold_ = std::clamp(threshold, 2, 64); }
    int get_parallel_structure_threshold() const { return parallel_structure_threshold_; }

    void register_destructible_structure(XPBDDestructibleStructure3D* structure);
    void unregister_destructible_structure(XPBDDestructibleStructure3D* structure);
    int get_registered_structure_count() const { return static_cast<int>(registered_structures_.size()); }

    // Inject transient per-frame moving OBB colliders (e.g. falling building roof islands)
    // so they couple two-way with XPBDRagdoll3D, XPBDCloth3D, and XPBDFluid3D!
    void push_transient_colliders(
        const godot::Transform3D& node_to_world,
        const std::vector<Collider>& local_colliders,
        uint64_t source_node_id = 0
    );

    // Two-way impulse feedback from XPBD nodes back to synced Godot RigidBody3D nodes
    void apply_collider_feedback(
        const godot::Transform3D& node_to_world,
        const std::vector<ColliderImpulseFeedback>& feedback
    );

    // Transform world-space colliders (including prev pose, OBB rotation & velocity) into node-local space
    // Optionally skips transient colliders owned by exclude_source_node_id to prevent self-collision!
    static void transform_colliders_to_local(
        const godot::Transform3D& inv_xform,
        const std::vector<Collider>& world_cols,
        std::vector<Collider>& out_local,
        uint64_t exclude_source_node_id = 0
    );

    void report_node_step_ms(double ms);
    godot::Dictionary get_telemetry() const;

    static XPBDWorld3D* find_world(godot::Node* node);

protected:
    static void _bind_methods();

private:
    struct SyncedShapeEntry {
        uint64_t shape_id = 0;
        uint64_t rigid_body_id = 0;
        float friction = 0.3f;
        float strength = 1.0f;
        bool enable_two_way = true;
        Collider cached_collider{};
        bool initialized = false;
    };

    void rebuild_job_system(uint32_t thread_count);
    void sync_all_colliders(float dt);
    void step_registered_structures(float dt);
    bool extract_shape_collider(SyncedShapeEntry& entry, float dt);
    void extract_heightmap_terrain(godot::CollisionShape3D* cs, float friction);

    PerformanceProfile profile_ = PerformanceProfile::from_tier(PerformanceTier::STEAM_DECK_60FPS);
    std::unique_ptr<JobSystem> jobs_;
    Vec3 gravity_{0.0f, -9.81f, 0.0f};
    Vec3 wind_{0.0f, 0.0f, 0.0f};

    godot::StringName auto_sync_group_{"xpbd_collider"};
    bool two_way_coupling_ = true;
    bool parallel_structure_stepping_ = true;
    int parallel_structure_threshold_ = 4;

    std::vector<Collider> manual_colliders_;
    std::vector<SyncedShapeEntry> synced_shapes_;
    std::vector<Collider> transient_colliders_;
    std::vector<Collider> next_transient_colliders_;
    std::vector<Collider> combined_colliders_;

    TerrainHeightfield world_terrain_;
    bool manual_world_terrain_ = false;
    uint64_t world_terrain_shape_id_ = 0;
    uint64_t world_terrain_version_ = 0;

    std::vector<XPBDDestructibleStructure3D*> registered_structures_;
    std::vector<XPBDDestructibleStructure3D*> active_structure_batch_;
    uint32_t last_parallel_stepped_structures_ = 0;
    double last_parallel_batch_ms_ = 0.0;

    double frame_accum_ms_ = 0.0;
    double last_frame_ms_ = 0.0;
    double ema_ms_ = 0.0;
    uint32_t total_feedback_impulses_ = 0;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDWorld3D::ProfilePreset);
