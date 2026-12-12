#pragma once

#include "../core/vertex_packer.hpp"
#include "../core/xpbd_solver.hpp"
#include "../gpu/rd_cloth_compute.hpp"

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/classes/skin.hpp>
#include <godot_cpp/classes/texture2drd.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/node_path.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string_name.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace xpbd {

// Production Hybrid Cloth Node:
// - Arbitrary ArrayMesh/GLTF import with neighbor-checked spatial-hash UV-seam welding,
//   smooth-hem stabilization, cross-panel seam stitching (panel joins), and octahedral tangent updates
// - Skeleton3D + Skin bone-driven skinned cloth on BOTH CPU and ZERO-READBACK Vulkan/Metal GPU Compute!
// - Havok/Chaos-style max-distance tether, backstop sphere, hem max-rise cap, bone-attached capsules,
//   and standing-safe rest-pose collider relief
// - Automatic teleport detection + camera-distance LOD & freeze (multi-NPC Steam Deck scaling)
class XPBDCloth3D : public godot::Node3D {
    GDCLASS(XPBDCloth3D, godot::Node3D)

public:
    enum BackendMode {
        BACKEND_CPU_RENDERING_SERVER = 0,
        BACKEND_GPU_COMPUTE = 1
    };

    XPBDCloth3D() = default;
    ~XPBDCloth3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void rebuild_cloth();
    void teleport_reset();
    int tear_in_sphere(const godot::Vector3& world_center, float radius);
    int tear_along_segment(const godot::Vector3& world_a, const godot::Vector3& world_b, float radius);
    void apply_impulse(const godot::Vector3& world_center, float radius, float strength);
    godot::Dictionary get_stats() const;

    // Panel join & garment collider APIs
    void add_panel_join(int particle_a, int particle_b, float compliance = 0.0001f);
    int add_bone_capsule_collider(
        const godot::StringName& bone_name,
        const godot::Vector3& local_a,
        const godot::Vector3& local_b,
        float radius,
        float friction = 0.25f
    );
    int add_bone_sphere_collider(
        const godot::StringName& bone_name,
        const godot::Vector3& local_center,
        float radius,
        float friction = 0.25f
    );
    void clear_bone_colliders();
    void capture_rest_collider_clearance(float extra_margin = 0.0f);
    int get_welded_particle_count() const;
    int get_panel_join_count() const { return static_cast<int>(panel_join_count_); }

    // Backend & Mesh Import
    void set_backend(int mode);
    int get_backend() const { return static_cast<int>(backend_); }

    void set_source_mesh(const godot::Ref<godot::Mesh>& mesh);
    godot::Ref<godot::Mesh> get_source_mesh() const { return source_mesh_; }

    void set_surface_index(int idx) { surface_index_ = std::max(0, idx); }
    int get_surface_index() const { return surface_index_; }

    void set_skin(const godot::Ref<godot::Skin>& s) { skin_ = s; }
    godot::Ref<godot::Skin> get_skin() const { return skin_; }

    void set_weld_epsilon(float eps) { weld_epsilon_ = std::clamp(eps, 1e-6f, 0.05f); }
    float get_weld_epsilon() const { return weld_epsilon_; }

    void set_panel_join_distance(float d) { panel_join_distance_ = std::clamp(d, 0.0f, 0.25f); }
    float get_panel_join_distance() const { return panel_join_distance_; }

    void set_panel_join_compliance(float c) { panel_join_compliance_ = std::max(0.0f, c); }
    float get_panel_join_compliance() const { return panel_join_compliance_; }

    void set_panel_join_min_y_ratio(float r) { panel_join_min_y_ratio_ = std::clamp(r, 0.0f, 1.0f); }
    float get_panel_join_min_y_ratio() const { return panel_join_min_y_ratio_; }

    void set_auto_pin_top_band(float ratio) { auto_pin_top_band_ = std::clamp(ratio, 0.0f, 0.5f); }
    float get_auto_pin_top_band() const { return auto_pin_top_band_; }

    void set_world_space_simulation(bool enabled) { world_space_sim_ = enabled; }
    bool get_world_space_simulation() const { return world_space_sim_; }

    void set_enable_tangents(bool enabled) { enable_tangents_ = enabled; }
    bool get_enable_tangents() const { return enable_tangents_; }

    // Skeleton3D Skinning + Max-Distance Tether, Backstop & Hem Max-Rise Cap
    void set_skeleton_path(const godot::NodePath& path) { skeleton_path_ = path; }
    godot::NodePath get_skeleton_path() const { return skeleton_path_; }

    void set_max_distance_scale(float s) { max_distance_scale_ = std::max(0.0f, s); }
    float get_max_distance_scale() const { return max_distance_scale_; }

    void set_backstop_radius(float r) { backstop_radius_ = std::max(0.0f, r); }
    float get_backstop_radius() const { return backstop_radius_; }

    void set_backstop_offset(float o) { backstop_offset_ = std::max(0.0f, o); }
    float get_backstop_offset() const { return backstop_offset_; }

    void set_max_rise_height(float h) { max_rise_height_ = h; }
    float get_max_rise_height() const { return max_rise_height_; }

    // Standing-Safe Garment Colliders
    void set_particle_radius(float r) { particle_radius_ = std::clamp(r, 0.001f, 0.1f); }
    float get_particle_radius() const { return particle_radius_; }

    void set_use_world_colliders(bool enabled) { use_world_colliders_ = enabled; }
    bool get_use_world_colliders() const { return use_world_colliders_; }

    void set_collider_group(const godot::StringName& group) { collider_group_ = group; }
    godot::StringName get_collider_group() const { return collider_group_; }

    void set_enable_rest_collider_relief(bool enabled) { enable_rest_collider_relief_ = enabled; }
    bool get_enable_rest_collider_relief() const { return enable_rest_collider_relief_; }

    void set_standing_collider_scale(float s) { standing_collider_scale_ = std::clamp(s, 0.0f, 1.0f); }
    float get_standing_collider_scale() const { return standing_collider_scale_; }

    void set_standing_speed_threshold(float v) { standing_speed_threshold_ = std::max(0.01f, v); }
    float get_standing_speed_threshold() const { return standing_speed_threshold_; }

    // Teleport & Steam Deck Camera-Distance LOD
    void set_teleport_threshold(float d) { teleport_threshold_ = std::max(0.1f, d); }
    float get_teleport_threshold() const { return teleport_threshold_; }

    void set_lod_medium_distance(float d) { lod_medium_distance_ = std::max(1.0f, d); }
    float get_lod_medium_distance() const { return lod_medium_distance_; }

    void set_lod_freeze_distance(float d) { lod_freeze_distance_ = std::max(2.0f, d); }
    float get_lod_freeze_distance() const { return lod_freeze_distance_; }

    // Procedural Grid Settings
    void set_cols(int v) { cols_ = std::clamp(v, 4, 256); }
    int get_cols() const { return cols_; }
    void set_rows(int v) { rows_ = std::clamp(v, 4, 256); }
    int get_rows() const { return rows_; }

    void set_cloth_size(const godot::Vector2& s) { width_ = std::max(0.1f, s.x); height_ = std::max(0.1f, s.y); }
    godot::Vector2 get_cloth_size() const { return {width_, height_}; }

    void set_stretch_compliance(float c) { stretch_compliance_ = std::max(0.0f, c); }
    float get_stretch_compliance() const { return stretch_compliance_; }
    void set_bend_compliance(float c) { bend_compliance_ = std::max(0.0f, c); }
    float get_bend_compliance() const { return bend_compliance_; }

    void set_tearing_enabled(bool e) { tearing_enabled_ = e; }
    bool get_tearing_enabled() const { return tearing_enabled_; }
    void set_break_strain(float s) { break_strain_ = std::max(0.0f, s); }
    float get_break_strain() const { return break_strain_; }

    void set_pin_top_edge(bool p) { pin_top_edge_ = p; }
    bool get_pin_top_edge() const { return pin_top_edge_; }

    // Dynamic pin strength (0 = free, 1 = fully pinned, smooth pull after collisions, CPU + GPU, zero rebuild)
    void set_pin_strength(float strength);
    float get_pin_strength() const { return pin_strength_; }
    void set_particle_pin_strength(int index, float strength);
    float get_particle_pin_strength(int index) const;

    // Frame motion carry [0..1]: drags free particles along with node translation + rotation during fast lunges (CPU + GPU)
    void set_motion_carry(float carry) { motion_carry_ = std::clamp(carry, 0.0f, 1.0f); }
    float get_motion_carry() const { return motion_carry_; }

    // Bone-attached ellipsoid collider & per-bone-collider strength fade [0..1]
    int add_bone_ellipsoid_collider(
        const godot::StringName& bone_name,
        const godot::Vector3& local_center,
        const godot::Vector3& radii,
        const godot::Quaternion& local_rot = godot::Quaternion(),
        float friction = 0.25f,
        float strength = 1.0f
    );
    void set_bone_collider_strength(int index, float strength);

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }
    void set_custom_gpu_shader(const godot::Ref<godot::Shader>& shader);
    godot::Ref<godot::Shader> get_custom_gpu_shader() const { return custom_gpu_shader_; }
    godot::Ref<godot::ShaderMaterial> get_gpu_shader_material() const { return gpu_shader_mat_; }
    void sync_gpu_material_parameters();

    // Distance fade for GPU cloth shader (-1 = inherit from StandardMaterial3D, 0 = Disabled,
    // 1 = PixelAlpha, 2 = PixelDither, 3 = ObjectDither)
    void set_distance_fade_mode(int mode);
    int get_distance_fade_mode() const { return distance_fade_mode_; }
    void set_distance_fade_min_distance(float d);
    float get_distance_fade_min_distance() const { return distance_fade_min_distance_; }
    void set_distance_fade_max_distance(float d);
    float get_distance_fade_max_distance() const { return distance_fade_max_distance_; }

protected:
    static void _bind_methods();

private:
    struct BoneColliderEntry {
        godot::StringName bone_name;
        int bone_index = -1;
        ColliderType type = ColliderType::CAPSULE;
        godot::Vector3 local_a{0, 0, 0};
        godot::Vector3 local_b{0, 0.3f, 0};
        godot::Quaternion local_rot{};
        float radius = 0.08f;
        float friction = 0.25f;
        float strength = 1.0f;
        Vec3 prev_a{0, 0, 0};
        Vec3 prev_b{0, 0, 0};
        Quat prev_rot{0, 0, 0, 1};
        bool has_prev = false;
    };

    void create_rendering_server_mesh(
        const std::vector<Vec3>& render_verts,
        const std::vector<Vec3>& render_norms,
        const std::vector<uint32_t>& render_indices,
        const std::vector<float>& uvs,
        uint32_t gpu_tex_w,
        uint32_t gpu_tex_h
    );
    void configure_gpu_material(uint32_t tex_w, uint32_t tex_h, bool use_uv2);
    void sync_cpu_mesh_to_rendering_server();
    void update_world_space_pins();
    uint32_t compute_bone_skin_matrices(godot::Skeleton3D*& out_skel);
    void pack_bone_palette_3x4(uint32_t bone_count, std::vector<float>& out_rows);
    void update_skinned_tethers();
    void collect_cloth_colliders(float dt, std::vector<Collider>& out_colliders);
    void free_rendering_resources();
    static godot::String resolve_shader_dir();

    void _rt_init_gpu(uint64_t gen);
    void _rt_step_gpu(uint64_t gen);
    void _rt_cleanup_gpu();
    void _on_gpu_tear_mask_ready(const godot::PackedByteArray& data, uint64_t gen);
    void _apply_gpu_tear_mask(const godot::PackedByteArray& data, uint64_t gen);

    BackendMode backend_ = BACKEND_CPU_RENDERING_SERVER;
    bool gpu_active_ = false;
    bool gpu_using_uv2_ = false;
    uint32_t gpu_tex_w_ = 0;
    uint32_t gpu_tex_h_ = 0;
    bool world_space_sim_ = false;
    bool enable_tangents_ = true;
    std::atomic<uint64_t> gpu_generation_{0};

    std::mutex rt_mutex_;
    GPUClothFrameData rt_step_snap_;
    std::shared_ptr<GPUClothInitData> rt_init_snap_;
    bool pending_gpu_snap_ = false;
    bool pending_gpu_teleport_ = false;
    Vec3 pending_gpu_teleport_delta_{0, 0, 0};
    bool pending_gpu_carry_ = false;
    Vec3 pending_gpu_carry_pivot_{0, 0, 0};
    Vec3 pending_gpu_carry_delta_{0, 0, 0};
    Quat pending_gpu_carry_rot_{0, 0, 0, 1};
    bool pending_gpu_clearance_upload_ = false;
    bool pending_gpu_pin_strength_upload_ = false;
    uint32_t gpu_pin_dirty_min_ = UINT32_MAX;
    uint32_t gpu_pin_dirty_max_ = 0;
    bool pending_gpu_radial_impulse_ = false;
    Vec3 pending_gpu_impulse_center_{0, 0, 0};
    float pending_gpu_impulse_radius_ = 0.0f;
    float pending_gpu_impulse_strength_ = 0.0f;
    std::vector<GPUClothTearOp> pending_gpu_tears_;

    godot::Ref<godot::Mesh> source_mesh_;
    int surface_index_ = 0;
    godot::Ref<godot::Skin> skin_;
    float weld_epsilon_ = 0.0005f;
    float panel_join_distance_ = 0.0f;
    float panel_join_compliance_ = 0.0001f;
    float panel_join_min_y_ratio_ = 0.0f;
    uint32_t panel_join_count_ = 0;
    float auto_pin_top_band_ = 0.05f;

    // Skeleton3D skinning + max-distance tether / backstop / hem max-rise cap
    godot::NodePath skeleton_path_;
    float max_distance_scale_ = 0.0f;
    float backstop_radius_ = 0.0f;
    float backstop_offset_ = 0.04f;
    float max_rise_height_ = -1.0f; // < 0 disabled; >= 0 caps hem rise above skinned target
    bool has_skeleton_skinning_ = false;
    bool use_tethers_ = false;
    std::vector<SkinWeight4> particle_skin_weights_;
    std::vector<Vec3> particle_rest_pos_;
    std::vector<Vec3> particle_rest_norm_;
    std::vector<godot::Transform3D> bone_skin_matrices_;

    // Standing-safe garment collider settings
    float particle_radius_ = 0.012f;
    bool use_world_colliders_ = true;
    godot::StringName collider_group_;
    bool enable_rest_collider_relief_ = true;
    bool rest_clearance_captured_ = false;
    float standing_collider_scale_ = 1.0f;
    float standing_speed_threshold_ = 0.25f;
    std::vector<BoneColliderEntry> bone_colliders_;

    // Teleport, Motion Carry & Camera-Distance LOD state
    float teleport_threshold_ = 2.0f;
    float motion_carry_ = 0.0f;
    float pin_strength_ = 1.0f;
    float lod_medium_distance_ = 16.0f;
    float lod_freeze_distance_ = 36.0f;
    godot::Transform3D last_global_xform_;
    bool has_last_xform_ = false;
    int lod_level_ = 0; // 0 = Full, 1 = Half Substeps, 2 = Frozen
    uint32_t base_substeps_ = 6;

    int cols_ = 32;
    int rows_ = 32;
    float width_ = 2.6f;
    float height_ = 2.0f;
    float stretch_compliance_ = 0.0001f;
    float bend_compliance_ = 0.025f;
    bool tearing_enabled_ = false; // Opt-in so character garments never accidentally shred hems!
    float break_strain_ = 1.5f;
    bool pin_top_edge_ = false;
    float elapsed_time_ = 0.0f;

    std::unique_ptr<XPBDSolver> solver_;
    RDClothCompute gpu_compute_;

    std::vector<uint32_t> render_to_particle_;
    std::vector<uint32_t> render_indices_;
    std::vector<float> particle_uvs_; // 2 floats per welded physics particle (for tangent computation)
    std::vector<std::pair<uint32_t, Vec3>> local_pin_rest_positions_;

    godot::RID mesh_rid_;
    godot::RID instance_rid_;
    godot::Ref<godot::Material> material_;
    godot::Ref<godot::Shader> custom_gpu_shader_;
    bool has_user_material_ = false;
    godot::Ref<godot::ShaderMaterial> gpu_shader_mat_;
    bool gpu_shader_uses_alpha_ = false;
    int distance_fade_mode_ = -1; // -1 = inherit from StandardMaterial3D, 0..3 = explicit override
    float distance_fade_min_distance_ = 0.0f;
    float distance_fade_max_distance_ = 10.0f;
    int cached_gpu_fade_mode_ = -99;
    float cached_gpu_fade_min_ = -1.0f;
    float cached_gpu_fade_max_ = -1.0f;
    godot::Ref<godot::Texture2DRD> pos_tex_rd_;
    godot::Ref<godot::Texture2DRD> norm_tex_rd_;

    MeshVertexLayout vertex_layout_{};
    godot::PackedByteArray vertex_bytes_;
    godot::PackedByteArray index_bytes_;
    bool index_is_16bit_ = false;

    AlignedVector<float> norm_x_, norm_y_, norm_z_;
    AlignedVector<float> tang_x_, tang_y_, tang_z_, tang_sign_;
    std::vector<Collider> cached_local_colliders_;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDCloth3D::BackendMode);
