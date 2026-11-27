#pragma once

#include "../core/vertex_packer.hpp"
#include "../core/xpbd_solver.hpp"
#include "../gpu/rd_cloth_compute.hpp"

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/classes/texture2drd.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/node_path.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace xpbd {

// Production Hybrid Cloth Node:
// - Arbitrary ArrayMesh/GLTF import with UV-seam welding & normal-map octahedral tangent updates
// - Skeleton3D bone-driven skinned cloth with Havok/Chaos-style max-distance tether & backstop spheres
// - Automatic teleport detection + camera-distance LOD & freeze (multi-NPC Steam Deck scaling)
// - Multi-threaded CPU RenderingServer path + zero-readback Vulkan GPU Compute Texture2DRD path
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

    // Backend & Mesh Import
    void set_backend(int mode);
    int get_backend() const { return static_cast<int>(backend_); }

    void set_source_mesh(const godot::Ref<godot::Mesh>& mesh);
    godot::Ref<godot::Mesh> get_source_mesh() const { return source_mesh_; }

    void set_auto_pin_top_band(float ratio) { auto_pin_top_band_ = std::clamp(ratio, 0.0f, 0.5f); }
    float get_auto_pin_top_band() const { return auto_pin_top_band_; }

    void set_world_space_simulation(bool enabled) { world_space_sim_ = enabled; }
    bool get_world_space_simulation() const { return world_space_sim_; }

    void set_enable_tangents(bool enabled) { enable_tangents_ = enabled; }
    bool get_enable_tangents() const { return enable_tangents_; }

    // Skeleton3D Skinning + Max-Distance Tether & Backstop
    void set_skeleton_path(const godot::NodePath& path) { skeleton_path_ = path; }
    godot::NodePath get_skeleton_path() const { return skeleton_path_; }

    void set_max_distance_scale(float s) { max_distance_scale_ = std::max(0.0f, s); }
    float get_max_distance_scale() const { return max_distance_scale_; }

    void set_backstop_radius(float r) { backstop_radius_ = std::max(0.0f, r); }
    float get_backstop_radius() const { return backstop_radius_; }

    void set_backstop_offset(float o) { backstop_offset_ = std::max(0.0f, o); }
    float get_backstop_offset() const { return backstop_offset_; }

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

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    void create_rendering_server_mesh(
        const std::vector<Vec3>& render_verts,
        const std::vector<uint32_t>& render_indices,
        const std::vector<float>& uvs
    );
    void sync_cpu_mesh_to_rendering_server();
    void update_world_space_pins();
    void update_skinned_tethers();
    void free_rendering_resources();
    static godot::String resolve_shader_dir();

    void _rt_init_gpu(uint64_t gen);
    void _rt_step_gpu(uint64_t gen, float dt);
    void _rt_cleanup_gpu();

    BackendMode backend_ = BACKEND_CPU_RENDERING_SERVER;
    bool gpu_active_ = false;
    bool world_space_sim_ = false;
    bool enable_tangents_ = true;
    std::atomic<uint64_t> gpu_generation_{0};

    struct GpuStepSnapshot {
        SolverConfig config;
        float elapsed_time = 0.0f;
        std::vector<Collider> colliders;
    };
    struct GpuInitSnapshot {
        uint32_t cols = 0;
        uint32_t rows = 0;
        std::unique_ptr<XPBDSolver> solver_copy;
    };
    std::mutex rt_mutex_;
    GpuStepSnapshot rt_step_snap_;
    std::shared_ptr<GpuInitSnapshot> rt_init_snap_;

    godot::Ref<godot::Mesh> source_mesh_;
    float auto_pin_top_band_ = 0.05f;

    // Skeleton3D skinning + max-distance tether / backstop parameters
    godot::NodePath skeleton_path_;
    float max_distance_scale_ = 0.0f;
    float backstop_radius_ = 0.0f;
    float backstop_offset_ = 0.04f;
    bool has_skeleton_skinning_ = false;
    std::vector<SkinWeight4> particle_skin_weights_;
    std::vector<Vec3> particle_rest_pos_;
    std::vector<Vec3> particle_rest_norm_;
    std::vector<godot::Transform3D> bone_skin_matrices_;

    // Teleport & Camera-Distance LOD state
    float teleport_threshold_ = 2.0f;
    float lod_medium_distance_ = 16.0f;
    float lod_freeze_distance_ = 36.0f;
    godot::Vector3 last_global_origin_{0, 0, 0};
    bool has_last_origin_ = false;
    int lod_level_ = 0; // 0 = Full, 1 = Half Substeps, 2 = Frozen
    uint32_t base_substeps_ = 6;

    int cols_ = 32;
    int rows_ = 32;
    float width_ = 2.6f;
    float height_ = 2.0f;
    float stretch_compliance_ = 0.0001f;
    float bend_compliance_ = 0.025f;
    bool tearing_enabled_ = true;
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
    bool has_user_material_ = false;
    godot::Ref<godot::ShaderMaterial> gpu_shader_mat_;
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
