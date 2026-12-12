#pragma once

#include "../core/xpbd_solver.hpp"
#include "../core/xpbd_types.hpp"

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>

#include <cstdint>
#include <vector>

namespace xpbd {

// Complete topology, skinning, and tether initialization payload for GPU Cloth (grid OR arbitrary skinned mesh).
struct GPUClothInitData {
    uint32_t vertex_count = 0;
    uint32_t cols = 0;
    uint32_t rows = 0;
    bool is_grid_mode = true;
    bool use_tethers = false;
    bool has_skinning = false;

    std::vector<Vec3> init_pos;
    std::vector<float> inv_mass;
    std::vector<Vec3> rest_pos;
    std::vector<Vec3> rest_norm;

    std::vector<float> max_distance;            // 0 = hard pin, >0 = tether radius, <0 = free
    std::vector<float> backstop_radius;
    std::vector<float> backstop_offset;
    std::vector<float> max_rise_height;         // >=0 caps upward rise, <0 disabled
    std::vector<float> rest_collider_clearance; // >=0 rest-pose overlap relief
    std::vector<uint8_t> tether_active;

    std::vector<SkinWeight4> skin_weights;
    std::vector<DistanceConstraint> merged_constraints;
    std::vector<uint32_t> triangles; // Welded particle indices (3 * T) for arbitrary-mesh CSR normals
};

// One queued GPU cloth tear operation (sphere or line segment in sim space)
struct GPUClothTearOp {
    Vec3 a{0.0f, 0.0f, 0.0f};
    Vec3 b{0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    bool is_segment = false;
};

// Per-frame GPU step payload (tiny upload: bone palette + colliders + control flags, ZERO vertex readback!).
struct GPUClothFrameData {
    float dt = 1.0f / 60.0f;
    float elapsed_time = 0.0f;
    SolverConfig config;
    std::vector<Collider> colliders;

    // 3x4 affine bone matrices (12 floats/bone) + 1 trailing fallback node transform!
    uint32_t bone_count = 0;
    std::vector<float> bone_rows_3x4;

    bool snap_to_skinned_targets = false;
    bool has_teleport_delta = false;
    Vec3 teleport_delta{0.0f, 0.0f, 0.0f};

    // Optional frame motion carry (translation + rotation for free particles on substep 0)
    bool has_motion_carry = false;
    Vec3 carry_pivot{0.0f, 0.0f, 0.0f};
    Vec3 carry_delta{0.0f, 0.0f, 0.0f};
    Quat carry_rot{0.0f, 0.0f, 0.0f, 1.0f};

    // Optional substep-0 radial impulse (matches CPU XPBDSolver::apply_radial_impulse, zero readback)
    bool has_radial_impulse = false;
    Vec3 radial_impulse_center{0.0f, 0.0f, 0.0f};
    float radial_impulse_radius = 0.0f;
    float radial_impulse_strength = 0.0f;

    // Optional updated per-particle rest collider clearance (when captured after first collider sync)
    std::vector<float> updated_rest_clearance;
    // Optional dirty-range per-particle pin strength overrides (< 0 = inherit config.pin_strength)
    uint32_t updated_pin_strength_offset = 0;
    std::vector<float> updated_pin_strengths;

    // Optional GPU cloth tear operations queued this frame (sphere or segment)
    std::vector<GPUClothTearOp> tear_ops;
};

// Vulkan / RenderingDevice GPU Cloth Solver supporting BOTH:
//  1) High-density procedural grids (up to 256x256)
//  2) Arbitrary skinned ArrayMesh garments with GPU LBS bone skinning, substep tether interpolation,
//     backstop spheres, hem max-rise cap, panel joins, standing-safe OBB/Capsule/Sphere/Plane colliders,
//     and lock-free CSR smooth vertex normals written directly to RGBA32F Texture2DRD (ZERO CPU READBACK!).
class RDClothCompute {
public:
    static constexpr uint32_t kMaxGpuBones = 256u;

    RDClothCompute() = default;
    ~RDClothCompute() = default;

    // Deterministic atlas dimensions shared by CPU mesh UV2 setup and GPU Texture2DRD creation
    static void compute_texture_dims(
        uint32_t vertex_count,
        bool is_grid_mode,
        uint32_t cols,
        uint32_t rows,
        uint32_t& out_w,
        uint32_t& out_h
    );

    bool initialize_on_render_thread(
        const GPUClothInitData& init_data,
        const godot::String& shader_dir = "res://addons/xpbd_physics/shaders"
    );

    void step_on_render_thread(
        const GPUClothFrameData& frame,
        const godot::Callable& on_tear_mask_ready = godot::Callable()
    );

    void cleanup_on_render_thread();

    bool is_initialized() const { return initialized_; }
    uint32_t texture_width() const { return tex_w_; }
    uint32_t texture_height() const { return tex_h_; }
    godot::RID position_texture_rd() const { return tex_pos_; }
    godot::RID normal_texture_rd() const { return tex_norm_; }

private:
    godot::RID load_compute_shader(godot::RenderingDevice* rd, const godot::String& path);

    bool initialized_ = false;
    bool is_grid_mode_ = true;
    bool use_tethers_ = false;
    bool has_prev_target_ = false;
    uint32_t cols_ = 0;
    uint32_t rows_ = 0;
    uint32_t tex_w_ = 0;
    uint32_t tex_h_ = 0;
    uint32_t vertex_count_ = 0;
    uint32_t constraint_count_ = 0;
    uint32_t tri_count_ = 0;
    uint32_t max_colliders_ = 64;
    static constexpr uint32_t kClothHashSize = 16384u;

    std::vector<ColorBatch> batches_;
    std::vector<float> cached_tether_params_; // 4 floats per vertex for fast clearance updates
    std::vector<float> cached_pin_state_;     // 4 floats per vertex (is_orig_pinned, override_strength, base_inv_mass, 0)

    godot::RID shader_skin_;
    godot::RID shader_predict_;
    godot::RID shader_constraints_;
    godot::RID shader_self_col_;
    godot::RID shader_tear_;
    godot::RID shader_finalize_;

    godot::RID pipe_skin_;
    godot::RID pipe_predict_;
    godot::RID pipe_constraints_;
    godot::RID pipe_self_col_;
    godot::RID pipe_tear_;
    godot::RID pipe_finalize_;

    godot::RID buf_pos_;
    godot::RID buf_prev_pos_;
    godot::RID buf_vel_;
    godot::RID buf_constraints_;
    godot::RID buf_colliders_;
    godot::RID buf_cell_head_;
    godot::RID buf_particle_next_;
    godot::RID buf_self_corr_;
    godot::RID buf_tri_active_;

    // Skinned cloth + tether + CSR normal buffers
    godot::RID buf_rest_pos_;
    godot::RID buf_rest_norm_;
    godot::RID buf_tether_params_;
    godot::RID buf_skin_bones_;
    godot::RID buf_skin_weights_;
    godot::RID buf_bones_;
    godot::RID buf_target_pos_;
    godot::RID buf_prev_target_pos_;
    godot::RID buf_target_norm_;
    godot::RID buf_tri_indices_;
    godot::RID buf_vert_tri_offsets_;
    godot::RID buf_vert_tri_list_;
    godot::RID buf_pin_state_;

    godot::RID tex_pos_;
    godot::RID tex_norm_;

    godot::RID uset_skin_;
    godot::RID uset_predict_;
    godot::RID uset_constraints_;
    godot::RID uset_self_col_;
    godot::RID uset_tear_;
    godot::RID uset_finalize_;
};

} // namespace xpbd
