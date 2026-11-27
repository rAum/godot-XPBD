#pragma once

#include "../core/xpbd_solver.hpp"
#include "../core/xpbd_types.hpp"

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>

#include <cstdint>
#include <vector>

namespace xpbd {

// Vulkan / RenderingDevice GPU High-Density Cloth Solver.
// Executes graph-colored XPBD constraints entirely on GPU and writes vertex positions & smooth normals
// straight into RGBA32F storage textures bound to Godot Texture2DRD uniforms — ZERO CPU READBACK!
class RDClothCompute {
public:
    RDClothCompute() = default;
    ~RDClothCompute() = default;

    bool initialize_on_render_thread(
        uint32_t cols,
        uint32_t rows,
        const XPBDSolver& cpu_template,
        const godot::String& shader_dir = "res://shaders"
    );

    void step_on_render_thread(
        float dt,
        float elapsed_time,
        const SolverConfig& config,
        const std::vector<Collider>& colliders
    );

    void cleanup_on_render_thread();

    bool is_initialized() const { return initialized_; }
    godot::RID position_texture_rd() const { return tex_pos_; }
    godot::RID normal_texture_rd() const { return tex_norm_; }

private:
    godot::RID load_compute_shader(godot::RenderingDevice* rd, const godot::String& path);

    bool initialized_ = false;
    uint32_t cols_ = 0;
    uint32_t rows_ = 0;
    uint32_t vertex_count_ = 0;
    uint32_t max_colliders_ = 64;

    std::vector<ColorBatch> batches_;

    godot::RID shader_predict_;
    godot::RID shader_constraints_;
    godot::RID shader_finalize_;

    godot::RID pipe_predict_;
    godot::RID pipe_constraints_;
    godot::RID pipe_finalize_;

    godot::RID buf_pos_;
    godot::RID buf_prev_pos_;
    godot::RID buf_vel_;
    godot::RID buf_constraints_;
    godot::RID buf_colliders_;

    godot::RID tex_pos_;
    godot::RID tex_norm_;

    godot::RID uset_predict_;
    godot::RID uset_constraints_;
    godot::RID uset_finalize_;
};

} // namespace xpbd
