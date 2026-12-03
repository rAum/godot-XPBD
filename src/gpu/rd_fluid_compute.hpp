#pragma once

#include "../core/pbf_fluid_solver.hpp"
#include "../core/xpbd_types.hpp"

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>

#include <cstdint>
#include <vector>

namespace xpbd {

// Vulkan / RenderingDevice GPU Compute PBF Fluid Solver.
// Runs entirely on Godot 4.7's main RenderingDevice and writes particle transforms & colors
// directly into RenderingServer::multimesh_get_buffer_rd_rid(multimesh_rid) — ZERO CPU READBACK!
// Tuned for Steam Deck RDNA 2 (8 CUs, 64-thread workgroups, bounded linked-list traversal).
class RDFluidCompute {
public:
    RDFluidCompute() = default;
    ~RDFluidCompute() = default;

    // Must be called on the render thread (via RenderingServer::call_on_render_thread).
    bool initialize_on_render_thread(
        const ParticleSystemSoA& initial_particles,
        const FluidConfig& config,
        const godot::RID& multimesh_buffer_rd_rid,
        bool multimesh_has_color,
        const godot::String& shader_dir = "res://addons/xpbd_physics/shaders"
    );

    // Dispatch one frame of GPU PBF fluid substeps on the render thread.
    void step_on_render_thread(
        float dt,
        const FluidConfig& config,
        float particle_scale,
        const std::vector<Collider>& colliders
    );

    // Free all RenderingDevice RIDs on the render thread.
    void cleanup_on_render_thread();

    bool is_initialized() const { return initialized_; }
    uint32_t particle_count() const { return particle_count_; }

private:
    godot::RID load_compute_shader(godot::RenderingDevice* rd, const godot::String& path);
    void upload_colliders(godot::RenderingDevice* rd, const std::vector<Collider>& colliders);

    bool initialized_ = false;
    bool multimesh_has_color_ = true;
    uint32_t particle_count_ = 0;
    uint32_t table_size_ = 32768;
    uint32_t max_colliders_ = 64;

    // Shaders & pipelines
    godot::RID shader_clear_;
    godot::RID shader_predict_;
    godot::RID shader_lambda_;
    godot::RID shader_delta_;
    godot::RID shader_finalize_;

    godot::RID pipe_clear_;
    godot::RID pipe_predict_;
    godot::RID pipe_lambda_;
    godot::RID pipe_delta_;
    godot::RID pipe_finalize_;

    // Storage buffers (ping-pong pos_a / pos_b for race-free delta_p updates)
    godot::RID buf_pos_a_;
    godot::RID buf_pos_b_;
    godot::RID buf_prev_pos_;
    godot::RID buf_vel_;
    godot::RID buf_cell_head_;
    godot::RID buf_particle_next_;
    godot::RID buf_colliders_;
    godot::RID multimesh_buf_rd_; // Borrowed from RenderingServer, never freed here!

    // Uniform sets (two sets for ping-pong A->B and B->A)
    godot::RID uset_clear_;
    godot::RID uset_predict_a_;
    godot::RID uset_lambda_a_;
    godot::RID uset_lambda_b_;
    godot::RID uset_delta_a_to_b_;
    godot::RID uset_delta_b_to_a_;
    godot::RID uset_finalize_a_;
    godot::RID uset_finalize_b_;
};

} // namespace xpbd
