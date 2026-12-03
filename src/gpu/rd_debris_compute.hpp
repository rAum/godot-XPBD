#pragma once

#include "../core/debris_pool.hpp"
#include "../core/xpbd_types.hpp"

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>

#include <cstdint>
#include <vector>

namespace xpbd {

// Vulkan / RenderingDevice GPU Compute Layer-2 Visual Debris Pool.
// Uploads only newly spawned ring-buffer slots and writes transforms + colors
// directly into RenderingServer::multimesh_get_buffer_rd_rid (ZERO CPU READBACK!).
class RDDebrisCompute {
public:
    RDDebrisCompute() = default;
    ~RDDebrisCompute() = default;

    bool initialize_on_render_thread(
        uint32_t capacity,
        const godot::RID& multimesh_buffer_rd_rid,
        bool multimesh_has_color,
        const godot::String& shader_dir = "res://addons/xpbd_physics/shaders"
    );

    void step_on_render_thread(
        float dt,
        const DebrisPoolConfig& config,
        const std::vector<DebrisPoolSolver::SlotUpdate>& new_spawns,
        const std::vector<Collider>& colliders,
        const TerrainHeightfield* terrain_update = nullptr,
        bool clear_terrain = false
    );

    void clear_on_render_thread();
    void cleanup_on_render_thread();

    bool is_initialized() const { return initialized_; }
    bool has_terrain() const { return terrain_active_; }
    uint32_t capacity() const { return capacity_; }

private:
    godot::RID load_compute_shader(godot::RenderingDevice* rd, const godot::String& path);
    void rebuild_uniform_set(godot::RenderingDevice* rd);
    void upload_colliders(godot::RenderingDevice* rd, const std::vector<Collider>& colliders);
    void upload_spawns(godot::RenderingDevice* rd, const std::vector<DebrisPoolSolver::SlotUpdate>& spawns);
    void upload_terrain(godot::RenderingDevice* rd, const TerrainHeightfield& hf);

    bool initialized_ = false;
    bool multimesh_has_color_ = true;
    bool terrain_active_ = false;
    uint32_t capacity_ = 0;
    uint32_t max_colliders_ = 64;
    size_t terrain_buf_bytes_ = 0;

    godot::RID shader_step_;
    godot::RID pipe_step_;
    godot::RID buf_debris_;
    godot::RID buf_colliders_;
    godot::RID buf_terrain_;
    godot::RID multimesh_buf_rd_; // Borrowed from RenderingServer, never freed here!
    godot::RID uset_step_;
};

} // namespace xpbd
