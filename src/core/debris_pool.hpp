#pragma once

#include "job_system.hpp"
#include "structural_destruction.hpp"
#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Layer 2 Lightweight "Pseudo-Physical" Visual Debris Pool (CPU Fallback +
// GPU Upload Queue).
//
// Fixed-capacity ring buffer of spinning 3D rigid visual chunks (wood splinters,
// brick chips, concrete rubble, glass shards). Zero inter-debris collision —
// collides only with the floor and analytical world colliders, then smoothly
// shrinks & despawns when lifetime expires.
// -----------------------------------------------------------------------------

struct alignas(16) DebrisItem {
    Vec3 pos{0, -1000.0f, 0};
    float age = 0.0f;

    Vec3 vel{0, 0, 0};
    float lifetime = 0.0f; // <= 0 means inactive slot

    Quat rot{0, 0, 0, 1};

    Vec3 ang_vel{0, 0, 0};
    float restitution = 0.25f;

    Vec3 scale{0.0f, 0.0f, 0.0f};
    float friction = 0.60f;

    float color[4] = {0.6f, 0.5f, 0.4f, 1.0f};
};

struct DebrisPoolConfig {
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    float linear_damping = 0.15f;
    float angular_damping = 0.35f;
    float ground_y = 0.0f;
    float fade_out_fraction = 0.22f; // Last 22% of lifetime smoothly scales down to 0
};

struct DebrisPoolStats {
    uint32_t capacity = 0;
    uint32_t active_count = 0;
    uint64_t total_spawned = 0;
    double step_ms = 0.0;
};

class DebrisPoolSolver {
public:
    explicit DebrisPoolSolver(JobSystem* jobs = nullptr) : jobs_(jobs) {}

    void init(uint32_t capacity);
    void clear();

    // Enqueue into ring buffer; returns slot index written
    uint32_t spawn(const DebrisSpawnRequest& req);
    void spawn_batch(const std::vector<DebrisSpawnRequest>& reqs);

    // Step ballistic motion + analytic world collider bounce (multi-threaded when large)
    void step(float dt);

    // Pack into Godot 4 MultiMesh 3D+COLOR buffer (16 floats per instance)
    void pack_multimesh_buffer(float* out_floats, bool include_color = true) const;

    void set_colliders(const std::vector<Collider>& colliders) { colliders_ = colliders; }

    void set_terrain_heightfield(const TerrainHeightfield& hf) { terrain_ = hf; }
    void clear_terrain_heightfield() { terrain_.clear(); }
    bool has_terrain_heightfield() const { return terrain_.valid(); }
    const TerrainHeightfield& terrain_heightfield() const { return terrain_; }

    DebrisPoolConfig& config() { return config_; }
    const DebrisPoolConfig& config() const { return config_; }
    const DebrisPoolStats& stats() const { return stats_; }
    uint32_t capacity() const { return static_cast<uint32_t>(items_.size()); }
    const std::vector<DebrisItem>& items() const { return items_; }

    // For GPU Compute path: drain recently spawned (slot_index, DebrisItem) updates
    struct SlotUpdate {
        uint32_t slot = 0;
        DebrisItem item;
    };
    void drain_gpu_spawn_updates(std::vector<SlotUpdate>& out);

private:
    JobSystem* jobs_ = nullptr;
    DebrisPoolConfig config_;
    DebrisPoolStats stats_;
    std::vector<DebrisItem> items_;
    std::vector<Collider> colliders_;
    TerrainHeightfield terrain_;
    std::vector<SlotUpdate> gpu_pending_uploads_;
    uint32_t write_cursor_ = 0;
};

} // namespace xpbd
