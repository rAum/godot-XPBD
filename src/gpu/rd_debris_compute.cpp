#include "rd_debris_compute.hpp"

#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace godot;

namespace xpbd {

static_assert(sizeof(DebrisItem) == 96, "DebrisItem must stay 96 bytes (6 x vec4) for std430 GPU compute compatibility");

namespace {

constexpr uint32_t kWorkgroupSize = 64u;

inline uint32_t dispatch_groups(uint32_t count) {
    return (count + kWorkgroupSize - 1u) / kWorkgroupSize;
}

template <typename T>
PackedByteArray to_bytes(const T& pod) {
    PackedByteArray arr;
    arr.resize(static_cast<int64_t>(sizeof(T)));
    std::memcpy(arr.ptrw(), &pod, sizeof(T));
    return arr;
}

Ref<RDUniform> make_ssbo_uniform(int32_t binding, const RID& rid) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER);
    u->set_binding(binding);
    u->add_id(rid);
    return u;
}

} // namespace

RID RDDebrisCompute::load_compute_shader(RenderingDevice* rd, const String& path) {
    Ref<RDShaderFile> file = ResourceLoader::get_singleton()->load(path);
    if (file.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Debris: Failed to load compute shader: ", path);
        return RID();
    }
    Ref<RDShaderSPIRV> spirv = file->get_spirv();
    if (spirv.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Debris: Failed to compile SPIR-V: ", path);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

bool RDDebrisCompute::initialize_on_render_thread(
    uint32_t capacity,
    const RID& multimesh_buffer_rd_rid,
    bool multimesh_has_color,
    const String& shader_dir
) {
    cleanup_on_render_thread();

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd || !multimesh_buffer_rd_rid.is_valid() || capacity == 0) {
        return false;
    }

    capacity_ = capacity;
    multimesh_has_color_ = multimesh_has_color;
    multimesh_buf_rd_ = multimesh_buffer_rd_rid;

    shader_step_ = load_compute_shader(rd, shader_dir.path_join("xpbd_debris_step.glsl"));
    if (!shader_step_.is_valid()) {
        cleanup_on_render_thread();
        return false;
    }
    pipe_step_ = rd->compute_pipeline_create(shader_step_);

    PackedByteArray init_bytes;
    init_bytes.resize(static_cast<int64_t>(capacity_ * sizeof(DebrisItem)));
    std::memset(init_bytes.ptrw(), 0, init_bytes.size());

    PackedByteArray col_bytes;
    col_bytes.resize(static_cast<int64_t>(max_colliders_ * sizeof(GPUCollider)));
    std::memset(col_bytes.ptrw(), 0, col_bytes.size());

    buf_debris_ = rd->storage_buffer_create(init_bytes.size(), init_bytes);
    buf_colliders_ = rd->storage_buffer_create(col_bytes.size(), col_bytes);

    TypedArray<RDUniform> u;
    u.push_back(make_ssbo_uniform(0, buf_debris_));
    u.push_back(make_ssbo_uniform(1, buf_colliders_));
    u.push_back(make_ssbo_uniform(2, multimesh_buf_rd_));
    uset_step_ = rd->uniform_set_create(u, shader_step_, 0);

    initialized_ = true;
    return true;
}

void RDDebrisCompute::upload_colliders(RenderingDevice* rd, const std::vector<Collider>& colliders) {
    if (colliders.empty() || !buf_colliders_.is_valid()) return;
    uint32_t count = std::min(static_cast<uint32_t>(colliders.size()), max_colliders_);
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(count * sizeof(GPUCollider)));
    auto* dst = reinterpret_cast<GPUCollider*>(bytes.ptrw());
    for (uint32_t i = 0; i < count; ++i) {
        dst[i] = colliders[i].to_gpu();
    }
    rd->buffer_update(buf_colliders_, 0, bytes.size(), bytes);
}

void RDDebrisCompute::upload_spawns(
    RenderingDevice* rd,
    const std::vector<DebrisPoolSolver::SlotUpdate>& spawns
) {
    if (spawns.empty() || !buf_debris_.is_valid()) return;

    // Coalesce contiguous ring-buffer slot runs into minimal buffer_update calls!
    size_t i = 0;
    while (i < spawns.size()) {
        size_t j = i + 1;
        while (j < spawns.size() && spawns[j].slot == spawns[j - 1].slot + 1u && spawns[j].slot < capacity_) {
            ++j;
        }
        uint32_t start_slot = spawns[i].slot;
        if (start_slot < capacity_) {
            uint32_t run_len = static_cast<uint32_t>(std::min<size_t>(j - i, capacity_ - start_slot));
            PackedByteArray bytes;
            bytes.resize(static_cast<int64_t>(run_len * sizeof(DebrisItem)));
            auto* dst = reinterpret_cast<DebrisItem*>(bytes.ptrw());
            for (uint32_t k = 0; k < run_len; ++k) {
                dst[k] = spawns[i + k].item;
            }
            rd->buffer_update(buf_debris_, start_slot * sizeof(DebrisItem), bytes.size(), bytes);
        }
        i = j;
    }
}

void RDDebrisCompute::step_on_render_thread(
    float dt,
    const DebrisPoolConfig& config,
    const std::vector<DebrisPoolSolver::SlotUpdate>& new_spawns,
    const std::vector<Collider>& colliders
) {
    if (!initialized_ || dt <= 0.0f || capacity_ == 0) return;

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;

    dt = std::min(dt, 1.0f / 30.0f);
    upload_spawns(rd, new_spawns);
    upload_colliders(rd, colliders);

    const uint32_t col_count = std::min(static_cast<uint32_t>(colliders.size()), max_colliders_);
    const float lin_damp = std::exp(-config.linear_damping * dt);
    const float ang_damp = std::exp(-config.angular_damping * dt);
    const float fade_start = 1.0f - std::clamp(config.fade_out_fraction, 0.05f, 0.8f);

    struct StepPC {
        float gx, gy, gz, dt_val;
        float lin_damp, ang_damp, ground_y, fade_start;
        uint32_t capacity, col_count, write_color, pad0;
    } pc{
        config.gravity.x, config.gravity.y, config.gravity.z, dt,
        lin_damp, ang_damp, config.ground_y, fade_start,
        capacity_, col_count, multimesh_has_color_ ? 1u : 0u, 0u
    };

    auto bytes = to_bytes(pc);
    int64_t cl = rd->compute_list_begin();
    rd->compute_list_bind_compute_pipeline(cl, pipe_step_);
    rd->compute_list_bind_uniform_set(cl, uset_step_, 0);
    rd->compute_list_set_push_constant(cl, bytes, bytes.size());
    rd->compute_list_dispatch(cl, dispatch_groups(capacity_), 1, 1);
    rd->compute_list_end();
}

void RDDebrisCompute::clear_on_render_thread() {
    if (!initialized_ || !buf_debris_.is_valid()) return;
    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;
    PackedByteArray zeros;
    zeros.resize(static_cast<int64_t>(capacity_ * sizeof(DebrisItem)));
    std::memset(zeros.ptrw(), 0, zeros.size());
    rd->buffer_update(buf_debris_, 0, zeros.size(), zeros);
}

void RDDebrisCompute::cleanup_on_render_thread() {
    RenderingDevice* rd = RenderingServer::get_singleton()
        ? RenderingServer::get_singleton()->get_rendering_device()
        : nullptr;

    auto free_if = [rd](RID& r) {
        if (rd && r.is_valid()) rd->free_rid(r);
        r = RID();
    };

    free_if(uset_step_);
    free_if(pipe_step_);
    free_if(shader_step_);
    free_if(buf_debris_);
    free_if(buf_colliders_);

    multimesh_buf_rd_ = RID();
    initialized_ = false;
    capacity_ = 0;
}

} // namespace xpbd
