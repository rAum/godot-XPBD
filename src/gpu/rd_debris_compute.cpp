#include "rd_debris_compute.hpp"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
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
    // Path 1: Compile from live .glsl source with Godot's content-hashed SPIR-V cache enabled.
    // Prevents stale .godot/imported/*.res descriptor-set/push-constant mismatches across addon upgrades!
    if (FileAccess::file_exists(path)) {
        String code = FileAccess::get_file_as_string(path);
        if (!code.is_empty()) {
            code = code.replace("#[compute]\r\n", "");
            code = code.replace("#[compute]\n", "");
            code = code.replace("#[compute]", "");
            Ref<RDShaderSource> src;
            src.instantiate();
            src->set_language(RenderingDevice::SHADER_LANGUAGE_GLSL);
            src->set_stage_source(RenderingDevice::SHADER_STAGE_COMPUTE, code);
            Ref<RDShaderSPIRV> spirv = rd->shader_compile_spirv_from_source(src, true);
            if (spirv.is_valid()) {
                String err = spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE);
                if (err.is_empty()) {
                    return rd->shader_create_from_spirv(spirv);
                }
                UtilityFunctions::push_error("XPBD GPU Debris: GLSL compile error in ", path, ": ", err);
                return RID();
            }
        }
    }

    // Path 2: Fallback to pre-imported Godot RDShaderFile (e.g. exported PCK without raw .glsl)
    if (ResourceLoader::get_singleton()->exists(path)) {
        Ref<RDShaderFile> file = ResourceLoader::get_singleton()->load(path);
        if (file.is_valid()) {
            Ref<RDShaderSPIRV> spirv = file->get_spirv();
            if (spirv.is_valid() && !spirv->get_stage_bytecode(RenderingDevice::SHADER_STAGE_COMPUTE).is_empty()) {
                return rd->shader_create_from_spirv(spirv);
            }
        }
    }

    UtilityFunctions::push_error("XPBD GPU Debris: Failed to load compute shader: ", path);
    return RID();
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

    // Dummy 48-byte terrain SSBO (2x vec4 header + 4 floats) so binding 3 is always valid
    PackedByteArray terr_bytes;
    terr_bytes.resize(48);
    std::memset(terr_bytes.ptrw(), 0, terr_bytes.size());
    buf_terrain_ = rd->storage_buffer_create(terr_bytes.size(), terr_bytes);
    terrain_buf_bytes_ = static_cast<size_t>(terr_bytes.size());
    terrain_active_ = false;

    rebuild_uniform_set(rd);

    initialized_ = true;
    return true;
}

void RDDebrisCompute::rebuild_uniform_set(RenderingDevice* rd) {
    if (!rd || !shader_step_.is_valid()) return;
    if (uset_step_.is_valid()) {
        rd->free_rid(uset_step_);
        uset_step_ = RID();
    }
    TypedArray<RDUniform> u;
    u.push_back(make_ssbo_uniform(0, buf_debris_));
    u.push_back(make_ssbo_uniform(1, buf_colliders_));
    u.push_back(make_ssbo_uniform(2, multimesh_buf_rd_));
    u.push_back(make_ssbo_uniform(3, buf_terrain_));
    uset_step_ = rd->uniform_set_create(u, shader_step_, 0);
}

void RDDebrisCompute::upload_terrain(RenderingDevice* rd, const TerrainHeightfield& hf) {
    if (!rd || !hf.valid()) {
        terrain_active_ = false;
        return;
    }

    const size_t header_bytes = 32; // 2 x vec4 (origin_x, origin_z, cell_x, cell_z; fric, rest, w, d)
    const size_t data_bytes = hf.heights.size() * sizeof(float);
    const size_t total_bytes = header_bytes + data_bytes;

    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(total_bytes));
    float* dst = reinterpret_cast<float*>(bytes.ptrw());
    dst[0] = hf.origin_x;
    dst[1] = hf.origin_z;
    dst[2] = hf.cell_size_x;
    dst[3] = hf.cell_size_z;
    dst[4] = hf.friction;
    dst[5] = hf.restitution;
    dst[6] = static_cast<float>(hf.width);
    dst[7] = static_cast<float>(hf.depth);
    std::memcpy(dst + 8, hf.heights.data(), data_bytes);

    if (total_bytes > terrain_buf_bytes_ || !buf_terrain_.is_valid()) {
        if (buf_terrain_.is_valid()) {
            rd->free_rid(buf_terrain_);
        }
        buf_terrain_ = rd->storage_buffer_create(bytes.size(), bytes);
        terrain_buf_bytes_ = total_bytes;
        rebuild_uniform_set(rd);
    } else {
        rd->buffer_update(buf_terrain_, 0, bytes.size(), bytes);
    }
    terrain_active_ = true;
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
    const std::vector<Collider>& colliders,
    const TerrainHeightfield* terrain_update,
    bool clear_terrain
) {
    if (!initialized_ || dt <= 0.0f || capacity_ == 0) return;

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;

    if (clear_terrain) {
        terrain_active_ = false;
    } else if (terrain_update && terrain_update->valid()) {
        upload_terrain(rd, *terrain_update);
    }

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
        uint32_t capacity, col_count, write_color, has_terrain;
    } pc{
        config.gravity.x, config.gravity.y, config.gravity.z, dt,
        lin_damp, ang_damp, config.ground_y, fade_start,
        capacity_, col_count, multimesh_has_color_ ? 1u : 0u, terrain_active_ ? 1u : 0u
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
    free_if(buf_terrain_);

    multimesh_buf_rd_ = RID();
    initialized_ = false;
    terrain_active_ = false;
    terrain_buf_bytes_ = 0;
    capacity_ = 0;
}

} // namespace xpbd
