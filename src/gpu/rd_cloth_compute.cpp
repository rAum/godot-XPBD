#include "rd_cloth_compute.hpp"

#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cstring>

using namespace godot;

namespace xpbd {

namespace {

constexpr uint32_t kWorkgroupSize = 64u;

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

Ref<RDUniform> make_image_uniform(int32_t binding, const RID& rid) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_IMAGE);
    u->set_binding(binding);
    u->add_id(rid);
    return u;
}

struct GPUConstraintData {
    uint32_t i0;
    uint32_t i1;
    float rest_length;
    float compliance;
};

} // namespace

RID RDClothCompute::load_compute_shader(RenderingDevice* rd, const String& path) {
    Ref<RDShaderFile> file = ResourceLoader::get_singleton()->load(path);
    if (file.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Cloth: Failed to load compute shader: ", path);
        return RID();
    }
    Ref<RDShaderSPIRV> spirv = file->get_spirv();
    if (spirv.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Cloth: Failed to compile SPIR-V: ", path);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

bool RDClothCompute::initialize_on_render_thread(
    uint32_t cols,
    uint32_t rows,
    const XPBDSolver& cpu_template,
    const String& shader_dir
) {
    cleanup_on_render_thread();

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd || cols < 2 || rows < 2) return false;

    cols_ = cols;
    rows_ = rows;
    vertex_count_ = cols * rows;
    if (cpu_template.particles().count != vertex_count_) return false;

    shader_predict_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_predict.glsl"));
    shader_constraints_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_constraints.glsl"));
    shader_finalize_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_finalize.glsl"));

    if (!shader_predict_.is_valid() || !shader_constraints_.is_valid() || !shader_finalize_.is_valid()) {
        cleanup_on_render_thread();
        return false;
    }

    pipe_predict_ = rd->compute_pipeline_create(shader_predict_);
    pipe_constraints_ = rd->compute_pipeline_create(shader_constraints_);
    pipe_finalize_ = rd->compute_pipeline_create(shader_finalize_);

    // Pack initial vertices
    const uint32_t vec4_bytes = vertex_count_ * 16u;
    PackedByteArray pos_bytes;
    pos_bytes.resize(vec4_bytes);
    PackedByteArray vel_bytes;
    vel_bytes.resize(vec4_bytes);
    std::memset(vel_bytes.ptrw(), 0, vec4_bytes);

    auto* p_ptr = reinterpret_cast<float*>(pos_bytes.ptrw());
    const auto& pts = cpu_template.particles();
    for (uint32_t i = 0; i < vertex_count_; ++i) {
        p_ptr[i * 4 + 0] = pts.pos_x[i];
        p_ptr[i * 4 + 1] = pts.pos_y[i];
        p_ptr[i * 4 + 2] = pts.pos_z[i];
        p_ptr[i * 4 + 3] = pts.inv_mass[i];
    }

    // Merge distance constraints + opposite-edge bending constraints and graph-color for GPU!
    std::vector<DistanceConstraint> merged = cpu_template.distance_constraints();
    for (const auto& b : cpu_template.bending_constraints()) {
        DistanceConstraint dc;
        dc.i0 = b.i2;
        dc.i1 = b.i3;
        dc.rest_length = b.rest_distance;
        dc.compliance = b.compliance;
        dc.active = 1;
        merged.push_back(dc);
    }
    batches_ = color_distance_constraints(merged, vertex_count_);

    std::vector<GPUConstraintData> gpu_c;
    gpu_c.reserve(merged.size());
    for (const auto& c : merged) {
        gpu_c.push_back({c.i0, c.i1, c.rest_length, c.compliance});
    }

    PackedByteArray c_bytes;
    c_bytes.resize(static_cast<int64_t>(std::max<size_t>(1, gpu_c.size()) * sizeof(GPUConstraintData)));
    if (!gpu_c.empty()) {
        std::memcpy(c_bytes.ptrw(), gpu_c.data(), gpu_c.size() * sizeof(GPUConstraintData));
    } else {
        std::memset(c_bytes.ptrw(), 0, c_bytes.size());
    }

    PackedByteArray col_bytes;
    col_bytes.resize(max_colliders_ * sizeof(GPUCollider));
    std::memset(col_bytes.ptrw(), 0, col_bytes.size());

    buf_pos_ = rd->storage_buffer_create(vec4_bytes, pos_bytes);
    buf_prev_pos_ = rd->storage_buffer_create(vec4_bytes, pos_bytes);
    buf_vel_ = rd->storage_buffer_create(vec4_bytes, vel_bytes);
    buf_constraints_ = rd->storage_buffer_create(c_bytes.size(), c_bytes);
    buf_colliders_ = rd->storage_buffer_create(col_bytes.size(), col_bytes);

    // Create RGBA32F output textures for Texture2DRD (zero readback!)
    Ref<RDTextureFormat> fmt;
    fmt.instantiate();
    fmt->set_format(RenderingDevice::DATA_FORMAT_R32G32B32A32_SFLOAT);
    fmt->set_width(cols_);
    fmt->set_height(rows_);
    fmt->set_depth(1);
    fmt->set_array_layers(1);
    fmt->set_mipmaps(1);
    fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
    fmt->set_usage_bits(
        RenderingDevice::TEXTURE_USAGE_STORAGE_BIT |
        RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
        RenderingDevice::TEXTURE_USAGE_CAN_UPDATE_BIT
    );

    Ref<RDTextureView> view;
    view.instantiate();

    PackedByteArray init_norm;
    init_norm.resize(vec4_bytes);
    auto* n_ptr = reinterpret_cast<float*>(init_norm.ptrw());
    for (uint32_t i = 0; i < vertex_count_; ++i) {
        n_ptr[i * 4 + 0] = 0.0f;
        n_ptr[i * 4 + 1] = 0.0f;
        n_ptr[i * 4 + 2] = 1.0f;
        n_ptr[i * 4 + 3] = 0.0f;
    }

    TypedArray<PackedByteArray> pos_init_arr;
    pos_init_arr.push_back(pos_bytes);
    TypedArray<PackedByteArray> norm_init_arr;
    norm_init_arr.push_back(init_norm);

    tex_pos_ = rd->texture_create(fmt, view, pos_init_arr);
    tex_norm_ = rd->texture_create(fmt, view, norm_init_arr);

    // Uniform sets
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        uset_predict_ = rd->uniform_set_create(u, shader_predict_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_constraints_));
        uset_constraints_ = rd->uniform_set_create(u, shader_constraints_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_colliders_));
        u.push_back(make_image_uniform(4, tex_pos_));
        u.push_back(make_image_uniform(5, tex_norm_));
        uset_finalize_ = rd->uniform_set_create(u, shader_finalize_, 0);
    }

    initialized_ = true;
    return true;
}

void RDClothCompute::step_on_render_thread(
    float dt,
    float elapsed_time,
    const SolverConfig& config,
    const std::vector<Collider>& colliders
) {
    if (!initialized_ || dt <= 0.0f) return;

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;

    const uint32_t col_count = std::min(static_cast<uint32_t>(colliders.size()), max_colliders_);
    if (col_count > 0) {
        PackedByteArray cbytes;
        cbytes.resize(static_cast<int64_t>(col_count * sizeof(GPUCollider)));
        auto* dst = reinterpret_cast<GPUCollider*>(cbytes.ptrw());
        for (uint32_t i = 0; i < col_count; ++i) {
            dst[i] = colliders[i].to_gpu();
        }
        rd->buffer_update(buf_colliders_, 0, cbytes.size(), cbytes);
    }

    dt = std::min(dt, 1.0f / 20.0f);
    const uint32_t substeps = std::max(1u, config.substeps);
    const uint32_t iters = std::max(1u, config.iterations);
    const float h = dt / static_cast<float>(substeps);
    const float inv_h2 = 1.0f / (h * h);

    const uint32_t v_groups = (vertex_count_ + kWorkgroupSize - 1u) / kWorkgroupSize;
    const uint32_t gx = (cols_ + 7u) / 8u;
    const uint32_t gy = (rows_ + 7u) / 8u;

    int64_t cl = rd->compute_list_begin();

    for (uint32_t s = 0; s < substeps; ++s) {
        // 1. Predict
        {
            struct PredictPC {
                float gx, gy, gz, h;
                float wx, wy, wz, time;
                float damping, wind_strength, p0, p1;
                uint32_t vcount, cols, rows, p2;
            } pc{
                config.gravity.x, config.gravity.y, config.gravity.z, h,
                config.wind_velocity.x, config.wind_velocity.y, config.wind_velocity.z, elapsed_time,
                config.linear_damping, std::max(0.05f, config.wind_drag * 12.0f), 0.0f, 0.0f,
                vertex_count_, cols_, rows_, 0u
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_predict_);
            rd->compute_list_bind_uniform_set(cl, uset_predict_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);
        }

        // 2. Graph-colored lock-free constraint batches
        rd->compute_list_bind_compute_pipeline(cl, pipe_constraints_);
        rd->compute_list_bind_uniform_set(cl, uset_constraints_, 0);
        for (uint32_t it = 0; it < iters; ++it) {
            for (const auto& batch : batches_) {
                if (batch.count == 0) continue;
                struct BatchPC { uint32_t offset, count; float inv_h2, pad0; } pc{
                    batch.offset, batch.count, inv_h2, 0.0f
                };
                auto bytes = to_bytes(pc);
                rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                rd->compute_list_dispatch(cl, (batch.count + kWorkgroupSize - 1u) / kWorkgroupSize, 1, 1);
                rd->compute_list_add_barrier(cl);
            }
        }

        // 3a. Colliders & velocity integration
        {
            const bool is_last = (s + 1u == substeps);
            struct FinalizePC {
                uint32_t cols, rows, col_cnt, write_tex;
                float inv_h, prad, max_vel, pad0;
            } pc{
                cols_, rows_, col_count, 0u,
                1.0f / h, config.particle_radius, config.max_velocity, 0.0f
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_finalize_);
            rd->compute_list_bind_uniform_set(cl, uset_finalize_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, gx, gy, 1);
            rd->compute_list_add_barrier(cl);

            // 3b. On final substep, after barrier, compute race-free outward normals & store Texture2DRD
            if (is_last) {
                pc.write_tex = 1u;
                auto tex_bytes = to_bytes(pc);
                rd->compute_list_set_push_constant(cl, tex_bytes, tex_bytes.size());
                rd->compute_list_dispatch(cl, gx, gy, 1);
            }
        }
    }

    rd->compute_list_end();
}

void RDClothCompute::cleanup_on_render_thread() {
    RenderingDevice* rd = RenderingServer::get_singleton()
        ? RenderingServer::get_singleton()->get_rendering_device()
        : nullptr;

    auto free_if = [rd](RID& r) {
        if (rd && r.is_valid()) rd->free_rid(r);
        r = RID();
    };

    free_if(uset_predict_);
    free_if(uset_constraints_);
    free_if(uset_finalize_);
    free_if(pipe_predict_);
    free_if(pipe_constraints_);
    free_if(pipe_finalize_);
    free_if(shader_predict_);
    free_if(shader_constraints_);
    free_if(shader_finalize_);
    free_if(buf_pos_);
    free_if(buf_prev_pos_);
    free_if(buf_vel_);
    free_if(buf_constraints_);
    free_if(buf_colliders_);
    free_if(tex_pos_);
    free_if(tex_norm_);

    batches_.clear();
    initialized_ = false;
}

} // namespace xpbd
