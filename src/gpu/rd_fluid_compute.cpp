#include "rd_fluid_compute.hpp"

#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace godot;

namespace xpbd {

namespace {

constexpr float kPi = 3.14159265358979323846f;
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

uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1024u;
    while (p < v && p < (1u << 20)) p <<= 1u;
    return p;
}

} // namespace

RID RDFluidCompute::load_compute_shader(RenderingDevice* rd, const String& path) {
    Ref<RDShaderFile> file = ResourceLoader::get_singleton()->load(path);
    if (file.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Fluid: Failed to load compute shader: ", path);
        return RID();
    }
    Ref<RDShaderSPIRV> spirv = file->get_spirv();
    if (spirv.is_null()) {
        UtilityFunctions::push_error("XPBD GPU Fluid: Failed to compile SPIR-V: ", path);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

bool RDFluidCompute::initialize_on_render_thread(
    const ParticleSystemSoA& initial_particles,
    const FluidConfig& config,
    const RID& multimesh_buffer_rd_rid,
    bool multimesh_has_color,
    const String& shader_dir
) {
    cleanup_on_render_thread();

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd || !multimesh_buffer_rd_rid.is_valid() || initial_particles.count == 0) {
        return false;
    }

    particle_count_ = initial_particles.count;
    table_size_ = next_pow2(particle_count_ * 2u);
    multimesh_has_color_ = multimesh_has_color;
    multimesh_buf_rd_ = multimesh_buffer_rd_rid;

    shader_clear_ = load_compute_shader(rd, shader_dir.path_join("xpbd_fluid_clear_grid.glsl"));
    shader_predict_ = load_compute_shader(rd, shader_dir.path_join("xpbd_fluid_predict_hash.glsl"));
    shader_lambda_ = load_compute_shader(rd, shader_dir.path_join("xpbd_fluid_lambda.glsl"));
    shader_delta_ = load_compute_shader(rd, shader_dir.path_join("xpbd_fluid_delta.glsl"));
    shader_finalize_ = load_compute_shader(rd, shader_dir.path_join("xpbd_fluid_finalize_multimesh.glsl"));

    if (!shader_clear_.is_valid() || !shader_predict_.is_valid() ||
        !shader_lambda_.is_valid() || !shader_delta_.is_valid() || !shader_finalize_.is_valid()) {
        cleanup_on_render_thread();
        return false;
    }

    pipe_clear_ = rd->compute_pipeline_create(shader_clear_);
    pipe_predict_ = rd->compute_pipeline_create(shader_predict_);
    pipe_lambda_ = rd->compute_pipeline_create(shader_lambda_);
    pipe_delta_ = rd->compute_pipeline_create(shader_delta_);
    pipe_finalize_ = rd->compute_pipeline_create(shader_finalize_);

    // Pack initial vec4 particle buffers
    const uint32_t vec4_bytes = particle_count_ * 16u;
    PackedByteArray pos_bytes;
    pos_bytes.resize(vec4_bytes);
    PackedByteArray vel_bytes;
    vel_bytes.resize(vec4_bytes);

    auto* p_ptr = reinterpret_cast<float*>(pos_bytes.ptrw());
    auto* v_ptr = reinterpret_cast<float*>(vel_bytes.ptrw());
    for (uint32_t i = 0; i < particle_count_; ++i) {
        p_ptr[i * 4 + 0] = initial_particles.pos_x[i];
        p_ptr[i * 4 + 1] = initial_particles.pos_y[i];
        p_ptr[i * 4 + 2] = initial_particles.pos_z[i];
        p_ptr[i * 4 + 3] = initial_particles.inv_mass[i];

        v_ptr[i * 4 + 0] = initial_particles.vel_x[i];
        v_ptr[i * 4 + 1] = initial_particles.vel_y[i];
        v_ptr[i * 4 + 2] = initial_particles.vel_z[i];
        v_ptr[i * 4 + 3] = 0.0f;
    }

    PackedByteArray zero_vec4;
    zero_vec4.resize(vec4_bytes);
    std::memset(zero_vec4.ptrw(), 0, vec4_bytes);

    PackedByteArray grid_bytes;
    grid_bytes.resize(table_size_ * sizeof(int32_t));
    std::memset(grid_bytes.ptrw(), 0xFF, grid_bytes.size()); // -1

    PackedByteArray next_bytes;
    next_bytes.resize(particle_count_ * sizeof(int32_t));
    std::memset(next_bytes.ptrw(), 0xFF, next_bytes.size());

    PackedByteArray col_bytes;
    col_bytes.resize(max_colliders_ * sizeof(GPUCollider));
    std::memset(col_bytes.ptrw(), 0, col_bytes.size());

    buf_pos_a_ = rd->storage_buffer_create(vec4_bytes, pos_bytes);
    buf_pos_b_ = rd->storage_buffer_create(vec4_bytes, pos_bytes);
    buf_prev_pos_ = rd->storage_buffer_create(vec4_bytes, pos_bytes);
    buf_vel_ = rd->storage_buffer_create(vec4_bytes, vel_bytes);
    buf_cell_head_ = rd->storage_buffer_create(grid_bytes.size(), grid_bytes);
    buf_particle_next_ = rd->storage_buffer_create(next_bytes.size(), next_bytes);
    buf_colliders_ = rd->storage_buffer_create(col_bytes.size(), col_bytes);

    // Build Uniform Sets
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_cell_head_));
        uset_clear_ = rd->uniform_set_create(u, shader_clear_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_a_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_cell_head_));
        u.push_back(make_ssbo_uniform(4, buf_particle_next_));
        uset_predict_a_ = rd->uniform_set_create(u, shader_predict_, 0);
    }
    auto make_lambda_set = [&](const RID& pos_buf) {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, pos_buf));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_cell_head_));
        u.push_back(make_ssbo_uniform(4, buf_particle_next_));
        return rd->uniform_set_create(u, shader_lambda_, 0);
    };
    uset_lambda_a_ = make_lambda_set(buf_pos_a_);
    uset_lambda_b_ = make_lambda_set(buf_pos_b_);

    auto make_delta_set = [&](const RID& pos_in, const RID& pos_out) {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, pos_in));
        u.push_back(make_ssbo_uniform(1, pos_out));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_cell_head_));
        u.push_back(make_ssbo_uniform(4, buf_particle_next_));
        u.push_back(make_ssbo_uniform(5, buf_colliders_));
        return rd->uniform_set_create(u, shader_delta_, 0);
    };
    uset_delta_a_to_b_ = make_delta_set(buf_pos_a_, buf_pos_b_);
    uset_delta_b_to_a_ = make_delta_set(buf_pos_b_, buf_pos_a_);

    auto make_finalize_set = [&](const RID& pos_buf) {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, pos_buf));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, multimesh_buf_rd_));
        return rd->uniform_set_create(u, shader_finalize_, 0);
    };
    uset_finalize_a_ = make_finalize_set(buf_pos_a_);
    uset_finalize_b_ = make_finalize_set(buf_pos_b_);

    initialized_ = true;
    return true;
}

void RDFluidCompute::upload_colliders(RenderingDevice* rd, const std::vector<Collider>& colliders) {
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

void RDFluidCompute::step_on_render_thread(
    float dt,
    const FluidConfig& config,
    float particle_scale,
    const std::vector<Collider>& colliders
) {
    if (!initialized_ || dt <= 0.0f || particle_count_ == 0) return;

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;

    upload_colliders(rd, colliders);
    const uint32_t col_count = std::min(static_cast<uint32_t>(colliders.size()), max_colliders_);

    dt = std::min(dt, 1.0f / 30.0f);
    const uint32_t substeps = std::max(1u, config.substeps);
    const uint32_t iters = std::max(1u, config.solver_iterations);
    const float h = dt / static_cast<float>(substeps);

    const float H = config.smoothing_radius;
    const float H2 = H * H;
    const float poly6_c = 315.0f / (64.0f * kPi * std::pow(H, 9.0f));
    const float spiky_c = -45.0f / (kPi * std::pow(H, 6.0f));
    const float inv_rho0 = 1.0f / config.rest_density;
    const float dq = config.scorr_dq_ratio * H;
    const float d_dq = H2 - dq * dq;
    const float w_dq = std::max(poly6_c * d_dq * d_dq * d_dq, 1e-6f);

    const uint32_t p_groups = dispatch_groups(particle_count_);
    const uint32_t t_groups = dispatch_groups(table_size_);
    const uint32_t table_mask = table_size_ - 1u;

    int64_t cl = rd->compute_list_begin();

    for (uint32_t s = 0; s < substeps; ++s) {
        // 1. Clear spatial hash table heads -> -1
        {
            struct ClearPC { uint32_t table_size, p0, p1, p2; } pc{table_size_, 0, 0, 0};
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_clear_);
            rd->compute_list_bind_uniform_set(cl, uset_clear_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, t_groups, 1, 1);
            rd->compute_list_add_barrier(cl);
        }

        // 2. Predict positions & atomic linked-list spatial hash insert (reads/writes pos_a)
        {
            struct PredictPC {
                float gx, gy, gz, dt_h;
                float bmin_x, bmin_y, bmin_z, H;
                float bmax_x, bmax_y, bmax_z, inv_H;
                uint32_t pcount, mask, col_cnt, flags;
            } pc{
                config.gravity.x, config.gravity.y, config.gravity.z, h,
                config.bounds_min.x, config.bounds_min.y, config.bounds_min.z, H,
                config.bounds_max.x, config.bounds_max.y, config.bounds_max.z, 1.0f / H,
                particle_count_, table_mask, col_count, 0u
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_predict_);
            rd->compute_list_bind_uniform_set(cl, uset_predict_a_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, p_groups, 1, 1);
            rd->compute_list_add_barrier(cl);
        }

        // 3. PBF Constraint Iterations (ping-pong pos_a <-> pos_b)
        // Ensure even number of swaps or track which buffer holds latest positions;
        // if odd iterations, an extra copy or finalize binds the active buffer.
        bool current_is_a = true;
        // Make sure iteration count is even or ends on pos_a for next substep predict!
        uint32_t even_iters = (iters % 2u == 0u) ? iters : (iters + 1u);
        for (uint32_t it = 0; it < even_iters; ++it) {
            // Lambda pass
            {
                struct LambdaPC {
                    float H, H2, poly6_c, spiky_c;
                    float mass, inv_rho0, eps, inv_H;
                    uint32_t pcount, mask, max_steps, pad0;
                } pc{
                    H, H2, poly6_c, spiky_c,
                    config.particle_mass, inv_rho0, config.epsilon_cfm, 1.0f / H,
                    particle_count_, table_mask, 48u, 0u
                };
                auto bytes = to_bytes(pc);
                rd->compute_list_bind_compute_pipeline(cl, pipe_lambda_);
                rd->compute_list_bind_uniform_set(cl, current_is_a ? uset_lambda_a_ : uset_lambda_b_, 0);
                rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                rd->compute_list_dispatch(cl, p_groups, 1, 1);
                rd->compute_list_add_barrier(cl);
            }

            // Delta pos pass (A -> B or B -> A)
            {
                struct DeltaPC {
                    float H, H2, poly6_c, spiky_c;
                    float m_inv_rho0, k_scorr, inv_w_dq, inv_H;
                    float bmin_x, bmin_y, bmin_z, prad;
                    float bmax_x, bmax_y, bmax_z, pad0;
                    uint32_t pcount, mask, col_cnt, max_steps;
                } pc{
                    H, H2, poly6_c, spiky_c,
                    config.particle_mass * inv_rho0, config.scorr_k, 1.0f / w_dq, 1.0f / H,
                    config.bounds_min.x, config.bounds_min.y, config.bounds_min.z, H * 0.25f,
                    config.bounds_max.x, config.bounds_max.y, config.bounds_max.z, 0.0f,
                    particle_count_, table_mask, col_count, 48u
                };
                auto bytes = to_bytes(pc);
                rd->compute_list_bind_compute_pipeline(cl, pipe_delta_);
                rd->compute_list_bind_uniform_set(cl, current_is_a ? uset_delta_a_to_b_ : uset_delta_b_to_a_, 0);
                rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                rd->compute_list_dispatch(cl, p_groups, 1, 1);
                rd->compute_list_add_barrier(cl);
            }
            current_is_a = !current_is_a;
        }

        // 4. Finalize velocity & write directly to Godot MultiMesh RD buffer on final substep!
        {
            const bool is_last = (s + 1u == substeps);
            struct FinalizePC {
                float inv_h, scale, damping, write_mm;
                uint32_t pcount, write_color, p0, p1;
            } pc{
                1.0f / h, particle_scale, 0.996f, is_last ? 1.0f : 0.0f,
                particle_count_, multimesh_has_color_ ? 1u : 0u, 0u, 0u
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_finalize_);
            rd->compute_list_bind_uniform_set(cl, current_is_a ? uset_finalize_a_ : uset_finalize_b_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, p_groups, 1, 1);
            if (!is_last) {
                rd->compute_list_add_barrier(cl);
            }
        }
    }

    rd->compute_list_end();
}

void RDFluidCompute::cleanup_on_render_thread() {
    RenderingDevice* rd = RenderingServer::get_singleton()
        ? RenderingServer::get_singleton()->get_rendering_device()
        : nullptr;

    auto free_if = [rd](RID& r) {
        if (rd && r.is_valid()) {
            rd->free_rid(r);
        }
        r = RID();
    };

    free_if(uset_clear_);
    free_if(uset_predict_a_);
    free_if(uset_lambda_a_);
    free_if(uset_lambda_b_);
    free_if(uset_delta_a_to_b_);
    free_if(uset_delta_b_to_a_);
    free_if(uset_finalize_a_);
    free_if(uset_finalize_b_);

    free_if(pipe_clear_);
    free_if(pipe_predict_);
    free_if(pipe_lambda_);
    free_if(pipe_delta_);
    free_if(pipe_finalize_);

    free_if(shader_clear_);
    free_if(shader_predict_);
    free_if(shader_lambda_);
    free_if(shader_delta_);
    free_if(shader_finalize_);

    free_if(buf_pos_a_);
    free_if(buf_pos_b_);
    free_if(buf_prev_pos_);
    free_if(buf_vel_);
    free_if(buf_cell_head_);
    free_if(buf_particle_next_);
    free_if(buf_colliders_);

    multimesh_buf_rd_ = RID();
    initialized_ = false;
    particle_count_ = 0;
}

} // namespace xpbd
