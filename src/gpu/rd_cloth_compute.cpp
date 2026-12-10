#include "rd_cloth_compute.hpp"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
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

template <typename T>
PackedByteArray vec_to_bytes(const std::vector<T>& v) {
    PackedByteArray arr;
    if (v.empty()) {
        arr.resize(16);
        std::memset(arr.ptrw(), 0, 16);
        return arr;
    }
    arr.resize(static_cast<int64_t>(v.size() * sizeof(T)));
    std::memcpy(arr.ptrw(), v.data(), v.size() * sizeof(T));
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

// 96-byte (6 x vec4) GPU cloth collider supporting Plane, Sphere, Capsule, OBB, and substep interpolation
struct alignas(16) GPUClothCollider {
    uint32_t type = 1;
    float friction = 0.25f;
    float restitution = 0.05f;
    float radius = 0.5f;

    float pos_a[3] = {0, 0, 0};
    float has_prev_pose = 0.0f;

    float pos_b[3] = {0, 1, 0};
    float strength = 1.0f;

    float rot[4] = {0, 0, 0, 1};

    float prev_pos_a[3] = {0, 0, 0};
    float pad2 = 0.0f;

    float prev_pos_b[3] = {0, 1, 0};
    float pad3 = 0.0f;
};
static_assert(sizeof(GPUClothCollider) == 96, "GPUClothCollider must be 6 x vec4 = 96 bytes");

} // namespace

void RDClothCompute::compute_texture_dims(
    uint32_t vertex_count,
    bool is_grid_mode,
    uint32_t cols,
    uint32_t rows,
    uint32_t& out_w,
    uint32_t& out_h
) {
    if (is_grid_mode && cols >= 2 && rows >= 2 && cols * rows == vertex_count) {
        out_w = cols;
        out_h = rows;
        return;
    }
    uint32_t vc = std::max(1u, vertex_count);
    uint32_t w = 256u;
    if (vc < 256u) {
        w = 16u;
        while (w < vc) w <<= 1u;
    }
    out_w = w;
    out_h = std::max(1u, (vc + w - 1u) / w);
}

RID RDClothCompute::load_compute_shader(RenderingDevice* rd, const String& path) {
    // Path 1: Compile from live .glsl source with Godot's content-hashed SPIR-V cache enabled.
    // Avoids stale .godot/imported/*.res bytecode mismatches when upgrading addon versions!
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
                UtilityFunctions::push_error("XPBD GPU Cloth: GLSL compile error in ", path, ": ", err);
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

    UtilityFunctions::push_error("XPBD GPU Cloth: Failed to load compute shader: ", path);
    return RID();
}

bool RDClothCompute::initialize_on_render_thread(
    const GPUClothInitData& init_data,
    const String& shader_dir
) {
    cleanup_on_render_thread();

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd || init_data.vertex_count < 3) return false;

    vertex_count_ = init_data.vertex_count;
    is_grid_mode_ = init_data.is_grid_mode;
    use_tethers_ = init_data.use_tethers;
    cols_ = init_data.cols;
    rows_ = init_data.rows;
    has_prev_target_ = false;
    compute_texture_dims(vertex_count_, is_grid_mode_, cols_, rows_, tex_w_, tex_h_);

    shader_skin_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_skin.glsl"));
    shader_predict_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_predict.glsl"));
    shader_constraints_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_constraints.glsl"));
    shader_self_col_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_self_collision.glsl"));
    shader_tear_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_tear.glsl"));
    shader_finalize_ = load_compute_shader(rd, shader_dir.path_join("xpbd_cloth_finalize.glsl"));

    if (!shader_skin_.is_valid() || !shader_predict_.is_valid() ||
        !shader_constraints_.is_valid() || !shader_finalize_.is_valid()) {
        cleanup_on_render_thread();
        return false;
    }

    pipe_skin_ = rd->compute_pipeline_create(shader_skin_);
    pipe_predict_ = rd->compute_pipeline_create(shader_predict_);
    pipe_constraints_ = rd->compute_pipeline_create(shader_constraints_);
    if (shader_self_col_.is_valid()) pipe_self_col_ = rd->compute_pipeline_create(shader_self_col_);
    if (shader_tear_.is_valid()) pipe_tear_ = rd->compute_pipeline_create(shader_tear_);
    pipe_finalize_ = rd->compute_pipeline_create(shader_finalize_);

    // 1. Pack initial positions, velocities, rest pose, tether params & skin weights
    std::vector<float> pos_f(vertex_count_ * 4u, 0.0f);
    std::vector<float> vel_f(vertex_count_ * 4u, 0.0f);
    std::vector<float> rest_pos_f(vertex_count_ * 4u, 0.0f);
    std::vector<float> rest_norm_f(vertex_count_ * 4u, 0.0f);
    cached_tether_params_.assign(vertex_count_ * 4u, 0.0f);
    cached_pin_state_.assign(vertex_count_ * 4u, 0.0f);
    std::vector<uint32_t> skin_bones_u(vertex_count_ * 4u, 0u);
    std::vector<float> skin_weights_f(vertex_count_ * 4u, 0.0f);

    for (uint32_t i = 0; i < vertex_count_; ++i) {
        const Vec3 p = (i < init_data.init_pos.size()) ? init_data.init_pos[i] : Vec3{0, 0, 0};
        const float im = (i < init_data.inv_mass.size()) ? init_data.inv_mass[i] : 1.0f;
        pos_f[i * 4 + 0] = p.x;
        pos_f[i * 4 + 1] = p.y;
        pos_f[i * 4 + 2] = p.z;
        pos_f[i * 4 + 3] = im;

        const Vec3 rp = (i < init_data.rest_pos.size()) ? init_data.rest_pos[i] : p;
        const float md = (i < init_data.max_distance.size()) ? init_data.max_distance[i] : -1.0f;
        rest_pos_f[i * 4 + 0] = rp.x;
        rest_pos_f[i * 4 + 1] = rp.y;
        rest_pos_f[i * 4 + 2] = rp.z;
        rest_pos_f[i * 4 + 3] = md;

        const bool is_orig_pin = (im <= 0.0f) || (md == 0.0f);
        cached_pin_state_[i * 4 + 0] = is_orig_pin ? 1.0f : 0.0f;
        cached_pin_state_[i * 4 + 1] = -1.0f; // Inherit global pin_strength
        cached_pin_state_[i * 4 + 2] = im;
        cached_pin_state_[i * 4 + 3] = 0.0f;

        const Vec3 rn = (i < init_data.rest_norm.size()) ? init_data.rest_norm[i] : Vec3{0, 0, 1};
        const float br = (i < init_data.backstop_radius.size()) ? init_data.backstop_radius[i] : 0.0f;
        rest_norm_f[i * 4 + 0] = rn.x;
        rest_norm_f[i * 4 + 1] = rn.y;
        rest_norm_f[i * 4 + 2] = rn.z;
        rest_norm_f[i * 4 + 3] = br;

        cached_tether_params_[i * 4 + 0] = (i < init_data.backstop_offset.size()) ? init_data.backstop_offset[i] : 0.04f;
        cached_tether_params_[i * 4 + 1] = (i < init_data.max_rise_height.size()) ? init_data.max_rise_height[i] : -1.0f;
        cached_tether_params_[i * 4 + 2] = (i < init_data.rest_collider_clearance.size()) ? init_data.rest_collider_clearance[i] : 0.0f;
        cached_tether_params_[i * 4 + 3] = (i < init_data.tether_active.size() && init_data.tether_active[i]) ? 1.0f : 0.0f;

        if (i < init_data.skin_weights.size() && init_data.skin_weights[i].valid) {
            const SkinWeight4& sw = init_data.skin_weights[i];
            for (int b = 0; b < 4; ++b) {
                skin_bones_u[i * 4 + b] = static_cast<uint32_t>(sw.bone[b]);
                skin_weights_f[i * 4 + b] = sw.weight[b];
            }
        }
    }

    // 2. Graph-color merged distance + bending + panel-join constraints for lock-free GPU execution
    std::vector<DistanceConstraint> merged = init_data.merged_constraints;
    batches_ = color_distance_constraints(merged, vertex_count_);

    std::vector<GPUConstraintData> gpu_c;
    gpu_c.reserve(merged.size());
    for (const auto& c : merged) {
        if (!c.active) continue;
        gpu_c.push_back({c.i0, c.i1, c.rest_length, c.compliance});
    }
    constraint_count_ = static_cast<uint32_t>(gpu_c.size());

    // 3. Build CSR incident-triangle adjacency for lock-free arbitrary-mesh smooth normals on GPU!
    const uint32_t tri_count = static_cast<uint32_t>(init_data.triangles.size() / 3u);
    tri_count_ = tri_count;
    std::vector<uint32_t> tri_indices = init_data.triangles;
    std::vector<uint32_t> vert_tri_offsets(vertex_count_ + 1u, 0u);
    std::vector<uint32_t> vert_tri_list;

    if (tri_count > 0u) {
        std::vector<uint32_t> counts(vertex_count_, 0u);
        for (uint32_t t = 0; t < tri_count; ++t) {
            uint32_t i0 = tri_indices[t * 3 + 0];
            uint32_t i1 = tri_indices[t * 3 + 1];
            uint32_t i2 = tri_indices[t * 3 + 2];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            if (i0 < vertex_count_) counts[i0]++;
            if (i1 < vertex_count_) counts[i1]++;
            if (i2 < vertex_count_) counts[i2]++;
        }
        for (uint32_t i = 0; i < vertex_count_; ++i) {
            vert_tri_offsets[i + 1] = vert_tri_offsets[i] + counts[i];
        }
        vert_tri_list.resize(vert_tri_offsets[vertex_count_], 0u);
        std::vector<uint32_t> cursor = vert_tri_offsets;
        for (uint32_t t = 0; t < tri_count; ++t) {
            uint32_t i0 = tri_indices[t * 3 + 0];
            uint32_t i1 = tri_indices[t * 3 + 1];
            uint32_t i2 = tri_indices[t * 3 + 2];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            if (i0 < vertex_count_) vert_tri_list[cursor[i0]++] = t;
            if (i1 < vertex_count_) vert_tri_list[cursor[i1]++] = t;
            if (i2 < vertex_count_) vert_tri_list[cursor[i2]++] = t;
        }
    }

    // 4. Allocate GPU storage buffers
    PackedByteArray pos_bytes = vec_to_bytes(pos_f);
    PackedByteArray vel_bytes = vec_to_bytes(vel_f);
    PackedByteArray c_bytes = vec_to_bytes(gpu_c);

    PackedByteArray col_bytes;
    col_bytes.resize(static_cast<int64_t>(max_colliders_ * sizeof(GPUClothCollider)));
    std::memset(col_bytes.ptrw(), 0, col_bytes.size());

    // Bone palette: (kMaxGpuBones + 1) x 3 vec4 rows (identity default)
    std::vector<float> init_bones((kMaxGpuBones + 1u) * 12u, 0.0f);
    for (uint32_t b = 0; b <= kMaxGpuBones; ++b) {
        init_bones[b * 12 + 0] = 1.0f; // row0.x
        init_bones[b * 12 + 5] = 1.0f; // row1.y
        init_bones[b * 12 + 10] = 1.0f; // row2.z
    }
    PackedByteArray bone_bytes = vec_to_bytes(init_bones);

    PackedByteArray rest_pos_bytes = vec_to_bytes(rest_pos_f);
    PackedByteArray rest_norm_bytes = vec_to_bytes(rest_norm_f);
    PackedByteArray tparam_bytes = vec_to_bytes(cached_tether_params_);
    PackedByteArray sbones_bytes = vec_to_bytes(skin_bones_u);
    PackedByteArray sweights_bytes = vec_to_bytes(skin_weights_f);
    PackedByteArray tri_bytes = vec_to_bytes(tri_indices);
    PackedByteArray voff_bytes = vec_to_bytes(vert_tri_offsets);
    PackedByteArray vlist_bytes = vec_to_bytes(vert_tri_list);
    PackedByteArray pin_bytes = vec_to_bytes(cached_pin_state_);

    buf_pos_ = rd->storage_buffer_create(pos_bytes.size(), pos_bytes);
    buf_prev_pos_ = rd->storage_buffer_create(pos_bytes.size(), pos_bytes);
    buf_vel_ = rd->storage_buffer_create(vel_bytes.size(), vel_bytes);
    buf_constraints_ = rd->storage_buffer_create(c_bytes.size(), c_bytes);
    buf_colliders_ = rd->storage_buffer_create(col_bytes.size(), col_bytes);

    buf_rest_pos_ = rd->storage_buffer_create(rest_pos_bytes.size(), rest_pos_bytes);
    buf_rest_norm_ = rd->storage_buffer_create(rest_norm_bytes.size(), rest_norm_bytes);
    buf_tether_params_ = rd->storage_buffer_create(tparam_bytes.size(), tparam_bytes);
    buf_skin_bones_ = rd->storage_buffer_create(sbones_bytes.size(), sbones_bytes);
    buf_skin_weights_ = rd->storage_buffer_create(sweights_bytes.size(), sweights_bytes);
    buf_bones_ = rd->storage_buffer_create(bone_bytes.size(), bone_bytes);
    buf_target_pos_ = rd->storage_buffer_create(pos_bytes.size(), pos_bytes);
    buf_prev_target_pos_ = rd->storage_buffer_create(pos_bytes.size(), pos_bytes);
    buf_target_norm_ = rd->storage_buffer_create(rest_norm_bytes.size(), rest_norm_bytes);
    buf_tri_indices_ = rd->storage_buffer_create(tri_bytes.size(), tri_bytes);
    buf_vert_tri_offsets_ = rd->storage_buffer_create(voff_bytes.size(), voff_bytes);
    buf_vert_tri_list_ = rd->storage_buffer_create(vlist_bytes.size(), vlist_bytes);
    buf_pin_state_ = rd->storage_buffer_create(pin_bytes.size(), pin_bytes);

    // Self-collision spatial hash & race-free Jacobi correction buffers + triangle active mask for GPU tearing
    std::vector<int32_t> init_cell_head(kClothHashSize, -1);
    std::vector<int32_t> init_next(vertex_count_, -1);
    std::vector<float> init_self_corr(vertex_count_ * 4u, 0.0f);
    std::vector<uint32_t> init_tri_active(std::max(1u, tri_count_), 1u);
    PackedByteArray ch_bytes = vec_to_bytes(init_cell_head);
    PackedByteArray pn_bytes = vec_to_bytes(init_next);
    PackedByteArray sc_bytes = vec_to_bytes(init_self_corr);
    PackedByteArray ta_bytes = vec_to_bytes(init_tri_active);
    buf_cell_head_ = rd->storage_buffer_create(ch_bytes.size(), ch_bytes);
    buf_particle_next_ = rd->storage_buffer_create(pn_bytes.size(), pn_bytes);
    buf_self_corr_ = rd->storage_buffer_create(sc_bytes.size(), sc_bytes);
    buf_tri_active_ = rd->storage_buffer_create(ta_bytes.size(), ta_bytes);

    // 5. Create packed RGBA32F output textures for Texture2DRD (zero readback!)
    Ref<RDTextureFormat> fmt;
    fmt.instantiate();
    fmt->set_format(RenderingDevice::DATA_FORMAT_R32G32B32A32_SFLOAT);
    fmt->set_width(tex_w_);
    fmt->set_height(tex_h_);
    fmt->set_depth(1);
    fmt->set_array_layers(1);
    fmt->set_mipmaps(1);
    fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
    fmt->set_usage_bits(
        RenderingDevice::TEXTURE_USAGE_STORAGE_BIT |
        RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
        RenderingDevice::TEXTURE_USAGE_CAN_UPDATE_BIT |
        RenderingDevice::TEXTURE_USAGE_CAN_COPY_FROM_BIT
    );

    Ref<RDTextureView> view;
    view.instantiate();

    const uint32_t tex_pixels = tex_w_ * tex_h_;
    PackedByteArray init_pos_tex;
    init_pos_tex.resize(static_cast<int64_t>(tex_pixels * 16u));
    std::memset(init_pos_tex.ptrw(), 0, init_pos_tex.size());
    std::memcpy(init_pos_tex.ptrw(), pos_f.data(), vertex_count_ * 16u);

    PackedByteArray init_norm_tex;
    init_norm_tex.resize(static_cast<int64_t>(tex_pixels * 16u));
    auto* n_ptr = reinterpret_cast<float*>(init_norm_tex.ptrw());
    for (uint32_t i = 0; i < tex_pixels; ++i) {
        if (i < vertex_count_) {
            n_ptr[i * 4 + 0] = rest_norm_f[i * 4 + 0];
            n_ptr[i * 4 + 1] = rest_norm_f[i * 4 + 1];
            n_ptr[i * 4 + 2] = rest_norm_f[i * 4 + 2];
            n_ptr[i * 4 + 3] = 0.0f;
        } else {
            n_ptr[i * 4 + 0] = 0.0f;
            n_ptr[i * 4 + 1] = 0.0f;
            n_ptr[i * 4 + 2] = 1.0f;
            n_ptr[i * 4 + 3] = 0.0f;
        }
    }

    TypedArray<PackedByteArray> pos_init_arr;
    pos_init_arr.push_back(init_pos_tex);
    TypedArray<PackedByteArray> norm_init_arr;
    norm_init_arr.push_back(init_norm_tex);

    tex_pos_ = rd->texture_create(fmt, view, pos_init_arr);
    tex_norm_ = rd->texture_create(fmt, view, norm_init_arr);

    // 6. Build uniform sets for all 4 passes
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_rest_pos_));
        u.push_back(make_ssbo_uniform(4, buf_rest_norm_));
        u.push_back(make_ssbo_uniform(5, buf_skin_bones_));
        u.push_back(make_ssbo_uniform(6, buf_skin_weights_));
        u.push_back(make_ssbo_uniform(7, buf_bones_));
        u.push_back(make_ssbo_uniform(8, buf_target_pos_));
        u.push_back(make_ssbo_uniform(9, buf_prev_target_pos_));
        u.push_back(make_ssbo_uniform(10, buf_target_norm_));
        uset_skin_ = rd->uniform_set_create(u, shader_skin_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_pin_state_));
        uset_predict_ = rd->uniform_set_create(u, shader_predict_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_constraints_));
        uset_constraints_ = rd->uniform_set_create(u, shader_constraints_, 0);
    }
    if (shader_self_col_.is_valid()) {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_rest_pos_));
        u.push_back(make_ssbo_uniform(2, buf_cell_head_));
        u.push_back(make_ssbo_uniform(3, buf_particle_next_));
        u.push_back(make_ssbo_uniform(4, buf_self_corr_));
        uset_self_col_ = rd->uniform_set_create(u, shader_self_col_, 0);
    }
    if (shader_tear_.is_valid()) {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_constraints_));
        u.push_back(make_ssbo_uniform(2, buf_tri_indices_));
        u.push_back(make_ssbo_uniform(3, buf_tri_active_));
        uset_tear_ = rd->uniform_set_create(u, shader_tear_, 0);
    }
    {
        TypedArray<RDUniform> u;
        u.push_back(make_ssbo_uniform(0, buf_pos_));
        u.push_back(make_ssbo_uniform(1, buf_prev_pos_));
        u.push_back(make_ssbo_uniform(2, buf_vel_));
        u.push_back(make_ssbo_uniform(3, buf_colliders_));
        u.push_back(make_image_uniform(4, tex_pos_));
        u.push_back(make_image_uniform(5, tex_norm_));
        u.push_back(make_ssbo_uniform(6, buf_target_pos_));
        u.push_back(make_ssbo_uniform(7, buf_prev_target_pos_));
        u.push_back(make_ssbo_uniform(8, buf_target_norm_));
        u.push_back(make_ssbo_uniform(9, buf_rest_pos_));
        u.push_back(make_ssbo_uniform(10, buf_rest_norm_));
        u.push_back(make_ssbo_uniform(11, buf_tether_params_));
        u.push_back(make_ssbo_uniform(12, buf_tri_indices_));
        u.push_back(make_ssbo_uniform(13, buf_vert_tri_offsets_));
        u.push_back(make_ssbo_uniform(14, buf_vert_tri_list_));
        u.push_back(make_ssbo_uniform(15, buf_pin_state_));
        uset_finalize_ = rd->uniform_set_create(u, shader_finalize_, 0);
    }

    initialized_ = true;
    return true;
}

void RDClothCompute::step_on_render_thread(
    const GPUClothFrameData& frame,
    const Callable& on_tear_mask_ready
) {
    if (!initialized_ || frame.dt <= 0.0f) return;

    RenderingDevice* rd = RenderingServer::get_singleton()->get_rendering_device();
    if (!rd) return;

    // 1. Optional updated per-particle rest collider clearance & per-particle pin strengths upload
    if (frame.updated_rest_clearance.size() == vertex_count_) {
        for (uint32_t i = 0; i < vertex_count_; ++i) {
            cached_tether_params_[i * 4 + 2] = frame.updated_rest_clearance[i];
        }
        PackedByteArray tp_bytes = vec_to_bytes(cached_tether_params_);
        rd->buffer_update(buf_tether_params_, 0, tp_bytes.size(), tp_bytes);
    }
    if (!frame.updated_pin_strengths.empty() && frame.updated_pin_strength_offset < vertex_count_) {
        const uint32_t offset = frame.updated_pin_strength_offset;
        const uint32_t count = std::min(
            static_cast<uint32_t>(frame.updated_pin_strengths.size()),
            vertex_count_ - offset
        );
        for (uint32_t i = 0; i < count; ++i) {
            cached_pin_state_[(offset + i) * 4u + 1u] = frame.updated_pin_strengths[i];
        }
        const uint32_t byte_offset = offset * 4u * sizeof(float);
        const uint32_t byte_size = count * 4u * sizeof(float);
        PackedByteArray ps_bytes;
        ps_bytes.resize(static_cast<int64_t>(byte_size));
        std::memcpy(ps_bytes.ptrw(), &cached_pin_state_[offset * 4u], byte_size);
        rd->buffer_update(buf_pin_state_, byte_offset, byte_size, ps_bytes);
    }

    // 2. Upload bone palette (tiny: (bone_count + 1) * 48 bytes!)
    const uint32_t capped_bones = std::min(frame.bone_count, kMaxGpuBones);
    const size_t needed_floats = static_cast<size_t>(capped_bones + 1u) * 12u;
    if (use_tethers_ && frame.bone_rows_3x4.size() >= needed_floats) {
        PackedByteArray bbytes;
        bbytes.resize(static_cast<int64_t>(needed_floats * sizeof(float)));
        std::memcpy(bbytes.ptrw(), frame.bone_rows_3x4.data(), needed_floats * sizeof(float));
        rd->buffer_update(buf_bones_, 0, bbytes.size(), bbytes);
    }

    // 3. Apply standing collider scaling & upload colliders (with OBB rotation & prev poses!)
    std::vector<Collider> eff_cols;
    XPBDSolver::apply_standing_collider_scaling(
        frame.colliders,
        frame.config.standing_collider_scale,
        frame.config.standing_speed_threshold,
        eff_cols
    );

    const uint32_t col_count = std::min(static_cast<uint32_t>(eff_cols.size()), max_colliders_);
    if (col_count > 0) {
        PackedByteArray cbytes;
        cbytes.resize(static_cast<int64_t>(col_count * sizeof(GPUClothCollider)));
        auto* dst = reinterpret_cast<GPUClothCollider*>(cbytes.ptrw());
        for (uint32_t i = 0; i < col_count; ++i) {
            const Collider& c = eff_cols[i];
            GPUClothCollider g{};
            g.type = static_cast<uint32_t>(c.type);
            g.friction = c.friction;
            g.restitution = c.restitution;
            g.radius = c.radius;
            g.pos_a[0] = c.pos_a.x; g.pos_a[1] = c.pos_a.y; g.pos_a[2] = c.pos_a.z;
            g.has_prev_pose = (frame.config.interpolate_colliders && c.has_prev_pose) ? 1.0f : 0.0f;
            g.pos_b[0] = c.pos_b.x; g.pos_b[1] = c.pos_b.y; g.pos_b[2] = c.pos_b.z;
            g.strength = std::clamp(c.strength, 0.0f, 1.0f);
            g.rot[0] = c.rot.x; g.rot[1] = c.rot.y; g.rot[2] = c.rot.z; g.rot[3] = c.rot.w;
            g.prev_pos_a[0] = c.prev_pos_a.x; g.prev_pos_a[1] = c.prev_pos_a.y; g.prev_pos_a[2] = c.prev_pos_a.z;
            g.prev_pos_b[0] = c.prev_pos_b.x; g.prev_pos_b[1] = c.prev_pos_b.y; g.prev_pos_b[2] = c.prev_pos_b.z;
            dst[i] = g;
        }
        rd->buffer_update(buf_colliders_, 0, cbytes.size(), cbytes);
    }

    float dt = std::min(frame.dt, 1.0f / 20.0f);
    const uint32_t substeps = std::max(1u, frame.config.substeps);
    const uint32_t iters = std::max(1u, frame.config.iterations);
    const float h = dt / static_cast<float>(substeps);
    const float inv_h2 = 1.0f / (h * h);

    const uint32_t v_groups = (vertex_count_ + kWorkgroupSize - 1u) / kWorkgroupSize;
    const Vec3 up_dir = (frame.config.gravity.length_sq() > 1e-6f)
        ? (-frame.config.gravity).normalized()
        : Vec3{0.0f, 1.0f, 0.0f};

    int64_t cl = rd->compute_list_begin();

    // Optional GPU Tearing Pass (runs only on frames where tear_in_sphere / tear_along_segment was called)
    const bool did_tear = !frame.tear_ops.empty() && pipe_tear_.is_valid() && uset_tear_.is_valid();
    if (did_tear) {
        rd->compute_list_bind_compute_pipeline(cl, pipe_tear_);
        rd->compute_list_bind_uniform_set(cl, uset_tear_, 0);
        const uint32_t c_groups = (constraint_count_ + kWorkgroupSize - 1u) / kWorkgroupSize;
        const uint32_t t_groups = (tri_count_ + kWorkgroupSize - 1u) / kWorkgroupSize;
        for (const auto& op : frame.tear_ops) {
            if (op.radius <= 1e-5f) continue;
            struct TearPC {
                float ax, ay, az, radius;
                float bx, by, bz, is_seg;
                uint32_t c_cnt, t_cnt, mode, pad;
            } pc{
                op.a.x, op.a.y, op.a.z, op.radius,
                op.b.x, op.b.y, op.b.z, op.is_segment ? 1.0f : 0.0f,
                constraint_count_, tri_count_, 0u, 0u
            };
            if (c_groups > 0u) {
                auto bytes = to_bytes(pc);
                rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                rd->compute_list_dispatch(cl, c_groups, 1, 1);
            }
            if (t_groups > 0u) {
                pc.mode = 1u;
                auto bytes = to_bytes(pc);
                rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                rd->compute_list_dispatch(cl, t_groups, 1, 1);
            }
            rd->compute_list_add_barrier(cl);
        }
    }

    // Pass 0: GPU Linear-Blend Skinning (computes target_pos & target_norm directly on GPU!)
    if (use_tethers_) {
        struct SkinPC {
            float dx, dy, dz, has_tp;
            uint32_t vcount, bcount, snap, has_prev;
        } pc{
            frame.teleport_delta.x, frame.teleport_delta.y, frame.teleport_delta.z,
            frame.has_teleport_delta ? 1.0f : 0.0f,
            vertex_count_, capped_bones,
            frame.snap_to_skinned_targets ? 1u : 0u,
            has_prev_target_ ? 1u : 0u
        };
        auto bytes = to_bytes(pc);
        rd->compute_list_bind_compute_pipeline(cl, pipe_skin_);
        rd->compute_list_bind_uniform_set(cl, uset_skin_, 0);
        rd->compute_list_set_push_constant(cl, bytes, bytes.size());
        rd->compute_list_dispatch(cl, v_groups, 1, 1);
        rd->compute_list_add_barrier(cl);
        has_prev_target_ = true;
    }

    for (uint32_t s = 0; s < substeps; ++s) {
        const float substep_alpha = static_cast<float>(s + 1u) / static_cast<float>(substeps);

        // Pass 1: Predict (plus substep-0 rigid motion carry, radial impulse & dynamic pin_strength inv_mass)
        {
            const bool do_carry = (s == 0u) && frame.has_motion_carry && !frame.snap_to_skinned_targets && !frame.has_teleport_delta;
            const bool do_impulse = (s == 0u) && frame.has_radial_impulse && frame.radial_impulse_radius > 1e-5f;
            struct PredictPC {
                float gx, gy, gz, h;
                float wx, wy, wz, time;
                float damping, wind_strength, pin_strength, has_carry;
                uint32_t vcount, cols, rows, p2;
                float piv_x, piv_y, piv_z, radial_radius;
                float del_x, del_y, del_z, max_velocity;
                float rot_x, rot_y, rot_z, rot_w;
                float imp_x, imp_y, imp_z, imp_strength;
            };
            static_assert(sizeof(PredictPC) == 128, "PredictPC must fit Vulkan 128-byte guaranteed push constant limit");
            PredictPC pc{
                frame.config.gravity.x, frame.config.gravity.y, frame.config.gravity.z, h,
                frame.config.wind_velocity.x, frame.config.wind_velocity.y, frame.config.wind_velocity.z, frame.elapsed_time,
                frame.config.linear_damping, std::max(0.05f, frame.config.wind_drag * 12.0f),
                std::clamp(frame.config.pin_strength, 0.0f, 1.0f), do_carry ? 1.0f : 0.0f,
                vertex_count_, cols_, rows_, 0u,
                frame.carry_pivot.x, frame.carry_pivot.y, frame.carry_pivot.z, do_impulse ? frame.radial_impulse_radius : 0.0f,
                frame.carry_delta.x, frame.carry_delta.y, frame.carry_delta.z, frame.config.max_velocity,
                frame.carry_rot.x, frame.carry_rot.y, frame.carry_rot.z, frame.carry_rot.w,
                frame.radial_impulse_center.x, frame.radial_impulse_center.y, frame.radial_impulse_center.z,
                do_impulse ? frame.radial_impulse_strength : 0.0f
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_predict_);
            rd->compute_list_bind_uniform_set(cl, uset_predict_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);
        }

        // Pass 2: Graph-colored lock-free distance + bending + panel-join constraint batches
        if (!batches_.empty()) {
            rd->compute_list_bind_compute_pipeline(cl, pipe_constraints_);
            rd->compute_list_bind_uniform_set(cl, uset_constraints_, 0);
            for (uint32_t it = 0; it < iters; ++it) {
                for (const auto& batch : batches_) {
                    if (batch.count == 0) continue;
                    struct BatchPC { uint32_t offset, count; float inv_h2, max_corr; } pc{
                        batch.offset, batch.count, inv_h2, frame.config.max_correction
                    };
                    auto bytes = to_bytes(pc);
                    rd->compute_list_set_push_constant(cl, bytes, bytes.size());
                    rd->compute_list_dispatch(cl, (batch.count + kWorkgroupSize - 1u) / kWorkgroupSize, 1, 1);
                    rd->compute_list_add_barrier(cl);
                }
            }
        }

        // Pass 2b: Optional GPU spatial-hash self-collision (zero overhead when disabled)
        if (frame.config.enable_self_collision && pipe_self_col_.is_valid() && uset_self_col_.is_valid()) {
            const float min_dist = std::max(frame.config.particle_radius * 2.0f, 0.015f);
            const float inv_cell = 1.0f / std::max(min_dist, 0.02f);
            // Skip 1-ring and 2-ring rest neighbors so self-collision never fights distance/bending constraints
            const float rest_min_d = std::max(min_dist * 2.2f, 0.065f);
            struct SelfColPC {
                uint32_t vcount, mask, hash_size, mode;
                float min_d, inv_c, rest_min_d2, max_corr;
            } pc{
                vertex_count_, kClothHashSize - 1u, kClothHashSize, 0u,
                min_dist, inv_cell, rest_min_d * rest_min_d, frame.config.max_correction
            };
            const uint32_t h_groups = (kClothHashSize + kWorkgroupSize - 1u) / kWorkgroupSize;
            rd->compute_list_bind_compute_pipeline(cl, pipe_self_col_);
            rd->compute_list_bind_uniform_set(cl, uset_self_col_, 0);

            // Mode 0: clear hash table
            auto b0 = to_bytes(pc);
            rd->compute_list_set_push_constant(cl, b0, b0.size());
            rd->compute_list_dispatch(cl, h_groups, 1, 1);
            rd->compute_list_add_barrier(cl);

            // Mode 1: hash insert
            pc.mode = 1u;
            auto b1 = to_bytes(pc);
            rd->compute_list_set_push_constant(cl, b1, b1.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);

            // Mode 2: Jacobi repulsion resolve
            pc.mode = 2u;
            auto b2 = to_bytes(pc);
            rd->compute_list_set_push_constant(cl, b2, b2.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);

            // Mode 3: apply corrections
            pc.mode = 3u;
            auto b3 = to_bytes(pc);
            rd->compute_list_set_push_constant(cl, b3, b3.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);
        }

        // Pass 3a: Skinned tethers (backstop + max-rise + max-dist), colliders & velocity integration
        {
            const bool is_last = (s + 1u == substeps);
            const uint32_t base_flags = (is_grid_mode_ ? 2u : 0u) | (use_tethers_ ? 4u : 0u);
            struct FinalizePC {
                uint32_t vcount, tex_w, tex_h, flags;
                uint32_t col_cnt, cols, rows, pad0;
                float inv_h, prad, max_vel, alpha;
                float up_x, up_y, up_z, sleep_vel;
                float pin_strength, inv_substeps, pad1, pad2;
            } pc{
                vertex_count_, tex_w_, tex_h_, base_flags,
                col_count, cols_, rows_, 0u,
                1.0f / h, frame.config.particle_radius, frame.config.max_velocity, substep_alpha,
                up_dir.x, up_dir.y, up_dir.z, frame.config.sleep_velocity,
                std::clamp(frame.config.pin_strength, 0.0f, 1.0f), 1.0f / static_cast<float>(substeps), 0.0f, 0.0f
            };
            auto bytes = to_bytes(pc);
            rd->compute_list_bind_compute_pipeline(cl, pipe_finalize_);
            rd->compute_list_bind_uniform_set(cl, uset_finalize_, 0);
            rd->compute_list_set_push_constant(cl, bytes, bytes.size());
            rd->compute_list_dispatch(cl, v_groups, 1, 1);
            rd->compute_list_add_barrier(cl);

            // Pass 3b: On final substep, after barrier, compute race-free smooth normals & store Texture2DRD
            if (is_last) {
                pc.flags = base_flags | 1u;
                auto tex_bytes = to_bytes(pc);
                rd->compute_list_set_push_constant(cl, tex_bytes, tex_bytes.size());
                rd->compute_list_dispatch(cl, v_groups, 1, 1);
            }
        }
    }

    rd->compute_list_end();

    // Non-blocking async triangle-active mask readback ONLY when a tear occurred this frame
    if (did_tear && tri_count_ > 0u && buf_tri_active_.is_valid() && on_tear_mask_ready.is_valid()) {
        rd->buffer_get_data_async(buf_tri_active_, on_tear_mask_ready, 0u, tri_count_ * sizeof(uint32_t));
    }
}

void RDClothCompute::cleanup_on_render_thread() {
    RenderingDevice* rd = RenderingServer::get_singleton()
        ? RenderingServer::get_singleton()->get_rendering_device()
        : nullptr;

    auto free_if = [rd](RID& r) {
        if (rd && r.is_valid()) rd->free_rid(r);
        r = RID();
    };

    free_if(uset_skin_);
    free_if(uset_predict_);
    free_if(uset_constraints_);
    free_if(uset_self_col_);
    free_if(uset_tear_);
    free_if(uset_finalize_);
    free_if(pipe_skin_);
    free_if(pipe_predict_);
    free_if(pipe_constraints_);
    free_if(pipe_self_col_);
    free_if(pipe_tear_);
    free_if(pipe_finalize_);
    free_if(shader_skin_);
    free_if(shader_predict_);
    free_if(shader_constraints_);
    free_if(shader_self_col_);
    free_if(shader_tear_);
    free_if(shader_finalize_);
    free_if(buf_pos_);
    free_if(buf_prev_pos_);
    free_if(buf_vel_);
    free_if(buf_constraints_);
    free_if(buf_colliders_);
    free_if(buf_cell_head_);
    free_if(buf_particle_next_);
    free_if(buf_self_corr_);
    free_if(buf_tri_active_);
    free_if(buf_rest_pos_);
    free_if(buf_rest_norm_);
    free_if(buf_tether_params_);
    free_if(buf_skin_bones_);
    free_if(buf_skin_weights_);
    free_if(buf_bones_);
    free_if(buf_target_pos_);
    free_if(buf_prev_target_pos_);
    free_if(buf_target_norm_);
    free_if(buf_tri_indices_);
    free_if(buf_vert_tri_offsets_);
    free_if(buf_vert_tri_list_);
    free_if(buf_pin_state_);
    free_if(tex_pos_);
    free_if(tex_norm_);

    batches_.clear();
    cached_tether_params_.clear();
    cached_pin_state_.clear();
    constraint_count_ = 0;
    tri_count_ = 0;
    has_prev_target_ = false;
    initialized_ = false;
}

} // namespace xpbd
