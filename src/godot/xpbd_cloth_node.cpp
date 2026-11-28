#include "xpbd_cloth_node.hpp"
#include "xpbd_world.hpp"
#include "../core/mesh_generators.hpp"

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include <algorithm>
#include <cmath>

using namespace godot;

namespace xpbd {

XPBDCloth3D::~XPBDCloth3D() {
    free_rendering_resources();
}

void XPBDCloth3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    rebuild_cloth();
}

void XPBDCloth3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDCloth3D::set_backend(int mode) {
    backend_ = static_cast<BackendMode>(std::clamp(mode, 0, 1));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        rebuild_cloth();
    }
}

void XPBDCloth3D::set_source_mesh(const Ref<Mesh>& mesh) {
    source_mesh_ = mesh;
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        rebuild_cloth();
    }
}

void XPBDCloth3D::set_material(const Ref<Material>& mat) {
    material_ = mat;
    has_user_material_ = mat.is_valid();
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && mesh_rid_.is_valid() && !gpu_active_ && material_.is_valid()) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }
}

String XPBDCloth3D::resolve_shader_dir() {
    if (FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_cloth_predict.glsl")) {
        return "res://addons/xpbd_physics/shaders";
    }
    return "res://shaders";
}

void XPBDCloth3D::rebuild_cloth() {
    free_rendering_resources();
    render_to_particle_.clear();
    render_indices_.clear();
    particle_uvs_.clear();
    local_pin_rest_positions_.clear();
    particle_skin_weights_.clear();
    particle_rest_pos_.clear();
    particle_rest_norm_.clear();
    has_skeleton_skinning_ = false;
    has_last_origin_ = false;
    lod_level_ = 0;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    JobSystem* shared_jobs = world ? world->job_system() : nullptr;
    solver_ = std::make_unique<XPBDSolver>(shared_jobs);

    if (world) {
        const auto& prof = world->profile();
        base_substeps_ = prof.cloth_substeps;
        solver_->config().substeps = base_substeps_;
        solver_->config().iterations = prof.cloth_iterations;
        solver_->config().enable_self_collision = prof.enable_self_collision;
    } else {
        base_substeps_ = 6;
        solver_->config().substeps = base_substeps_;
    }
    solver_->config().enable_tearing = tearing_enabled_;
    solver_->config().particle_radius = 0.025f;

    std::vector<Vec3> render_verts;
    std::vector<float> render_uvs;
    std::vector<float> tether_weights; // Per welded particle [0..1] from vertex color Green (or 1 - Red)
    bool using_imported_mesh = false;

    // Path A: Arbitrary imported ArrayMesh / GLTF Mesh with UV-seam welding & optional Skeleton3D skin weights!
    if (source_mesh_.is_valid() && source_mesh_->get_surface_count() > 0) {
        Array surf_arrays = source_mesh_->surface_get_arrays(0);
        PackedVector3Array pverts = surf_arrays[Mesh::ARRAY_VERTEX];
        PackedVector3Array pnorms = surf_arrays[Mesh::ARRAY_NORMAL];
        PackedInt32Array pidx = surf_arrays[Mesh::ARRAY_INDEX];
        PackedVector2Array puvs = surf_arrays[Mesh::ARRAY_TEX_UV];
        PackedColorArray pcols = surf_arrays[Mesh::ARRAY_COLOR];
        PackedInt32Array pbones = surf_arrays[Mesh::ARRAY_BONES];
        PackedFloat32Array pweights = surf_arrays[Mesh::ARRAY_WEIGHTS];

        if (!pverts.is_empty()) {
            using_imported_mesh = true;
            const uint32_t rv_count = static_cast<uint32_t>(pverts.size());
            render_verts.resize(rv_count);
            render_uvs.resize(rv_count * 2, 0.0f);
            std::vector<float> red_ch, green_ch;
            ResolvedClothVertexColors resolved_colors;
            const float* pin_ptr = nullptr;

            bool has_colors = (pcols.size() == pverts.size());
            if (has_colors) {
                red_ch.resize(rv_count);
                green_ch.resize(rv_count);
                for (uint32_t i = 0; i < rv_count; ++i) {
                    red_ch[i] = pcols[i].r;
                    green_ch[i] = pcols[i].g;
                }
                resolved_colors = resolve_cloth_vertex_colors(red_ch.data(), green_ch.data(), rv_count);
                if (resolved_colors.has_explicit_painting) {
                    pin_ptr = resolved_colors.pin_weights.data();
                }
            }

            for (uint32_t i = 0; i < rv_count; ++i) {
                Vector3 v = pverts[i];
                render_verts[i] = {v.x, v.y, v.z};
                if (static_cast<int64_t>(i) < puvs.size()) {
                    render_uvs[i * 2 + 0] = puvs[i].x;
                    render_uvs[i * 2 + 1] = puvs[i].y;
                }
            }

            if (pidx.is_empty()) {
                render_indices_.resize(rv_count);
                for (uint32_t i = 0; i < rv_count; ++i) render_indices_[i] = i;
            } else {
                render_indices_.resize(static_cast<size_t>(pidx.size()));
                for (int64_t i = 0; i < pidx.size(); ++i) render_indices_[i] = static_cast<uint32_t>(pidx[i]);
            }

            // Do not override artist-painted Green/Red vertex color maps with auto_pin_top_band fallback
            float eff_auto_pin = resolved_colors.has_explicit_painting ? 0.0f : auto_pin_top_band_;

            ImportedMeshResult imp = import_arbitrary_cloth_mesh(
                *solver_,
                render_verts.data(),
                rv_count,
                render_indices_.data(),
                static_cast<uint32_t>(render_indices_.size()),
                pin_ptr,
                eff_auto_pin,
                stretch_compliance_,
                bend_compliance_,
                tearing_enabled_ ? break_strain_ : 0.0f
            );
            render_to_particle_ = std::move(imp.render_to_particle);

            const uint32_t pcount = solver_->particles().count;
            particle_uvs_.assign(pcount * 2u, 0.0f);
            particle_rest_pos_.resize(pcount);
            particle_rest_norm_.assign(pcount, Vec3{0, 0, 1});
            tether_weights.assign(pcount, 1.0f);
            std::vector<uint8_t> tether_set(pcount, 0u);

            for (uint32_t rv = 0; rv < rv_count; ++rv) {
                uint32_t pid = render_to_particle_[rv];
                particle_uvs_[pid * 2 + 0] = render_uvs[rv * 2 + 0];
                particle_uvs_[pid * 2 + 1] = render_uvs[rv * 2 + 1];
                if (static_cast<int64_t>(rv) < pnorms.size()) {
                    Vector3 n = pnorms[rv].normalized();
                    particle_rest_norm_[pid] = {n.x, n.y, n.z};
                }
                if (resolved_colors.has_explicit_painting && rv < resolved_colors.tether_weights.size()) {
                    float tw = resolved_colors.tether_weights[rv];
                    // Take tightest (minimum) tether across welded UV seams so seams never pop open
                    tether_weights[pid] = tether_set[pid] ? std::min(tether_weights[pid], tw) : tw;
                    tether_set[pid] = 1u;
                }
            }
            for (uint32_t pid = 0; pid < pcount; ++pid) {
                particle_rest_pos_[pid] = solver_->particles().get_pos(pid);
            }

            // Extract Skeleton3D bone weights (4 or 8 bones per vertex -> top 4 normalized)
            if (!pbones.is_empty() && !pweights.is_empty() && pbones.size() == pweights.size()) {
                uint32_t stride_bones = static_cast<uint32_t>(pbones.size() / rv_count);
                if (stride_bones == 4 || stride_bones == 8) {
                    particle_skin_weights_.resize(pcount);
                    for (uint32_t rv = 0; rv < rv_count; ++rv) {
                        uint32_t pid = render_to_particle_[rv];
                        if (particle_skin_weights_[pid].valid) continue;
                        SkinWeight4 sw;
                        float wsum = 0.0f;
                        for (uint32_t b = 0; b < 4; ++b) {
                            sw.bone[b] = static_cast<uint16_t>(std::max(0, pbones[rv * stride_bones + b]));
                            sw.weight[b] = std::max(0.0f, pweights[rv * stride_bones + b]);
                            wsum += sw.weight[b];
                        }
                        if (wsum > 1e-5f) {
                            float inv = 1.0f / wsum;
                            for (uint32_t b = 0; b < 4; ++b) sw.weight[b] *= inv;
                            sw.valid = true;
                            particle_skin_weights_[pid] = sw;
                            has_skeleton_skinning_ = true;
                        }
                    }
                }
            }

            if (!has_user_material_) {
                Ref<Material> smat = source_mesh_->surface_get_material(0);
                if (smat.is_valid()) material_ = smat;
            }
        }
    }

    // Path B: Procedural grid cloth
    if (!using_imported_mesh) {
        int eff_cols = cols_;
        int eff_rows = rows_;
        if (world) {
            const auto& prof = world->profile();
            int cap = (backend_ == BACKEND_GPU_COMPUTE)
                ? static_cast<int>(prof.max_gpu_cloth_resolution)
                : static_cast<int>(prof.max_cpu_cloth_resolution);
            eff_cols = std::min(eff_cols, cap);
            eff_rows = std::min(eff_rows, cap);
        }

        GeneratedMesh mesh = build_cloth_grid(
            *solver_,
            static_cast<uint32_t>(eff_cols),
            static_cast<uint32_t>(eff_rows),
            width_,
            height_,
            Vec3{0.0f, 0.0f, 0.0f},
            true,
            !pin_top_edge_,
            pin_top_edge_,
            stretch_compliance_,
            bend_compliance_,
            tearing_enabled_ ? break_strain_ : 0.0f
        );
        cols_ = eff_cols;
        rows_ = eff_rows;

        const auto& pts = solver_->particles();
        render_verts.resize(pts.count);
        particle_rest_pos_.resize(pts.count);
        particle_rest_norm_.assign(pts.count, Vec3{0, 0, 1});
        tether_weights.resize(pts.count, 1.0f);
        for (uint32_t i = 0; i < pts.count; ++i) {
            render_verts[i] = pts.get_pos(i);
            particle_rest_pos_[i] = render_verts[i];
            uint32_t r = i / static_cast<uint32_t>(cols_);
            tether_weights[i] = static_cast<float>(r) / static_cast<float>(std::max(1, rows_ - 1));
        }
        render_indices_ = std::move(mesh.indices);
        render_uvs = mesh.uvs;
        particle_uvs_ = std::move(mesh.uvs);
    }

    // Configure Havok/Chaos-style skinned max-distance tether & backstop constraints
    const auto& pts = solver_->particles();
    Transform3D gx = get_global_transform();
    last_global_origin_ = gx.origin;
    has_last_origin_ = true;

    bool use_tethers = (has_skeleton_skinning_ && !skeleton_path_.is_empty()) ||
                       (max_distance_scale_ > 0.0f) || (backstop_radius_ > 0.0f);
    if (use_tethers) {
        std::vector<SkinnedTetherConstraint> tethers;
        tethers.reserve(pts.count);
        for (uint32_t i = 0; i < pts.count; ++i) {
            SkinnedTetherConstraint t;
            t.particle = i;
            Vec3 rp = particle_rest_pos_[i];
            Vector3 wp = world_space_sim_ ? gx.xform(Vector3(rp.x, rp.y, rp.z)) : Vector3(rp.x, rp.y, rp.z);
            t.target_pos = {wp.x, wp.y, wp.z};
            t.prev_target_pos = t.target_pos;
            t.target_normal = particle_rest_norm_[i];
            if (pts.inv_mass[i] <= 0.0f) {
                t.max_distance = 0.0f;
            } else if (max_distance_scale_ > 0.0f) {
                float w = (i < tether_weights.size()) ? tether_weights[i] : 1.0f;
                t.max_distance = std::max(0.0f, w * max_distance_scale_);
            } else {
                t.max_distance = -1.0f; // Free except backstop
            }
            t.backstop_radius = (pts.inv_mass[i] <= 0.0f) ? 0.0f : backstop_radius_;
            t.backstop_offset = backstop_offset_;
            tethers.push_back(t);
        }
        solver_->set_skinned_tethers(std::move(tethers));
    }

    // Cache local pin rest positions ONLY for non-skinned world-space cloth.
    // When Skeleton3D skinning is active, skinned_tethers_ drives pinned vertices with exact
    // substep-interpolated bone poses — clearing static pins avoids fighting the animated skeleton!
    if (has_skeleton_skinning_ && !skeleton_path_.is_empty()) {
        solver_->clear_pins();
    } else {
        for (uint32_t i = 0; i < pts.count; ++i) {
            if (pts.inv_mass[i] <= 0.0f) {
                local_pin_rest_positions_.push_back({i, pts.get_pos(i)});
            }
        }
    }

    // Check if GPU compute path is active (procedural local grids on Vulkan/Metal)
    RenderingServer* rs = RenderingServer::get_singleton();
    gpu_active_ = (!using_imported_mesh && !world_space_sim_ && !use_tethers &&
                   backend_ == BACKEND_GPU_COMPUTE && rs && rs->get_rendering_device() != nullptr);

    if (world_space_sim_ && !gpu_active_) {
        auto& mpts = solver_->particles();
        for (uint32_t i = 0; i < mpts.count; ++i) {
            Vector3 wp = gx.xform(Vector3(mpts.pos_x[i], mpts.pos_y[i], mpts.pos_z[i]));
            mpts.set_pos(i, {wp.x, wp.y, wp.z});
            mpts.set_prev(i, {wp.x, wp.y, wp.z});
        }
        update_world_space_pins();
        if (use_tethers) {
            update_skinned_tethers();
            solver_->snap_to_skinned_targets();
        }
    }

    create_rendering_server_mesh(render_verts, render_indices_, render_uvs);

    if (gpu_active_) {
        pos_tex_rd_.instantiate();
        norm_tex_rd_.instantiate();

        String sdir = resolve_shader_dir();
        Ref<Shader> shader = ResourceLoader::get_singleton()->load(sdir.path_join("xpbd_gpu_cloth_surface.gdshader"));
        if (shader.is_valid()) {
            gpu_shader_mat_.instantiate();
            gpu_shader_mat_->set_shader(shader);
            gpu_shader_mat_->set_shader_parameter("pos_tex", pos_tex_rd_);
            gpu_shader_mat_->set_shader_parameter("norm_tex", norm_tex_rd_);
            gpu_shader_mat_->set_shader_parameter("grid_dims", Vector2i(cols_, rows_));
            rs->mesh_surface_set_material(mesh_rid_, 0, gpu_shader_mat_->get_rid());
        }

        auto init_snap = std::make_shared<GpuInitSnapshot>();
        init_snap->cols = static_cast<uint32_t>(cols_);
        init_snap->rows = static_cast<uint32_t>(rows_);
        init_snap->solver_copy = std::make_unique<XPBDSolver>(nullptr);
        build_cloth_grid(
            *init_snap->solver_copy,
            init_snap->cols, init_snap->rows, width_, height_,
            Vec3{0.0f, 0.0f, 0.0f}, true, !pin_top_edge_, pin_top_edge_,
            stretch_compliance_, bend_compliance_, 0.0f
        );
        uint64_t gen = ++gpu_generation_;
        {
            std::lock_guard<std::mutex> lock(rt_mutex_);
            rt_init_snap_ = init_snap;
            rt_step_snap_.config = solver_->config();
            rt_step_snap_.elapsed_time = elapsed_time_;
            rt_step_snap_.colliders.clear();
        }
        rs->call_on_render_thread(Callable(this, "_rt_init_gpu").bind(gen));
    } else {
        sync_cpu_mesh_to_rendering_server();
    }
}

void XPBDCloth3D::teleport_reset() {
    if (!solver_ || gpu_active_) return;
    Transform3D gx = get_global_transform();
    if (has_skeleton_skinning_ && !skeleton_path_.is_empty()) {
        update_skinned_tethers();
        solver_->snap_to_skinned_targets();
    } else if (world_space_sim_) {
        auto& pts = solver_->particles();
        for (uint32_t i = 0; i < pts.count && i < particle_rest_pos_.size(); ++i) {
            Vec3 rp = particle_rest_pos_[i];
            Vector3 wp = gx.xform(Vector3(rp.x, rp.y, rp.z));
            pts.set_pos(i, {wp.x, wp.y, wp.z});
            pts.set_prev(i, {wp.x, wp.y, wp.z});
            pts.set_vel(i, {0, 0, 0});
        }
        update_world_space_pins();
        if (!solver_->skinned_tethers().empty()) {
            update_skinned_tethers();
            solver_->snap_to_skinned_targets();
        }
    }
    last_global_origin_ = gx.origin;
    has_last_origin_ = true;
    sync_cpu_mesh_to_rendering_server();
}

void XPBDCloth3D::update_world_space_pins() {
    if (!solver_ || !world_space_sim_) return;
    Transform3D gx = get_global_transform();
    for (uint32_t k = 0; k < static_cast<uint32_t>(local_pin_rest_positions_.size()); ++k) {
        const auto& kv = local_pin_rest_positions_[k];
        Vector3 wp = gx.xform(Vector3(kv.second.x, kv.second.y, kv.second.z));
        solver_->update_pin_target(k, {wp.x, wp.y, wp.z});
    }
}

void XPBDCloth3D::update_skinned_tethers() {
    if (!solver_ || solver_->skinned_tethers().empty()) return;

    Skeleton3D* skel = nullptr;
    if (has_skeleton_skinning_ && !skeleton_path_.is_empty()) {
        skel = Object::cast_to<Skeleton3D>(get_node_or_null(skeleton_path_));
    }

    Transform3D gx = get_global_transform();
    Transform3D inv_gx = gx.affine_inverse();

    if (skel) {
        const int bone_count = skel->get_bone_count();
        if (bone_count <= 0) return;

        Transform3D skel_xform = world_space_sim_
            ? skel->get_global_transform()
            : (inv_gx * skel->get_global_transform());

        bone_skin_matrices_.resize(static_cast<size_t>(bone_count));
        for (int b = 0; b < bone_count; ++b) {
            Transform3D global_pose = skel->get_bone_global_pose(b);
            Transform3D inv_rest = skel->get_bone_global_rest(b).affine_inverse();
            bone_skin_matrices_[b] = skel_xform * global_pose * inv_rest;
        }

        const uint32_t tcount = static_cast<uint32_t>(solver_->skinned_tethers().size());
        for (uint32_t k = 0; k < tcount; ++k) {
            uint32_t pid = solver_->skinned_tethers()[k].particle;
            const Vec3& rp = particle_rest_pos_[pid];
            const Vec3& rn = particle_rest_norm_[pid];
            Vector3 vpos(rp.x, rp.y, rp.z);
            Vector3 vnorm(rn.x, rn.y, rn.z);

            if (pid < particle_skin_weights_.size() && particle_skin_weights_[pid].valid) {
                const SkinWeight4& sw = particle_skin_weights_[pid];
                Vector3 skinned_p(0, 0, 0);
                Vector3 skinned_n(0, 0, 0);
                for (int j = 0; j < 4; ++j) {
                    float w = sw.weight[j];
                    if (w <= 0.0f) continue;
                    uint16_t bi = sw.bone[j];
                    if (bi < static_cast<uint16_t>(bone_count)) {
                        const Transform3D& m = bone_skin_matrices_[bi];
                        skinned_p += m.xform(vpos) * w;
                        skinned_n += m.basis.xform(vnorm) * w;
                    }
                }
                skinned_n = skinned_n.length_squared() > 1e-8f ? skinned_n.normalized() : Vector3(0, 0, 1);
                solver_->update_skinned_target(k, {skinned_p.x, skinned_p.y, skinned_p.z}, {skinned_n.x, skinned_n.y, skinned_n.z});
            } else {
                Vector3 wp = world_space_sim_ ? gx.xform(vpos) : vpos;
                Vector3 wn = world_space_sim_ ? gx.basis.xform(vnorm).normalized() : vnorm;
                solver_->update_skinned_target(k, {wp.x, wp.y, wp.z}, {wn.x, wn.y, wn.z});
            }
        }
    } else {
        // Non-rigged max-distance / backstop relative to moving node transform
        const uint32_t tcount = static_cast<uint32_t>(solver_->skinned_tethers().size());
        for (uint32_t k = 0; k < tcount; ++k) {
            uint32_t pid = solver_->skinned_tethers()[k].particle;
            const Vec3& rp = particle_rest_pos_[pid];
            const Vec3& rn = particle_rest_norm_[pid];
            Vector3 wp = world_space_sim_ ? gx.xform(Vector3(rp.x, rp.y, rp.z)) : Vector3(rp.x, rp.y, rp.z);
            Vector3 wn = world_space_sim_ ? gx.basis.xform(Vector3(rn.x, rn.y, rn.z)).normalized() : Vector3(rn.x, rn.y, rn.z);
            solver_->update_skinned_target(k, {wp.x, wp.y, wp.z}, {wn.x, wn.y, wn.z});
        }
    }
}

void XPBDCloth3D::create_rendering_server_mesh(
    const std::vector<Vec3>& render_verts,
    const std::vector<uint32_t>& render_indices,
    const std::vector<float>& uvs
) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || render_verts.empty() || render_indices.empty()) return;

    const uint32_t vcount = static_cast<uint32_t>(render_verts.size());

    PackedVector3Array verts;
    PackedVector3Array norms;
    PackedFloat32Array tangents;
    PackedVector2Array uv_arr;
    PackedInt32Array idx_arr;
    verts.resize(vcount);
    norms.resize(vcount);
    uv_arr.resize(vcount);
    idx_arr.resize(static_cast<int64_t>(render_indices.size()));

    if (enable_tangents_) {
        tangents.resize(static_cast<int64_t>(vcount) * 4);
    }

    for (uint32_t i = 0; i < vcount; ++i) {
        verts.set(i, Vector3(render_verts[i].x, render_verts[i].y, render_verts[i].z));
        norms.set(i, Vector3(0.0f, 0.0f, 1.0f));
        uv_arr.set(i, Vector2(uvs[i * 2], uvs[i * 2 + 1]));
        if (enable_tangents_) {
            tangents.set(i * 4 + 0, 1.0f);
            tangents.set(i * 4 + 1, 0.0f);
            tangents.set(i * 4 + 2, 0.0f);
            tangents.set(i * 4 + 3, 1.0f);
        }
    }
    for (size_t i = 0; i < render_indices.size(); ++i) {
        idx_arr.set(static_cast<int64_t>(i), static_cast<int32_t>(render_indices[i]));
    }

    Array arrays;
    arrays.resize(RenderingServer::ARRAY_MAX);
    arrays[RenderingServer::ARRAY_VERTEX] = verts;
    arrays[RenderingServer::ARRAY_NORMAL] = norms;
    if (enable_tangents_) {
        arrays[RenderingServer::ARRAY_TANGENT] = tangents;
    }
    arrays[RenderingServer::ARRAY_TEX_UV] = uv_arr;
    arrays[RenderingServer::ARRAY_INDEX] = idx_arr;

    mesh_rid_ = rs->mesh_create();
    rs->mesh_add_surface_from_arrays(
        mesh_rid_,
        RenderingServer::PRIMITIVE_TRIANGLES,
        arrays,
        Array(),
        Dictionary(),
        RenderingServer::ARRAY_FLAG_USE_DYNAMIC_UPDATE
    );

    Dictionary surf = rs->mesh_get_surface(mesh_rid_, 0);
    int64_t fmt = surf["format"];
    vertex_bytes_ = surf["vertex_data"];
    index_bytes_ = surf["index_data"];

    vertex_layout_.vertex_count = vcount;
    vertex_layout_.vertex_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_vertex_stride(fmt, vcount));
    vertex_layout_.normal_tangent_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_normal_tangent_stride(fmt, vcount));
    vertex_layout_.pos_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_VERTEX));
    vertex_layout_.normal_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_NORMAL));
    vertex_layout_.total_vertex_bytes = static_cast<uint32_t>(vertex_bytes_.size());
    vertex_layout_.normal_is_octahedral_u16 = (vertex_layout_.normal_tangent_stride == 4 || vertex_layout_.normal_tangent_stride == 8);
    vertex_layout_.has_tangents = enable_tangents_ && ((fmt & RenderingServer::ARRAY_FORMAT_TANGENT) != 0);
    index_is_16bit_ = (rs->mesh_surface_get_format_index_stride(fmt, vcount) == 2);

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        mat->set_albedo(Color(0.22f, 0.56f, 0.85f, 1.0f));
        mat->set_roughness(0.75f);
        material_ = mat;
    }
    rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    rs->mesh_set_custom_aabb(mesh_rid_, godot::AABB(Vector3(-25.0f, -25.0f, -25.0f), Vector3(50.0f, 50.0f, 50.0f)));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, mesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, world_space_sim_ ? Transform3D() : get_global_transform());
}

void XPBDCloth3D::_rt_init_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    std::shared_ptr<GpuInitSnapshot> snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_init_snap_;
    }
    if (!snap || !snap->solver_copy) return;
    if (gpu_compute_.initialize_on_render_thread(snap->cols, snap->rows, *snap->solver_copy, resolve_shader_dir())) {
        if (pos_tex_rd_.is_valid()) pos_tex_rd_->set_texture_rd_rid(gpu_compute_.position_texture_rd());
        if (norm_tex_rd_.is_valid()) norm_tex_rd_->set_texture_rd_rid(gpu_compute_.normal_texture_rd());
    } else {
        gpu_active_ = false;
    }
}

void XPBDCloth3D::_rt_step_gpu(uint64_t gen, float dt) {
    if (gen != gpu_generation_.load(std::memory_order_acquire) || !gpu_compute_.is_initialized()) return;
    GpuStepSnapshot snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_step_snap_;
    }
    gpu_compute_.step_on_render_thread(dt, snap.elapsed_time, snap.config, snap.colliders);
}

void XPBDCloth3D::_rt_cleanup_gpu() {
    if (pos_tex_rd_.is_valid()) pos_tex_rd_->set_texture_rd_rid(RID());
    if (norm_tex_rd_.is_valid()) norm_tex_rd_->set_texture_rd_rid(RID());
    gpu_compute_.cleanup_on_render_thread();
}

void XPBDCloth3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    elapsed_time_ += static_cast<float>(delta);
    Transform3D gx = get_global_transform();

    // 1. Automatic Teleport Detection (prevents cross-map cape stretching on character respawn!)
    if (world_space_sim_ && !gpu_active_) {
        if (has_last_origin_) {
            Vector3 jump = gx.origin - last_global_origin_;
            if (jump.length() > teleport_threshold_) {
                solver_->teleport_offset({jump.x, jump.y, jump.z});
            }
        }
        last_global_origin_ = gx.origin;
        has_last_origin_ = true;
    }

    // 2. Steam Deck Multi-NPC Camera-Distance LOD & Freeze
    lod_level_ = 0;
    if (Viewport* vp = get_viewport()) {
        if (Camera3D* cam = vp->get_camera_3d()) {
            float cam_dist = cam->get_global_position().distance_to(gx.origin);
            if (cam_dist > lod_freeze_distance_) {
                lod_level_ = 2;
                return; // Zero CPU & zero GPU buffer traffic when distant!
            } else if (cam_dist > lod_medium_distance_) {
                lod_level_ = 1;
            }
        }
    }
    solver_->config().substeps = (lod_level_ == 1) ? std::max(2u, base_substeps_ / 2u) : base_substeps_;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, world_space_sim_ ? Transform3D() : gx);
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    if (world_space_sim_) {
        update_world_space_pins();
        update_skinned_tethers();
        if (world) {
            Vector3 g = world->get_gravity();
            Vector3 w = world->get_wind();
            solver_->config().gravity = {g.x, g.y, g.z};
            solver_->config().wind_velocity = {w.x, w.y, w.z};
            cached_local_colliders_ = world->colliders();
        } else {
            cached_local_colliders_.clear();
        }
    } else {
        update_skinned_tethers();
        Transform3D inv_xform = gx.affine_inverse();
        if (world) {
            Vector3 g = inv_xform.basis.xform(world->get_gravity());
            Vector3 w = inv_xform.basis.xform(world->get_wind());
            solver_->config().gravity = {g.x, g.y, g.z};
            solver_->config().wind_velocity = {w.x, w.y, w.z};
            XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), cached_local_colliders_);
        } else {
            cached_local_colliders_.clear();
        }
    }

    if (gpu_active_) {
        if (rs) {
            {
                std::lock_guard<std::mutex> lock(rt_mutex_);
                rt_step_snap_.config = solver_->config();
                rt_step_snap_.elapsed_time = elapsed_time_;
                rt_step_snap_.colliders = cached_local_colliders_;
            }
            rs->call_on_render_thread(
                Callable(this, "_rt_step_gpu").bind(gpu_generation_.load(std::memory_order_acquire), static_cast<float>(delta))
            );
        }
        return;
    }

    solver_->set_colliders(cached_local_colliders_);
    solver_->step(static_cast<float>(delta));
    if (world) {
        world->report_node_step_ms(solver_->stats().total_ms);
        world->apply_collider_feedback(
            world_space_sim_ ? Transform3D() : gx,
            solver_->collider_feedback()
        );
    }
    sync_cpu_mesh_to_rendering_server();
}

void XPBDCloth3D::sync_cpu_mesh_to_rendering_server() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !mesh_rid_.is_valid() || !solver_ || vertex_bytes_.is_empty()) return;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    JobSystem* jobs = world ? world->job_system() : nullptr;

    if (vertex_layout_.has_tangents && !particle_uvs_.empty()) {
        compute_smooth_normals_and_tangents(
            solver_->particles(),
            solver_->triangles(),
            solver_->triangle_active(),
            particle_uvs_,
            norm_x_, norm_y_, norm_z_,
            tang_x_, tang_y_, tang_z_, tang_sign_,
            jobs
        );
        pack_rendering_server_vertex_buffer_mapped(
            solver_->particles(),
            norm_x_, norm_y_, norm_z_,
            render_to_particle_,
            vertex_layout_,
            vertex_bytes_.ptrw(),
            jobs,
            &tang_x_, &tang_y_, &tang_z_, &tang_sign_
        );
    } else {
        compute_smooth_normals(
            solver_->particles(),
            solver_->triangles(),
            solver_->triangle_active(),
            norm_x_, norm_y_, norm_z_,
            jobs
        );
        pack_rendering_server_vertex_buffer_mapped(
            solver_->particles(),
            norm_x_, norm_y_, norm_z_,
            render_to_particle_,
            vertex_layout_,
            vertex_bytes_.ptrw(),
            jobs
        );
    }

    rs->mesh_surface_update_vertex_region(mesh_rid_, 0, 0, vertex_bytes_);

    if (solver_->consume_topology_dirty() && !index_bytes_.is_empty()) {
        pack_active_index_buffer(
            render_indices_,
            solver_->triangle_active(),
            index_is_16bit_,
            index_bytes_.ptrw()
        );
        rs->mesh_surface_update_index_region(mesh_rid_, 0, 0, index_bytes_);
    }
}

int XPBDCloth3D::tear_in_sphere(const Vector3& world_center, float radius) {
    if (!solver_ || gpu_active_) return 0;
    Vector3 p = world_space_sim_ ? world_center : get_global_transform().affine_inverse().xform(world_center);
    return static_cast<int>(solver_->tear_constraints_in_sphere({p.x, p.y, p.z}, radius));
}

int XPBDCloth3D::tear_along_segment(const Vector3& world_a, const Vector3& world_b, float radius) {
    if (!solver_ || gpu_active_) return 0;
    Transform3D inv = get_global_transform().affine_inverse();
    Vector3 a = world_space_sim_ ? world_a : inv.xform(world_a);
    Vector3 b = world_space_sim_ ? world_b : inv.xform(world_b);
    return static_cast<int>(solver_->tear_constraints_along_segment({a.x, a.y, a.z}, {b.x, b.y, b.z}, radius));
}

void XPBDCloth3D::apply_impulse(const Vector3& world_center, float radius, float strength) {
    if (!solver_ || gpu_active_) return;
    Vector3 p = world_space_sim_ ? world_center : get_global_transform().affine_inverse().xform(world_center);
    solver_->apply_radial_impulse({p.x, p.y, p.z}, radius, strength);
}

Dictionary XPBDCloth3D::get_stats() const {
    Dictionary d;
    d["backend"] = gpu_active_
        ? "GPU Compute (Texture2DRD)"
        : (has_skeleton_skinning_ ? "CPU Skinned Skeleton3D" : (source_mesh_.is_valid() ? "CPU Imported ArrayMesh" : "CPU Multi-Threaded"));
    d["cols"] = cols_;
    d["rows"] = rows_;
    d["world_space"] = world_space_sim_;
    d["has_tangents"] = vertex_layout_.has_tangents;
    d["lod_level"] = lod_level_;
    if (solver_) {
        const auto& s = solver_->stats();
        d["particles"] = s.active_particles;
        d["constraints"] = s.active_constraints;
        d["skinned_tethers"] = static_cast<int>(solver_->skinned_tethers().size());
        d["broken_constraints"] = s.broken_constraints;
        d["sanitized_nans"] = s.sanitized_nan_count;
        d["total_ms"] = s.total_ms;
    }
    return d;
}

void XPBDCloth3D::free_rendering_resources() {
    gpu_generation_.fetch_add(1, std::memory_order_acq_rel);
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && gpu_active_) {
        rs->call_on_render_thread(Callable(this, "_rt_cleanup_gpu"));
    }
    gpu_active_ = false;
    if (rs) {
        if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
        if (mesh_rid_.is_valid()) { rs->free_rid(mesh_rid_); mesh_rid_ = RID(); }
    }
    pos_tex_rd_.unref();
    norm_tex_rd_.unref();
    gpu_shader_mat_.unref();
}

void XPBDCloth3D::_bind_methods() {
    BIND_ENUM_CONSTANT(BACKEND_CPU_RENDERING_SERVER);
    BIND_ENUM_CONSTANT(BACKEND_GPU_COMPUTE);

    ClassDB::bind_method(D_METHOD("_rt_init_gpu", "gen"), &XPBDCloth3D::_rt_init_gpu);
    ClassDB::bind_method(D_METHOD("_rt_step_gpu", "gen", "dt"), &XPBDCloth3D::_rt_step_gpu);
    ClassDB::bind_method(D_METHOD("_rt_cleanup_gpu"), &XPBDCloth3D::_rt_cleanup_gpu);

    ClassDB::bind_method(D_METHOD("rebuild_cloth"), &XPBDCloth3D::rebuild_cloth);
    ClassDB::bind_method(D_METHOD("teleport_reset"), &XPBDCloth3D::teleport_reset);
    ClassDB::bind_method(D_METHOD("tear_in_sphere", "world_center", "radius"), &XPBDCloth3D::tear_in_sphere);
    ClassDB::bind_method(D_METHOD("tear_along_segment", "world_a", "world_b", "radius"), &XPBDCloth3D::tear_along_segment);
    ClassDB::bind_method(D_METHOD("apply_impulse", "world_center", "radius", "strength"), &XPBDCloth3D::apply_impulse);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDCloth3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_backend", "mode"), &XPBDCloth3D::set_backend);
    ClassDB::bind_method(D_METHOD("get_backend"), &XPBDCloth3D::get_backend);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "CPU_RenderingServer,GPU_Compute"),
                 "set_backend", "get_backend");

    ClassDB::bind_method(D_METHOD("set_source_mesh", "mesh"), &XPBDCloth3D::set_source_mesh);
    ClassDB::bind_method(D_METHOD("get_source_mesh"), &XPBDCloth3D::get_source_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "source_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_source_mesh", "get_source_mesh");

    ClassDB::bind_method(D_METHOD("set_skeleton_path", "path"), &XPBDCloth3D::set_skeleton_path);
    ClassDB::bind_method(D_METHOD("get_skeleton_path"), &XPBDCloth3D::get_skeleton_path);
    ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "skeleton_path", PROPERTY_HINT_NODE_PATH_VALID_TYPES, "Skeleton3D"),
                 "set_skeleton_path", "get_skeleton_path");

    ClassDB::bind_method(D_METHOD("set_max_distance_scale", "scale"), &XPBDCloth3D::set_max_distance_scale);
    ClassDB::bind_method(D_METHOD("get_max_distance_scale"), &XPBDCloth3D::get_max_distance_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "max_distance_scale", PROPERTY_HINT_RANGE, "0.0,3.0,0.01"),
                 "set_max_distance_scale", "get_max_distance_scale");

    ClassDB::bind_method(D_METHOD("set_backstop_radius", "radius"), &XPBDCloth3D::set_backstop_radius);
    ClassDB::bind_method(D_METHOD("get_backstop_radius"), &XPBDCloth3D::get_backstop_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "backstop_radius", PROPERTY_HINT_RANGE, "0.0,0.5,0.005"),
                 "set_backstop_radius", "get_backstop_radius");

    ClassDB::bind_method(D_METHOD("set_backstop_offset", "offset"), &XPBDCloth3D::set_backstop_offset);
    ClassDB::bind_method(D_METHOD("get_backstop_offset"), &XPBDCloth3D::get_backstop_offset);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "backstop_offset", PROPERTY_HINT_RANGE, "0.0,0.3,0.005"),
                 "set_backstop_offset", "get_backstop_offset");

    ClassDB::bind_method(D_METHOD("set_auto_pin_top_band", "ratio"), &XPBDCloth3D::set_auto_pin_top_band);
    ClassDB::bind_method(D_METHOD("get_auto_pin_top_band"), &XPBDCloth3D::get_auto_pin_top_band);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "auto_pin_top_band", PROPERTY_HINT_RANGE, "0.0,0.5,0.01"),
                 "set_auto_pin_top_band", "get_auto_pin_top_band");

    ClassDB::bind_method(D_METHOD("set_world_space_simulation", "enabled"), &XPBDCloth3D::set_world_space_simulation);
    ClassDB::bind_method(D_METHOD("get_world_space_simulation"), &XPBDCloth3D::get_world_space_simulation);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "world_space_simulation"),
                 "set_world_space_simulation", "get_world_space_simulation");

    ClassDB::bind_method(D_METHOD("set_enable_tangents", "enabled"), &XPBDCloth3D::set_enable_tangents);
    ClassDB::bind_method(D_METHOD("get_enable_tangents"), &XPBDCloth3D::get_enable_tangents);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_tangents"),
                 "set_enable_tangents", "get_enable_tangents");

    ClassDB::bind_method(D_METHOD("set_teleport_threshold", "dist"), &XPBDCloth3D::set_teleport_threshold);
    ClassDB::bind_method(D_METHOD("get_teleport_threshold"), &XPBDCloth3D::get_teleport_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "teleport_threshold", PROPERTY_HINT_RANGE, "0.2,20.0,0.1"),
                 "set_teleport_threshold", "get_teleport_threshold");

    ClassDB::bind_method(D_METHOD("set_lod_medium_distance", "dist"), &XPBDCloth3D::set_lod_medium_distance);
    ClassDB::bind_method(D_METHOD("get_lod_medium_distance"), &XPBDCloth3D::get_lod_medium_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lod_medium_distance", PROPERTY_HINT_RANGE, "2.0,100.0,1.0"),
                 "set_lod_medium_distance", "get_lod_medium_distance");

    ClassDB::bind_method(D_METHOD("set_lod_freeze_distance", "dist"), &XPBDCloth3D::set_lod_freeze_distance);
    ClassDB::bind_method(D_METHOD("get_lod_freeze_distance"), &XPBDCloth3D::get_lod_freeze_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lod_freeze_distance", PROPERTY_HINT_RANGE, "5.0,200.0,1.0"),
                 "set_lod_freeze_distance", "get_lod_freeze_distance");

    ClassDB::bind_method(D_METHOD("set_cols", "cols"), &XPBDCloth3D::set_cols);
    ClassDB::bind_method(D_METHOD("get_cols"), &XPBDCloth3D::get_cols);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "cols", PROPERTY_HINT_RANGE, "4,256,1"), "set_cols", "get_cols");

    ClassDB::bind_method(D_METHOD("set_rows", "rows"), &XPBDCloth3D::set_rows);
    ClassDB::bind_method(D_METHOD("get_rows"), &XPBDCloth3D::get_rows);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "rows", PROPERTY_HINT_RANGE, "4,256,1"), "set_rows", "get_rows");

    ClassDB::bind_method(D_METHOD("set_cloth_size", "size"), &XPBDCloth3D::set_cloth_size);
    ClassDB::bind_method(D_METHOD("get_cloth_size"), &XPBDCloth3D::get_cloth_size);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR2, "cloth_size"), "set_cloth_size", "get_cloth_size");

    ClassDB::bind_method(D_METHOD("set_stretch_compliance", "val"), &XPBDCloth3D::set_stretch_compliance);
    ClassDB::bind_method(D_METHOD("get_stretch_compliance"), &XPBDCloth3D::get_stretch_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stretch_compliance", PROPERTY_HINT_RANGE, "0.0,0.1,0.0001"),
                 "set_stretch_compliance", "get_stretch_compliance");

    ClassDB::bind_method(D_METHOD("set_bend_compliance", "val"), &XPBDCloth3D::set_bend_compliance);
    ClassDB::bind_method(D_METHOD("get_bend_compliance"), &XPBDCloth3D::get_bend_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "bend_compliance", PROPERTY_HINT_RANGE, "0.0,1.0,0.001"),
                 "set_bend_compliance", "get_bend_compliance");

    ClassDB::bind_method(D_METHOD("set_tearing_enabled", "enabled"), &XPBDCloth3D::set_tearing_enabled);
    ClassDB::bind_method(D_METHOD("get_tearing_enabled"), &XPBDCloth3D::get_tearing_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "tearing_enabled"), "set_tearing_enabled", "get_tearing_enabled");

    ClassDB::bind_method(D_METHOD("set_break_strain", "strain"), &XPBDCloth3D::set_break_strain);
    ClassDB::bind_method(D_METHOD("get_break_strain"), &XPBDCloth3D::get_break_strain);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "break_strain", PROPERTY_HINT_RANGE, "0.05,5.0,0.05"),
                 "set_break_strain", "get_break_strain");

    ClassDB::bind_method(D_METHOD("set_pin_top_edge", "pin"), &XPBDCloth3D::set_pin_top_edge);
    ClassDB::bind_method(D_METHOD("get_pin_top_edge"), &XPBDCloth3D::get_pin_top_edge);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "pin_top_edge"), "set_pin_top_edge", "get_pin_top_edge");

    ClassDB::bind_method(D_METHOD("set_material", "material"), &XPBDCloth3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDCloth3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"),
                 "set_material", "get_material");
}

} // namespace xpbd
