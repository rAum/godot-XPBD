#include "xpbd_cloth_node.hpp"
#include "xpbd_world.hpp"
#include "../core/mesh_generators.hpp"

#include <godot_cpp/classes/box_shape3d.hpp>
#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/capsule_shape3d.hpp>
#include <godot_cpp/classes/collision_shape3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/shape3d.hpp>
#include <godot_cpp/classes/sphere_shape3d.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/texture2d.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/classes/world_boundary_shape3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <algorithm>
#include <cmath>

using namespace godot;

namespace xpbd {

namespace {

inline void pack_transform_3x4(const Transform3D& m, float* dst12) {
    dst12[0] = m.basis[0][0]; dst12[1] = m.basis[0][1]; dst12[2]  = m.basis[0][2]; dst12[3]  = m.origin.x;
    dst12[4] = m.basis[1][0]; dst12[5] = m.basis[1][1]; dst12[6]  = m.basis[1][2]; dst12[7]  = m.origin.y;
    dst12[8] = m.basis[2][0]; dst12[9] = m.basis[2][1]; dst12[10] = m.basis[2][2]; dst12[11] = m.origin.z;
}

inline Vector4 texture_channel_mask(BaseMaterial3D::TextureChannel ch) {
    switch (ch) {
        case BaseMaterial3D::TEXTURE_CHANNEL_RED:       return Vector4(1.0f, 0.0f, 0.0f, 0.0f);
        case BaseMaterial3D::TEXTURE_CHANNEL_GREEN:     return Vector4(0.0f, 1.0f, 0.0f, 0.0f);
        case BaseMaterial3D::TEXTURE_CHANNEL_BLUE:      return Vector4(0.0f, 0.0f, 1.0f, 0.0f);
        case BaseMaterial3D::TEXTURE_CHANNEL_ALPHA:     return Vector4(0.0f, 0.0f, 0.0f, 1.0f);
        case BaseMaterial3D::TEXTURE_CHANNEL_GRAYSCALE: return Vector4(0.333333f, 0.333333f, 0.333333f, 0.0f);
    }
    return Vector4(1.0f, 0.0f, 0.0f, 0.0f);
}

} // namespace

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
    if (!rs || !mesh_rid_.is_valid()) return;

    if (gpu_active_) {
        configure_gpu_material(gpu_tex_w_, gpu_tex_h_, gpu_using_uv2_);
    } else if (material_.is_valid()) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }
}

String XPBDCloth3D::resolve_shader_dir() {
    if (FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_cloth_predict.glsl")) {
        return "res://addons/xpbd_physics/shaders";
    }
    return "res://shaders";
}

void XPBDCloth3D::add_panel_join(int particle_a, int particle_b, float compliance) {
    if (!solver_ || particle_a < 0 || particle_b < 0 || particle_a == particle_b) return;
    uint32_t a = static_cast<uint32_t>(particle_a);
    uint32_t b = static_cast<uint32_t>(particle_b);
    if (a >= solver_->particles().count || b >= solver_->particles().count) return;
    float rest_len = (solver_->particles().get_pos(a) - solver_->particles().get_pos(b)).length();
    solver_->add_distance_constraint(a, b, std::max(0.0f, compliance), 0.0f, std::max(rest_len, 1e-4f));
    solver_->build_color_batches();
    panel_join_count_++;
}

int XPBDCloth3D::add_bone_capsule_collider(
    const StringName& bone_name,
    const Vector3& local_a,
    const Vector3& local_b,
    float radius,
    float friction
) {
    BoneColliderEntry e;
    e.bone_name = bone_name;
    e.type = ColliderType::CAPSULE;
    e.local_a = local_a;
    e.local_b = local_b;
    e.radius = std::max(0.005f, radius);
    e.friction = std::clamp(friction, 0.0f, 1.0f);
    bone_colliders_.push_back(e);
    rest_clearance_captured_ = false;
    return static_cast<int>(bone_colliders_.size() - 1);
}

int XPBDCloth3D::add_bone_sphere_collider(
    const StringName& bone_name,
    const Vector3& local_center,
    float radius,
    float friction
) {
    BoneColliderEntry e;
    e.bone_name = bone_name;
    e.type = ColliderType::SPHERE;
    e.local_a = local_center;
    e.radius = std::max(0.005f, radius);
    e.friction = std::clamp(friction, 0.0f, 1.0f);
    bone_colliders_.push_back(e);
    rest_clearance_captured_ = false;
    return static_cast<int>(bone_colliders_.size() - 1);
}

void XPBDCloth3D::clear_bone_colliders() {
    bone_colliders_.clear();
    rest_clearance_captured_ = false;
}

int XPBDCloth3D::add_bone_ellipsoid_collider(
    const StringName& bone_name,
    const Vector3& local_center,
    const Vector3& radii,
    const Quaternion& local_rot,
    float friction,
    float strength
) {
    BoneColliderEntry e;
    e.bone_name = bone_name;
    e.type = ColliderType::ELLIPSOID;
    e.local_a = local_center;
    e.local_b = Vector3(
        std::max(0.005f, std::abs(radii.x)),
        std::max(0.005f, std::abs(radii.y)),
        std::max(0.005f, std::abs(radii.z))
    );
    e.local_rot = local_rot.normalized();
    e.radius = std::max({e.local_b.x, e.local_b.y, e.local_b.z});
    e.friction = std::clamp(friction, 0.0f, 1.0f);
    e.strength = std::clamp(strength, 0.0f, 1.0f);
    bone_colliders_.push_back(e);
    rest_clearance_captured_ = false;
    return static_cast<int>(bone_colliders_.size() - 1);
}

void XPBDCloth3D::set_bone_collider_strength(int index, float strength) {
    if (index < 0 || static_cast<size_t>(index) >= bone_colliders_.size()) return;
    bone_colliders_[static_cast<size_t>(index)].strength = std::clamp(strength, 0.0f, 1.0f);
}

void XPBDCloth3D::set_pin_strength(float strength) {
    pin_strength_ = std::clamp(strength, 0.0f, 1.0f);
    if (solver_) {
        solver_->set_pin_strength(pin_strength_);
    }
}

void XPBDCloth3D::set_particle_pin_strength(int index, float strength) {
    if (!solver_ || index < 0) return;
    const uint32_t idx = static_cast<uint32_t>(index);
    if (idx >= solver_->particles().count) return;
    solver_->set_particle_pin_strength(idx, strength);
    if (gpu_active_) {
        pending_gpu_pin_strength_upload_ = true;
        gpu_pin_dirty_min_ = std::min(gpu_pin_dirty_min_, idx);
        gpu_pin_dirty_max_ = std::max(gpu_pin_dirty_max_, idx);
    }
}

float XPBDCloth3D::get_particle_pin_strength(int index) const {
    if (!solver_ || index < 0) return pin_strength_;
    return solver_->get_particle_pin_strength(static_cast<uint32_t>(index));
}

void XPBDCloth3D::set_custom_gpu_shader(const Ref<Shader>& shader) {
    custom_gpu_shader_ = shader;
    if (gpu_active_) {
        sync_gpu_material_parameters();
    }
}

int XPBDCloth3D::get_welded_particle_count() const {
    return solver_ ? static_cast<int>(solver_->particles().count) : 0;
}

void XPBDCloth3D::capture_rest_collider_clearance(float extra_margin) {
    if (!solver_) return;
    std::vector<Collider> cols;
    collect_cloth_colliders(1.0f / 60.0f, cols);
    if (use_tethers_) {
        update_skinned_tethers();
        // Temporarily align solver particle positions to current skinned targets when measuring rest clearance
        auto& pts = solver_->particles();
        std::vector<Vec3> saved(pts.count);
        for (uint32_t i = 0; i < pts.count; ++i) saved[i] = pts.get_pos(i);
        for (const auto& t : solver_->skinned_tethers()) {
            if (t.particle < pts.count) pts.set_pos(t.particle, t.target_pos);
        }
        solver_->capture_rest_collider_clearance(cols, extra_margin);
        for (uint32_t i = 0; i < pts.count; ++i) pts.set_pos(i, saved[i]);
    } else {
        solver_->capture_rest_collider_clearance(cols, extra_margin);
    }
    rest_clearance_captured_ = !cols.empty();
    if (gpu_active_) {
        pending_gpu_clearance_upload_ = true;
    }
}

void XPBDCloth3D::set_distance_fade_mode(int mode) {
    distance_fade_mode_ = std::clamp(mode, -1, 3);
    if (gpu_active_) sync_gpu_material_parameters();
}

void XPBDCloth3D::set_distance_fade_min_distance(float d) {
    distance_fade_min_distance_ = std::max(0.0f, d);
    if (gpu_active_) sync_gpu_material_parameters();
}

void XPBDCloth3D::set_distance_fade_max_distance(float d) {
    distance_fade_max_distance_ = std::max(0.0f, d);
    if (gpu_active_) sync_gpu_material_parameters();
}

void XPBDCloth3D::sync_gpu_material_parameters() {
    if (!gpu_active_) return;
    configure_gpu_material(gpu_tex_w_, gpu_tex_h_, gpu_using_uv2_);
}

void XPBDCloth3D::configure_gpu_material(uint32_t tex_w, uint32_t tex_h, bool use_uv2) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !mesh_rid_.is_valid()) return;

    // If the user explicitly passed a custom ShaderMaterial, bind our Texture2DRD + distance-fade uniforms onto it directly!
    if (auto* custom_sm = Object::cast_to<ShaderMaterial>(material_.ptr())) {
        custom_sm->set_shader_parameter("pos_tex", pos_tex_rd_);
        custom_sm->set_shader_parameter("norm_tex", norm_tex_rd_);
        custom_sm->set_shader_parameter("grid_dims", Vector2i(static_cast<int>(tex_w), static_cast<int>(tex_h)));
        custom_sm->set_shader_parameter("use_uv2_lookup", use_uv2);
        custom_sm->set_shader_parameter("use_object_world_pos", world_space_sim_);
        custom_sm->set_shader_parameter("object_world_pos", get_global_position());
        if (distance_fade_mode_ >= 0) {
            custom_sm->set_shader_parameter("distance_fade_mode", distance_fade_mode_);
            custom_sm->set_shader_parameter("distance_fade_min", distance_fade_min_distance_);
            custom_sm->set_shader_parameter("distance_fade_max", distance_fade_max_distance_);
        }
        rs->mesh_surface_set_material(mesh_rid_, 0, custom_sm->get_rid());
        return;
    }

    auto* smat = Object::cast_to<StandardMaterial3D>(material_.ptr());

    int eff_fade_mode = 0;
    float eff_fade_min = distance_fade_min_distance_;
    float eff_fade_max = distance_fade_max_distance_;
    if (distance_fade_mode_ >= 0) {
        eff_fade_mode = distance_fade_mode_;
    } else if (smat) {
        eff_fade_mode = static_cast<int>(smat->get_distance_fade());
        eff_fade_min = smat->get_distance_fade_min_distance();
        eff_fade_max = smat->get_distance_fade_max_distance();
    }

    bool need_alpha_shader = (eff_fade_mode == static_cast<int>(BaseMaterial3D::DISTANCE_FADE_PIXEL_ALPHA));
    if (smat) {
        auto tr = smat->get_transparency();
        if (tr == BaseMaterial3D::TRANSPARENCY_ALPHA || tr == BaseMaterial3D::TRANSPARENCY_ALPHA_DEPTH_PRE_PASS) {
            need_alpha_shader = true;
        }
    }

    Ref<Shader> shader;
    if (custom_gpu_shader_.is_valid()) {
        // Shader inversion escape hatch: game provides its own Shader while keeping automatic PBR forwarding!
        shader = custom_gpu_shader_;
    } else {
        String sdir = resolve_shader_dir();
        String shader_file = need_alpha_shader
            ? "xpbd_gpu_cloth_surface_alpha.gdshader"
            : "xpbd_gpu_cloth_surface.gdshader";
        shader = ResourceLoader::get_singleton()->load(sdir.path_join(shader_file));
        if (!shader.is_valid() && need_alpha_shader) {
            // Fallback to opaque shader (dither distance fade) if alpha shader isn't present
            shader = ResourceLoader::get_singleton()->load(sdir.path_join("xpbd_gpu_cloth_surface.gdshader"));
            need_alpha_shader = false;
        }
    }
    if (!shader.is_valid()) return;

    if (gpu_shader_mat_.is_null()) {
        gpu_shader_mat_.instantiate();
    }
    if (gpu_shader_mat_->get_shader() != shader) {
        gpu_shader_mat_->set_shader(shader);
    }
    gpu_shader_uses_alpha_ = need_alpha_shader;

    gpu_shader_mat_->set_shader_parameter("pos_tex", pos_tex_rd_);
    gpu_shader_mat_->set_shader_parameter("norm_tex", norm_tex_rd_);
    gpu_shader_mat_->set_shader_parameter("grid_dims", Vector2i(static_cast<int>(tex_w), static_cast<int>(tex_h)));
    gpu_shader_mat_->set_shader_parameter("use_uv2_lookup", use_uv2);

    gpu_shader_mat_->set_shader_parameter("distance_fade_mode", eff_fade_mode);
    gpu_shader_mat_->set_shader_parameter("distance_fade_min", eff_fade_min);
    gpu_shader_mat_->set_shader_parameter("distance_fade_max", eff_fade_max);
    gpu_shader_mat_->set_shader_parameter("use_object_world_pos", world_space_sim_);
    gpu_shader_mat_->set_shader_parameter("object_world_pos", get_global_position());
    cached_gpu_fade_mode_ = eff_fade_mode;
    cached_gpu_fade_min_ = eff_fade_min;
    cached_gpu_fade_max_ = eff_fade_max;

    // Automatically forward artist PBR properties from StandardMaterial3D (GLTF skirt/coat textures!)
    if (smat) {
        gpu_shader_mat_->set_shader_parameter("albedo_color", smat->get_albedo());
        gpu_shader_mat_->set_shader_parameter("roughness_val", smat->get_roughness());
        gpu_shader_mat_->set_shader_parameter("metallic_val", smat->get_metallic());
        gpu_shader_mat_->set_shader_parameter("specular_val", smat->get_specular());
        gpu_shader_mat_->set_shader_parameter("procedural_weave", false);

        Vector3 uv_sc = smat->get_uv1_scale();
        Vector3 uv_off = smat->get_uv1_offset();
        gpu_shader_mat_->set_shader_parameter("uv1_scale", Vector2(uv_sc.x, uv_sc.y));
        gpu_shader_mat_->set_shader_parameter("uv1_offset", Vector2(uv_off.x, uv_off.y));

        bool use_scissor = (smat->get_transparency() == BaseMaterial3D::TRANSPARENCY_ALPHA_SCISSOR);
        gpu_shader_mat_->set_shader_parameter("use_alpha_scissor", use_scissor);
        gpu_shader_mat_->set_shader_parameter("alpha_scissor_threshold", smat->get_alpha_scissor_threshold());

        Ref<Texture2D> atex = smat->get_texture(BaseMaterial3D::TEXTURE_ALBEDO);
        gpu_shader_mat_->set_shader_parameter("use_albedo_tex", atex.is_valid());
        if (atex.is_valid()) {
            gpu_shader_mat_->set_shader_parameter("albedo_tex", atex);
        }

        Ref<Texture2D> rtex = smat->get_texture(BaseMaterial3D::TEXTURE_ROUGHNESS);
        gpu_shader_mat_->set_shader_parameter("use_roughness_tex", rtex.is_valid());
        if (rtex.is_valid()) {
            gpu_shader_mat_->set_shader_parameter("roughness_tex", rtex);
            gpu_shader_mat_->set_shader_parameter("roughness_channel", texture_channel_mask(smat->get_roughness_texture_channel()));
        }

        Ref<Texture2D> mtex = smat->get_texture(BaseMaterial3D::TEXTURE_METALLIC);
        gpu_shader_mat_->set_shader_parameter("use_metallic_tex", mtex.is_valid());
        if (mtex.is_valid()) {
            gpu_shader_mat_->set_shader_parameter("metallic_tex", mtex);
            gpu_shader_mat_->set_shader_parameter("metallic_channel", texture_channel_mask(smat->get_metallic_texture_channel()));
        }

        Ref<Texture2D> ntex = smat->get_texture(BaseMaterial3D::TEXTURE_NORMAL);
        bool use_n = smat->get_feature(BaseMaterial3D::FEATURE_NORMAL_MAPPING) && ntex.is_valid();
        gpu_shader_mat_->set_shader_parameter("use_normal_map", use_n);
        if (use_n) {
            gpu_shader_mat_->set_shader_parameter("normal_map_tex", ntex);
            gpu_shader_mat_->set_shader_parameter("normal_scale", smat->get_normal_scale());
        }

        Ref<Texture2D> aotex = smat->get_texture(BaseMaterial3D::TEXTURE_AMBIENT_OCCLUSION);
        bool use_ao = smat->get_feature(BaseMaterial3D::FEATURE_AMBIENT_OCCLUSION) && aotex.is_valid();
        gpu_shader_mat_->set_shader_parameter("use_ao_tex", use_ao);
        if (use_ao) {
            gpu_shader_mat_->set_shader_parameter("ao_tex", aotex);
            gpu_shader_mat_->set_shader_parameter("ao_channel", texture_channel_mask(smat->get_ao_texture_channel()));
            gpu_shader_mat_->set_shader_parameter("ao_light_affect", smat->get_ao_light_affect());
        }

        bool use_rim = smat->get_feature(BaseMaterial3D::FEATURE_RIM);
        gpu_shader_mat_->set_shader_parameter("use_rim", use_rim);
        if (use_rim) {
            gpu_shader_mat_->set_shader_parameter("rim_val", smat->get_rim());
            gpu_shader_mat_->set_shader_parameter("rim_tint", smat->get_rim_tint());
            Ref<Texture2D> rimtex = smat->get_texture(BaseMaterial3D::TEXTURE_RIM);
            gpu_shader_mat_->set_shader_parameter("use_rim_tex", rimtex.is_valid());
            if (rimtex.is_valid()) {
                gpu_shader_mat_->set_shader_parameter("rim_tex", rimtex);
            }
        }
    } else {
        gpu_shader_mat_->set_shader_parameter("procedural_weave", true);
        gpu_shader_mat_->set_shader_parameter("specular_val", 0.5f);
        gpu_shader_mat_->set_shader_parameter("use_albedo_tex", false);
        gpu_shader_mat_->set_shader_parameter("use_roughness_tex", false);
        gpu_shader_mat_->set_shader_parameter("use_metallic_tex", false);
        gpu_shader_mat_->set_shader_parameter("use_normal_map", false);
        gpu_shader_mat_->set_shader_parameter("use_ao_tex", false);
        gpu_shader_mat_->set_shader_parameter("use_rim", false);
        gpu_shader_mat_->set_shader_parameter("use_rim_tex", false);
        gpu_shader_mat_->set_shader_parameter("use_alpha_scissor", false);
        gpu_shader_mat_->set_shader_parameter("uv1_scale", Vector2(1.0f, 1.0f));
        gpu_shader_mat_->set_shader_parameter("uv1_offset", Vector2(0.0f, 0.0f));
    }

    rs->mesh_surface_set_material(mesh_rid_, 0, gpu_shader_mat_->get_rid());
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
    use_tethers_ = false;
    has_last_xform_ = false;
    pending_gpu_carry_ = false;
    pending_gpu_pin_strength_upload_ = false;
    gpu_pin_dirty_min_ = UINT32_MAX;
    gpu_pin_dirty_max_ = 0;
    pending_gpu_radial_impulse_ = false;
    pending_gpu_tears_.clear();
    rest_clearance_captured_ = false;
    pending_gpu_snap_ = false;
    pending_gpu_teleport_ = false;
    pending_gpu_clearance_upload_ = false;
    panel_join_count_ = 0;
    lod_level_ = 0;
    for (auto& bc : bone_colliders_) {
        bc.bone_index = -1;
        bc.has_prev = false;
    }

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
    solver_->config().particle_radius = particle_radius_;
    solver_->config().standing_collider_scale = standing_collider_scale_;
    solver_->config().standing_speed_threshold = standing_speed_threshold_;

    std::vector<Vec3> render_verts;
    std::vector<Vec3> render_norms;
    std::vector<float> render_uvs;
    std::vector<float> tether_weights; // Per welded particle [0..1] from vertex color Green (or 1 - Red)
    bool using_imported_mesh = false;

    // Path A: Arbitrary imported ArrayMesh / GLTF Mesh with neighbor-checked UV-seam welding,
    // hem stabilization, optional panel joins & Skeleton3D skin weights!
    if (source_mesh_.is_valid() && source_mesh_->get_surface_count() > 0) {
        int surf_idx = std::clamp(surface_index_, 0, source_mesh_->get_surface_count() - 1);
        Array surf_arrays = source_mesh_->surface_get_arrays(surf_idx);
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
            render_norms.assign(rv_count, Vec3{0, 0, 1});
            render_uvs.resize(rv_count * 2, 0.0f);
            std::vector<float> red_ch;
            std::vector<float> green_ch;
            ResolvedClothVertexColors vcol;
            const float* pin_ptr = nullptr;

            if (pcols.size() == pverts.size()) {
                red_ch.resize(rv_count);
                green_ch.resize(rv_count);
                for (uint32_t i = 0; i < rv_count; ++i) {
                    red_ch[i] = pcols[i].r;
                    green_ch[i] = pcols[i].g;
                }
                vcol = resolve_cloth_vertex_colors(red_ch.data(), green_ch.data(), rv_count);
                if (vcol.pinned_vertex_count > 0) {
                    pin_ptr = vcol.pin_weights.data();
                }
            }

            // Do not silently hijack explicitly painted garments (including Green-only non-zero tethers)
            // with the automatic top-Y band pinning fallback!
            const float eff_auto_pin = vcol.has_explicit_painting ? 0.0f : auto_pin_top_band_;

            for (uint32_t i = 0; i < rv_count; ++i) {
                Vector3 v = pverts[i];
                render_verts[i] = {v.x, v.y, v.z};
                if (static_cast<int64_t>(i) < pnorms.size()) {
                    Vector3 n = pnorms[i].normalized();
                    render_norms[i] = {n.x, n.y, n.z};
                }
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
                tearing_enabled_ ? break_strain_ : 0.0f,
                weld_epsilon_,
                panel_join_distance_,
                panel_join_compliance_,
                panel_join_min_y_ratio_
            );
            render_to_particle_ = std::move(imp.render_to_particle);
            panel_join_count_ = imp.panel_join_count;

            const uint32_t pcount = solver_->particles().count;
            particle_uvs_.assign(pcount * 2u, 0.0f);
            particle_rest_pos_.resize(pcount);
            particle_rest_norm_.assign(pcount, Vec3{0, 0, 1});
            tether_weights.assign(pcount, 1.0f);
            std::vector<uint8_t> tether_written(pcount, 0u);

            for (uint32_t rv = 0; rv < rv_count; ++rv) {
                uint32_t pid = render_to_particle_[rv];
                particle_uvs_[pid * 2 + 0] = render_uvs[rv * 2 + 0];
                particle_uvs_[pid * 2 + 1] = render_uvs[rv * 2 + 1];
                if (static_cast<int64_t>(rv) < pnorms.size()) {
                    particle_rest_norm_[pid] = render_norms[rv];
                }
                if (vcol.has_explicit_painting) {
                    const float w = vcol.tether_weights[rv];
                    if (!tether_written[pid]) {
                        tether_weights[pid] = w;
                        tether_written[pid] = 1u;
                    } else {
                        // Tightest tether constraint wins across coincident welded UV-seam vertices
                        tether_weights[pid] = std::min(tether_weights[pid], w);
                    }
                }
            }
            for (uint32_t pid = 0; pid < pcount; ++pid) {
                particle_rest_pos_[pid] = solver_->particles().get_pos(pid);
            }

            // Extract Skeleton3D bone weights (4 or 8 bones per vertex -> top 4 normalized!)
            if (!pbones.is_empty() && !pweights.is_empty() && pbones.size() == pweights.size()) {
                uint32_t stride_bones = static_cast<uint32_t>(pbones.size() / rv_count);
                if (stride_bones == 4 || stride_bones == 8) {
                    particle_skin_weights_.resize(pcount);
                    for (uint32_t rv = 0; rv < rv_count; ++rv) {
                        uint32_t pid = render_to_particle_[rv];
                        if (particle_skin_weights_[pid].valid) continue;

                        // Pick top 4 weights when mesh uses 8-bone skinning
                        std::pair<float, uint16_t> bw[8];
                        for (uint32_t b = 0; b < stride_bones; ++b) {
                            bw[b] = {
                                std::max(0.0f, pweights[rv * stride_bones + b]),
                                static_cast<uint16_t>(std::max(0, pbones[rv * stride_bones + b]))
                            };
                        }
                        if (stride_bones == 8) {
                            std::sort(bw, bw + 8, [](const auto& a, const auto& b) { return a.first > b.first; });
                        }

                        SkinWeight4 sw;
                        float wsum = 0.0f;
                        for (uint32_t b = 0; b < 4; ++b) {
                            sw.bone[b] = bw[b].second;
                            sw.weight[b] = bw[b].first;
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
                Ref<Material> smat = source_mesh_->surface_get_material(surf_idx);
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
        render_norms.assign(pts.count, Vec3{0, 0, 1});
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

    // Configure Havok/Chaos-style skinned max-distance tether, backstop & hem max-rise cap
    const auto& pts = solver_->particles();
    Transform3D gx = get_global_transform();
    last_global_xform_ = gx;
    has_last_xform_ = true;

    use_tethers_ = (has_skeleton_skinning_ && !skeleton_path_.is_empty()) ||
                   (max_distance_scale_ > 0.0f) ||
                   (backstop_radius_ > 0.0f) ||
                   (max_rise_height_ >= 0.0f) ||
                   world_space_sim_;

    if (use_tethers_) {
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
                t.max_distance = -1.0f; // Free except backstop / rise cap
            }
            t.backstop_radius = (pts.inv_mass[i] <= 0.0f) ? 0.0f : backstop_radius_;
            t.backstop_offset = backstop_offset_;
            t.max_rise_height = (pts.inv_mass[i] <= 0.0f) ? -1.0f : max_rise_height_;
            tethers.push_back(t);
        }
        solver_->set_skinned_tethers(std::move(tethers));
    }

    // For Skeleton3D-driven garments, skinned tethers drive pinned particles every substep;
    // clear static un-skinned rest-pose pins so world-space pins never fight the skeleton!
    if (has_skeleton_skinning_ && !skeleton_path_.is_empty()) {
        solver_->clear_pins();
    } else {
        // Cache local pin rest positions for world-space attachment
        for (uint32_t i = 0; i < pts.count; ++i) {
            if (pts.inv_mass[i] <= 0.0f) {
                local_pin_rest_positions_.push_back({i, pts.get_pos(i)});
            }
        }
    }

    // Enable GPU Compute for BOTH procedural grids AND arbitrary skinned ArrayMesh garments!
    RenderingServer* rs = RenderingServer::get_singleton();
    gpu_active_ = (backend_ == BACKEND_GPU_COMPUTE && rs && rs->get_rendering_device() != nullptr);
    gpu_using_uv2_ = using_imported_mesh;

    RDClothCompute::compute_texture_dims(
        pts.count, !using_imported_mesh,
        static_cast<uint32_t>(cols_), static_cast<uint32_t>(rows_),
        gpu_tex_w_, gpu_tex_h_
    );

    if (world_space_sim_ && !gpu_active_) {
        auto& mpts = solver_->particles();
        for (uint32_t i = 0; i < mpts.count; ++i) {
            Vector3 wp = gx.xform(Vector3(mpts.pos_x[i], mpts.pos_y[i], mpts.pos_z[i]));
            mpts.set_pos(i, {wp.x, wp.y, wp.z});
            mpts.set_prev(i, {wp.x, wp.y, wp.z});
        }
        update_world_space_pins();
        if (use_tethers_) {
            update_skinned_tethers();
            solver_->snap_to_skinned_targets();
        }
    }

    create_rendering_server_mesh(render_verts, render_norms, render_indices_, render_uvs, gpu_tex_w_, gpu_tex_h_);

    if (gpu_active_) {
        pos_tex_rd_.instantiate();
        norm_tex_rd_.instantiate();
        configure_gpu_material(gpu_tex_w_, gpu_tex_h_, gpu_using_uv2_);

        // Build complete GPU init payload (rest pose, skin weights, tethers, graph-colored constraints + panel joins, CSR tris)
        auto init_data = std::make_shared<GPUClothInitData>();
        const uint32_t pcount = pts.count;
        init_data->vertex_count = pcount;
        init_data->cols = static_cast<uint32_t>(cols_);
        init_data->rows = static_cast<uint32_t>(rows_);
        init_data->is_grid_mode = !using_imported_mesh;
        init_data->use_tethers = use_tethers_;
        init_data->has_skinning = has_skeleton_skinning_;

        init_data->init_pos.resize(pcount);
        init_data->inv_mass.resize(pcount);
        init_data->rest_pos = particle_rest_pos_;
        init_data->rest_norm = particle_rest_norm_;
        init_data->max_distance.assign(pcount, -1.0f);
        init_data->backstop_radius.assign(pcount, 0.0f);
        init_data->backstop_offset.assign(pcount, backstop_offset_);
        init_data->max_rise_height.assign(pcount, -1.0f);
        init_data->rest_collider_clearance.assign(pcount, 0.0f);
        init_data->tether_active.assign(pcount, 0u);

        for (uint32_t i = 0; i < pcount; ++i) {
            Vec3 rp = particle_rest_pos_[i];
            if (world_space_sim_) {
                Vector3 wp = gx.xform(Vector3(rp.x, rp.y, rp.z));
                init_data->init_pos[i] = {wp.x, wp.y, wp.z};
            } else {
                init_data->init_pos[i] = pts.get_pos(i);
            }
            init_data->inv_mass[i] = pts.inv_mass[i];
        }

        for (const auto& t : solver_->skinned_tethers()) {
            if (t.particle < pcount) {
                init_data->max_distance[t.particle] = t.max_distance;
                init_data->backstop_radius[t.particle] = t.backstop_radius;
                init_data->backstop_offset[t.particle] = t.backstop_offset;
                init_data->max_rise_height[t.particle] = t.max_rise_height;
                init_data->rest_collider_clearance[t.particle] = t.rest_collider_clearance;
                init_data->tether_active[t.particle] = 1u;
            }
        }

        init_data->skin_weights = particle_skin_weights_;

        // Merge structural distance + panel joins + opposite-edge bending for lock-free GPU batches
        init_data->merged_constraints = solver_->distance_constraints();
        for (const auto& b : solver_->bending_constraints()) {
            if (!b.active) continue;
            DistanceConstraint dc;
            dc.i0 = b.i2;
            dc.i1 = b.i3;
            dc.rest_length = b.rest_distance;
            dc.compliance = b.compliance;
            dc.active = 1;
            init_data->merged_constraints.push_back(dc);
        }
        init_data->triangles = solver_->triangles();

        pending_gpu_snap_ = use_tethers_;
        uint64_t gen = ++gpu_generation_;
        {
            std::lock_guard<std::mutex> lock(rt_mutex_);
            rt_init_snap_ = init_data;
            rt_step_snap_ = GPUClothFrameData{};
            rt_step_snap_.config = solver_->config();
            rt_step_snap_.elapsed_time = elapsed_time_;
        }
        rs->call_on_render_thread(Callable(this, "_rt_init_gpu").bind(gen));
    } else {
        sync_cpu_mesh_to_rendering_server();
    }
}

void XPBDCloth3D::teleport_reset() {
    if (!solver_) return;
    Transform3D gx = get_global_transform();
    last_global_xform_ = gx;
    has_last_xform_ = true;

    if (gpu_active_) {
        pending_gpu_snap_ = true;
        pending_gpu_teleport_ = false;
        return;
    }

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

uint32_t XPBDCloth3D::compute_bone_skin_matrices(Skeleton3D*& out_skel) {
    out_skel = nullptr;
    if (skeleton_path_.is_empty()) return 0;

    out_skel = Object::cast_to<Skeleton3D>(get_node_or_null(skeleton_path_));
    if (!out_skel) return 0;

    const int bone_count = out_skel->get_bone_count();
    if (bone_count <= 0) return 0;

    Transform3D gx = get_global_transform();
    Transform3D inv_gx = gx.affine_inverse();
    Transform3D skel_xform = world_space_sim_
        ? out_skel->get_global_transform()
        : (inv_gx * out_skel->get_global_transform());

    // Support Godot Skin resource bind poses (standard GLTF/FBX imports) when provided!
    if (skin_.is_valid() && skin_->get_bind_count() > 0) {
        const int bind_count = skin_->get_bind_count();
        bone_skin_matrices_.resize(static_cast<size_t>(bind_count));
        for (int i = 0; i < bind_count; ++i) {
            int bi = skin_->get_bind_bone(i);
            if (bi < 0) {
                StringName bname = skin_->get_bind_name(i);
                if (!bname.is_empty()) bi = out_skel->find_bone(bname);
            }
            if (bi >= 0 && bi < bone_count) {
                Transform3D global_pose = out_skel->get_bone_global_pose(bi);
                Transform3D inv_bind = skin_->get_bind_pose(i);
                bone_skin_matrices_[static_cast<size_t>(i)] = skel_xform * global_pose * inv_bind;
            } else {
                bone_skin_matrices_[static_cast<size_t>(i)] = skel_xform;
            }
        }
        return static_cast<uint32_t>(bind_count);
    }

    bone_skin_matrices_.resize(static_cast<size_t>(bone_count));
    for (int b = 0; b < bone_count; ++b) {
        Transform3D global_pose = out_skel->get_bone_global_pose(b);
        Transform3D inv_rest = out_skel->get_bone_global_rest(b).affine_inverse();
        bone_skin_matrices_[static_cast<size_t>(b)] = skel_xform * global_pose * inv_rest;
    }
    return static_cast<uint32_t>(bone_count);
}

void XPBDCloth3D::pack_bone_palette_3x4(uint32_t bone_count, std::vector<float>& out_rows) {
    const uint32_t capped = std::min(bone_count, RDClothCompute::kMaxGpuBones);
    out_rows.resize(static_cast<size_t>(capped + 1u) * 12u);
    for (uint32_t b = 0; b < capped; ++b) {
        pack_transform_3x4(bone_skin_matrices_[b], out_rows.data() + b * 12u);
    }
    // Slot `capped` holds fallback transform for unskinned vertices (node global xform in world space, identity in local)
    Transform3D fallback = world_space_sim_ ? get_global_transform() : Transform3D();
    pack_transform_3x4(fallback, out_rows.data() + capped * 12u);
}

void XPBDCloth3D::update_skinned_tethers() {
    if (!solver_ || solver_->skinned_tethers().empty()) return;

    Skeleton3D* skel = nullptr;
    uint32_t bone_count = has_skeleton_skinning_ ? compute_bone_skin_matrices(skel) : 0u;
    Transform3D gx = get_global_transform();

    if (skel && bone_count > 0) {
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
                    if (bi < bone_count) {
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
        // Non-rigged max-distance / backstop / rise cap relative to moving node transform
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

void XPBDCloth3D::collect_cloth_colliders(float dt, std::vector<Collider>& out_colliders) {
    out_colliders.clear();
    Transform3D gx = get_global_transform();
    Transform3D inv_gx = gx.affine_inverse();
    XPBDWorld3D* world = XPBDWorld3D::find_world(this);

    // 1. Optional world colliders (disable via use_world_colliders = false to avoid CharacterBody3D capsule puffing!)
    if (use_world_colliders_ && world) {
        if (world_space_sim_) {
            out_colliders = world->colliders();
        } else {
            XPBDWorld3D::transform_colliders_to_local(inv_gx, world->colliders(), out_colliders);
        }
    }

    // 2. Optional per-cloth collider group (e.g. "hero_skirt_colliders" dedicated leg/hip shapes)
    if (!collider_group_.is_empty()) {
        if (SceneTree* tree = get_tree()) {
            TypedArray<Node> nodes = tree->get_nodes_in_group(collider_group_);
            auto append_shape = [&](CollisionShape3D* cs) {
                if (!cs || !cs->is_inside_tree() || cs->is_disabled()) return;
                Ref<Shape3D> shape = cs->get_shape();
                if (shape.is_null()) return;

                Transform3D sx = world_space_sim_ ? cs->get_global_transform() : (inv_gx * cs->get_global_transform());
                Vector3 sc = sx.basis.get_scale();
                float max_sc = std::max({std::abs(sc.x), std::abs(sc.y), std::abs(sc.z), 1e-4f});
                Quaternion q = sx.basis.orthonormalized().get_rotation_quaternion();

                Collider c;
                c.friction = 0.25f;
                if (cs->has_meta("xpbd_collider_strength")) {
                    c.strength = std::clamp(static_cast<float>(double(cs->get_meta("xpbd_collider_strength"))), 0.0f, 1.0f);
                }
                if (auto* sph = Object::cast_to<SphereShape3D>(shape.ptr())) {
                    float sx_a = std::abs(sc.x), sy_a = std::abs(sc.y), sz_a = std::abs(sc.z);
                    float min_sc = std::min({sx_a, sy_a, sz_a});
                    float r = std::max(0.005f, sph->get_radius());
                    if (max_sc - min_sc > 1e-3f * max_sc) {
                        c.type = ColliderType::ELLIPSOID;
                        c.pos_a = {sx.origin.x, sx.origin.y, sx.origin.z};
                        c.pos_b = {
                            std::max(0.005f, r * sx_a),
                            std::max(0.005f, r * sy_a),
                            std::max(0.005f, r * sz_a)
                        };
                        c.rot = Quat{q.x, q.y, q.z, q.w}.normalized();
                        c.radius = r * max_sc;
                    } else {
                        c.type = ColliderType::SPHERE;
                        c.pos_a = {sx.origin.x, sx.origin.y, sx.origin.z};
                        c.radius = std::max(0.005f, r * max_sc);
                    }
                } else if (auto* cap = Object::cast_to<CapsuleShape3D>(shape.ptr())) {
                    c.type = ColliderType::CAPSULE;
                    float r = std::max(0.005f, cap->get_radius() * std::max(std::abs(sc.x), std::abs(sc.z)));
                    float half_seg = std::max(0.0f, (cap->get_height() * std::abs(sc.y) * 0.5f) - r);
                    Vector3 up_ax = sx.basis.get_column(1).normalized();
                    Vector3 pa = sx.origin - up_ax * half_seg;
                    Vector3 pb = sx.origin + up_ax * half_seg;
                    c.pos_a = {pa.x, pa.y, pa.z};
                    c.pos_b = {pb.x, pb.y, pb.z};
                    c.radius = r;
                } else if (auto* box = Object::cast_to<BoxShape3D>(shape.ptr())) {
                    c.type = ColliderType::BOX;
                    Vector3 sz = box->get_size();
                    c.pos_a = {sx.origin.x, sx.origin.y, sx.origin.z};
                    c.pos_b = {
                        std::max(0.005f, sz.x * std::abs(sc.x) * 0.5f),
                        std::max(0.005f, sz.y * std::abs(sc.y) * 0.5f),
                        std::max(0.005f, sz.z * std::abs(sc.z) * 0.5f)
                    };
                    c.rot = Quat{q.x, q.y, q.z, q.w}.normalized();
                } else if (auto* wb = Object::cast_to<WorldBoundaryShape3D>(shape.ptr())) {
                    c.type = ColliderType::PLANE;
                    Plane pl = wb->get_plane();
                    Vector3 wn = sx.basis.xform(pl.normal).normalized();
                    Vector3 wpt = sx.xform(pl.normal * pl.d);
                    c.pos_a = {wn.x, wn.y, wn.z};
                    c.radius = wn.dot(wpt);
                } else {
                    return;
                }
                c.prev_pos_a = c.pos_a;
                c.prev_pos_b = c.pos_b;
                c.prev_rot = c.rot;
                out_colliders.push_back(c);
            };

            for (int i = 0; i < nodes.size(); ++i) {
                Node* n = Object::cast_to<Node>(nodes[i]);
                if (!n) continue;
                if (auto* cs = Object::cast_to<CollisionShape3D>(n)) {
                    append_shape(cs);
                } else {
                    for (int ch = 0; ch < n->get_child_count(); ++ch) {
                        if (auto* cs = Object::cast_to<CollisionShape3D>(n->get_child(ch))) {
                            append_shape(cs);
                        }
                    }
                }
            }
        }
    }

    // 3. Bone-attached capsules & spheres directly synced to Skeleton3D (zero node-lag thigh/hip collision!)
    if (!bone_colliders_.empty() && !skeleton_path_.is_empty()) {
        if (auto* skel = Object::cast_to<Skeleton3D>(get_node_or_null(skeleton_path_))) {
            Transform3D skel_xform = world_space_sim_
                ? skel->get_global_transform()
                : (inv_gx * skel->get_global_transform());
            const float inv_dt = (dt > 1e-5f) ? (1.0f / dt) : 60.0f;

            for (auto& bc : bone_colliders_) {
                if (bc.bone_index < 0 && !bc.bone_name.is_empty()) {
                    bc.bone_index = skel->find_bone(bc.bone_name);
                }
                if (bc.bone_index < 0 || bc.bone_index >= skel->get_bone_count()) continue;

                Transform3D bx = skel_xform * skel->get_bone_global_pose(bc.bone_index);
                Vector3 pa = bx.xform(bc.local_a);
                Vector3 pb = (bc.type == ColliderType::ELLIPSOID) ? bc.local_b : bx.xform(bc.local_b);

                Collider c;
                c.type = bc.type;
                c.radius = bc.radius;
                c.friction = bc.friction;
                c.strength = bc.strength;
                c.pos_a = {pa.x, pa.y, pa.z};
                c.pos_b = {pb.x, pb.y, pb.z};
                if (bc.type == ColliderType::ELLIPSOID) {
                    Quaternion bq = bx.basis.orthonormalized().get_rotation_quaternion() * bc.local_rot;
                    c.rot = Quat{bq.x, bq.y, bq.z, bq.w}.normalized();
                }
                if (bc.has_prev) {
                    c.prev_pos_a = bc.prev_a;
                    c.prev_pos_b = bc.prev_b;
                    c.prev_rot = bc.prev_rot;
                    c.has_prev_pose = true;
                    // Use max endpoint speed so rotating thighs register full velocity for standing relief!
                    Vec3 va = (c.pos_a - bc.prev_a) * inv_dt;
                    Vec3 vb = (bc.type == ColliderType::ELLIPSOID) ? va : ((c.pos_b - bc.prev_b) * inv_dt);
                    c.velocity = (vb.length_sq() > va.length_sq()) ? vb : va;
                } else {
                    c.prev_pos_a = c.pos_a;
                    c.prev_pos_b = c.pos_b;
                    c.prev_rot = c.rot;
                    c.has_prev_pose = false;
                    c.velocity = {0, 0, 0};
                }
                bc.prev_a = c.pos_a;
                bc.prev_b = c.pos_b;
                bc.prev_rot = c.rot;
                bc.has_prev = true;
                out_colliders.push_back(c);
            }
        }
    }
}

void XPBDCloth3D::create_rendering_server_mesh(
    const std::vector<Vec3>& render_verts,
    const std::vector<Vec3>& render_norms,
    const std::vector<uint32_t>& render_indices,
    const std::vector<float>& uvs,
    uint32_t gpu_tex_w,
    uint32_t gpu_tex_h
) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || render_verts.empty() || render_indices.empty()) return;

    const uint32_t vcount = static_cast<uint32_t>(render_verts.size());

    PackedVector3Array verts;
    PackedVector3Array norms;
    PackedFloat32Array tangents;
    PackedVector2Array uv_arr;
    PackedVector2Array uv2_arr;
    PackedInt32Array idx_arr;
    verts.resize(vcount);
    norms.resize(vcount);
    uv_arr.resize(vcount);
    idx_arr.resize(static_cast<int64_t>(render_indices.size()));

    if (gpu_active_ && gpu_tex_w > 0) {
        uv2_arr.resize(vcount);
    }
    if (enable_tangents_) {
        tangents.resize(static_cast<int64_t>(vcount) * 4);
    }

    for (uint32_t i = 0; i < vcount; ++i) {
        verts.set(i, Vector3(render_verts[i].x, render_verts[i].y, render_verts[i].z));
        Vec3 rn = (i < render_norms.size()) ? render_norms[i] : Vec3{0.0f, 0.0f, 1.0f};
        norms.set(i, Vector3(rn.x, rn.y, rn.z));
        uv_arr.set(i, Vector2(uvs[i * 2], uvs[i * 2 + 1]));
        if (gpu_active_ && gpu_tex_w > 0) {
            uint32_t pid = (i < render_to_particle_.size()) ? render_to_particle_[i] : i;
            uv2_arr.set(i, Vector2(static_cast<float>(pid % gpu_tex_w), static_cast<float>(pid / gpu_tex_w)));
        }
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
    if (gpu_active_ && gpu_tex_w > 0) {
        arrays[RenderingServer::ARRAY_TEX_UV2] = uv2_arr;
    }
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
    index_bytes_ = surf["index_data"];
    index_is_16bit_ = (rs->mesh_surface_get_format_index_stride(fmt, vcount) == 2);

    if (!gpu_active_) {
        vertex_bytes_ = surf["vertex_data"];

        vertex_layout_.vertex_count = vcount;
        vertex_layout_.vertex_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_vertex_stride(fmt, vcount));
        vertex_layout_.normal_tangent_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_normal_tangent_stride(fmt, vcount));
        vertex_layout_.pos_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_VERTEX));
        vertex_layout_.normal_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_NORMAL));
        vertex_layout_.total_vertex_bytes = static_cast<uint32_t>(vertex_bytes_.size());
        vertex_layout_.normal_is_octahedral_u16 = (vertex_layout_.normal_tangent_stride == 4 || vertex_layout_.normal_tangent_stride == 8);
        vertex_layout_.has_tangents = enable_tangents_ && ((fmt & RenderingServer::ARRAY_FORMAT_TANGENT) != 0);
    }

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        mat->set_albedo(Color(0.22f, 0.56f, 0.85f, 1.0f));
        mat->set_roughness(0.75f);
        material_ = mat;
    }
    if (!gpu_active_) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }

    Vector3 aabb_center = world_space_sim_ ? get_global_position() : Vector3(0, 0, 0);
    rs->mesh_set_custom_aabb(mesh_rid_, godot::AABB(aabb_center - Vector3(25.0f, 25.0f, 25.0f), Vector3(50.0f, 50.0f, 50.0f)));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, mesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, world_space_sim_ ? Transform3D() : get_global_transform());
}

void XPBDCloth3D::_rt_init_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    std::shared_ptr<GPUClothInitData> snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_init_snap_;
    }
    if (!snap) return;
    if (gpu_compute_.initialize_on_render_thread(*snap, resolve_shader_dir())) {
        if (pos_tex_rd_.is_valid()) pos_tex_rd_->set_texture_rd_rid(gpu_compute_.position_texture_rd());
        if (norm_tex_rd_.is_valid()) norm_tex_rd_->set_texture_rd_rid(gpu_compute_.normal_texture_rd());
    } else {
        gpu_active_ = false;
    }
}

void XPBDCloth3D::_rt_step_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire) || !gpu_compute_.is_initialized()) return;
    GPUClothFrameData snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_step_snap_;
        // Consume one-shot control flags after copying snapshot
        rt_step_snap_.snap_to_skinned_targets = false;
        rt_step_snap_.has_teleport_delta = false;
        rt_step_snap_.has_motion_carry = false;
        rt_step_snap_.has_radial_impulse = false;
        rt_step_snap_.updated_rest_clearance.clear();
        rt_step_snap_.updated_pin_strength_offset = 0;
        rt_step_snap_.updated_pin_strengths.clear();
        rt_step_snap_.tear_ops.clear();
    }
    Callable tear_cb;
    if (!snap.tear_ops.empty()) {
        tear_cb = Callable(this, "_on_gpu_tear_mask_ready").bind(gen);
    }
    gpu_compute_.step_on_render_thread(snap, tear_cb);
}

void XPBDCloth3D::_on_gpu_tear_mask_ready(const PackedByteArray& data, uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    // Defer mesh index update to the main thread so render_indices_/index_bytes_ never race with rebuild_cloth()
    call_deferred("_apply_gpu_tear_mask", data, gen);
}

void XPBDCloth3D::_apply_gpu_tear_mask(const PackedByteArray& data, uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !mesh_rid_.is_valid() || index_bytes_.is_empty() || render_indices_.empty()) return;
    const size_t tri_count = render_indices_.size() / 3u;
    if (static_cast<size_t>(data.size()) < tri_count * sizeof(uint32_t)) return;

    const auto* raw = reinterpret_cast<const uint32_t*>(data.ptr());
    std::vector<uint8_t> active(tri_count, 1u);
    for (size_t t = 0; t < tri_count; ++t) {
        active[t] = (raw[t] != 0u) ? 1u : 0u;
    }
    pack_active_index_buffer(render_indices_, active, index_is_16bit_, index_bytes_.ptrw());
    rs->mesh_surface_update_index_region(mesh_rid_, 0, 0, index_bytes_);
}

void XPBDCloth3D::_rt_cleanup_gpu() {
    if (pos_tex_rd_.is_valid()) pos_tex_rd_->set_texture_rd_rid(RID());
    if (norm_tex_rd_.is_valid()) norm_tex_rd_->set_texture_rd_rid(RID());
    gpu_compute_.cleanup_on_render_thread();
}

void XPBDCloth3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    const float dt = static_cast<float>(delta);
    elapsed_time_ += dt;
    Transform3D gx = get_global_transform();

    // 1. Automatic Teleport Detection & Frame Motion Carry (works on BOTH CPU and GPU!)
    if (world_space_sim_) {
        if (has_last_xform_) {
            Vector3 jump = gx.origin - last_global_xform_.origin;
            if (jump.length() > teleport_threshold_) {
                if (gpu_active_) {
                    pending_gpu_teleport_ = true;
                    pending_gpu_teleport_delta_ = {jump.x, jump.y, jump.z};
                } else {
                    solver_->teleport_offset({jump.x, jump.y, jump.z});
                }
            } else if (motion_carry_ > 1e-4f) {
                Quaternion q_prev = last_global_xform_.basis.orthonormalized().get_rotation_quaternion();
                Quaternion q_curr = gx.basis.orthonormalized().get_rotation_quaternion();
                Quaternion q_delta = (q_curr * q_prev.inverse()).normalized();
                Quaternion q_carry = Quaternion().slerp(q_delta, motion_carry_).normalized();
                Vector3 carry_delta = jump * motion_carry_;
                Vec3 piv{last_global_xform_.origin.x, last_global_xform_.origin.y, last_global_xform_.origin.z};
                Vec3 del{carry_delta.x, carry_delta.y, carry_delta.z};
                Quat qrot{q_carry.x, q_carry.y, q_carry.z, q_carry.w};
                if (gpu_active_) {
                    pending_gpu_carry_ = true;
                    pending_gpu_carry_pivot_ = piv;
                    pending_gpu_carry_delta_ = del;
                    pending_gpu_carry_rot_ = qrot;
                } else {
                    solver_->apply_motion_carry(piv, del, qrot);
                }
            }
        }
        last_global_xform_ = gx;
        has_last_xform_ = true;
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
    solver_->config().particle_radius = particle_radius_;
    solver_->config().standing_collider_scale = standing_collider_scale_;
    solver_->config().standing_speed_threshold = standing_speed_threshold_;
    solver_->config().pin_strength = pin_strength_;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, world_space_sim_ ? Transform3D() : gx);
        if (world_space_sim_ && mesh_rid_.is_valid()) {
            // Keep world-space frustum culling AABB centered on the moving character!
            rs->mesh_set_custom_aabb(mesh_rid_, godot::AABB(gx.origin - Vector3(8.0f, 8.0f, 8.0f), Vector3(16.0f, 16.0f, 16.0f)));
        }
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    if (world_space_sim_) {
        if (world) {
            Vector3 g = world->get_gravity();
            Vector3 w = world->get_wind();
            solver_->config().gravity = {g.x, g.y, g.z};
            solver_->config().wind_velocity = {w.x, w.y, w.z};
        }
    } else {
        Transform3D inv_xform = gx.affine_inverse();
        if (world) {
            Vector3 g = inv_xform.basis.xform(world->get_gravity());
            Vector3 w = inv_xform.basis.xform(world->get_wind());
            solver_->config().gravity = {g.x, g.y, g.z};
            solver_->config().wind_velocity = {w.x, w.y, w.z};
        }
    }

    // Gather world / group / bone-attached colliders
    collect_cloth_colliders(dt, cached_local_colliders_);

    // Auto-capture standing rest-pose collider relief once on first frame with colliders!
    if (enable_rest_collider_relief_ && !rest_clearance_captured_ && !cached_local_colliders_.empty()) {
        capture_rest_collider_clearance(0.0f);
    }

    if (gpu_active_) {
        if (auto* custom_sm = Object::cast_to<ShaderMaterial>(material_.ptr())) {
            if (world_space_sim_) {
                custom_sm->set_shader_parameter("object_world_pos", gx.origin);
            }
        }
        if (gpu_shader_mat_.is_valid()) {
            if (world_space_sim_) {
                gpu_shader_mat_->set_shader_parameter("object_world_pos", gx.origin);
            }
            // Dynamically mirror runtime StandardMaterial3D distance-fade changes (e.g. camera proximity fade)
            if (distance_fade_mode_ < 0) {
                if (auto* smat = Object::cast_to<StandardMaterial3D>(material_.ptr())) {
                    int m = static_cast<int>(smat->get_distance_fade());
                    float fmin = smat->get_distance_fade_min_distance();
                    float fmax = smat->get_distance_fade_max_distance();
                    bool want_alpha = (m == static_cast<int>(BaseMaterial3D::DISTANCE_FADE_PIXEL_ALPHA)) ||
                                      (smat->get_transparency() == BaseMaterial3D::TRANSPARENCY_ALPHA) ||
                                      (smat->get_transparency() == BaseMaterial3D::TRANSPARENCY_ALPHA_DEPTH_PRE_PASS);
                    if (want_alpha != gpu_shader_uses_alpha_) {
                        configure_gpu_material(gpu_tex_w_, gpu_tex_h_, gpu_using_uv2_);
                    } else if (m != cached_gpu_fade_mode_ || fmin != cached_gpu_fade_min_ || fmax != cached_gpu_fade_max_) {
                        gpu_shader_mat_->set_shader_parameter("distance_fade_mode", m);
                        gpu_shader_mat_->set_shader_parameter("distance_fade_min", fmin);
                        gpu_shader_mat_->set_shader_parameter("distance_fade_max", fmax);
                        cached_gpu_fade_mode_ = m;
                        cached_gpu_fade_min_ = fmin;
                        cached_gpu_fade_max_ = fmax;
                    }
                }
            }
        }
        if (rs) {
            // Compute bone palette ONLY (~3 KB for 64 bones) — GPU computes all per-vertex LBS skinning!
            uint32_t bcount = 0;
            std::vector<float> bone_rows;
            if (use_tethers_) {
                Skeleton3D* skel = nullptr;
                bcount = has_skeleton_skinning_ ? compute_bone_skin_matrices(skel) : 0u;
                pack_bone_palette_3x4(bcount, bone_rows);
            }

            {
                std::lock_guard<std::mutex> lock(rt_mutex_);
                rt_step_snap_.dt = dt;
                rt_step_snap_.elapsed_time = elapsed_time_;
                rt_step_snap_.config = solver_->config();
                rt_step_snap_.colliders = cached_local_colliders_;
                rt_step_snap_.bone_count = bcount;
                rt_step_snap_.bone_rows_3x4 = std::move(bone_rows);
                if (pending_gpu_snap_) {
                    rt_step_snap_.snap_to_skinned_targets = true;
                    pending_gpu_snap_ = false;
                }
                if (pending_gpu_teleport_) {
                    rt_step_snap_.has_teleport_delta = true;
                    rt_step_snap_.teleport_delta = pending_gpu_teleport_delta_;
                    pending_gpu_teleport_ = false;
                }
                if (pending_gpu_carry_) {
                    rt_step_snap_.has_motion_carry = true;
                    rt_step_snap_.carry_pivot = pending_gpu_carry_pivot_;
                    rt_step_snap_.carry_delta = pending_gpu_carry_delta_;
                    rt_step_snap_.carry_rot = pending_gpu_carry_rot_;
                    pending_gpu_carry_ = false;
                }
                if (pending_gpu_radial_impulse_) {
                    rt_step_snap_.has_radial_impulse = true;
                    rt_step_snap_.radial_impulse_center = pending_gpu_impulse_center_;
                    rt_step_snap_.radial_impulse_radius = pending_gpu_impulse_radius_;
                    rt_step_snap_.radial_impulse_strength = pending_gpu_impulse_strength_;
                    pending_gpu_radial_impulse_ = false;
                }
                if (!pending_gpu_tears_.empty()) {
                    rt_step_snap_.tear_ops.insert(
                        rt_step_snap_.tear_ops.end(),
                        pending_gpu_tears_.begin(),
                        pending_gpu_tears_.end()
                    );
                    pending_gpu_tears_.clear();
                }
                if (pending_gpu_clearance_upload_) {
                    rt_step_snap_.updated_rest_clearance = solver_->particle_rest_clearance();
                    pending_gpu_clearance_upload_ = false;
                }
                if (pending_gpu_pin_strength_upload_) {
                    const auto& all_pins = solver_->particle_pin_strengths();
                    if (!all_pins.empty() && gpu_pin_dirty_min_ <= gpu_pin_dirty_max_ && gpu_pin_dirty_max_ < all_pins.size()) {
                        rt_step_snap_.updated_pin_strength_offset = gpu_pin_dirty_min_;
                        rt_step_snap_.updated_pin_strengths.assign(
                            all_pins.begin() + static_cast<std::ptrdiff_t>(gpu_pin_dirty_min_),
                            all_pins.begin() + static_cast<std::ptrdiff_t>(gpu_pin_dirty_max_ + 1u)
                        );
                    } else {
                        rt_step_snap_.updated_pin_strength_offset = 0;
                        rt_step_snap_.updated_pin_strengths = all_pins;
                    }
                    gpu_pin_dirty_min_ = UINT32_MAX;
                    gpu_pin_dirty_max_ = 0;
                    pending_gpu_pin_strength_upload_ = false;
                }
            }
            rs->call_on_render_thread(
                Callable(this, "_rt_step_gpu").bind(gpu_generation_.load(std::memory_order_acquire))
            );
        }
        return;
    }

    // CPU Path
    if (world_space_sim_) {
        update_world_space_pins();
    }
    update_skinned_tethers();

    solver_->set_colliders(cached_local_colliders_);
    solver_->step(dt);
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
    if (!solver_ || radius <= 1e-5f) return 0;
    Vector3 p = world_space_sim_ ? world_center : get_global_transform().affine_inverse().xform(world_center);
    if (gpu_active_) {
        pending_gpu_tears_.push_back({{p.x, p.y, p.z}, {p.x, p.y, p.z}, radius, false});
        return 1;
    }
    return static_cast<int>(solver_->tear_constraints_in_sphere({p.x, p.y, p.z}, radius));
}

int XPBDCloth3D::tear_along_segment(const Vector3& world_a, const Vector3& world_b, float radius) {
    if (!solver_ || radius <= 1e-5f) return 0;
    Transform3D inv = get_global_transform().affine_inverse();
    Vector3 a = world_space_sim_ ? world_a : inv.xform(world_a);
    Vector3 b = world_space_sim_ ? world_b : inv.xform(world_b);
    if (gpu_active_) {
        pending_gpu_tears_.push_back({{a.x, a.y, a.z}, {b.x, b.y, b.z}, radius, true});
        return 1;
    }
    return static_cast<int>(solver_->tear_constraints_along_segment({a.x, a.y, a.z}, {b.x, b.y, b.z}, radius));
}

void XPBDCloth3D::apply_impulse(const Vector3& world_center, float radius, float strength) {
    if (!solver_ || radius <= 1e-5f || std::abs(strength) <= 1e-6f) return;
    Vector3 p = world_space_sim_ ? world_center : get_global_transform().affine_inverse().xform(world_center);
    if (gpu_active_) {
        pending_gpu_radial_impulse_ = true;
        pending_gpu_impulse_center_ = {p.x, p.y, p.z};
        pending_gpu_impulse_radius_ = radius;
        pending_gpu_impulse_strength_ = strength;
        return;
    }
    solver_->apply_radial_impulse({p.x, p.y, p.z}, radius, strength);
}

Dictionary XPBDCloth3D::get_stats() const {
    Dictionary d;
    if (gpu_active_) {
        d["backend"] = has_skeleton_skinning_
            ? "GPU Compute Skinned (Texture2DRD)"
            : (source_mesh_.is_valid() ? "GPU Compute ArrayMesh (Texture2DRD)" : "GPU Compute (Texture2DRD)");
    } else {
        d["backend"] = has_skeleton_skinning_
            ? "CPU Skinned Skeleton3D"
            : (source_mesh_.is_valid() ? "CPU Imported ArrayMesh" : "CPU Multi-Threaded");
    }
    d["gpu_active"] = gpu_active_;
    d["cols"] = cols_;
    d["rows"] = rows_;
    d["world_space"] = world_space_sim_;
    d["has_tangents"] = vertex_layout_.has_tangents;
    d["lod_level"] = lod_level_;
    d["panel_joins"] = static_cast<int>(panel_join_count_);
    d["bone_colliders"] = static_cast<int>(bone_colliders_.size());
    d["rest_collider_relief"] = rest_clearance_captured_;
    d["max_rise_height"] = max_rise_height_;
    if (solver_) {
        const auto& s = solver_->stats();
        d["particles"] = static_cast<int>(solver_->particles().count);
        d["constraints"] = static_cast<int>(solver_->distance_constraints().size() + solver_->bending_constraints().size());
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
    ClassDB::bind_method(D_METHOD("_rt_step_gpu", "gen"), &XPBDCloth3D::_rt_step_gpu);
    ClassDB::bind_method(D_METHOD("_rt_cleanup_gpu"), &XPBDCloth3D::_rt_cleanup_gpu);
    ClassDB::bind_method(D_METHOD("_on_gpu_tear_mask_ready", "data", "gen"), &XPBDCloth3D::_on_gpu_tear_mask_ready);
    ClassDB::bind_method(D_METHOD("_apply_gpu_tear_mask", "data", "gen"), &XPBDCloth3D::_apply_gpu_tear_mask);

    ClassDB::bind_method(D_METHOD("rebuild_cloth"), &XPBDCloth3D::rebuild_cloth);
    ClassDB::bind_method(D_METHOD("teleport_reset"), &XPBDCloth3D::teleport_reset);
    ClassDB::bind_method(D_METHOD("tear_in_sphere", "world_center", "radius"), &XPBDCloth3D::tear_in_sphere);
    ClassDB::bind_method(D_METHOD("tear_along_segment", "world_a", "world_b", "radius"), &XPBDCloth3D::tear_along_segment);
    ClassDB::bind_method(D_METHOD("apply_impulse", "world_center", "radius", "strength"), &XPBDCloth3D::apply_impulse);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDCloth3D::get_stats);

    ClassDB::bind_method(D_METHOD("add_panel_join", "particle_a", "particle_b", "compliance"),
                         &XPBDCloth3D::add_panel_join, DEFVAL(0.0001f));
    ClassDB::bind_method(D_METHOD("add_bone_capsule_collider", "bone_name", "local_a", "local_b", "radius", "friction"),
                         &XPBDCloth3D::add_bone_capsule_collider, DEFVAL(0.25f));
    ClassDB::bind_method(D_METHOD("add_bone_sphere_collider", "bone_name", "local_center", "radius", "friction"),
                         &XPBDCloth3D::add_bone_sphere_collider, DEFVAL(0.25f));
    ClassDB::bind_method(D_METHOD("clear_bone_colliders"), &XPBDCloth3D::clear_bone_colliders);
    ClassDB::bind_method(D_METHOD("capture_rest_collider_clearance", "extra_margin"),
                         &XPBDCloth3D::capture_rest_collider_clearance, DEFVAL(0.0f));
    ClassDB::bind_method(D_METHOD("get_welded_particle_count"), &XPBDCloth3D::get_welded_particle_count);
    ClassDB::bind_method(D_METHOD("get_panel_join_count"), &XPBDCloth3D::get_panel_join_count);

    ClassDB::bind_method(D_METHOD("set_backend", "mode"), &XPBDCloth3D::set_backend);
    ClassDB::bind_method(D_METHOD("get_backend"), &XPBDCloth3D::get_backend);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "CPU_RenderingServer,GPU_Compute"),
                 "set_backend", "get_backend");

    ClassDB::bind_method(D_METHOD("set_source_mesh", "mesh"), &XPBDCloth3D::set_source_mesh);
    ClassDB::bind_method(D_METHOD("get_source_mesh"), &XPBDCloth3D::get_source_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "source_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_source_mesh", "get_source_mesh");

    ClassDB::bind_method(D_METHOD("set_surface_index", "index"), &XPBDCloth3D::set_surface_index);
    ClassDB::bind_method(D_METHOD("get_surface_index"), &XPBDCloth3D::get_surface_index);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "surface_index", PROPERTY_HINT_RANGE, "0,32,1"),
                 "set_surface_index", "get_surface_index");

    ClassDB::bind_method(D_METHOD("set_skin", "skin"), &XPBDCloth3D::set_skin);
    ClassDB::bind_method(D_METHOD("get_skin"), &XPBDCloth3D::get_skin);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "skin", PROPERTY_HINT_RESOURCE_TYPE, "Skin"),
                 "set_skin", "get_skin");

    ClassDB::bind_method(D_METHOD("set_weld_epsilon", "epsilon"), &XPBDCloth3D::set_weld_epsilon);
    ClassDB::bind_method(D_METHOD("get_weld_epsilon"), &XPBDCloth3D::get_weld_epsilon);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "weld_epsilon", PROPERTY_HINT_RANGE, "0.00001,0.02,0.0001"),
                 "set_weld_epsilon", "get_weld_epsilon");

    ClassDB::bind_method(D_METHOD("set_panel_join_distance", "distance"), &XPBDCloth3D::set_panel_join_distance);
    ClassDB::bind_method(D_METHOD("get_panel_join_distance"), &XPBDCloth3D::get_panel_join_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "panel_join_distance", PROPERTY_HINT_RANGE, "0.0,0.2,0.002"),
                 "set_panel_join_distance", "get_panel_join_distance");

    ClassDB::bind_method(D_METHOD("set_panel_join_compliance", "compliance"), &XPBDCloth3D::set_panel_join_compliance);
    ClassDB::bind_method(D_METHOD("get_panel_join_compliance"), &XPBDCloth3D::get_panel_join_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "panel_join_compliance", PROPERTY_HINT_RANGE, "0.0,0.1,0.0001"),
                 "set_panel_join_compliance", "get_panel_join_compliance");

    ClassDB::bind_method(D_METHOD("set_panel_join_min_y_ratio", "ratio"), &XPBDCloth3D::set_panel_join_min_y_ratio);
    ClassDB::bind_method(D_METHOD("get_panel_join_min_y_ratio"), &XPBDCloth3D::get_panel_join_min_y_ratio);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "panel_join_min_y_ratio", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"),
                 "set_panel_join_min_y_ratio", "get_panel_join_min_y_ratio");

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

    ClassDB::bind_method(D_METHOD("set_max_rise_height", "height"), &XPBDCloth3D::set_max_rise_height);
    ClassDB::bind_method(D_METHOD("get_max_rise_height"), &XPBDCloth3D::get_max_rise_height);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "max_rise_height", PROPERTY_HINT_RANGE, "-1.0,1.0,0.005"),
                 "set_max_rise_height", "get_max_rise_height");

    ClassDB::bind_method(D_METHOD("set_particle_radius", "radius"), &XPBDCloth3D::set_particle_radius);
    ClassDB::bind_method(D_METHOD("get_particle_radius"), &XPBDCloth3D::get_particle_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "particle_radius", PROPERTY_HINT_RANGE, "0.001,0.1,0.001"),
                 "set_particle_radius", "get_particle_radius");

    ClassDB::bind_method(D_METHOD("set_use_world_colliders", "enabled"), &XPBDCloth3D::set_use_world_colliders);
    ClassDB::bind_method(D_METHOD("get_use_world_colliders"), &XPBDCloth3D::get_use_world_colliders);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_world_colliders"),
                 "set_use_world_colliders", "get_use_world_colliders");

    ClassDB::bind_method(D_METHOD("set_collider_group", "group"), &XPBDCloth3D::set_collider_group);
    ClassDB::bind_method(D_METHOD("get_collider_group"), &XPBDCloth3D::get_collider_group);
    ADD_PROPERTY(PropertyInfo(Variant::STRING_NAME, "collider_group"),
                 "set_collider_group", "get_collider_group");

    ClassDB::bind_method(D_METHOD("set_enable_rest_collider_relief", "enabled"), &XPBDCloth3D::set_enable_rest_collider_relief);
    ClassDB::bind_method(D_METHOD("get_enable_rest_collider_relief"), &XPBDCloth3D::get_enable_rest_collider_relief);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_rest_collider_relief"),
                 "set_enable_rest_collider_relief", "get_enable_rest_collider_relief");

    ClassDB::bind_method(D_METHOD("set_standing_collider_scale", "scale"), &XPBDCloth3D::set_standing_collider_scale);
    ClassDB::bind_method(D_METHOD("get_standing_collider_scale"), &XPBDCloth3D::get_standing_collider_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "standing_collider_scale", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"),
                 "set_standing_collider_scale", "get_standing_collider_scale");

    ClassDB::bind_method(D_METHOD("set_standing_speed_threshold", "speed"), &XPBDCloth3D::set_standing_speed_threshold);
    ClassDB::bind_method(D_METHOD("get_standing_speed_threshold"), &XPBDCloth3D::get_standing_speed_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "standing_speed_threshold", PROPERTY_HINT_RANGE, "0.01,5.0,0.01"),
                 "set_standing_speed_threshold", "get_standing_speed_threshold");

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

    ClassDB::bind_method(D_METHOD("set_pin_strength", "strength"), &XPBDCloth3D::set_pin_strength);
    ClassDB::bind_method(D_METHOD("get_pin_strength"), &XPBDCloth3D::get_pin_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pin_strength", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"),
                 "set_pin_strength", "get_pin_strength");
    ClassDB::bind_method(D_METHOD("set_particle_pin_strength", "index", "strength"), &XPBDCloth3D::set_particle_pin_strength);
    ClassDB::bind_method(D_METHOD("get_particle_pin_strength", "index"), &XPBDCloth3D::get_particle_pin_strength);

    ClassDB::bind_method(D_METHOD("set_motion_carry", "carry"), &XPBDCloth3D::set_motion_carry);
    ClassDB::bind_method(D_METHOD("get_motion_carry"), &XPBDCloth3D::get_motion_carry);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "motion_carry", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"),
                 "set_motion_carry", "get_motion_carry");

    ClassDB::bind_method(D_METHOD("add_bone_ellipsoid_collider", "bone_name", "local_center", "radii", "local_rot", "friction", "strength"),
                         &XPBDCloth3D::add_bone_ellipsoid_collider, DEFVAL(Quaternion()), DEFVAL(0.25f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("set_bone_collider_strength", "index", "strength"), &XPBDCloth3D::set_bone_collider_strength);

    ClassDB::bind_method(D_METHOD("set_material", "material"), &XPBDCloth3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDCloth3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"),
                 "set_material", "get_material");

    ClassDB::bind_method(D_METHOD("set_custom_gpu_shader", "shader"), &XPBDCloth3D::set_custom_gpu_shader);
    ClassDB::bind_method(D_METHOD("get_custom_gpu_shader"), &XPBDCloth3D::get_custom_gpu_shader);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "custom_gpu_shader", PROPERTY_HINT_RESOURCE_TYPE, "Shader"),
                 "set_custom_gpu_shader", "get_custom_gpu_shader");

    ClassDB::bind_method(D_METHOD("get_gpu_shader_material"), &XPBDCloth3D::get_gpu_shader_material);
    ClassDB::bind_method(D_METHOD("sync_gpu_material_parameters"), &XPBDCloth3D::sync_gpu_material_parameters);

    ClassDB::bind_method(D_METHOD("set_distance_fade_mode", "mode"), &XPBDCloth3D::set_distance_fade_mode);
    ClassDB::bind_method(D_METHOD("get_distance_fade_mode"), &XPBDCloth3D::get_distance_fade_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "distance_fade_mode", PROPERTY_HINT_ENUM,
                              "InheritMaterial:-1,Disabled:0,PixelAlpha:1,PixelDither:2,ObjectDither:3"),
                 "set_distance_fade_mode", "get_distance_fade_mode");

    ClassDB::bind_method(D_METHOD("set_distance_fade_min_distance", "distance"), &XPBDCloth3D::set_distance_fade_min_distance);
    ClassDB::bind_method(D_METHOD("get_distance_fade_min_distance"), &XPBDCloth3D::get_distance_fade_min_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "distance_fade_min_distance", PROPERTY_HINT_RANGE, "0.0,100.0,0.05"),
                 "set_distance_fade_min_distance", "get_distance_fade_min_distance");

    ClassDB::bind_method(D_METHOD("set_distance_fade_max_distance", "distance"), &XPBDCloth3D::set_distance_fade_max_distance);
    ClassDB::bind_method(D_METHOD("get_distance_fade_max_distance"), &XPBDCloth3D::get_distance_fade_max_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "distance_fade_max_distance", PROPERTY_HINT_RANGE, "0.0,100.0,0.05"),
                 "set_distance_fade_max_distance", "get_distance_fade_max_distance");
}

} // namespace xpbd
