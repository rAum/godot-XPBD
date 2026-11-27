#include "xpbd_softbody_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

using namespace godot;

namespace xpbd {

XPBDSoftBody3D::~XPBDSoftBody3D() {
    free_rendering_resources();
}

void XPBDSoftBody3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    rebuild_softbody();
}

void XPBDSoftBody3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDSoftBody3D::set_material(const Ref<Material>& mat) {
    material_ = mat;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && mesh_rid_.is_valid() && material_.is_valid()) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }
}

void XPBDSoftBody3D::rebuild_softbody() {
    free_rendering_resources();
    using_cage_embedding_ = false;
    cage_embedding_.bindings.clear();
    render_to_particle_.clear();
    render_triangles_.clear();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<XPBDSolver>(world ? world->job_system() : nullptr);
    solver_->config().substeps = world ? world->profile().cloth_substeps : 6;
    solver_->config().iterations = 3;
    solver_->config().linear_damping = 0.08f;
    solver_->config().particle_radius = 0.025f;

    std::vector<Vec3> render_verts;
    std::vector<uint32_t> render_indices;
    std::vector<float> render_uvs;

    bool has_custom = (source_mesh_.is_valid() && source_mesh_->get_surface_count() > 0);
    if (has_custom) {
        Array arrays = source_mesh_->surface_get_arrays(0);
        PackedVector3Array pv = arrays[Mesh::ARRAY_VERTEX];
        PackedInt32Array pi = arrays[Mesh::ARRAY_INDEX];
        PackedVector2Array puv = arrays[Mesh::ARRAY_TEX_UV];

        if (!pv.is_empty()) {
            render_verts.resize(pv.size());
            render_uvs.resize(pv.size() * 2, 0.0f);
            for (int64_t i = 0; i < pv.size(); ++i) {
                Vector3 v = pv[i];
                render_verts[i] = {v.x, v.y, v.z};
                if (i < puv.size()) {
                    render_uvs[i * 2 + 0] = puv[i].x;
                    render_uvs[i * 2 + 1] = puv[i].y;
                }
            }
            if (!pi.is_empty()) {
                render_indices.resize(pi.size());
                for (int64_t i = 0; i < pi.size(); ++i) render_indices[i] = static_cast<uint32_t>(pi[i]);
            } else {
                render_indices.resize(pv.size());
                for (size_t i = 0; i < render_indices.size(); ++i) render_indices[i] = static_cast<uint32_t>(i);
            }
        } else {
            has_custom = false;
        }
    }

    if (mode_ == MODE_PRESSURE_SURFACE) {
        solver_->config().enable_pressure = true;
        solver_->config().pressure_factor = pressure_factor_;
        solver_->config().pressure_compliance = pressure_compliance_;
        solver_->config().deflate_on_puncture = deflate_on_puncture_;
        solver_->config().deflate_rate = deflate_rate_;
        solver_->config().enable_tearing = tearing_enabled_;

        if (has_custom) {
            ImportedMeshResult imp = import_arbitrary_cloth_mesh(
                *solver_,
                render_verts.data(),
                static_cast<uint32_t>(render_verts.size()),
                render_indices.data(),
                static_cast<uint32_t>(render_indices.size()),
                nullptr,
                0.0f, // Do NOT auto-pin top band for free-floating inflatables!
                stretch_compliance_,
                bend_compliance_,
                tearing_enabled_ ? break_strain_ : 0.0f
            );
            render_to_particle_ = std::move(imp.render_to_particle);
            solver_->recompute_rest_enclosed_volume();
        } else {
            GeneratedMesh mesh = build_pressure_icosphere(
                *solver_,
                static_cast<uint32_t>(icosphere_subdivisions_),
                radius_,
                Vec3{0.0f, 0.0f, 0.0f},
                stretch_compliance_,
                bend_compliance_,
                tearing_enabled_ ? break_strain_ : 0.0f
            );
            const auto& pts = solver_->particles();
            render_verts.resize(pts.count);
            for (uint32_t i = 0; i < pts.count; ++i) render_verts[i] = pts.get_pos(i);
            render_indices = std::move(mesh.indices);
            render_uvs = std::move(mesh.uvs);
        }
    } else {
        // MODE_NEO_HOOKEAN_TET
        solver_->config().enable_pressure = false;
        solver_->config().enable_tearing = false;

        if (has_custom) {
            using_cage_embedding_ = true;
            cage_embedding_ = build_embedded_neohookean_cage(
                *solver_,
                render_verts.data(),
                static_cast<uint32_t>(render_verts.size()),
                static_cast<uint32_t>(cage_subdivisions_.x),
                static_cast<uint32_t>(cage_subdivisions_.y),
                static_cast<uint32_t>(cage_subdivisions_.z),
                0.04f,
                youngs_modulus_,
                poisson_ratio_,
                plastic_yield_,
                plastic_rate_
            );
            render_triangles_ = render_indices;
        } else {
            GeneratedMesh mesh = build_neohookean_tet_box(
                *solver_,
                static_cast<uint32_t>(cage_subdivisions_.x),
                static_cast<uint32_t>(cage_subdivisions_.y),
                static_cast<uint32_t>(cage_subdivisions_.z),
                Vec3{0.0f, 0.0f, 0.0f},
                Vec3{box_size_.x, box_size_.y, box_size_.z},
                youngs_modulus_,
                poisson_ratio_,
                plastic_yield_,
                plastic_rate_
            );
            const auto& pts = solver_->particles();
            render_verts.resize(pts.count);
            for (uint32_t i = 0; i < pts.count; ++i) render_verts[i] = pts.get_pos(i);
            render_indices = std::move(mesh.indices);
            render_uvs = std::move(mesh.uvs);
        }
    }

    create_surface_mesh(render_verts, render_indices, render_uvs);
    sync_to_rendering_server();
}

void XPBDSoftBody3D::create_surface_mesh(
    const std::vector<Vec3>& render_verts,
    const std::vector<uint32_t>& render_indices,
    const std::vector<float>& render_uvs
) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || render_verts.empty() || render_indices.empty()) return;

    const uint32_t vcount = static_cast<uint32_t>(render_verts.size());
    PackedVector3Array verts, norms;
    PackedVector2Array uvs;
    PackedInt32Array idxs;
    verts.resize(vcount);
    norms.resize(vcount);
    uvs.resize(vcount);
    idxs.resize(static_cast<int64_t>(render_indices.size()));

    for (uint32_t i = 0; i < vcount; ++i) {
        verts.set(i, Vector3(render_verts[i].x, render_verts[i].y, render_verts[i].z));
        norms.set(i, Vector3(0.0f, 1.0f, 0.0f));
        uvs.set(i, Vector2(render_uvs[i * 2 + 0], render_uvs[i * 2 + 1]));
    }
    for (size_t i = 0; i < render_indices.size(); ++i) {
        idxs.set(static_cast<int64_t>(i), static_cast<int32_t>(render_indices[i]));
    }

    Array arrays;
    arrays.resize(RenderingServer::ARRAY_MAX);
    arrays[RenderingServer::ARRAY_VERTEX] = verts;
    arrays[RenderingServer::ARRAY_NORMAL] = norms;
    arrays[RenderingServer::ARRAY_TEX_UV] = uvs;
    arrays[RenderingServer::ARRAY_INDEX] = idxs;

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
    index_is_16bit_ = (rs->mesh_surface_get_format_index_stride(fmt, vcount) == 2);

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        if (mode_ == MODE_PRESSURE_SURFACE) {
            mat->set_albedo(Color(0.22f, 0.85f, 0.45f, 1.0f)); // Glossy emerald slime / balloon
            mat->set_roughness(0.18f);
        } else {
            mat->set_albedo(Color(0.76f, 0.28f, 0.86f, 1.0f)); // Firm squishy violet Neo-Hookean gel
            mat->set_roughness(0.32f);
        }
        material_ = mat;
    }
    rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    rs->mesh_set_custom_aabb(mesh_rid_, godot::AABB(Vector3(-8.0f, -8.0f, -8.0f), Vector3(16.0f, 16.0f, 16.0f)));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, mesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
}

void XPBDSoftBody3D::sync_to_rendering_server() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !mesh_rid_.is_valid() || !solver_ || vertex_bytes_.is_empty()) return;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    JobSystem* jobs = world ? world->job_system() : nullptr;

    if (using_cage_embedding_) {
        evaluate_cage_embedding(cage_embedding_, solver_->particles(), embedded_render_pts_, jobs);
        static const std::vector<uint8_t> all_active;
        compute_smooth_normals(embedded_render_pts_, render_triangles_, all_active, norm_x_, norm_y_, norm_z_, jobs);
        pack_rendering_server_vertex_buffer(
            embedded_render_pts_, norm_x_, norm_y_, norm_z_, vertex_layout_, vertex_bytes_.ptrw(), jobs
        );
    } else {
        compute_smooth_normals(
            solver_->particles(), solver_->triangles(), solver_->triangle_active(),
            norm_x_, norm_y_, norm_z_, jobs
        );
        pack_rendering_server_vertex_buffer_mapped(
            solver_->particles(), norm_x_, norm_y_, norm_z_,
            render_to_particle_, vertex_layout_, vertex_bytes_.ptrw(), jobs
        );
    }

    rs->mesh_surface_update_vertex_region(mesh_rid_, 0, 0, vertex_bytes_);

    if (!using_cage_embedding_ && solver_->consume_topology_dirty() && !index_bytes_.is_empty()) {
        pack_active_index_buffer(
            solver_->triangles(), solver_->triangle_active(), index_is_16bit_, index_bytes_.ptrw()
        );
        rs->mesh_surface_update_index_region(mesh_rid_, 0, 0, index_bytes_);
    }
}

void XPBDSoftBody3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, get_global_transform());
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    Transform3D inv_xform = get_global_transform().affine_inverse();
    if (world) {
        Vector3 g = inv_xform.basis.xform(world->get_gravity());
        solver_->config().gravity = {g.x, g.y, g.z};
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_);
        solver_->set_colliders(local_colliders_);
    }

    solver_->step(static_cast<float>(delta));
    if (world) {
        world->report_node_step_ms(solver_->stats().total_ms);
        world->apply_collider_feedback(get_global_transform(), solver_->collider_feedback());
    }
    sync_to_rendering_server();
}

void XPBDSoftBody3D::apply_impulse(const Vector3& world_center, float radius, float strength) {
    if (!solver_) return;
    Vector3 local = get_global_transform().affine_inverse().xform(world_center);
    solver_->apply_radial_impulse({local.x, local.y, local.z}, radius, strength);
}

int XPBDSoftBody3D::puncture_at(const Vector3& world_center, float radius, float impulse_strength) {
    if (!solver_) return 0;
    Vector3 local = get_global_transform().affine_inverse().xform(world_center);
    Vec3 c{local.x, local.y, local.z};
    uint32_t broken = solver_->tear_constraints_in_sphere(c, radius);
    if (impulse_strength != 0.0f) {
        solver_->apply_radial_impulse(c, radius * 2.0f, impulse_strength);
    }
    return static_cast<int>(broken);
}

Dictionary XPBDSoftBody3D::get_stats() const {
    Dictionary d;
    d["mode"] = (mode_ == MODE_PRESSURE_SURFACE) ? "PressureSurface" : "NeoHookeanFEM";
    d["cage_embedded"] = using_cage_embedding_;
    if (solver_) {
        const auto& s = solver_->stats();
        d["particles"] = s.active_particles;
        d["neohookean_tets"] = static_cast<int>(solver_->neohookean_constraints().size());
        d["rest_volume"] = solver_->rest_enclosed_volume();
        d["current_volume"] = solver_->current_enclosed_volume();
        d["effective_pressure"] = solver_->effective_pressure_factor();
        d["broken_constraints"] = s.broken_constraints;
        d["total_ms"] = s.total_ms;
    }
    return d;
}

void XPBDSoftBody3D::free_rendering_resources() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
    if (mesh_rid_.is_valid()) { rs->free_rid(mesh_rid_); mesh_rid_ = RID(); }
}

void XPBDSoftBody3D::_bind_methods() {
    BIND_ENUM_CONSTANT(MODE_PRESSURE_SURFACE);
    BIND_ENUM_CONSTANT(MODE_NEO_HOOKEAN_TET);

    ClassDB::bind_method(D_METHOD("rebuild_softbody"), &XPBDSoftBody3D::rebuild_softbody);
    ClassDB::bind_method(D_METHOD("apply_impulse", "world_center", "radius", "strength"), &XPBDSoftBody3D::apply_impulse);
    ClassDB::bind_method(D_METHOD("puncture_at", "world_center", "radius", "impulse_strength"), &XPBDSoftBody3D::puncture_at);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDSoftBody3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_simulation_mode", "mode"), &XPBDSoftBody3D::set_simulation_mode);
    ClassDB::bind_method(D_METHOD("get_simulation_mode"), &XPBDSoftBody3D::get_simulation_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "simulation_mode", PROPERTY_HINT_ENUM, "PressureSurface,NeoHookeanTet"), "set_simulation_mode", "get_simulation_mode");

    ClassDB::bind_method(D_METHOD("set_source_mesh", "mesh"), &XPBDSoftBody3D::set_source_mesh);
    ClassDB::bind_method(D_METHOD("get_source_mesh"), &XPBDSoftBody3D::get_source_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "source_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"), "set_source_mesh", "get_source_mesh");

    ClassDB::bind_method(D_METHOD("set_icosphere_subdivisions", "s"), &XPBDSoftBody3D::set_icosphere_subdivisions);
    ClassDB::bind_method(D_METHOD("get_icosphere_subdivisions"), &XPBDSoftBody3D::get_icosphere_subdivisions);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "icosphere_subdivisions", PROPERTY_HINT_RANGE, "1,4,1"), "set_icosphere_subdivisions", "get_icosphere_subdivisions");

    ClassDB::bind_method(D_METHOD("set_radius", "r"), &XPBDSoftBody3D::set_radius);
    ClassDB::bind_method(D_METHOD("get_radius"), &XPBDSoftBody3D::get_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "radius", PROPERTY_HINT_RANGE, "0.05,5.0,0.05"), "set_radius", "get_radius");

    ClassDB::bind_method(D_METHOD("set_pressure_factor", "p"), &XPBDSoftBody3D::set_pressure_factor);
    ClassDB::bind_method(D_METHOD("get_pressure_factor"), &XPBDSoftBody3D::get_pressure_factor);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pressure_factor", PROPERTY_HINT_RANGE, "0.1,3.0,0.02"), "set_pressure_factor", "get_pressure_factor");

    ClassDB::bind_method(D_METHOD("set_pressure_compliance", "c"), &XPBDSoftBody3D::set_pressure_compliance);
    ClassDB::bind_method(D_METHOD("get_pressure_compliance"), &XPBDSoftBody3D::get_pressure_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pressure_compliance", PROPERTY_HINT_RANGE, "0.0,0.05,0.00001"), "set_pressure_compliance", "get_pressure_compliance");

    ClassDB::bind_method(D_METHOD("set_stretch_compliance", "c"), &XPBDSoftBody3D::set_stretch_compliance);
    ClassDB::bind_method(D_METHOD("get_stretch_compliance"), &XPBDSoftBody3D::get_stretch_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stretch_compliance", PROPERTY_HINT_RANGE, "0.0,0.05,0.0001"), "set_stretch_compliance", "get_stretch_compliance");

    ClassDB::bind_method(D_METHOD("set_bend_compliance", "c"), &XPBDSoftBody3D::set_bend_compliance);
    ClassDB::bind_method(D_METHOD("get_bend_compliance"), &XPBDSoftBody3D::get_bend_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "bend_compliance", PROPERTY_HINT_RANGE, "0.0,0.5,0.001"), "set_bend_compliance", "get_bend_compliance");

    ClassDB::bind_method(D_METHOD("set_tearing_enabled", "e"), &XPBDSoftBody3D::set_tearing_enabled);
    ClassDB::bind_method(D_METHOD("is_tearing_enabled"), &XPBDSoftBody3D::is_tearing_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "tearing_enabled"), "set_tearing_enabled", "is_tearing_enabled");

    ClassDB::bind_method(D_METHOD("set_break_strain", "s"), &XPBDSoftBody3D::set_break_strain);
    ClassDB::bind_method(D_METHOD("get_break_strain"), &XPBDSoftBody3D::get_break_strain);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "break_strain", PROPERTY_HINT_RANGE, "0.05,5.0,0.05"), "set_break_strain", "get_break_strain");

    ClassDB::bind_method(D_METHOD("set_deflate_on_puncture", "d"), &XPBDSoftBody3D::set_deflate_on_puncture);
    ClassDB::bind_method(D_METHOD("get_deflate_on_puncture"), &XPBDSoftBody3D::get_deflate_on_puncture);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "deflate_on_puncture"), "set_deflate_on_puncture", "get_deflate_on_puncture");

    ClassDB::bind_method(D_METHOD("set_deflate_rate", "r"), &XPBDSoftBody3D::set_deflate_rate);
    ClassDB::bind_method(D_METHOD("get_deflate_rate"), &XPBDSoftBody3D::get_deflate_rate);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "deflate_rate", PROPERTY_HINT_RANGE, "0.0,10.0,0.1"), "set_deflate_rate", "get_deflate_rate");

    ClassDB::bind_method(D_METHOD("set_cage_subdivisions", "sub"), &XPBDSoftBody3D::set_cage_subdivisions);
    ClassDB::bind_method(D_METHOD("get_cage_subdivisions"), &XPBDSoftBody3D::get_cage_subdivisions);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3I, "cage_subdivisions"), "set_cage_subdivisions", "get_cage_subdivisions");

    ClassDB::bind_method(D_METHOD("set_box_size", "sz"), &XPBDSoftBody3D::set_box_size);
    ClassDB::bind_method(D_METHOD("get_box_size"), &XPBDSoftBody3D::get_box_size);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "box_size"), "set_box_size", "get_box_size");

    ClassDB::bind_method(D_METHOD("set_youngs_modulus", "e"), &XPBDSoftBody3D::set_youngs_modulus);
    ClassDB::bind_method(D_METHOD("get_youngs_modulus"), &XPBDSoftBody3D::get_youngs_modulus);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "youngs_modulus", PROPERTY_HINT_RANGE, "100.0,200000.0,100.0"), "set_youngs_modulus", "get_youngs_modulus");

    ClassDB::bind_method(D_METHOD("set_poisson_ratio", "nu"), &XPBDSoftBody3D::set_poisson_ratio);
    ClassDB::bind_method(D_METHOD("get_poisson_ratio"), &XPBDSoftBody3D::get_poisson_ratio);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "poisson_ratio", PROPERTY_HINT_RANGE, "0.01,0.495,0.005"), "set_poisson_ratio", "get_poisson_ratio");

    ClassDB::bind_method(D_METHOD("set_plastic_yield", "y"), &XPBDSoftBody3D::set_plastic_yield);
    ClassDB::bind_method(D_METHOD("get_plastic_yield"), &XPBDSoftBody3D::get_plastic_yield);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "plastic_yield", PROPERTY_HINT_RANGE, "0.0,5.0,0.05"), "set_plastic_yield", "get_plastic_yield");

    ClassDB::bind_method(D_METHOD("set_plastic_rate", "r"), &XPBDSoftBody3D::set_plastic_rate);
    ClassDB::bind_method(D_METHOD("get_plastic_rate"), &XPBDSoftBody3D::get_plastic_rate);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "plastic_rate", PROPERTY_HINT_RANGE, "0.0,20.0,0.1"), "set_plastic_rate", "get_plastic_rate");

    ClassDB::bind_method(D_METHOD("set_material", "mat"), &XPBDSoftBody3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDSoftBody3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material", "get_material");
}

} // namespace xpbd
