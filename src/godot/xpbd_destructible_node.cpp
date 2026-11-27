#include "xpbd_destructible_node.hpp"
#include "xpbd_world.hpp"
#include "../core/mesh_generators.hpp"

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

XPBDDestructibleMesh3D::~XPBDDestructibleMesh3D() {
    free_rendering_resources();
}

void XPBDDestructibleMesh3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    rebuild_mesh();
}

void XPBDDestructibleMesh3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDDestructibleMesh3D::set_material(const Ref<Material>& mat) {
    material_ = mat;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && mesh_rid_.is_valid() && material_.is_valid()) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }
}

void XPBDDestructibleMesh3D::rebuild_mesh() {
    free_rendering_resources();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<XPBDSolver>(world ? world->job_system() : nullptr);
    solver_->config().substeps = world ? world->profile().cloth_substeps : 6;
    solver_->config().iterations = 4;
    solver_->config().linear_damping = 0.25f;
    solver_->config().enable_tearing = true;
    solver_->config().particle_radius = 0.04f;

    GeneratedMesh mesh = build_destructible_tet_box(
        *solver_,
        static_cast<uint32_t>(subdivisions_.x),
        static_cast<uint32_t>(subdivisions_.y),
        static_cast<uint32_t>(subdivisions_.z),
        Vec3{0.0f, 0.0f, 0.0f},
        Vec3{box_size_.x, box_size_.y, box_size_.z},
        edge_compliance_,
        volume_compliance_,
        break_strain_
    );

    create_surface_mesh(mesh.indices, mesh.uvs);
    sync_to_rendering_server();
}

void XPBDDestructibleMesh3D::create_surface_mesh(const std::vector<uint32_t>& indices, const std::vector<float>& uvs) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_) return;

    const auto& pts = solver_->particles();
    const uint32_t vcount = pts.count;

    PackedVector3Array verts, norms;
    PackedVector2Array uv_arr;
    PackedInt32Array idx_arr;
    verts.resize(vcount);
    norms.resize(vcount);
    uv_arr.resize(vcount);
    idx_arr.resize(static_cast<int64_t>(indices.size()));

    for (uint32_t i = 0; i < vcount; ++i) {
        verts.set(i, Vector3(pts.pos_x[i], pts.pos_y[i], pts.pos_z[i]));
        norms.set(i, Vector3(0.0f, 1.0f, 0.0f));
        uv_arr.set(i, Vector2(uvs[i * 2], uvs[i * 2 + 1]));
    }
    for (size_t i = 0; i < indices.size(); ++i) {
        idx_arr.set(static_cast<int64_t>(i), static_cast<int32_t>(indices[i]));
    }

    Array arrays;
    arrays.resize(RenderingServer::ARRAY_MAX);
    arrays[RenderingServer::ARRAY_VERTEX] = verts;
    arrays[RenderingServer::ARRAY_NORMAL] = norms;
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
    index_is_16bit_ = (rs->mesh_surface_get_format_index_stride(fmt, vcount) == 2);

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        mat->set_albedo(Color(0.86f, 0.42f, 0.18f, 1.0f));
        mat->set_roughness(0.55f);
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

void XPBDDestructibleMesh3D::sync_to_rendering_server() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !mesh_rid_.is_valid() || !solver_ || vertex_bytes_.is_empty()) return;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    JobSystem* jobs = world ? world->job_system() : nullptr;

    compute_smooth_normals(
        solver_->particles(),
        solver_->triangles(),
        solver_->triangle_active(),
        norm_x_, norm_y_, norm_z_,
        jobs
    );

    pack_rendering_server_vertex_buffer(
        solver_->particles(),
        norm_x_, norm_y_, norm_z_,
        vertex_layout_,
        vertex_bytes_.ptrw(),
        jobs
    );

    rs->mesh_surface_update_vertex_region(mesh_rid_, 0, 0, vertex_bytes_);

    if (solver_->consume_topology_dirty() && !index_bytes_.is_empty()) {
        pack_active_index_buffer(
            solver_->triangles(),
            solver_->triangle_active(),
            index_is_16bit_,
            index_bytes_.ptrw()
        );
        rs->mesh_surface_update_index_region(mesh_rid_, 0, 0, index_bytes_);
    }
}

void XPBDDestructibleMesh3D::_physics_process(double delta) {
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

int XPBDDestructibleMesh3D::fracture_blast(const Vector3& world_center, float radius, float impulse_strength) {
    if (!solver_) return 0;
    Vector3 local = get_global_transform().affine_inverse().xform(world_center);
    Vec3 c{local.x, local.y, local.z};
    uint32_t broken = solver_->tear_constraints_in_sphere(c, radius);
    solver_->apply_radial_impulse(c, radius * 1.8f, impulse_strength);
    return static_cast<int>(broken);
}

Dictionary XPBDDestructibleMesh3D::get_stats() const {
    Dictionary d;
    if (solver_) {
        const auto& s = solver_->stats();
        d["particles"] = s.active_particles;
        d["constraints"] = s.active_constraints;
        d["broken_constraints"] = s.broken_constraints;
        d["total_ms"] = s.total_ms;
    }
    return d;
}

void XPBDDestructibleMesh3D::free_rendering_resources() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
    if (mesh_rid_.is_valid()) { rs->free_rid(mesh_rid_); mesh_rid_ = RID(); }
}

void XPBDDestructibleMesh3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("rebuild_mesh"), &XPBDDestructibleMesh3D::rebuild_mesh);
    ClassDB::bind_method(D_METHOD("fracture_blast", "world_center", "radius", "impulse_strength"), &XPBDDestructibleMesh3D::fracture_blast);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDDestructibleMesh3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_subdivisions", "subdivisions"), &XPBDDestructibleMesh3D::set_subdivisions);
    ClassDB::bind_method(D_METHOD("get_subdivisions"), &XPBDDestructibleMesh3D::get_subdivisions);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3I, "subdivisions"), "set_subdivisions", "get_subdivisions");

    ClassDB::bind_method(D_METHOD("set_box_size", "size"), &XPBDDestructibleMesh3D::set_box_size);
    ClassDB::bind_method(D_METHOD("get_box_size"), &XPBDDestructibleMesh3D::get_box_size);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "box_size"), "set_box_size", "get_box_size");

    ClassDB::bind_method(D_METHOD("set_edge_compliance", "val"), &XPBDDestructibleMesh3D::set_edge_compliance);
    ClassDB::bind_method(D_METHOD("get_edge_compliance"), &XPBDDestructibleMesh3D::get_edge_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "edge_compliance", PROPERTY_HINT_RANGE, "0.0,0.1,0.0001"), "set_edge_compliance", "get_edge_compliance");

    ClassDB::bind_method(D_METHOD("set_volume_compliance", "val"), &XPBDDestructibleMesh3D::set_volume_compliance);
    ClassDB::bind_method(D_METHOD("get_volume_compliance"), &XPBDDestructibleMesh3D::get_volume_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "volume_compliance", PROPERTY_HINT_RANGE, "0.0,0.1,0.0001"), "set_volume_compliance", "get_volume_compliance");

    ClassDB::bind_method(D_METHOD("set_break_strain", "strain"), &XPBDDestructibleMesh3D::set_break_strain);
    ClassDB::bind_method(D_METHOD("get_break_strain"), &XPBDDestructibleMesh3D::get_break_strain);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "break_strain", PROPERTY_HINT_RANGE, "0.05,5.0,0.05"), "set_break_strain", "get_break_strain");

    ClassDB::bind_method(D_METHOD("set_material", "material"), &XPBDDestructibleMesh3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDDestructibleMesh3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material", "get_material");
}

} // namespace xpbd
