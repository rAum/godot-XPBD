#include "xpbd_rope_node.hpp"
#include "xpbd_world.hpp"
#include "../core/mesh_generators.hpp"

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/rigid_body3d.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/torus_mesh.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include <algorithm>
#include <cmath>

using namespace godot;

namespace xpbd {

XPBDRope3D::~XPBDRope3D() {
    free_rendering_resources();
}

void XPBDRope3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    rebuild_rope();
}

void XPBDRope3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDRope3D::set_render_mode(int mode) {
    render_mode_ = static_cast<RenderMode>(std::clamp(mode, 0, 1));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        rebuild_rope();
    }
}

void XPBDRope3D::set_link_mesh(const Ref<Mesh>& mesh) {
    link_mesh_ = mesh;
    if (is_inside_tree() && render_mode_ == RENDER_CHAIN_LINKS && !Engine::get_singleton()->is_editor_hint()) {
        rebuild_rope();
    }
}

void XPBDRope3D::set_material(const Ref<Material>& mat) {
    material_ = mat;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && mesh_rid_.is_valid() && material_.is_valid()) {
        rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    }
}

void XPBDRope3D::rebuild_rope() {
    free_rendering_resources();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<XPBDSolver>(world ? world->job_system() : nullptr);
    solver_->config().substeps = world ? world->profile().rope_substeps : 8;
    solver_->config().iterations = 1;
    solver_->config().particle_radius = (render_mode_ == RENDER_CHAIN_LINKS) ? (link_thickness_scale_ * 0.6f) : tube_radius_;

    // Resolve initial endpoints from NodePath anchors if set
    Transform3D inv_gx = get_global_transform().affine_inverse();
    Vec3 p_start{-rope_length_ * 0.5f, 0.0f, 0.0f};
    Vec3 p_end{rope_length_ * 0.5f, 0.0f, 0.0f};
    bool eff_pin_start = pin_start_;
    bool eff_pin_end = pin_end_;

    if (!start_anchor_.is_empty()) {
        if (auto* n = Object::cast_to<Node3D>(get_node_or_null(start_anchor_))) {
            Vector3 lp = inv_gx.xform(n->get_global_position());
            p_start = {lp.x, lp.y, lp.z};
            eff_pin_start = true;
        }
    }
    if (!end_anchor_.is_empty()) {
        if (auto* n = Object::cast_to<Node3D>(get_node_or_null(end_anchor_))) {
            Vector3 lp = inv_gx.xform(n->get_global_position());
            p_end = {lp.x, lp.y, lp.z};
            eff_pin_end = true;
        }
    }

    build_rope_chain(
        *solver_,
        static_cast<uint32_t>(segments_),
        p_start,
        p_end,
        eff_pin_start,
        eff_pin_end,
        stretch_compliance_,
        bend_compliance_
    );

    // Preserve explicit rope_length_ if anchors start closer than rope_length_ (allows natural slack!)
    float cur_span = (p_end - p_start).length();
    if (cur_span > 1e-3f && rope_length_ > cur_span) {
        // Re-scale rest lengths proportionally so chain hangs with realistic catenary slack!
        float ratio = rope_length_ / cur_span;
        // Rebuild with slack rest lengths directly
        solver_->clear();
        uint32_t segs = static_cast<uint32_t>(std::max(2, segments_));
        float seg_rest = rope_length_ / static_cast<float>(segs);
        for (uint32_t i = 0; i <= segs; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(segs);
            Vec3 p = lerp_vec3(p_start, p_end, t);
            p.y -= std::sin(t * 3.14159265f) * std::min(rope_length_ * 0.25f, (rope_length_ - cur_span) * 0.6f);
            bool pinned = (i == 0 && eff_pin_start) || (i == segs && eff_pin_end);
            uint32_t idx = solver_->particles().add_particle(p, pinned ? 0.0f : 1.0f);
            if (pinned) solver_->add_pin_constraint(idx, p, 0.0f);
        }
        for (uint32_t i = 0; i < segs; ++i) {
            solver_->add_distance_constraint(i, i + 1, stretch_compliance_, 0.0f, seg_rest);
        }
        if (bend_compliance_ >= 0.0f) {
            for (uint32_t i = 0; i + 2 <= segs; ++i) {
                solver_->add_distance_constraint(i, i + 2, bend_compliance_, 0.0f, seg_rest * 2.0f);
            }
        }
        solver_->build_color_batches();
        (void)ratio;
    }

    if (render_mode_ == RENDER_CHAIN_LINKS) {
        create_chain_multimesh();
    } else {
        create_tube_mesh();
    }
    sync_visuals_to_rendering_server();
}

void XPBDRope3D::teleport_reset() {
    rebuild_rope();
}

void XPBDRope3D::create_tube_mesh() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_) return;

    const uint32_t rings = solver_->particles().count;
    const uint32_t rad = static_cast<uint32_t>(radial_segments_);
    const uint32_t vcount = rings * rad;

    build_rope_tube_geometry(
        solver_->particles(), tube_radius_, rad,
        tube_px_, tube_py_, tube_pz_, tube_nx_, tube_ny_, tube_nz_
    );

    PackedVector3Array verts, norms;
    PackedVector2Array uvs;
    verts.resize(vcount);
    norms.resize(vcount);
    uvs.resize(vcount);

    for (uint32_t r = 0; r < rings; ++r) {
        float v = static_cast<float>(r) / static_cast<float>(rings - 1);
        for (uint32_t s = 0; s < rad; ++s) {
            uint32_t idx = r * rad + s;
            float u = static_cast<float>(s) / static_cast<float>(rad);
            verts.set(idx, Vector3(tube_px_[idx], tube_py_[idx], tube_pz_[idx]));
            norms.set(idx, Vector3(tube_nx_[idx], tube_ny_[idx], tube_nz_[idx]));
            uvs.set(idx, Vector2(u, v * 4.0f));
        }
    }

    PackedInt32Array indices;
    indices.resize(static_cast<int64_t>((rings - 1) * rad * 6));
    int64_t write = 0;
    for (uint32_t r = 0; r < rings - 1; ++r) {
        for (uint32_t s = 0; s < rad; ++s) {
            uint32_t next_s = (s + 1) % rad;
            uint32_t a = r * rad + s;
            uint32_t b = r * rad + next_s;
            uint32_t c = (r + 1) * rad + s;
            uint32_t d = (r + 1) * rad + next_s;
            indices.set(write++, static_cast<int32_t>(a));
            indices.set(write++, static_cast<int32_t>(c));
            indices.set(write++, static_cast<int32_t>(b));
            indices.set(write++, static_cast<int32_t>(b));
            indices.set(write++, static_cast<int32_t>(c));
            indices.set(write++, static_cast<int32_t>(d));
        }
    }

    Array arrays;
    arrays.resize(RenderingServer::ARRAY_MAX);
    arrays[RenderingServer::ARRAY_VERTEX] = verts;
    arrays[RenderingServer::ARRAY_NORMAL] = norms;
    arrays[RenderingServer::ARRAY_TEX_UV] = uvs;
    arrays[RenderingServer::ARRAY_INDEX] = indices;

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

    vertex_layout_.vertex_count = vcount;
    vertex_layout_.vertex_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_vertex_stride(fmt, vcount));
    vertex_layout_.normal_tangent_stride = static_cast<uint32_t>(rs->mesh_surface_get_format_normal_tangent_stride(fmt, vcount));
    vertex_layout_.pos_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_VERTEX));
    vertex_layout_.normal_offset = static_cast<uint32_t>(rs->mesh_surface_get_format_offset(fmt, vcount, RenderingServer::ARRAY_NORMAL));
    vertex_layout_.total_vertex_bytes = static_cast<uint32_t>(vertex_bytes_.size());
    vertex_layout_.normal_is_octahedral_u16 = (vertex_layout_.normal_tangent_stride == 4 || vertex_layout_.normal_tangent_stride == 8);

    if (material_.is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.82f, 0.65f, 0.35f, 1.0f));
        mat->set_roughness(0.85f);
        material_ = mat;
    }
    rs->mesh_surface_set_material(mesh_rid_, 0, material_->get_rid());
    rs->mesh_set_custom_aabb(mesh_rid_, godot::AABB(Vector3(-rope_length_ * 2.0f, -rope_length_ * 2.0f, -rope_length_ * 2.0f),
                                                    Vector3(rope_length_ * 4.0f, rope_length_ * 4.0f, rope_length_ * 4.0f)));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, mesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
}

void XPBDRope3D::create_chain_multimesh() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_ || solver_->particles().count < 2) return;

    const uint32_t segs = solver_->particles().count - 1;

    if (link_mesh_.is_null()) {
        Ref<TorusMesh> torus;
        torus.instantiate();
        torus->set_inner_radius(0.55f);
        torus->set_outer_radius(1.0f);
        torus->set_rings(14);
        torus->set_ring_segments(8);

        Ref<StandardMaterial3D> metal;
        metal.instantiate();
        metal->set_albedo(Color(0.52f, 0.56f, 0.62f, 1.0f));
        metal->set_metallic(0.88f);
        metal->set_roughness(0.32f);
        torus->set_material(metal);
        link_mesh_ = torus;
    }

    multimesh_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(
        multimesh_rid_,
        static_cast<int32_t>(segs),
        RenderingServer::MULTIMESH_TRANSFORM_3D,
        false,
        false,
        false
    );
    rs->multimesh_set_mesh(multimesh_rid_, link_mesh_->get_rid());
    rs->multimesh_set_custom_aabb(
        multimesh_rid_,
        godot::AABB(Vector3(-rope_length_ * 2.0f, -rope_length_ * 2.0f, -rope_length_ * 2.0f),
                    Vector3(rope_length_ * 4.0f, rope_length_ * 4.0f, rope_length_ * 4.0f))
    );

    chain_mm_buffer_.resize(static_cast<int64_t>(segs * 12u));

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, multimesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
}

void XPBDRope3D::sync_visuals_to_rendering_server() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_) return;

    if (render_mode_ == RENDER_CHAIN_LINKS) {
        if (!multimesh_rid_.is_valid() || chain_mm_buffer_.is_empty()) return;
        pack_chain_links_multimesh_buffer(
            solver_->particles(),
            link_thickness_scale_,
            link_length_scale_,
            chain_mm_buffer_.ptrw()
        );
        rs->multimesh_set_buffer(multimesh_rid_, chain_mm_buffer_);
        return;
    }

    if (!mesh_rid_.is_valid() || vertex_bytes_.is_empty()) return;
    build_rope_tube_geometry(
        solver_->particles(), tube_radius_, static_cast<uint32_t>(radial_segments_),
        tube_px_, tube_py_, tube_pz_, tube_nx_, tube_ny_, tube_nz_
    );
    pack_rope_tube_vertex_buffer(
        tube_px_, tube_py_, tube_pz_,
        tube_nx_, tube_ny_, tube_nz_,
        vertex_layout_,
        vertex_bytes_.ptrw()
    );
    rs->mesh_surface_update_vertex_region(mesh_rid_, 0, 0, vertex_bytes_);
}

void XPBDRope3D::sync_nodepath_anchors_and_tension(float dt) {
    if (!solver_) return;
    Transform3D gx = get_global_transform();
    Transform3D inv_gx = gx.affine_inverse();

    Node3D* start_node = !start_anchor_.is_empty() ? Object::cast_to<Node3D>(get_node_or_null(start_anchor_)) : nullptr;
    Node3D* end_node = !end_anchor_.is_empty() ? Object::cast_to<Node3D>(get_node_or_null(end_anchor_)) : nullptr;

    if (start_node) {
        Vector3 lp = inv_gx.xform(start_node->get_global_position());
        solver_->update_pin_target(0u, {lp.x, lp.y, lp.z});
    }
    if (end_node) {
        Vector3 lp = inv_gx.xform(end_node->get_global_position());
        uint32_t pin_idx = (pin_start_ || start_node != nullptr) ? 1u : 0u;
        solver_->update_pin_target(pin_idx, {lp.x, lp.y, lp.z});
    }

    // Two-way taut-rope radial constraint back onto attached RigidBody3D anchors!
    // Cancels outward radial velocity and applies a stiff restoring impulse when span > rope_length_,
    // so tethered chandeliers/weights swing like a true physical pendulum without over-stretching the chain!
    if (two_way_anchor_tension_ && anchor_tension_strength_ > 0.0f && start_node && end_node) {
        Vector3 w_start = start_node->get_global_position();
        Vector3 w_end = end_node->get_global_position();
        Vector3 span_vec = w_end - w_start;
        float span = span_vec.length();
        if (span > rope_length_ && span > 1e-4f) {
            Vector3 dir = span_vec / span; // start -> end
            float excess = span - rope_length_;

            auto constrain_rb = [&](Node3D* anchor, const Vector3& pull_dir) {
                RigidBody3D* rb = Object::cast_to<RigidBody3D>(anchor);
                if (!rb) rb = Object::cast_to<RigidBody3D>(anchor->get_parent());
                if (!rb || !rb->is_inside_tree()) return;

                float mass = std::max(0.1f, static_cast<float>(rb->get_mass()));
                Vector3 vel = rb->get_linear_velocity();
                float v_out = -vel.dot(pull_dir); // positive if moving away from anchor
                // Cancel outward radial speed + Baumgarte position-error bias
                float j_mag = 0.0f;
                if (v_out > 0.0f) j_mag += v_out * mass * 1.05f;
                j_mag += excess * anchor_tension_strength_ * mass * std::max(dt, 1.0f / 120.0f);
                j_mag = std::min(j_mag, mass * 18.0f);

                if (j_mag > 1e-5f) {
                    Vector3 offset = anchor->get_global_position() - rb->get_global_position();
                    rb->apply_impulse(pull_dir * j_mag, offset);
                }
            };

            constrain_rb(end_node, -dir);
            constrain_rb(start_node, dir);
        }
    }
}

void XPBDRope3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    // Camera-distance LOD freeze for distant background ropes/chains on Steam Deck
    if (Viewport* vp = get_viewport()) {
        if (Camera3D* cam = vp->get_camera_3d()) {
            if (cam->get_global_position().distance_to(get_global_position()) > lod_freeze_distance_) {
                return;
            }
        }
    }

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, get_global_transform());
    }

    sync_nodepath_anchors_and_tension(static_cast<float>(delta));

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
    sync_visuals_to_rendering_server();
}

void XPBDRope3D::set_start_pin_world_position(const Vector3& world_pos) {
    if (!solver_ || !pin_start_) return;
    Vector3 local = get_global_transform().affine_inverse().xform(world_pos);
    solver_->update_pin_target(0u, {local.x, local.y, local.z});
}

void XPBDRope3D::set_end_pin_world_position(const Vector3& world_pos) {
    if (!solver_ || !pin_end_) return;
    Vector3 local = get_global_transform().affine_inverse().xform(world_pos);
    uint32_t pin_idx = pin_start_ ? 1u : 0u;
    solver_->update_pin_target(pin_idx, {local.x, local.y, local.z});
}

void XPBDRope3D::apply_impulse(const Vector3& world_center, float radius, float strength) {
    if (!solver_) return;
    Vector3 local = get_global_transform().affine_inverse().xform(world_center);
    solver_->apply_radial_impulse({local.x, local.y, local.z}, radius, strength);
}

Dictionary XPBDRope3D::get_stats() const {
    Dictionary d;
    d["render_mode"] = (render_mode_ == RENDER_CHAIN_LINKS) ? "ChainLinks (MultiMesh)" : "TubeMesh (RenderingServer)";
    if (solver_) {
        const auto& s = solver_->stats();
        d["particles"] = s.active_particles;
        d["constraints"] = s.active_constraints;
        d["total_ms"] = s.total_ms;
    }
    return d;
}

void XPBDRope3D::free_rendering_resources() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
    if (mesh_rid_.is_valid()) { rs->free_rid(mesh_rid_); mesh_rid_ = RID(); }
    if (multimesh_rid_.is_valid()) { rs->free_rid(multimesh_rid_); multimesh_rid_ = RID(); }
}

void XPBDRope3D::_bind_methods() {
    BIND_ENUM_CONSTANT(RENDER_TUBE_MESH);
    BIND_ENUM_CONSTANT(RENDER_CHAIN_LINKS);

    ClassDB::bind_method(D_METHOD("rebuild_rope"), &XPBDRope3D::rebuild_rope);
    ClassDB::bind_method(D_METHOD("teleport_reset"), &XPBDRope3D::teleport_reset);
    ClassDB::bind_method(D_METHOD("set_start_pin_world_position", "world_pos"), &XPBDRope3D::set_start_pin_world_position);
    ClassDB::bind_method(D_METHOD("set_end_pin_world_position", "world_pos"), &XPBDRope3D::set_end_pin_world_position);
    ClassDB::bind_method(D_METHOD("apply_impulse", "world_center", "radius", "strength"), &XPBDRope3D::apply_impulse);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDRope3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_render_mode", "mode"), &XPBDRope3D::set_render_mode);
    ClassDB::bind_method(D_METHOD("get_render_mode"), &XPBDRope3D::get_render_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "render_mode", PROPERTY_HINT_ENUM, "TubeMesh,ChainLinks"),
                 "set_render_mode", "get_render_mode");

    ClassDB::bind_method(D_METHOD("set_link_mesh", "mesh"), &XPBDRope3D::set_link_mesh);
    ClassDB::bind_method(D_METHOD("get_link_mesh"), &XPBDRope3D::get_link_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "link_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_link_mesh", "get_link_mesh");

    ClassDB::bind_method(D_METHOD("set_link_thickness_scale", "scale"), &XPBDRope3D::set_link_thickness_scale);
    ClassDB::bind_method(D_METHOD("get_link_thickness_scale"), &XPBDRope3D::get_link_thickness_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "link_thickness_scale", PROPERTY_HINT_RANGE, "0.01,0.5,0.005"),
                 "set_link_thickness_scale", "get_link_thickness_scale");

    ClassDB::bind_method(D_METHOD("set_link_length_scale", "scale"), &XPBDRope3D::set_link_length_scale);
    ClassDB::bind_method(D_METHOD("get_link_length_scale"), &XPBDRope3D::get_link_length_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "link_length_scale", PROPERTY_HINT_RANGE, "0.3,2.0,0.02"),
                 "set_link_length_scale", "get_link_length_scale");

    ClassDB::bind_method(D_METHOD("set_start_anchor", "path"), &XPBDRope3D::set_start_anchor);
    ClassDB::bind_method(D_METHOD("get_start_anchor"), &XPBDRope3D::get_start_anchor);
    ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "start_anchor", PROPERTY_HINT_NODE_PATH_VALID_TYPES, "Node3D"),
                 "set_start_anchor", "get_start_anchor");

    ClassDB::bind_method(D_METHOD("set_end_anchor", "path"), &XPBDRope3D::set_end_anchor);
    ClassDB::bind_method(D_METHOD("get_end_anchor"), &XPBDRope3D::get_end_anchor);
    ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "end_anchor", PROPERTY_HINT_NODE_PATH_VALID_TYPES, "Node3D"),
                 "set_end_anchor", "get_end_anchor");

    ClassDB::bind_method(D_METHOD("set_two_way_anchor_tension", "enabled"), &XPBDRope3D::set_two_way_anchor_tension);
    ClassDB::bind_method(D_METHOD("get_two_way_anchor_tension"), &XPBDRope3D::get_two_way_anchor_tension);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "two_way_anchor_tension"),
                 "set_two_way_anchor_tension", "get_two_way_anchor_tension");

    ClassDB::bind_method(D_METHOD("set_anchor_tension_strength", "strength"), &XPBDRope3D::set_anchor_tension_strength);
    ClassDB::bind_method(D_METHOD("get_anchor_tension_strength"), &XPBDRope3D::get_anchor_tension_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "anchor_tension_strength", PROPERTY_HINT_RANGE, "0.0,100.0,0.5"),
                 "set_anchor_tension_strength", "get_anchor_tension_strength");

    ClassDB::bind_method(D_METHOD("set_lod_freeze_distance", "dist"), &XPBDRope3D::set_lod_freeze_distance);
    ClassDB::bind_method(D_METHOD("get_lod_freeze_distance"), &XPBDRope3D::get_lod_freeze_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lod_freeze_distance", PROPERTY_HINT_RANGE, "5.0,200.0,1.0"),
                 "set_lod_freeze_distance", "get_lod_freeze_distance");

    ClassDB::bind_method(D_METHOD("set_segments", "segments"), &XPBDRope3D::set_segments);
    ClassDB::bind_method(D_METHOD("get_segments"), &XPBDRope3D::get_segments);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "segments", PROPERTY_HINT_RANGE, "3,256,1"), "set_segments", "get_segments");

    ClassDB::bind_method(D_METHOD("set_radial_segments", "radial_segments"), &XPBDRope3D::set_radial_segments);
    ClassDB::bind_method(D_METHOD("get_radial_segments"), &XPBDRope3D::get_radial_segments);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "radial_segments", PROPERTY_HINT_RANGE, "4,24,1"), "set_radial_segments", "get_radial_segments");

    ClassDB::bind_method(D_METHOD("set_rope_length", "length"), &XPBDRope3D::set_rope_length);
    ClassDB::bind_method(D_METHOD("get_rope_length"), &XPBDRope3D::get_rope_length);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "rope_length", PROPERTY_HINT_RANGE, "0.2,30.0,0.1"), "set_rope_length", "get_rope_length");

    ClassDB::bind_method(D_METHOD("set_tube_radius", "radius"), &XPBDRope3D::set_tube_radius);
    ClassDB::bind_method(D_METHOD("get_tube_radius"), &XPBDRope3D::get_tube_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "tube_radius", PROPERTY_HINT_RANGE, "0.005,0.5,0.005"), "set_tube_radius", "get_tube_radius");

    ClassDB::bind_method(D_METHOD("set_pin_start", "pin"), &XPBDRope3D::set_pin_start);
    ClassDB::bind_method(D_METHOD("get_pin_start"), &XPBDRope3D::get_pin_start);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "pin_start"), "set_pin_start", "get_pin_start");

    ClassDB::bind_method(D_METHOD("set_pin_end", "pin"), &XPBDRope3D::set_pin_end);
    ClassDB::bind_method(D_METHOD("get_pin_end"), &XPBDRope3D::get_pin_end);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "pin_end"), "set_pin_end", "get_pin_end");

    ClassDB::bind_method(D_METHOD("set_stretch_compliance", "val"), &XPBDRope3D::set_stretch_compliance);
    ClassDB::bind_method(D_METHOD("get_stretch_compliance"), &XPBDRope3D::get_stretch_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stretch_compliance", PROPERTY_HINT_RANGE, "0.0,0.05,0.00001"), "set_stretch_compliance", "get_stretch_compliance");

    ClassDB::bind_method(D_METHOD("set_bend_compliance", "val"), &XPBDRope3D::set_bend_compliance);
    ClassDB::bind_method(D_METHOD("get_bend_compliance"), &XPBDRope3D::get_bend_compliance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "bend_compliance", PROPERTY_HINT_RANGE, "0.0,1.0,0.001"), "set_bend_compliance", "get_bend_compliance");

    ClassDB::bind_method(D_METHOD("set_material", "material"), &XPBDRope3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDRope3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material", "get_material");
}

} // namespace xpbd
