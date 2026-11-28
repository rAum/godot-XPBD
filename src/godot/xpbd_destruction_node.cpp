#include "xpbd_destruction_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/box_mesh.hpp>
#include <godot_cpp/classes/cylinder_mesh.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/physics_server3d.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace godot;

namespace xpbd {

namespace {

inline float fast_rand_signed(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    float u = static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return u * 2.0f - 1.0f;
}

inline Quat basis_to_quat(const Basis& b) {
    Quaternion q = b.orthonormalized().get_rotation_quaternion();
    return Quat{q.x, q.y, q.z, q.w}.normalized();
}

Ref<ArrayMesh> build_jagged_debris_mesh(const Ref<Material>& override_mat) {
    ConvexPolyhedron poly = make_jagged_debris_polyhedron(0xDEB41577u);
    std::vector<PackedChunkVertex> verts;
    std::vector<uint32_t> indices;
    const float white[4] = {1, 1, 1, 1};
    append_polyhedron_mesh(poly, 0u, white, 1.5f, verts, indices);

    PackedVector3Array pos_arr;
    PackedVector3Array norm_arr;
    PackedVector2Array uv_arr;
    PackedInt32Array idx_arr;
    pos_arr.resize(static_cast<int64_t>(verts.size()));
    norm_arr.resize(static_cast<int64_t>(verts.size()));
    uv_arr.resize(static_cast<int64_t>(verts.size()));
    idx_arr.resize(static_cast<int64_t>(indices.size()));

    for (size_t i = 0; i < verts.size(); ++i) {
        pos_arr[static_cast<int64_t>(i)] = Vector3(verts[i].pos.x, verts[i].pos.y, verts[i].pos.z);
        norm_arr[static_cast<int64_t>(i)] = Vector3(verts[i].normal.x, verts[i].normal.y, verts[i].normal.z);
        uv_arr[static_cast<int64_t>(i)] = Vector2(verts[i].u, verts[i].v);
    }
    for (size_t i = 0; i < indices.size(); ++i) {
        idx_arr[static_cast<int64_t>(i)] = static_cast<int32_t>(indices[i]);
    }

    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = pos_arr;
    arrays[Mesh::ARRAY_NORMAL] = norm_arr;
    arrays[Mesh::ARRAY_TEX_UV] = uv_arr;
    arrays[Mesh::ARRAY_INDEX] = idx_arr;

    Ref<ArrayMesh> mesh;
    mesh.instantiate();
    mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);

    if (override_mat.is_valid()) {
        mesh->surface_set_material(0, override_mat);
    } else {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        mat->set_roughness(0.84f);
        mat->set_metallic(0.06f);
        mesh->surface_set_material(0, mat);
    }
    return mesh;
}

} // namespace

// =============================================================================
// XPBDDebrisPool3D
// =============================================================================

XPBDDebrisPool3D::~XPBDDebrisPool3D() {
    free_rendering_resources();
}

void XPBDDebrisPool3D::_ready() {
    add_to_group("xpbd_debris_pool");
    if (Engine::get_singleton()->is_editor_hint()) return;
    reset_pool();
}

void XPBDDebrisPool3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDDebrisPool3D::set_backend(int mode) {
    backend_ = static_cast<BackendMode>(std::clamp(mode, 0, 1));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        reset_pool();
    }
}

void XPBDDebrisPool3D::reset_pool() {
    free_rendering_resources();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    cpu_solver_ = std::make_unique<DebrisPoolSolver>(world ? world->job_system() : nullptr);

    uint32_t cap = static_cast<uint32_t>(capacity_);
    if (world) {
        cap = std::min(cap, world->profile().max_visual_debris);
    }
    cap = std::clamp(cap, 64u, 16384u);

    cpu_solver_->init(cap);
    cpu_solver_->config().ground_y = ground_y_;

    setup_multimesh(cap);

    cpu_mm_buffer_.resize(static_cast<int64_t>(cap * 16u));
    cpu_solver_->pack_multimesh_buffer(cpu_mm_buffer_.ptrw(), true);

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && multimesh_rid_.is_valid()) {
        rs->multimesh_set_buffer(multimesh_rid_, cpu_mm_buffer_);
    }

    bool wants_gpu = (backend_ == BACKEND_GPU_COMPUTE && rs && rs->get_rendering_device() != nullptr);
    gpu_active_ = wants_gpu;
    if (gpu_active_ && rs) {
        uint64_t gen = ++gpu_generation_;
        {
            std::lock_guard<std::mutex> lock(rt_mutex_);
            rt_init_mm_rid_ = multimesh_rid_;
            rt_init_capacity_ = cap;
            rt_step_snap_.config = cpu_solver_->config();
            rt_step_snap_.spawns.clear();
            rt_step_snap_.colliders.clear();
        }
        rs->call_on_render_thread(Callable(this, "_rt_init_gpu").bind(gen));
    }
}

void XPBDDebrisPool3D::clear_debris() {
    if (!cpu_solver_) return;
    cpu_solver_->clear();
    if (gpu_active_) {
        RenderingServer* rs = RenderingServer::get_singleton();
        if (rs) {
            {
                std::lock_guard<std::mutex> lock(rt_mutex_);
                rt_step_snap_.spawns.clear();
            }
            rs->call_on_render_thread(Callable(this, "_rt_clear_gpu").bind(gpu_generation_.load(std::memory_order_acquire)));
        }
    } else if (multimesh_rid_.is_valid()) {
        cpu_solver_->pack_multimesh_buffer(cpu_mm_buffer_.ptrw(), true);
        RenderingServer::get_singleton()->multimesh_set_buffer(multimesh_rid_, cpu_mm_buffer_);
    }
}

void XPBDDebrisPool3D::setup_multimesh(uint32_t count) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;

    // Default to a true jagged fractured convex polyhedron mesh (NOT a boxy cube!)
    if (debris_mesh_.is_null()) {
        debris_mesh_ = build_jagged_debris_mesh(material_);
    }

    multimesh_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(
        multimesh_rid_,
        static_cast<int32_t>(count),
        RenderingServer::MULTIMESH_TRANSFORM_3D,
        true,
        false,
        false
    );
    rs->multimesh_set_mesh(multimesh_rid_, debris_mesh_->get_rid());
    rs->multimesh_set_custom_aabb(
        multimesh_rid_,
        godot::AABB(Vector3(-80.0f, -10.0f, -80.0f), Vector3(160.0f, 80.0f, 160.0f))
    );

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, multimesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
}

void XPBDDebrisPool3D::enqueue_world_debris(
    const Transform3D& src_to_world,
    const std::vector<DebrisSpawnRequest>& local_requests
) {
    if (!cpu_solver_ || local_requests.empty()) return;

    Transform3D src_to_pool = get_global_transform().affine_inverse() * src_to_world;
    Quat rot_xform = basis_to_quat(src_to_pool.basis);

    for (const auto& req : local_requests) {
        DebrisSpawnRequest x = req;
        Vector3 p = src_to_pool.xform(Vector3(req.pos.x, req.pos.y, req.pos.z));
        Vector3 v = src_to_pool.basis.xform(Vector3(req.vel.x, req.vel.y, req.vel.z));
        Vector3 w = src_to_pool.basis.xform(Vector3(req.ang_vel.x, req.ang_vel.y, req.ang_vel.z));
        x.pos = {p.x, p.y, p.z};
        x.vel = {v.x, v.y, v.z};
        x.ang_vel = {w.x, w.y, w.z};
        x.rot = (rot_xform * req.rot).normalized();
        cpu_solver_->spawn(x);
    }
}

void XPBDDebrisPool3D::spawn_burst(
    const Vector3& world_pos,
    const Vector3& normal,
    int count,
    float speed_min,
    float speed_max,
    const Vector3& scale_vec,
    const Color& color,
    float lifetime
) {
    if (!cpu_solver_ || count <= 0) return;
    Transform3D inv_pool = get_global_transform().affine_inverse();
    Vector3 lp = inv_pool.xform(world_pos);
    Vector3 ln = inv_pool.basis.xform(normal).normalized();
    if (ln.length_squared() < 1e-4f) ln = Vector3(0.0f, 1.0f, 0.0f);

    count = std::clamp(count, 1, 512);
    for (int i = 0; i < count; ++i) {
        DebrisSpawnRequest req;
        req.pos = {
            lp.x + fast_rand_signed(rng_state_) * 0.18f,
            lp.y + fast_rand_signed(rng_state_) * 0.18f,
            lp.z + fast_rand_signed(rng_state_) * 0.18f
        };
        Vec3 dir{
            ln.x + fast_rand_signed(rng_state_) * 0.85f,
            ln.y + 0.35f + std::abs(fast_rand_signed(rng_state_)) * 0.75f,
            ln.z + fast_rand_signed(rng_state_) * 0.85f
        };
        float u = 0.5f * (fast_rand_signed(rng_state_) + 1.0f);
        float spd = speed_min + (speed_max - speed_min) * u;
        req.vel = dir.normalized() * spd;
        req.rot = Quat{fast_rand_signed(rng_state_), fast_rand_signed(rng_state_), fast_rand_signed(rng_state_), 1.0f}.normalized();
        req.ang_vel = {fast_rand_signed(rng_state_) * 12.0f, fast_rand_signed(rng_state_) * 12.0f, fast_rand_signed(rng_state_) * 12.0f};
        float sv = 0.65f + 0.70f * std::abs(fast_rand_signed(rng_state_));
        req.scale = {scale_vec.x * sv, scale_vec.y * sv, scale_vec.z * sv};
        req.color[0] = color.r; req.color[1] = color.g; req.color[2] = color.b; req.color[3] = color.a;
        req.lifetime = std::max(0.4f, lifetime * (0.75f + 0.5f * std::abs(fast_rand_signed(rng_state_))));
        cpu_solver_->spawn(req);
    }
}

void XPBDDebrisPool3D::_rt_init_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    RID mm_rid;
    uint32_t cap = 0;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        mm_rid = rt_init_mm_rid_;
        cap = rt_init_capacity_;
    }
    if (!rs || !mm_rid.is_valid() || cap == 0) {
        gpu_active_ = false;
        return;
    }
    RID mm_rd_buf = rs->multimesh_get_buffer_rd_rid(mm_rid);
    if (!mm_rd_buf.is_valid()) {
        gpu_active_ = false;
        return;
    }
    String sdir = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_debris_step.glsl")
        ? String("res://addons/xpbd_physics/shaders")
        : String("res://shaders");
    if (!gpu_compute_.initialize_on_render_thread(cap, mm_rd_buf, true, sdir)) {
        gpu_active_ = false;
    }
}

void XPBDDebrisPool3D::_rt_step_gpu(uint64_t gen, float dt) {
    if (gen != gpu_generation_.load(std::memory_order_acquire) || !gpu_compute_.is_initialized()) return;
    GpuStepSnapshot snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap.config = rt_step_snap_.config;
        snap.colliders = rt_step_snap_.colliders;
        snap.spawns.swap(rt_step_snap_.spawns);
    }
    gpu_compute_.step_on_render_thread(dt, snap.config, snap.spawns, snap.colliders);
}

void XPBDDebrisPool3D::_rt_clear_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    gpu_compute_.clear_on_render_thread();
}

void XPBDDebrisPool3D::_rt_cleanup_gpu() {
    gpu_compute_.cleanup_on_render_thread();
}

void XPBDDebrisPool3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !cpu_solver_) return;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, get_global_transform());
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    Transform3D inv_xform = get_global_transform().affine_inverse();
    cpu_solver_->config().ground_y = ground_y_;
    if (world) {
        Vector3 g = inv_xform.basis.xform(world->get_gravity());
        cpu_solver_->config().gravity = {g.x, g.y, g.z};
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_);
    } else {
        local_colliders_.clear();
    }

    if (gpu_active_ && rs) {
        std::vector<DebrisPoolSolver::SlotUpdate> newly_spawned;
        cpu_solver_->drain_gpu_spawn_updates(newly_spawned);
        {
            std::lock_guard<std::mutex> lock(rt_mutex_);
            rt_step_snap_.config = cpu_solver_->config();
            rt_step_snap_.colliders = local_colliders_;
            rt_step_snap_.spawns.insert(rt_step_snap_.spawns.end(), newly_spawned.begin(), newly_spawned.end());
        }
        rs->call_on_render_thread(
            Callable(this, "_rt_step_gpu").bind(gpu_generation_.load(std::memory_order_acquire), static_cast<float>(delta))
        );
        return;
    }

    std::vector<DebrisPoolSolver::SlotUpdate> discard;
    cpu_solver_->drain_gpu_spawn_updates(discard);

    cpu_solver_->set_colliders(local_colliders_);
    cpu_solver_->step(static_cast<float>(delta));
    if (world) world->report_node_step_ms(cpu_solver_->stats().step_ms);

    cpu_solver_->pack_multimesh_buffer(cpu_mm_buffer_.ptrw(), true);
    if (rs && multimesh_rid_.is_valid()) {
        rs->multimesh_set_buffer(multimesh_rid_, cpu_mm_buffer_);
    }
}

Dictionary XPBDDebrisPool3D::get_stats() const {
    Dictionary d;
    d["backend"] = gpu_active_ ? "GPU Compute (MultiMesh RD Zero-Readback)" : "CPU Multi-Threaded Debris";
    if (cpu_solver_) {
        const auto& st = cpu_solver_->stats();
        d["capacity"] = st.capacity;
        d["active_debris"] = gpu_active_ ? static_cast<uint64_t>(st.total_spawned) : static_cast<uint64_t>(st.active_count);
        d["total_spawned"] = static_cast<uint64_t>(st.total_spawned);
        d["step_ms"] = gpu_active_ ? 0.0 : st.step_ms;
    }
    return d;
}

XPBDDebrisPool3D* XPBDDebrisPool3D::find_pool(Node* from_node) {
    if (!from_node || !from_node->get_tree()) return nullptr;
    TypedArray<Node> nodes = from_node->get_tree()->get_nodes_in_group("xpbd_debris_pool");
    for (int64_t i = 0; i < nodes.size(); ++i) {
        if (auto* pool = Object::cast_to<XPBDDebrisPool3D>(nodes[i])) {
            return pool;
        }
    }
    return nullptr;
}

void XPBDDebrisPool3D::free_rendering_resources() {
    gpu_generation_.fetch_add(1, std::memory_order_acq_rel);
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && gpu_active_) {
        rs->call_on_render_thread(Callable(this, "_rt_cleanup_gpu"));
    }
    gpu_active_ = false;
    if (rs) {
        if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
        if (multimesh_rid_.is_valid()) { rs->free_rid(multimesh_rid_); multimesh_rid_ = RID(); }
    }
}

void XPBDDebrisPool3D::_bind_methods() {
    BIND_ENUM_CONSTANT(BACKEND_GPU_COMPUTE);
    BIND_ENUM_CONSTANT(BACKEND_CPU_MULTITHREADED);

    ClassDB::bind_method(D_METHOD("_rt_init_gpu", "gen"), &XPBDDebrisPool3D::_rt_init_gpu);
    ClassDB::bind_method(D_METHOD("_rt_step_gpu", "gen", "dt"), &XPBDDebrisPool3D::_rt_step_gpu);
    ClassDB::bind_method(D_METHOD("_rt_clear_gpu", "gen"), &XPBDDebrisPool3D::_rt_clear_gpu);
    ClassDB::bind_method(D_METHOD("_rt_cleanup_gpu"), &XPBDDebrisPool3D::_rt_cleanup_gpu);

    ClassDB::bind_method(D_METHOD("reset_pool"), &XPBDDebrisPool3D::reset_pool);
    ClassDB::bind_method(D_METHOD("clear_debris"), &XPBDDebrisPool3D::clear_debris);
    ClassDB::bind_method(D_METHOD("spawn_burst", "world_pos", "normal", "count", "speed_min", "speed_max", "scale_vec", "color", "lifetime"),
                         &XPBDDebrisPool3D::spawn_burst, DEFVAL(4.5f));
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDDebrisPool3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_backend", "mode"), &XPBDDebrisPool3D::set_backend);
    ClassDB::bind_method(D_METHOD("get_backend"), &XPBDDebrisPool3D::get_backend);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "GPU_Compute,CPU_MultiThreaded"),
                 "set_backend", "get_backend");

    ClassDB::bind_method(D_METHOD("set_capacity", "cap"), &XPBDDebrisPool3D::set_capacity);
    ClassDB::bind_method(D_METHOD("get_capacity"), &XPBDDebrisPool3D::get_capacity);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "capacity", PROPERTY_HINT_RANGE, "64,16384,64"),
                 "set_capacity", "get_capacity");

    ClassDB::bind_method(D_METHOD("set_ground_y", "y"), &XPBDDebrisPool3D::set_ground_y);
    ClassDB::bind_method(D_METHOD("get_ground_y"), &XPBDDebrisPool3D::get_ground_y);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "ground_y"), "set_ground_y", "get_ground_y");

    ClassDB::bind_method(D_METHOD("set_debris_mesh", "mesh"), &XPBDDebrisPool3D::set_debris_mesh);
    ClassDB::bind_method(D_METHOD("get_debris_mesh"), &XPBDDebrisPool3D::get_debris_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "debris_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_debris_mesh", "get_debris_mesh");

    ClassDB::bind_method(D_METHOD("set_material", "mat"), &XPBDDebrisPool3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDDebrisPool3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"),
                 "set_material", "get_material");
}

// =============================================================================
// XPBDDestructibleStructure3D (SOTA Single-Draw-Call GPU-Palette Voronoi Mesh!)
// =============================================================================

XPBDDestructibleStructure3D::~XPBDDestructibleStructure3D() {
    free_rendering_resources();
}

void XPBDDestructibleStructure3D::_ready() {
    if (!baked_asset_path_.is_empty() && FileAccess::file_exists(baked_asset_path_)) {
        if (!Engine::get_singleton()->is_editor_hint() || preview_in_editor_) {
            if (load_baked_file(baked_asset_path_)) return;
        }
    }
    if (Engine::get_singleton()->is_editor_hint()) {
        if (preview_in_editor_ && preset_ != PRESET_CUSTOM) {
            rebuild_structure();
        }
        return;
    }
    rebuild_structure();
}

void XPBDDestructibleStructure3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDDestructibleStructure3D::set_preset(int p) {
    preset_ = static_cast<StructurePreset>(std::clamp(p, 0, 5));
    if (is_inside_tree()) {
        if (!Engine::get_singleton()->is_editor_hint() || preview_in_editor_) {
            rebuild_structure();
        }
    }
}

void XPBDDestructibleStructure3D::set_preview_in_editor(bool p) {
    preview_in_editor_ = p;
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) {
        if (p && preset_ != PRESET_CUSTOM) rebuild_structure();
        else if (!p) free_rendering_resources();
    }
}

void XPBDDestructibleStructure3D::set_custom_albedo_texture(const Ref<Texture2D>& tex) {
    custom_albedo_texture_ = tex;
    apply_custom_texture_uniforms();
}

void XPBDDestructibleStructure3D::set_custom_normal_texture(const Ref<Texture2D>& tex) {
    custom_normal_texture_ = tex;
    apply_custom_texture_uniforms();
}

void XPBDDestructibleStructure3D::set_baked_asset_path(const String& p) {
    baked_asset_path_ = p;
    if (is_inside_tree() && !baked_asset_path_.is_empty() && FileAccess::file_exists(baked_asset_path_)) {
        if (!Engine::get_singleton()->is_editor_hint() || preview_in_editor_) {
            load_baked_file(baked_asset_path_);
        }
    }
}

void XPBDDestructibleStructure3D::apply_custom_texture_uniforms() {
    if (!voronoi_shader_mat_.is_valid()) return;
    voronoi_shader_mat_->set_shader_parameter("use_custom_albedo", custom_albedo_texture_.is_valid());
    if (custom_albedo_texture_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("custom_albedo_texture", custom_albedo_texture_);
    }
    voronoi_shader_mat_->set_shader_parameter("use_custom_normal", custom_normal_texture_.is_valid());
    if (custom_normal_texture_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("custom_normal_texture", custom_normal_texture_);
    }
}

void XPBDDestructibleStructure3D::set_quality_override(int q) {
    quality_override_ = static_cast<QualityOverride>(std::clamp(q, 0, 3));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint() && preset_ != PRESET_CUSTOM) {
        rebuild_structure();
    }
}

void XPBDDestructibleStructure3D::set_enable_godot_physics_colliders(bool e) {
    enable_godot_physics_colliders_ = e;
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
        if (!e && ps && static_body_rid_.is_valid()) {
            ps->body_set_space(static_body_rid_, RID());
        } else if (e && solver_ && !solver_->chunks().empty() && !static_body_rid_.is_valid()) {
            setup_static_physics_body();
        } else if (e && ps && static_body_rid_.is_valid() && get_world_3d().is_valid()) {
            ps->body_set_space(static_body_rid_, get_world_3d()->get_space());
        }
    }
}

void XPBDDestructibleStructure3D::set_collision_layer(uint32_t layer) {
    collision_layer_ = layer;
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (!ps) return;
    if (static_body_rid_.is_valid()) ps->body_set_collision_layer(static_body_rid_, layer);
    if (rubble_body_rid_.is_valid()) ps->body_set_collision_layer(rubble_body_rid_, layer);
    for (const auto& k : kinematic_slots_) {
        if (k.body_rid.is_valid()) ps->body_set_collision_layer(k.body_rid, layer);
    }
}

void XPBDDestructibleStructure3D::set_collision_mask(uint32_t mask) {
    collision_mask_ = mask;
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (!ps) return;
    if (static_body_rid_.is_valid()) ps->body_set_collision_mask(static_body_rid_, mask);
    if (rubble_body_rid_.is_valid()) ps->body_set_collision_mask(rubble_body_rid_, mask);
    for (const auto& k : kinematic_slots_) {
        if (k.body_rid.is_valid()) ps->body_set_collision_mask(k.body_rid, mask);
    }
}

void XPBDDestructibleStructure3D::apply_material_overrides_to_solver() {
    if (!solver_) return;
    solver_->reset_materials();
    for (size_t i = 0; i < has_material_override_.size(); ++i) {
        if (has_material_override_[i]) {
            solver_->set_material(static_cast<DestructionMaterialType>(i), material_overrides_[i]);
        }
    }
}

void XPBDDestructibleStructure3D::set_material_properties(int material_type, const Dictionary& props) {
    int idx = std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1);
    auto mt = static_cast<DestructionMaterialType>(idx);
    DestructionMaterial m = has_material_override_[static_cast<size_t>(idx)]
        ? material_overrides_[static_cast<size_t>(idx)]
        : DestructionMaterial::preset(mt);

    if (props.has("density")) m.density = std::max(50.0f, static_cast<float>(double(props["density"])));
    if (props.has("compressive_strength")) m.compressive_strength = std::max(1000.0f, static_cast<float>(double(props["compressive_strength"])));
    if (props.has("tensile_strength")) m.tensile_strength = std::max(1000.0f, static_cast<float>(double(props["tensile_strength"])));
    if (props.has("shear_strength")) m.shear_strength = std::max(1000.0f, static_cast<float>(double(props["shear_strength"])));
    if (props.has("bending_strength")) m.bending_strength = std::max(1000.0f, static_cast<float>(double(props["bending_strength"])));
    if (props.has("ductility")) m.ductility = std::clamp(static_cast<float>(double(props["ductility"])), 0.0f, 1.0f);
    if (props.has("restitution")) m.restitution = std::clamp(static_cast<float>(double(props["restitution"])), 0.0f, 0.95f);
    if (props.has("friction")) m.friction = std::clamp(static_cast<float>(double(props["friction"])), 0.01f, 1.5f);
    if (props.has("debris_burst_count")) m.debris_burst_count = static_cast<uint8_t>(std::clamp(static_cast<int>(props["debris_burst_count"]), 1, 24));
    if (props.has("color")) {
        Color c = props["color"];
        m.color[0] = c.r; m.color[1] = c.g; m.color[2] = c.b; m.color[3] = c.a;
    }

    has_material_override_[static_cast<size_t>(idx)] = true;
    material_overrides_[static_cast<size_t>(idx)] = m;
    if (solver_) {
        solver_->set_material(mt, m);
    }
}

Dictionary XPBDDestructibleStructure3D::get_material_properties(int material_type) const {
    int idx = std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1);
    auto mt = static_cast<DestructionMaterialType>(idx);
    DestructionMaterial m = solver_
        ? solver_->get_material(mt)
        : (has_material_override_[static_cast<size_t>(idx)] ? material_overrides_[static_cast<size_t>(idx)] : DestructionMaterial::preset(mt));

    Dictionary d;
    d["density"] = m.density;
    d["compressive_strength"] = m.compressive_strength;
    d["tensile_strength"] = m.tensile_strength;
    d["shear_strength"] = m.shear_strength;
    d["bending_strength"] = m.bending_strength;
    d["ductility"] = m.ductility;
    d["restitution"] = m.restitution;
    d["friction"] = m.friction;
    d["debris_burst_count"] = static_cast<int>(m.debris_burst_count);
    d["color"] = Color(m.color[0], m.color[1], m.color[2], m.color[3]);
    return d;
}

void XPBDDestructibleStructure3D::reset_material_overrides() {
    has_material_override_.fill(false);
    if (solver_) solver_->reset_materials();
}

void XPBDDestructibleStructure3D::apply_quality_to_solver() {
    if (!solver_) return;
    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    DestructionQualitySettings q;
    if (quality_override_ == QUALITY_AUTO_FROM_WORLD) {
        if (world) {
            q = world->profile().destruction_quality;
        } else {
            q = DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED);
        }
    } else {
        auto tier = static_cast<DestructionQualityTier>(static_cast<int>(quality_override_) - 1);
        q = DestructionQualitySettings::from_tier(tier);
    }
    active_quality_tier_ = q.tier;
    enable_walkable_rubble_ = walkable_rubble_override_ && q.enable_walkable_rubble_colliders;
    use_convex_physics_shapes_ = q.use_convex_physics_shapes;
    max_kinematic_physics_bodies_ = q.max_kinematic_physics_bodies;
    solver_->config().apply_quality(q);
    solver_->config().enable_stress_analysis = enable_stress_analysis_;
    solver_->config().load_scale = load_scale_;
    apply_material_overrides_to_solver();
}

void XPBDDestructibleStructure3D::set_show_stress_overlay(bool s) {
    show_stress_overlay_ = s;
    if (voronoi_shader_mat_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("stress_overlay", s ? 1.0f : 0.0f);
    }
    update_intact_visibility();
}

void XPBDDestructibleStructure3D::rebuild_structure() {
    free_rendering_resources();
    use_prefractured_artist_mesh_ = false;
    sdf_carvable_mode_ = false;
    live_sdf_.clear();
    sdf_carved_voxels_total_ = 0;
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    audio_cooldown_.fill(0.0f);
    emitted_audio_cues_ = 0;
    nav_dirty_ = false;
    nav_emit_timer_ = 0.0f;

    if (!baked_asset_path_.is_empty() && FileAccess::file_exists(baked_asset_path_) && preset_ == PRESET_CUSTOM) {
        if (load_baked_file(baked_asset_path_)) return;
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    switch (preset_) {
        case PRESET_WOODEN_BARREL:
            solver_->build_wooden_barrel({0, 0, 0}, barrel_radius_, barrel_height_, 14);
            break;
        case PRESET_BRICK_WALL:
            solver_->build_brick_wall({0, 0, 0}, static_cast<uint32_t>(wall_grid_.x), static_cast<uint32_t>(wall_grid_.y));
            break;
        case PRESET_TWO_STORY_BUILDING:
            solver_->build_multi_story_building({0, 0, 0}, static_cast<uint32_t>(building_floors_),
                                                building_size_.x, building_size_.z, building_size_.y);
            break;
        case PRESET_WOODEN_CRATE:
            solver_->build_wooden_crate({0, 0, 0}, {0.95f, 0.95f, 0.95f});
            break;
        case PRESET_FANTASY_WATCHTOWER:
            solver_->build_fantasy_watchtower({0, 0, 0});
            break;
        case PRESET_CUSTOM:
            break;
    }

    was_intact_ = true;
    if (!solver_->chunks().empty()) {
        setup_voronoi_mesh_and_palette();
        if (!Engine::get_singleton()->is_editor_hint()) {
            setup_static_physics_body();
        }
    }
    update_intact_visibility();
}

int XPBDDestructibleStructure3D::add_chunk(
    const Vector3& local_pos,
    const Vector3& half_extents,
    int material_type,
    int chunk_role,
    bool grounded,
    int parent_chunk
) {
    if (!solver_) {
        XPBDWorld3D* world = XPBDWorld3D::find_world(this);
        solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    }
    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    auto role = static_cast<ChunkRole>(std::clamp(chunk_role, 0, 2));
    uint16_t flags = grounded ? CHUNK_GROUNDED : CHUNK_NONE;
    uint32_t id = solver_->add_chunk(
        {local_pos.x, local_pos.y, local_pos.z},
        Quat{},
        {half_extents.x, half_extents.y, half_extents.z},
        mat, role, flags, parent_chunk
    );
    return static_cast<int>(id);
}

int XPBDDestructibleStructure3D::build_bonds_auto(float gap_tolerance, float strength_scale) {
    if (!solver_) return 0;
    uint32_t bonds = solver_->auto_generate_bonds(gap_tolerance, strength_scale);
    solver_->analyze_structure();
    if (!solver_->chunks().empty()) {
        free_rendering_resources();
        setup_voronoi_mesh_and_palette();
        setup_static_physics_body();
    }
    update_intact_visibility();
    return static_cast<int>(bonds);
}

int XPBDDestructibleStructure3D::import_chunks_from_node(
    Node3D* source_root,
    int default_material,
    float ground_epsilon,
    float gap_tolerance,
    float strength_scale
) {
    if (!source_root) return 0;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    const Transform3D inv_self = get_global_transform().affine_inverse();
    auto base_mat = static_cast<DestructionMaterialType>(std::clamp(default_material, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));

    std::vector<Node*> stack;
    stack.push_back(source_root);
    int imported = 0;
    uint32_t seed_ctr = 0xAA001100u;

    while (!stack.empty()) {
        Node* cur = stack.back();
        stack.pop_back();
        for (int i = 0; i < cur->get_child_count(); ++i) {
            stack.push_back(cur->get_child(i));
        }

        auto* mi = Object::cast_to<MeshInstance3D>(cur);
        if (!mi || mi->get_mesh().is_null()) continue;

        godot::AABB local_aabb = mi->get_aabb();
        if (local_aabb.size.length_squared() < 1e-6f) continue;

        Transform3D rel = inv_self * mi->get_global_transform();
        Vector3 sc = rel.basis.get_scale();
        Vector3 center = rel.xform(local_aabb.get_center());
        Vector3 he(
            std::max(0.015f, local_aabb.size.x * std::abs(sc.x) * 0.5f),
            std::max(0.015f, local_aabb.size.y * std::abs(sc.y) * 0.5f),
            std::max(0.015f, local_aabb.size.z * std::abs(sc.z) * 0.5f)
        );

        String lname = mi->get_name().to_lower();
        DestructionMaterialType mat = base_mat;
        ChunkRole role = ChunkRole::STRUCTURAL;
        FracturePattern pat = FracturePattern::ISOTROPIC;
        uint32_t sub_cells = 4u;

        if (lname.contains("glass") || lname.contains("window")) {
            mat = DestructionMaterialType::GLASS;
            role = ChunkRole::VISUAL_ONLY;
            pat = FracturePattern::RADIAL_SHARDS;
            sub_cells = 6u;
        } else if (lname.contains("ice") || lname.contains("frost") || lname.contains("glacier")) {
            mat = DestructionMaterialType::ICE;
            role = ChunkRole::PHYSICAL_DEBRIS;
            pat = FracturePattern::RADIAL_SHARDS;
            sub_cells = 6u;
        } else if (lname.contains("crystal") || lname.contains("mana") || lname.contains("gem")) {
            mat = DestructionMaterialType::CRYSTAL;
            role = ChunkRole::PHYSICAL_DEBRIS;
            pat = FracturePattern::RADIAL_SHARDS;
            sub_cells = 6u;
        } else if (lname.contains("cobble") || lname.contains("ruin") || lname.contains("fieldstone")) {
            mat = DestructionMaterialType::COBBLESTONE;
            role = ChunkRole::PHYSICAL_DEBRIS;
        } else if (lname.contains("stone") || lname.contains("granite") || lname.contains("castle") || lname.contains("ashlar")) {
            mat = DestructionMaterialType::STONE;
            role = ChunkRole::STRUCTURAL;
        } else if (lname.contains("timber") || lname.contains("log") || lname.contains("rafter")) {
            mat = DestructionMaterialType::TIMBER_LOG;
            role = ChunkRole::STRUCTURAL;
            pat = FracturePattern::WOOD_SPLINTER;
        } else if (lname.contains("visual") || lname.contains("trim") || lname.contains("hoop") || lname.contains("shingle")) {
            role = ChunkRole::VISUAL_ONLY;
            sub_cells = 1u;
        } else if (lname.contains("wood") || lname.contains("plank") || lname.contains("stave")) {
            mat = DestructionMaterialType::WOOD;
            role = ChunkRole::PHYSICAL_DEBRIS;
            pat = FracturePattern::WOOD_SPLINTER;
        } else if (lname.contains("brick") || lname.contains("wall")) {
            mat = DestructionMaterialType::BRICK;
            role = ChunkRole::PHYSICAL_DEBRIS;
        } else if (lname.contains("steel") || lname.contains("metal") || lname.contains("beam") || lname.contains("iron")) {
            mat = DestructionMaterialType::STEEL;
            role = ChunkRole::STRUCTURAL;
        }

        // Auto-fracture each imported kitbash element into jagged Voronoi polyhedra (scaled by quality tier!)
        uint32_t scaled_cells = (sub_cells <= 1u)
            ? 1u
            : std::max(2u, static_cast<uint32_t>(std::round(static_cast<float>(sub_cells) * solver_->config().voronoi_detail_scale)));
        ConvexPolyhedron box = make_convex_box({he.x, he.y, he.z});
        auto ids = solver_->add_voronoi_element(
            box, {center.x, center.y, center.z}, scaled_cells, pat, mat, role,
            ground_epsilon, strength_scale, seed_ctr++
        );
        imported += static_cast<int>(ids.size());
    }

    source_root->set_visible(false);
    preset_ = PRESET_CUSTOM;
    use_prefractured_artist_mesh_ = false;
    was_intact_ = true;
    build_bonds_auto(gap_tolerance, strength_scale);
    return imported;
}

int XPBDDestructibleStructure3D::import_prefractured_scene(
    Node3D* source_root,
    int default_material,
    float ground_epsilon,
    float gap_tolerance,
    float strength_scale
) {
    if (!source_root) return 0;

    free_rendering_resources();
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    const Transform3D inv_self = get_global_transform().affine_inverse();
    auto base_mat = static_cast<DestructionMaterialType>(std::clamp(default_material, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));

    std::vector<Node*> stack;
    stack.push_back(source_root);
    int imported = 0;

    while (!stack.empty()) {
        Node* cur = stack.back();
        stack.pop_back();
        for (int i = 0; i < cur->get_child_count(); ++i) {
            stack.push_back(cur->get_child(i));
        }

        auto* mi = Object::cast_to<MeshInstance3D>(cur);
        if (!mi || mi->get_mesh().is_null()) continue;
        Ref<Mesh> mesh = mi->get_mesh();
        const int32_t surf_count = mesh->get_surface_count();
        if (surf_count <= 0) continue;

        const Transform3D rel = inv_self * mi->get_global_transform();
        const Basis norm_basis = rel.basis.inverse().transposed();

        // Collect ALL surfaces of the artist chunk!
        // Blender Cell Fracture convention: Surface 0 = exterior PBR, Surface 1+ = interior fracture caps!
        std::vector<ArtistTriVertex> cell_verts;
        std::vector<uint32_t> cell_indices;
        for (int32_t s = 0; s < surf_count; ++s) {
            Array surf = mesh->surface_get_arrays(s);
            if (surf.size() <= Mesh::ARRAY_VERTEX) continue;
            PackedVector3Array verts = surf[Mesh::ARRAY_VERTEX];
            if (verts.is_empty()) continue;

            PackedVector3Array norms = (surf.size() > Mesh::ARRAY_NORMAL && surf[Mesh::ARRAY_NORMAL].get_type() == Variant::PACKED_VECTOR3_ARRAY)
                ? PackedVector3Array(surf[Mesh::ARRAY_NORMAL]) : PackedVector3Array();
            PackedVector2Array uvs = (surf.size() > Mesh::ARRAY_TEX_UV && surf[Mesh::ARRAY_TEX_UV].get_type() == Variant::PACKED_VECTOR2_ARRAY)
                ? PackedVector2Array(surf[Mesh::ARRAY_TEX_UV]) : PackedVector2Array();
            PackedInt32Array idx = (surf.size() > Mesh::ARRAY_INDEX && surf[Mesh::ARRAY_INDEX].get_type() == Variant::PACKED_INT32_ARRAY)
                ? PackedInt32Array(surf[Mesh::ARRAY_INDEX]) : PackedInt32Array();

            const uint32_t base_v = static_cast<uint32_t>(cell_verts.size());
            const float interior_flag = (s > 0) ? 1.0f : 0.0f;
            for (int64_t vi = 0; vi < verts.size(); ++vi) {
                Vector3 sp = rel.xform(verts[vi]);
                Vector3 sn = (vi < norms.size()) ? norm_basis.xform(norms[vi]).normalized() : Vector3(0, 1, 0);
                Vector2 uv = (vi < uvs.size()) ? uvs[vi] : Vector2(sp.x, sp.y);
                ArtistTriVertex av;
                av.pos = {sp.x, sp.y, sp.z};
                av.normal = {sn.x, sn.y, sn.z};
                av.u = uv.x;
                av.v = uv.y;
                av.is_interior = interior_flag;
                cell_verts.push_back(av);
            }
            if (!idx.is_empty()) {
                for (int64_t k = 0; k < idx.size(); ++k) cell_indices.push_back(base_v + static_cast<uint32_t>(idx[k]));
            } else {
                for (int64_t k = 0; k < verts.size(); ++k) cell_indices.push_back(base_v + static_cast<uint32_t>(k));
            }
        }
        if (cell_verts.empty() || cell_indices.size() < 3) continue;

        // Compute EXACT signed tetrahedron volume & volume-weighted centroid (no AABB mass overestimation!)
        MeshMassProperties mp = compute_mesh_volume_and_centroid(cell_verts, cell_indices);
        Vec3 he = (mp.aabb_max - mp.aabb_min) * 0.5f;
        he = {std::max(0.02f, he.x), std::max(0.02f, he.y), std::max(0.02f, he.z)};

        String lname = mi->get_name().to_lower();
        DestructionMaterialType mat = base_mat;
        ChunkRole role = ChunkRole::STRUCTURAL;
        if (lname.contains("glass") || lname.contains("window")) { mat = DestructionMaterialType::GLASS; role = ChunkRole::VISUAL_ONLY; }
        else if (lname.contains("ice") || lname.contains("frost")) { mat = DestructionMaterialType::ICE; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("crystal") || lname.contains("mana")) { mat = DestructionMaterialType::CRYSTAL; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("cobble") || lname.contains("ruin")) { mat = DestructionMaterialType::COBBLESTONE; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("stone") || lname.contains("granite")) { mat = DestructionMaterialType::STONE; role = ChunkRole::STRUCTURAL; }
        else if (lname.contains("timber") || lname.contains("log")) { mat = DestructionMaterialType::TIMBER_LOG; role = ChunkRole::STRUCTURAL; }
        else if (lname.contains("wood") || lname.contains("plank")) { mat = DestructionMaterialType::WOOD; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("brick") || lname.contains("wall")) { mat = DestructionMaterialType::BRICK; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("steel") || lname.contains("iron")) { mat = DestructionMaterialType::STEEL; role = ChunkRole::STRUCTURAL; }

        uint16_t flags = (role != ChunkRole::VISUAL_ONLY && mp.aabb_min.y <= ground_epsilon) ? CHUNK_GROUNDED : CHUNK_NONE;
        uint32_t cid = solver_->add_chunk(mp.centroid, Quat{}, he, mat, role, flags, -1);

        auto& ch = solver_->chunks()[cid];
        const auto& mprops = solver_->get_material(mat);
        ch.mass = std::max(0.4f, mp.volume * mprops.density);
        ch.geometry.unique_verts.clear();
        const size_t step_h = std::max<size_t>(1u, cell_verts.size() / 24u);
        for (size_t vi = 0; vi < cell_verts.size(); vi += step_h) {
            ch.geometry.unique_verts.push_back(cell_verts[vi].pos - mp.centroid);
        }

        const bool translucent = is_translucent_material(mat);
        auto& dst_v = translucent ? artist_glass_verts_ : artist_opaque_verts_;
        auto& dst_i = translucent ? artist_glass_indices_ : artist_opaque_indices_;
        const uint32_t out_base = static_cast<uint32_t>(dst_v.size());

        for (const auto& av : cell_verts) {
            PackedChunkVertex pv;
            pv.pos = av.pos - mp.centroid;
            pv.normal = av.normal;
            pv.u = av.u;
            pv.v = av.v;
            pv.chunk_id = cid;
            pv.is_interior = av.is_interior;
            for (int c = 0; c < 4; ++c) pv.color[c] = ch.color[c];
            dst_v.push_back(pv);
        }
        for (uint32_t idx_v : cell_indices) {
            dst_i.push_back(out_base + idx_v);
        }
        ++imported;
    }

    source_root->set_visible(false);
    preset_ = PRESET_CUSTOM;
    use_prefractured_artist_mesh_ = (imported > 0);
    was_intact_ = true;
    build_bonds_auto(gap_tolerance, strength_scale);
    return imported;
}

int XPBDDestructibleStructure3D::bake_mesh_node(
    Node3D* source_root,
    int cells_per_mesh,
    int default_material,
    int fracture_pattern,
    float ground_epsilon,
    float gap_tolerance,
    float strength_scale
) {
    if (!source_root) return 0;

    free_rendering_resources();
    sdf_carvable_mode_ = false;
    live_sdf_.clear();
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    const Transform3D inv_self = get_global_transform().affine_inverse();
    auto base_mat = static_cast<DestructionMaterialType>(std::clamp(default_material, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    auto base_pat = static_cast<FracturePattern>(std::clamp(fracture_pattern, 0, 2));
    uint32_t seed_ctr = 0x5DF00100u;
    int total_chunks = 0;

    std::vector<Node*> stack;
    stack.push_back(source_root);
    while (!stack.empty()) {
        Node* cur = stack.back();
        stack.pop_back();
        for (int i = 0; i < cur->get_child_count(); ++i) stack.push_back(cur->get_child(i));

        auto* mi = Object::cast_to<MeshInstance3D>(cur);
        if (!mi || mi->get_mesh().is_null()) continue;
        Ref<Mesh> mesh = mi->get_mesh();
        if (mesh->get_surface_count() <= 0) continue;

        const Transform3D rel = inv_self * mi->get_global_transform();
        const Basis norm_basis = rel.basis.inverse().transposed();

        std::vector<ArtistTriVertex> src_verts;
        std::vector<uint32_t> src_indices;
        for (int32_t s = 0; s < mesh->get_surface_count(); ++s) {
            Array surf = mesh->surface_get_arrays(s);
            if (surf.size() <= Mesh::ARRAY_VERTEX) continue;
            PackedVector3Array verts = surf[Mesh::ARRAY_VERTEX];
            if (verts.is_empty()) continue;
            PackedVector3Array norms = (surf.size() > Mesh::ARRAY_NORMAL && surf[Mesh::ARRAY_NORMAL].get_type() == Variant::PACKED_VECTOR3_ARRAY)
                ? PackedVector3Array(surf[Mesh::ARRAY_NORMAL]) : PackedVector3Array();
            PackedVector2Array uvs = (surf.size() > Mesh::ARRAY_TEX_UV && surf[Mesh::ARRAY_TEX_UV].get_type() == Variant::PACKED_VECTOR2_ARRAY)
                ? PackedVector2Array(surf[Mesh::ARRAY_TEX_UV]) : PackedVector2Array();
            PackedInt32Array idx = (surf.size() > Mesh::ARRAY_INDEX && surf[Mesh::ARRAY_INDEX].get_type() == Variant::PACKED_INT32_ARRAY)
                ? PackedInt32Array(surf[Mesh::ARRAY_INDEX]) : PackedInt32Array();

            const uint32_t base_v = static_cast<uint32_t>(src_verts.size());
            for (int64_t vi = 0; vi < verts.size(); ++vi) {
                Vector3 sp = rel.xform(verts[vi]);
                Vector3 sn = (vi < norms.size()) ? norm_basis.xform(norms[vi]).normalized() : Vector3(0, 1, 0);
                Vector2 uv = (vi < uvs.size()) ? uvs[vi] : Vector2(sp.x, sp.y);
                ArtistTriVertex av;
                av.pos = {sp.x, sp.y, sp.z};
                av.normal = {sn.x, sn.y, sn.z};
                av.u = uv.x;
                av.v = uv.y;
                av.is_interior = (s > 0) ? 1.0f : 0.0f;
                src_verts.push_back(av);
            }
            if (!idx.is_empty()) {
                for (int64_t k = 0; k < idx.size(); ++k) src_indices.push_back(base_v + static_cast<uint32_t>(idx[k]));
            } else {
                for (int64_t k = 0; k < verts.size(); ++k) src_indices.push_back(base_v + static_cast<uint32_t>(k));
            }
        }
        if (src_verts.empty() || src_indices.size() < 3) continue;

        String lname = mi->get_name().to_lower();
        DestructionMaterialType mat = base_mat;
        ChunkRole role = ChunkRole::STRUCTURAL;
        FracturePattern pat = base_pat;
        if (lname.contains("glass") || lname.contains("window")) { mat = DestructionMaterialType::GLASS; role = ChunkRole::VISUAL_ONLY; pat = FracturePattern::RADIAL_SHARDS; }
        else if (lname.contains("ice") || lname.contains("frost")) { mat = DestructionMaterialType::ICE; role = ChunkRole::PHYSICAL_DEBRIS; pat = FracturePattern::RADIAL_SHARDS; }
        else if (lname.contains("crystal") || lname.contains("mana")) { mat = DestructionMaterialType::CRYSTAL; role = ChunkRole::PHYSICAL_DEBRIS; pat = FracturePattern::RADIAL_SHARDS; }
        else if (lname.contains("cobble") || lname.contains("ruin")) { mat = DestructionMaterialType::COBBLESTONE; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("stone") || lname.contains("granite") || lname.contains("arch")) { mat = DestructionMaterialType::STONE; role = ChunkRole::STRUCTURAL; }
        else if (lname.contains("timber") || lname.contains("log")) { mat = DestructionMaterialType::TIMBER_LOG; role = ChunkRole::STRUCTURAL; pat = FracturePattern::WOOD_SPLINTER; }
        else if (lname.contains("wood") || lname.contains("plank")) { mat = DestructionMaterialType::WOOD; role = ChunkRole::PHYSICAL_DEBRIS; pat = FracturePattern::WOOD_SPLINTER; }
        else if (lname.contains("brick") || lname.contains("wall")) { mat = DestructionMaterialType::BRICK; role = ChunkRole::PHYSICAL_DEBRIS; }
        else if (lname.contains("steel") || lname.contains("iron")) { mat = DestructionMaterialType::STEEL; role = ChunkRole::STRUCTURAL; }

        uint32_t scaled_cells = std::max(2u, static_cast<uint32_t>(std::round(static_cast<float>(std::clamp(cells_per_mesh, 2, 48)) * solver_->config().voronoi_detail_scale)));
        uint32_t sdf_res = (active_quality_tier_ == DestructionQualityTier::LOW_END) ? 16u : 22u;
        bool rough_int = solver_->config().displace_interior_faces && (mat != DestructionMaterialType::GLASS);

        ArbitraryMeshFractureResult res = slice_arbitrary_mesh_voronoi(
            src_verts, src_indices, scaled_cells, pat, rough_int, 0.022f, seed_ctr++, sdf_res
        );

        std::vector<uint32_t> created_ids;
        created_ids.reserve(res.cells.size());
        const auto& mprops = solver_->get_material(mat);
        const bool translucent = is_translucent_material(mat);
        auto& dst_v = translucent ? artist_glass_verts_ : artist_opaque_verts_;
        auto& dst_i = translucent ? artist_glass_indices_ : artist_opaque_indices_;

        for (const auto& cell : res.cells) {
            float min_y = cell.centroid.y - cell.half_extents.y;
            uint16_t flags = (role != ChunkRole::VISUAL_ONLY && min_y <= ground_epsilon) ? CHUNK_GROUNDED : CHUNK_NONE;
            uint32_t cid = solver_->add_chunk(cell.centroid, Quat{}, cell.half_extents, mat, role, flags, -1);
            auto& ch = solver_->chunks()[cid];
            ch.mass = std::max(0.4f, cell.volume * mprops.density);
            ch.geometry.unique_verts = cell.hull_verts;

            const uint32_t out_base = static_cast<uint32_t>(dst_v.size());
            for (const auto& av : cell.verts) {
                PackedChunkVertex pv;
                pv.pos = av.pos;
                pv.normal = av.normal;
                pv.u = av.u;
                pv.v = av.v;
                pv.chunk_id = cid;
                pv.is_interior = av.is_interior;
                for (int c = 0; c < 4; ++c) pv.color[c] = ch.color[c];
                dst_v.push_back(pv);
            }
            for (uint32_t idx_v : cell.indices) dst_i.push_back(out_base + idx_v);
            created_ids.push_back(cid);
            ++total_chunks;
        }

        if (role != ChunkRole::VISUAL_ONLY) {
            for (const auto& b : res.bonds) {
                if (b.cell_a < created_ids.size() && b.cell_b < created_ids.size()) {
                    solver_->add_bond(created_ids[b.cell_a], created_ids[b.cell_b],
                                      b.contact_point, b.contact_normal, b.contact_area, strength_scale);
                }
            }
        }
    }

    source_root->set_visible(false);
    preset_ = PRESET_CUSTOM;
    use_prefractured_artist_mesh_ = (total_chunks > 0);
    was_intact_ = true;
    build_bonds_auto(gap_tolerance, strength_scale);
    return total_chunks;
}

bool XPBDDestructibleStructure3D::bake_to_file(const String& file_path) const {
    if (!solver_ || solver_->chunks().empty() || file_path.is_empty()) return false;

    std::vector<PackedChunkVertex> ov, gv;
    std::vector<uint32_t> oi, gi;
    if (use_prefractured_artist_mesh_) {
        ov = artist_opaque_verts_;
        oi = artist_opaque_indices_;
        gv = artist_glass_verts_;
        gi = artist_glass_indices_;
    } else {
        solver_->build_unified_chunk_mesh_split(ov, oi, gv, gi, 0.85f);
    }

    BakedDestructionAsset asset = BakedDestructionAsset::capture_from_solver(*solver_, ov, oi, gv, gi);
    std::vector<uint8_t> bin = asset.serialize_binary();
    if (bin.empty()) return false;

    Ref<FileAccess> fa = FileAccess::open(file_path, FileAccess::WRITE);
    if (!fa.is_valid()) return false;
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(bin.size()));
    std::memcpy(bytes.ptrw(), bin.data(), bin.size());
    fa->store_buffer(bytes);
    fa->close();
    return true;
}

bool XPBDDestructibleStructure3D::load_baked_file(const String& file_path) {
    if (file_path.is_empty() || !FileAccess::file_exists(file_path)) return false;
    Ref<FileAccess> fa = FileAccess::open(file_path, FileAccess::READ);
    if (!fa.is_valid()) return false;

    PackedByteArray bytes = fa->get_buffer(fa->get_length());
    fa->close();
    if (bytes.is_empty()) return false;

    BakedDestructionAsset asset;
    if (!BakedDestructionAsset::deserialize_binary(bytes.ptr(), static_cast<size_t>(bytes.size()), asset)) {
        return false;
    }

    free_rendering_resources();
    sdf_carvable_mode_ = false;
    live_sdf_.clear();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();
    if (!asset.restore_into_solver(*solver_)) return false;

    artist_opaque_verts_ = std::move(asset.opaque_verts);
    artist_opaque_indices_ = std::move(asset.opaque_indices);
    artist_glass_verts_ = std::move(asset.glass_verts);
    artist_glass_indices_ = std::move(asset.glass_indices);
    use_prefractured_artist_mesh_ = true;
    preset_ = PRESET_CUSTOM;
    was_intact_ = true;

    setup_voronoi_mesh_and_palette();
    if (!Engine::get_singleton()->is_editor_hint()) {
        setup_static_physics_body();
    }
    update_intact_visibility();
    return true;
}

void XPBDDestructibleStructure3D::build_sdf_carvable_rock(const Vector3& radii, int material_type) {
    free_rendering_resources();
    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    uint32_t res = (active_quality_tier_ == DestructionQualityTier::LOW_END) ? 18u : 26u;
    live_sdf_.build_ellipsoid_sdf({radii.x, radii.y, radii.z}, res, 0.14f);

    uint32_t cid = solver_->add_chunk({0.0f, radii.y, 0.0f}, Quat{}, {radii.x, radii.y, radii.z}, mat, ChunkRole::STRUCTURAL, CHUNK_GROUNDED, -1);
    const auto& ch = solver_->chunks()[cid];

    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    if (is_translucent_material(mat)) {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_glass_verts_, artist_glass_indices_);
    } else {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_opaque_verts_, artist_opaque_indices_);
    }

    sdf_carvable_mode_ = true;
    sdf_carved_voxels_total_ = 0;
    use_prefractured_artist_mesh_ = true;
    preset_ = PRESET_CUSTOM;
    was_intact_ = true;

    setup_voronoi_mesh_and_palette();
    if (!Engine::get_singleton()->is_editor_hint()) {
        setup_static_physics_body();
    }
    update_intact_visibility();
}

int XPBDDestructibleStructure3D::carve_sdf_crater(const Vector3& world_center, float radius, float noise_amp) {
    if (!sdf_carvable_mode_ || !live_sdf_.valid() || !solver_ || solver_->chunks().empty()) return 0;

    const auto& ch = solver_->chunks()[0];
    Transform3D gx = get_global_transform();
    Vector3 local_p = gx.affine_inverse().xform(world_center);
    Vec3 sdf_c{local_p.x - ch.pos.x, local_p.y - ch.pos.y, local_p.z - ch.pos.z};

    std::vector<Vec3> carved_pts;
    uint32_t carved = live_sdf_.carve_crater(sdf_c, radius, noise_amp, &carved_pts);
    if (carved == 0) return 0;
    sdf_carved_voxels_total_ += carved;

    // Re-extract crisp Surface Nets mesh with craggy interior crater walls tagged is_interior=1.0!
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    if (is_translucent_material(ch.material)) {
        live_sdf_.extract_surface_mesh(0u, ch.color, 0.9f, artist_glass_verts_, artist_glass_indices_);
    } else {
        live_sdf_.extract_surface_mesh(0u, ch.color, 0.9f, artist_opaque_verts_, artist_opaque_indices_);
    }

    // Emit physical visual rubble chunks from the carved volume into SharedDebrisPool!
    if (XPBDDebrisPool3D* pool = resolve_debris_pool()) {
        Color col(ch.color[0], ch.color[1], ch.color[2], ch.color[3]);
        for (size_t i = 0; i < std::min<size_t>(carved_pts.size(), 10u); ++i) {
            Vector3 wp = gx.xform(Vector3(ch.pos.x + carved_pts[i].x, ch.pos.y + carved_pts[i].y, ch.pos.z + carved_pts[i].z));
            Vector3 out_n = (wp - world_center).normalized();
            pool->spawn_burst(wp, out_n, 2, 2.2f, 6.4f, Vector3(0.08f, 0.06f, 0.09f), col, 4.2f);
        }
    }

    // Swap in a fresh ArrayMesh cleanly via RenderingServer::instance_set_base (avoids in-flight clear_surfaces() hazard on Metal 4.0!)
    const auto& verts = is_translucent_material(ch.material) ? artist_glass_verts_ : artist_opaque_verts_;
    const auto& indices = is_translucent_material(ch.material) ? artist_glass_indices_ : artist_opaque_indices_;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid() && !verts.empty() && !indices.empty()) {
        PackedVector3Array pos_arr;
        PackedVector3Array norm_arr;
        PackedVector2Array uv_arr;
        PackedVector2Array uv2_arr;
        PackedColorArray col_arr;
        PackedInt32Array idx_arr;
        pos_arr.resize(static_cast<int64_t>(verts.size()));
        norm_arr.resize(static_cast<int64_t>(verts.size()));
        uv_arr.resize(static_cast<int64_t>(verts.size()));
        uv2_arr.resize(static_cast<int64_t>(verts.size()));
        col_arr.resize(static_cast<int64_t>(verts.size()));
        idx_arr.resize(static_cast<int64_t>(indices.size()));
        for (size_t i = 0; i < verts.size(); ++i) {
            const auto& v = verts[i];
            int64_t k = static_cast<int64_t>(i);
            pos_arr[k] = Vector3(v.pos.x, v.pos.y, v.pos.z);
            norm_arr[k] = Vector3(v.normal.x, v.normal.y, v.normal.z);
            uv_arr[k] = Vector2(v.u, v.v);
            uv2_arr[k] = Vector2(static_cast<float>(v.chunk_id) + 0.5f, v.is_interior);
            col_arr[k] = Color(v.color[0], v.color[1], v.color[2], v.color[3]);
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            idx_arr[static_cast<int64_t>(i)] = static_cast<int32_t>(indices[i]);
        }
        Array arrays;
        arrays.resize(Mesh::ARRAY_MAX);
        arrays[Mesh::ARRAY_VERTEX] = pos_arr;
        arrays[Mesh::ARRAY_NORMAL] = norm_arr;
        arrays[Mesh::ARRAY_TEX_UV] = uv_arr;
        arrays[Mesh::ARRAY_TEX_UV2] = uv2_arr;
        arrays[Mesh::ARRAY_COLOR] = col_arr;
        arrays[Mesh::ARRAY_INDEX] = idx_arr;

        Ref<ArrayMesh> fresh_mesh;
        fresh_mesh.instantiate();
        fresh_mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
        fresh_mesh->set_custom_aabb(godot::AABB(Vector3(-28.0f, -6.0f, -28.0f), Vector3(56.0f, 36.0f, 56.0f)));
        if (is_translucent_material(ch.material) && glass_shader_mat_.is_valid()) {
            fresh_mesh->surface_set_material(0, glass_shader_mat_);
        } else if (voronoi_shader_mat_.is_valid()) {
            fresh_mesh->surface_set_material(0, material_.is_valid() ? material_ : Ref<Material>(voronoi_shader_mat_));
        }
        rs->instance_set_base(instance_rid_, fresh_mesh->get_rid());
        unified_mesh_ = fresh_mesh;
    }
    record_scorch_spot(local_p, radius * 1.1f);
    mark_navigation_dirty(world_center, radius + 0.35f);
    emit_signal("audio_cue", world_center, static_cast<int>(ch.material), std::clamp(radius * 2.0f, 0.5f, 2.5f), 0);
    ++emitted_audio_cues_;
    return static_cast<int>(carved);
}

Dictionary XPBDDestructibleStructure3D::raycast_world(
    const Vector3& world_origin,
    const Vector3& world_dir,
    float max_dist
) const {
    Dictionary d;
    d["hit"] = false;
    if (!solver_) return d;

    Transform3D gx = get_global_transform();
    Transform3D inv = gx.affine_inverse();
    Vector3 lo = inv.xform(world_origin);
    Vector3 ld = inv.basis.xform(world_dir).normalized();

    RaycastChunkHit r = solver_->raycast({lo.x, lo.y, lo.z}, {ld.x, ld.y, ld.z}, max_dist);
    if (!r.hit) return d;

    Vector3 wp = gx.xform(Vector3(r.point.x, r.point.y, r.point.z));
    Vector3 wn = gx.basis.xform(Vector3(r.normal.x, r.normal.y, r.normal.z)).normalized();
    const auto& ch = solver_->chunks()[r.chunk_index];

    d["hit"] = true;
    d["chunk_index"] = static_cast<int>(r.chunk_index);
    d["distance"] = wp.distance_to(world_origin);
    d["position"] = wp;
    d["normal"] = wn;
    d["role"] = static_cast<int>(ch.role);
    d["material"] = static_cast<int>(ch.material);
    return d;
}

Dictionary XPBDDestructibleStructure3D::query_impact_at_point(const Vector3& world_pos, float radius) const {
    Dictionary d;
    d["hit"] = false;
    d["speed"] = 0.0f;
    d["mass"] = 0.0f;
    d["momentum"] = 0.0f;
    d["damage_hint"] = 0.0f;
    d["material"] = 0;
    d["velocity"] = Vector3();
    if (!solver_) return d;

    Transform3D gx = get_global_transform();
    Vector3 lp = gx.affine_inverse().xform(world_pos);
    ImpactMomentumQuery q = solver_->query_impact_at_point({lp.x, lp.y, lp.z}, radius);
    if (!q.hit) return d;

    Vector3 wv = gx.basis.xform(Vector3(q.velocity.x, q.velocity.y, q.velocity.z));
    d["hit"] = true;
    d["speed"] = q.speed;
    d["mass"] = q.mass;
    d["momentum"] = q.momentum;
    d["damage_hint"] = q.damage_hint;
    d["material"] = static_cast<int>(q.material);
    d["velocity"] = wv;
    return d;
}

void XPBDDestructibleStructure3D::setup_voronoi_mesh_and_palette() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_ || solver_->chunks().empty()) return;

    const uint32_t chunk_count = static_cast<uint32_t>(solver_->chunks().size());

    // 1. Build dual-surface unified ArrayMesh:
    //    Uses exact artist vertices/UVs if imported via import_prefractured_scene(),
    //    or exact 3D Voronoi polyhedra from solver_->build_unified_chunk_mesh_split()!
    std::vector<PackedChunkVertex> opaque_verts, glass_verts;
    std::vector<uint32_t> opaque_indices, glass_indices;
    if (use_prefractured_artist_mesh_) {
        opaque_verts = artist_opaque_verts_;
        opaque_indices = artist_opaque_indices_;
        glass_verts = artist_glass_verts_;
        glass_indices = artist_glass_indices_;
    } else {
        solver_->build_unified_chunk_mesh_split(opaque_verts, opaque_indices, glass_verts, glass_indices, 0.85f);
    }
    if (opaque_verts.empty() && glass_verts.empty()) return;

    auto add_packed_surface = [](const Ref<ArrayMesh>& mesh,
                                 const std::vector<PackedChunkVertex>& verts,
                                 const std::vector<uint32_t>& indices) -> int32_t {
        if (verts.empty() || indices.empty()) return -1;
        PackedVector3Array pos_arr;
        PackedVector3Array norm_arr;
        PackedVector2Array uv_arr;
        PackedVector2Array uv2_arr;
        PackedColorArray col_arr;
        PackedInt32Array idx_arr;

        pos_arr.resize(static_cast<int64_t>(verts.size()));
        norm_arr.resize(static_cast<int64_t>(verts.size()));
        uv_arr.resize(static_cast<int64_t>(verts.size()));
        uv2_arr.resize(static_cast<int64_t>(verts.size()));
        col_arr.resize(static_cast<int64_t>(verts.size()));
        idx_arr.resize(static_cast<int64_t>(indices.size()));

        for (size_t i = 0; i < verts.size(); ++i) {
            const auto& v = verts[i];
            int64_t k = static_cast<int64_t>(i);
            pos_arr[k] = Vector3(v.pos.x, v.pos.y, v.pos.z);
            norm_arr[k] = Vector3(v.normal.x, v.normal.y, v.normal.z);
            uv_arr[k] = Vector2(v.u, v.v);
            uv2_arr[k] = Vector2(static_cast<float>(v.chunk_id) + 0.5f, v.is_interior);
            col_arr[k] = Color(v.color[0], v.color[1], v.color[2], v.color[3]);
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            idx_arr[static_cast<int64_t>(i)] = static_cast<int32_t>(indices[i]);
        }

        Array arrays;
        arrays.resize(Mesh::ARRAY_MAX);
        arrays[Mesh::ARRAY_VERTEX] = pos_arr;
        arrays[Mesh::ARRAY_NORMAL] = norm_arr;
        arrays[Mesh::ARRAY_TEX_UV] = uv_arr;
        arrays[Mesh::ARRAY_TEX_UV2] = uv2_arr;
        arrays[Mesh::ARRAY_COLOR] = col_arr;
        arrays[Mesh::ARRAY_INDEX] = idx_arr;

        int32_t surf_idx = mesh->get_surface_count();
        mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
        return surf_idx;
    };

    unified_mesh_.instantiate();
    int32_t opaque_surf = add_packed_surface(unified_mesh_, opaque_verts, opaque_indices);
    int32_t glass_surf = add_packed_surface(unified_mesh_, glass_verts, glass_indices);
    // Generous custom AABB so GPU-displaced falling chunks are never frustum-culled!
    unified_mesh_->set_custom_aabb(godot::AABB(Vector3(-28.0f, -6.0f, -28.0f), Vector3(56.0f, 36.0f, 56.0f)));

    // 2. Allocate tiny 4 x chunk_count RGBAF GPU transform+stress palette texture (shared by opaque & glass!)
    palette_bytes_.resize(static_cast<int64_t>(chunk_count * 16u * sizeof(float)));
    solver_->pack_transform_palette_rgba32f(reinterpret_cast<float*>(palette_bytes_.ptrw()));
    palette_image_ = Image::create_from_data(
        4, static_cast<int32_t>(chunk_count), false, Image::FORMAT_RGBAF, palette_bytes_
    );
    palette_texture_ = ImageTexture::create_from_image(palette_image_);

    for (int i = 0; i < 4; ++i) scorch_spots_[i] = Vector4(0.0f, 0.0f, 0.0f, 0.0f);
    scorch_cursor_ = 0;

    // 3. Bind SOTA procedural exterior/interior PBR Voronoi shader (Surface 0)
    if (opaque_surf >= 0) {
        String sh_path = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_voronoi_structure.gdshader")
            ? String("res://addons/xpbd_physics/shaders/xpbd_voronoi_structure.gdshader")
            : String("res://shaders/xpbd_voronoi_structure.gdshader");
        Ref<Shader> shader = ResourceLoader::get_singleton()->load(sh_path);
        voronoi_shader_mat_.instantiate();
        if (shader.is_valid()) {
            voronoi_shader_mat_->set_shader(shader);
            voronoi_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
            voronoi_shader_mat_->set_shader_parameter("stress_overlay", show_stress_overlay_ ? 1.0f : 0.0f);
            upload_scorch_uniforms();
            apply_custom_texture_uniforms();
        }
        unified_mesh_->surface_set_material(opaque_surf, material_.is_valid() ? material_ : Ref<Material>(voronoi_shader_mat_));
    }

    // 3b. Bind translucent Fresnel architectural glass shader (Surface 1, sharing chunk_palette!)
    if (glass_surf >= 0) {
        String gsh_path = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_voronoi_glass.gdshader")
            ? String("res://addons/xpbd_physics/shaders/xpbd_voronoi_glass.gdshader")
            : String("res://shaders/xpbd_voronoi_glass.gdshader");
        Ref<Shader> gshader = ResourceLoader::get_singleton()->load(gsh_path);
        glass_shader_mat_.instantiate();
        if (gshader.is_valid()) {
            glass_shader_mat_->set_shader(gshader);
            glass_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
        }
        unified_mesh_->surface_set_material(glass_surf, glass_shader_mat_);
    }

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, unified_mesh_->get_rid());
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());

    // 4. Setup lightweight MultiMesh for exposed bent Steel Rebar Rods (skipped on LOW_END tier!)
    if (!solver_->config().enable_rebar_spawning) {
        return;
    }
    constexpr int32_t kMaxRebar = 96;
    if (rebar_rod_mesh_.is_null()) {
        Ref<CylinderMesh> rod;
        rod.instantiate();
        rod->set_top_radius(0.015f);
        rod->set_bottom_radius(0.015f);
        rod->set_height(1.0f);
        rod->set_radial_segments(6);
        Ref<StandardMaterial3D> rmat;
        rmat.instantiate();
        rmat->set_albedo(Color(0.32f, 0.23f, 0.19f)); // Dark oxidized steel rebar
        rmat->set_metallic(0.82f);
        rmat->set_roughness(0.42f);
        rod->set_material(rmat);
        rebar_rod_mesh_ = rod;
    }

    rebar_mm_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(rebar_mm_rid_, kMaxRebar, RenderingServer::MULTIMESH_TRANSFORM_3D, false, false, false);
    rs->multimesh_set_mesh(rebar_mm_rid_, rebar_rod_mesh_->get_rid());
    rs->multimesh_set_custom_aabb(rebar_mm_rid_, godot::AABB(Vector3(-24.0f, -4.0f, -24.0f), Vector3(48.0f, 32.0f, 48.0f)));
    rebar_mm_buffer_.resize(kMaxRebar * 12);
    for (int32_t i = 0; i < kMaxRebar; ++i) {
        for (int k = 0; k < 12; ++k) rebar_mm_buffer_[i * 12 + k] = 0.0f;
        rebar_mm_buffer_[i * 12 + 7] = -1000.0f;
    }
    rs->multimesh_set_buffer(rebar_mm_rid_, rebar_mm_buffer_);

    rebar_inst_rid_ = rs->instance_create();
    rs->instance_set_base(rebar_inst_rid_, rebar_mm_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(rebar_inst_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(rebar_inst_rid_, get_global_transform());
    rs->instance_set_visible(rebar_inst_rid_, false);
}

void XPBDDestructibleStructure3D::record_scorch_spot(const Vector3& local_center, float radius) {
    scorch_spots_[scorch_cursor_ % 4u] = Vector4(local_center.x, local_center.y, local_center.z, std::max(0.25f, radius));
    scorch_cursor_ = (scorch_cursor_ + 1u) % 4u;
    upload_scorch_uniforms();
}

void XPBDDestructibleStructure3D::upload_scorch_uniforms() {
    if (!voronoi_shader_mat_.is_valid()) return;
    Array arr;
    arr.resize(4);
    for (int i = 0; i < 4; ++i) arr[i] = scorch_spots_[i];
    voronoi_shader_mat_->set_shader_parameter("scorch_spots", arr);
}

RID XPBDDestructibleStructure3D::create_chunk_physics_shape(const DestructibleChunk& ch) const {
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (!ps) return RID();
    // On BALANCED/HIGH_ULTRA tiers, build exact ConvexPolygonShape from Voronoi polyhedron vertices!
    // On LOW_END tier, use lightweight box shapes for minimal broadphase/narrowphase cost!
    if (use_convex_physics_shapes_ && ch.geometry.unique_verts.size() >= 4u) {
        PackedVector3Array pts;
        const size_t n = std::min<size_t>(ch.geometry.unique_verts.size(), 32u);
        pts.resize(static_cast<int64_t>(n));
        for (size_t i = 0; i < n; ++i) {
            const Vec3& v = ch.geometry.unique_verts[i];
            pts[static_cast<int64_t>(i)] = Vector3(v.x, v.y, v.z);
        }
        RID shape = ps->convex_polygon_shape_create();
        ps->shape_set_data(shape, pts);
        return shape;
    }
    RID shape = ps->box_shape_create();
    ps->shape_set_data(shape, Vector3(ch.half_extents.x, ch.half_extents.y, ch.half_extents.z));
    return shape;
}

void XPBDDestructibleStructure3D::setup_static_physics_body() {
    if (!enable_godot_physics_colliders_ || !solver_) return;
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    Ref<World3D> w3d = get_world_3d();
    if (!ps || !w3d.is_valid()) return;

    const auto& chunks = solver_->chunks();
    static_chunk_shape_idx_.assign(chunks.size(), -1);
    static_chunk_disabled_.assign(chunks.size(), 0);
    active_static_shapes_ = 0;

    static_body_rid_ = ps->body_create();
    ps->body_set_mode(static_body_rid_, PhysicsServer3D::BODY_MODE_STATIC);
    ps->body_set_space(static_body_rid_, w3d->get_space());
    ps->body_set_collision_layer(static_body_rid_, collision_layer_);
    ps->body_set_collision_mask(static_body_rid_, collision_mask_);
    ps->body_attach_object_instance_id(static_body_rid_, get_instance_id());
    ps->body_set_state(static_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, get_global_transform());

    int32_t shape_counter = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto& ch = chunks[i];
        if (ch.role == ChunkRole::VISUAL_ONLY || (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED))) {
            continue;
        }
        RID shape = create_chunk_physics_shape(ch);
        Quaternion q(ch.rest_rot.x, ch.rest_rot.y, ch.rest_rot.z, ch.rest_rot.w);
        Transform3D local_x(Basis(q.normalized()), Vector3(ch.rest_pos.x, ch.rest_pos.y, ch.rest_pos.z));
        ps->body_add_shape(static_body_rid_, shape, local_x);
        static_shape_rids_.push_back(shape);
        static_chunk_shape_idx_[i] = shape_counter++;
        ++active_static_shapes_;
    }
}

void XPBDDestructibleStructure3D::mark_navigation_dirty(const Vector3& world_pos, float extent) {
    godot::AABB box(world_pos - Vector3(extent, extent, extent), Vector3(extent * 2.0f, extent * 2.0f, extent * 2.0f));
    if (!nav_dirty_) {
        nav_dirty_ = true;
        nav_dirty_aabb_ = box;
    } else {
        nav_dirty_aabb_ = nav_dirty_aabb_.merge(box);
    }
}

void XPBDDestructibleStructure3D::flush_navigation_dirty(float dt) {
    if (nav_emit_timer_ > 0.0f) {
        nav_emit_timer_ = std::max(0.0f, nav_emit_timer_ - dt);
    }
    if (nav_dirty_ && nav_emit_timer_ <= 0.0f) {
        nav_dirty_ = false;
        nav_emit_timer_ = 0.35f; // Debounce NavigationRegion3D rebakes cleanly
        emit_signal("navigation_dirty", nav_dirty_aabb_);
    }
}

void XPBDDestructibleStructure3D::update_attached_nodes() {
    if (!solver_ || attachments_.empty()) return;
    const Transform3D gx = get_global_transform();
    const auto& chunks = solver_->chunks();

    for (auto it = attachments_.begin(); it != attachments_.end(); ) {
        Object* obj = ObjectDB::get_instance(it->node_id);
        Node3D* node = Object::cast_to<Node3D>(obj);
        if (!node || it->chunk_index >= chunks.size()) {
            it = attachments_.erase(it);
            continue;
        }
        const auto& ch = chunks[it->chunk_index];
        bool broken_loose = (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) != 0;
        if (broken_loose && !it->detached_notified) {
            it->detached_notified = true;
            emit_signal("attachment_detached", node, static_cast<int>(it->chunk_index));
        }
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
            it = attachments_.erase(it);
            continue;
        }
        Quaternion q(ch.rot.x, ch.rot.y, ch.rot.z, ch.rot.w);
        Transform3D chunk_local(Basis(q.normalized()), Vector3(ch.pos.x, ch.pos.y - ((ch.flags & CHUNK_DYNAMIC) ? 0.0f : ch.plastic_sag), ch.pos.z));
        node->set_global_transform(gx * chunk_local * it->local_offset);
        ++it;
    }
}

void XPBDDestructibleStructure3D::sync_godot_physics_colliders() {
    if (!enable_godot_physics_colliders_ || !solver_) return;
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    Ref<World3D> w3d = get_world_3d();
    if (!ps || !w3d.is_valid()) return;

    const Transform3D gx = get_global_transform();

    // 1. Disable any static shape the instant its chunk detaches -> immediate walkable holes for CharacterBody3D & RayCast3D!
    if (static_body_rid_.is_valid()) {
        ps->body_set_state(static_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, gx);
        const auto& chunks = solver_->chunks();
        const size_t n = std::min(chunks.size(), static_chunk_shape_idx_.size());
        for (size_t i = 0; i < n; ++i) {
            int32_t sidx = static_chunk_shape_idx_[i];
            if (sidx < 0 || static_chunk_disabled_[i]) continue;
            if (chunks[i].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) {
                ps->body_set_shape_disabled(static_body_rid_, sidx, true);
                static_chunk_disabled_[i] = 1;
                if (active_static_shapes_ > 0) --active_static_shapes_;
                Vector3 wp = gx.xform(Vector3(chunks[i].rest_pos.x, chunks[i].rest_pos.y, chunks[i].rest_pos.z));
                mark_navigation_dirty(wp, chunks[i].half_extents.length() + 0.4f);
            }
        }
    }

    // 2. Mirror heaviest active non-sleeping falling islands as BODY_MODE_KINEMATIC bodies in PhysicsServer3D
    //    so falling roofs & stone blocks physically push/block/crush CharacterBody3D players, enemies & RigidBody3D props!
    if (!enable_active_kinematic_bodies_ || max_kinematic_physics_bodies_ == 0u) return;

    struct ActiveIslRef {
        uint32_t idx;
        float mass;
    };
    std::vector<ActiveIslRef> active_isls;
    const auto& islands = solver_->islands();
    for (uint32_t i = 0; i < islands.size(); ++i) {
        const auto& isl = islands[i];
        if (!isl.alive || isl.sleeping || isl.mass < 45.0f) continue;
        active_isls.push_back({i, isl.mass});
    }
    if (active_isls.size() > max_kinematic_physics_bodies_) {
        std::partial_sort(
            active_isls.begin(),
            active_isls.begin() + max_kinematic_physics_bodies_,
            active_isls.end(),
            [](const ActiveIslRef& a, const ActiveIslRef& b) { return a.mass > b.mass; }
        );
        active_isls.resize(max_kinematic_physics_bodies_);
    }

    // Grow kinematic body pool lazily only up to active count (zero waste on intact structures!)
    while (kinematic_slots_.size() < active_isls.size()) {
        KinematicIslandSlot slot;
        slot.body_rid = ps->body_create();
        ps->body_set_mode(slot.body_rid, PhysicsServer3D::BODY_MODE_KINEMATIC);
        ps->body_set_space(slot.body_rid, w3d->get_space());
        ps->body_set_collision_layer(slot.body_rid, collision_layer_);
        ps->body_set_collision_mask(slot.body_rid, collision_mask_);
        ps->body_attach_object_instance_id(slot.body_rid, get_instance_id());
        slot.shape_rid = ps->box_shape_create();
        ps->shape_set_data(slot.shape_rid, Vector3(0.25f, 0.25f, 0.25f));
        ps->body_add_shape(slot.body_rid, slot.shape_rid, Transform3D());
        slot.active = false;
        kinematic_slots_.push_back(slot);
    }

    active_kinematic_bodies_ = static_cast<uint32_t>(active_isls.size());
    for (size_t s = 0; s < kinematic_slots_.size(); ++s) {
        auto& slot = kinematic_slots_[s];
        if (s < active_isls.size()) {
            const auto& isl = islands[active_isls[s].idx];
            if (!slot.active) {
                ps->body_set_shape_disabled(slot.body_rid, 0, false);
                slot.active = true;
            }
            ps->shape_set_data(slot.shape_rid, Vector3(
                std::max(0.05f, isl.local_half_extents.x * 0.90f),
                std::max(0.05f, isl.local_half_extents.y * 0.90f),
                std::max(0.05f, isl.local_half_extents.z * 0.90f)
            ));
            Quaternion q(isl.rot.x, isl.rot.y, isl.rot.z, isl.rot.w);
            Transform3D local_x(Basis(q.normalized()), Vector3(isl.pos.x, isl.pos.y, isl.pos.z));
            ps->body_set_state(slot.body_rid, PhysicsServer3D::BODY_STATE_TRANSFORM, gx * local_x);
        } else if (slot.active) {
            ps->body_set_shape_disabled(slot.body_rid, 0, true);
            ps->body_set_state(slot.body_rid, PhysicsServer3D::BODY_STATE_TRANSFORM, Transform3D(Basis(), Vector3(0, -5000, 0)));
            slot.active = false;
        }
    }
}

void XPBDDestructibleStructure3D::bake_newly_settled_rubble() {
    if (!enable_walkable_rubble_ || !solver_) return;

    scratch_settled_rubble_.clear();
    solver_->collect_newly_settled_rubble(scratch_settled_rubble_, 65.0f);
    if (scratch_settled_rubble_.empty()) return;

    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    Ref<World3D> w3d = get_world_3d();
    if (!ps || !w3d.is_valid()) return;

    if (!rubble_body_rid_.is_valid()) {
        rubble_body_rid_ = ps->body_create();
        ps->body_set_mode(rubble_body_rid_, PhysicsServer3D::BODY_MODE_STATIC);
        ps->body_set_space(rubble_body_rid_, w3d->get_space());
        ps->body_set_collision_layer(rubble_body_rid_, collision_layer_);
        ps->body_set_collision_mask(rubble_body_rid_, collision_mask_);
        ps->body_attach_object_instance_id(rubble_body_rid_, get_instance_id());
        ps->body_set_state(rubble_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, Transform3D());
    }

    const size_t cap = static_cast<size_t>(std::max(8, max_baked_rubble_shapes_));
    const Transform3D gx = get_global_transform();
    const auto& chunks = solver_->chunks();

    for (const auto& box : scratch_settled_rubble_) {
        Quaternion q(box.rot.x, box.rot.y, box.rot.z, box.rot.w);
        Transform3D local_x(Basis(q.normalized()), Vector3(box.pos.x, box.pos.y, box.pos.z));
        Transform3D world_x = gx * local_x;

        if (rubble_shape_rids_.size() < cap) {
            RID shape = (box.chunk_index < chunks.size())
                ? create_chunk_physics_shape(chunks[box.chunk_index])
                : ps->box_shape_create();
            if (box.chunk_index >= chunks.size()) {
                ps->shape_set_data(shape, Vector3(box.half_extents.x, box.half_extents.y, box.half_extents.z));
            }
            ps->body_add_shape(rubble_body_rid_, shape, world_x);
            rubble_shape_rids_.push_back(shape);
        } else {
            // FIFO recycling for long gameplay sessions: reuse oldest rubble slot cleanly!
            size_t slot = rubble_fifo_cursor_ % cap;
            rubble_fifo_cursor_ = (rubble_fifo_cursor_ + 1u) % cap;
            RID new_shape = (box.chunk_index < chunks.size())
                ? create_chunk_physics_shape(chunks[box.chunk_index])
                : ps->box_shape_create();
            if (box.chunk_index >= chunks.size()) {
                ps->shape_set_data(new_shape, Vector3(box.half_extents.x, box.half_extents.y, box.half_extents.z));
            }
            ps->body_set_shape(rubble_body_rid_, static_cast<int32_t>(slot), new_shape);
            ps->body_set_shape_transform(rubble_body_rid_, static_cast<int32_t>(slot), world_x);
            if (rubble_shape_rids_[slot].is_valid()) ps->free_rid(rubble_shape_rids_[slot]);
            rubble_shape_rids_[slot] = new_shape;
        }
        mark_navigation_dirty(world_x.origin, box.half_extents.length() + 0.35f);
    }
}

void XPBDDestructibleStructure3D::update_palette_texture() {
    if (!solver_ || palette_image_.is_null() || palette_texture_.is_null()) return;
    const uint32_t n = static_cast<uint32_t>(solver_->chunks().size());
    if (n == 0) return;
    if (static_cast<size_t>(palette_bytes_.size()) != n * 16u * sizeof(float)) return;

    solver_->pack_transform_palette_rgba32f(reinterpret_cast<float*>(palette_bytes_.ptrw()));
    palette_image_->set_data(4, static_cast<int32_t>(n), false, Image::FORMAT_RGBAF, palette_bytes_);
    palette_texture_->update(palette_image_);
}

void XPBDDestructibleStructure3D::update_rebar_multimesh() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || !solver_ || !rebar_mm_rid_.is_valid() || !rebar_inst_rid_.is_valid()) return;

    const auto& stubs = solver_->rebar_stubs();
    if (stubs.empty()) {
        rs->instance_set_visible(rebar_inst_rid_, false);
        return;
    }
    rs->instance_set_visible(rebar_inst_rid_, true);
    const size_t max_r = static_cast<size_t>(rebar_mm_buffer_.size() / 12);
    float* dst_base = rebar_mm_buffer_.ptrw();

    for (size_t i = 0; i < max_r; ++i) {
        float* dst = dst_base + i * 12;
        if (i >= stubs.size() || stubs[i].length <= 0.01f) {
            for (int k = 0; k < 12; ++k) dst[k] = 0.0f;
            dst[7] = -1000.0f;
            continue;
        }
        const auto& s = stubs[i];
        Vec3 y_axis = s.dir.normalized();
        Vec3 ref = (std::abs(y_axis.x) < 0.9f) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
        Vec3 z_axis = ref.cross(y_axis).normalized();
        Vec3 x_axis = y_axis.cross(z_axis).normalized();
        Vec3 center = s.pos + y_axis * (s.length * 0.45f);

        dst[0] = x_axis.x; dst[1] = y_axis.x * s.length; dst[2]  = z_axis.x; dst[3]  = center.x;
        dst[4] = x_axis.y; dst[5] = y_axis.y * s.length; dst[6]  = z_axis.y; dst[7]  = center.y;
        dst[8] = x_axis.z; dst[9] = y_axis.z * s.length; dst[10] = z_axis.z; dst[11] = center.z;
    }
    rs->multimesh_set_buffer(rebar_mm_rid_, rebar_mm_buffer_);
}

void XPBDDestructibleStructure3D::update_intact_visibility() {
    if (intact_node_path_.is_empty()) {
        if (RenderingServer::get_singleton() && instance_rid_.is_valid()) {
            RenderingServer::get_singleton()->instance_set_visible(instance_rid_, true);
        }
        return;
    }
    Node3D* intact_node = Object::cast_to<Node3D>(get_node_or_null(intact_node_path_));
    bool intact = is_intact();
    if (intact_node) {
        intact_node->set_visible(intact);
    }
    if (RenderingServer::get_singleton() && instance_rid_.is_valid()) {
        RenderingServer::get_singleton()->instance_set_visible(instance_rid_, !intact || show_stress_overlay_);
    }
}

XPBDDebrisPool3D* XPBDDestructibleStructure3D::resolve_debris_pool() {
    if (!debris_pool_path_.is_empty()) {
        if (auto* p = Object::cast_to<XPBDDebrisPool3D>(get_node_or_null(debris_pool_path_))) {
            return p;
        }
    }
    return XPBDDebrisPool3D::find_pool(this);
}

int XPBDDestructibleStructure3D::apply_blast(
    const Vector3& world_center,
    float radius,
    float impulse_strength,
    float damage,
    int damage_type
) {
    if (sdf_carvable_mode_ && live_sdf_.valid()) {
        return carve_sdf_crater(world_center, std::clamp(radius * 0.48f, 0.20f, 1.25f), 0.12f);
    }
    if (!solver_) return 0;
    auto dt_enum = static_cast<DamageType>(std::clamp(damage_type, 0, 7));
    Vector3 local_c = get_global_transform().affine_inverse().xform(world_center);
    uint32_t broken = solver_->apply_blast({local_c.x, local_c.y, local_c.z}, radius, impulse_strength, damage, dt_enum);
    if (broken > 0 || dt_enum == DamageType::FIRE) {
        record_scorch_spot(local_c, radius * 1.18f);
    }
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

int XPBDDestructibleStructure3D::apply_impact(
    const Vector3& world_point,
    const Vector3& world_impulse,
    float radius,
    float damage,
    int damage_type
) {
    if (!solver_) return 0;
    auto dt_enum = static_cast<DamageType>(std::clamp(damage_type, 0, 7));
    Transform3D inv = get_global_transform().affine_inverse();
    Vector3 lp = inv.xform(world_point);
    Vector3 li = inv.basis.xform(world_impulse);
    uint32_t broken = solver_->apply_impact({lp.x, lp.y, lp.z}, {li.x, li.y, li.z}, radius, damage, dt_enum);
    if (broken > 0) {
        record_scorch_spot(lp, radius * 0.90f);
    }
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

int XPBDDestructibleStructure3D::ignite_at(const Vector3& world_center, float radius, float intensity) {
    if (!solver_) return 0;
    Vector3 local_c = get_global_transform().affine_inverse().xform(world_center);
    uint32_t ignited = solver_->ignite_at({local_c.x, local_c.y, local_c.z}, radius, intensity);
    if (ignited > 0) {
        record_scorch_spot(local_c, radius * 0.95f);
        emit_signal("audio_cue", world_center, static_cast<int>(DestructionMaterialType::WOOD), intensity, 3);
        ++emitted_audio_cues_;
        update_palette_texture();
    }
    return static_cast<int>(ignited);
}

int XPBDDestructibleStructure3D::attach_node_to_chunk(Node3D* node, const Vector3& world_anchor_pos) {
    if (!solver_ || !node) return -1;
    const Transform3D gx = get_global_transform();
    Vector3 local_p = gx.affine_inverse().xform(world_anchor_pos);
    int32_t cid = solver_->find_nearest_chunk({local_p.x, local_p.y, local_p.z}, 2.5f);
    if (cid < 0) return -1;

    const auto& ch = solver_->chunks()[static_cast<uint32_t>(cid)];
    Quaternion q(ch.rot.x, ch.rot.y, ch.rot.z, ch.rot.w);
    Transform3D chunk_world = gx * Transform3D(Basis(q.normalized()), Vector3(ch.pos.x, ch.pos.y, ch.pos.z));

    ChunkAttachment att;
    att.node_id = node->get_instance_id();
    att.chunk_index = static_cast<uint32_t>(cid);
    att.local_offset = chunk_world.affine_inverse() * node->get_global_transform();
    att.detached_notified = false;
    detach_node(node);
    attachments_.push_back(att);
    return cid;
}

void XPBDDestructibleStructure3D::detach_node(Node3D* node) {
    if (!node) return;
    uint64_t nid = node->get_instance_id();
    attachments_.erase(
        std::remove_if(attachments_.begin(), attachments_.end(),
                       [nid](const ChunkAttachment& a) { return a.node_id == nid; }),
        attachments_.end()
    );
}

void XPBDDestructibleStructure3D::clear_attachments() {
    attachments_.clear();
}

PackedByteArray XPBDDestructibleStructure3D::serialize_destruction_state() const {
    PackedByteArray out;
    if (!solver_) return out;
    std::vector<uint8_t> raw = solver_->serialize_state();
    out.resize(static_cast<int64_t>(raw.size()));
    if (!raw.empty()) {
        std::memcpy(out.ptrw(), raw.data(), raw.size());
    }
    return out;
}

bool XPBDDestructibleStructure3D::apply_destruction_state(const PackedByteArray& state) {
    if (!solver_ || state.is_empty()) return false;
    bool ok = solver_->deserialize_state(state.ptr(), static_cast<size_t>(state.size()));
    if (ok) {
        sync_visuals_and_debris();
    }
    return ok;
}

void XPBDDestructibleStructure3D::sync_visuals_and_debris() {
    if (!solver_) return;

    if (was_intact_ && !solver_->is_intact()) {
        was_intact_ = false;
        update_intact_visibility();
        emit_signal("structure_fractured");
    } else if (!intact_node_path_.is_empty()) {
        update_intact_visibility();
    }

    scratch_debris_.clear();
    solver_->drain_debris_requests(scratch_debris_);
    if (!scratch_debris_.empty()) {
        if (XPBDDebrisPool3D* pool = resolve_debris_pool()) {
            pool->enqueue_world_debris(get_global_transform(), scratch_debris_);
        }
    }

    scratch_events_.clear();
    solver_->drain_events(scratch_events_);
    const Transform3D gx = get_global_transform();

    // Coalesce spatial audio cues per material bucket (prevents voice starvation during 50-bond blasts!)
    struct AudioBucket {
        bool active = false;
        Vector3 pos;
        float max_energy = 0.0f;
        int kind = 0;
    };
    std::array<AudioBucket, static_cast<size_t>(DestructionMaterialType::COUNT)> buckets{};

    for (const auto& ev : scratch_events_) {
        Vector3 wp = gx.xform(Vector3(ev.pos.x, ev.pos.y, ev.pos.z));
        Vector3 wn = gx.basis.xform(Vector3(ev.normal.x, ev.normal.y, ev.normal.z)).normalized();
        int kind = 0;
        switch (ev.type) {
            case DestructionEvent::BOND_BROKEN:
                emit_signal("bond_broken", wp, wn, ev.intensity, static_cast<int>(ev.material));
                kind = 0;
                break;
            case DestructionEvent::STRESS_CREAK:
                emit_signal("stress_warning", wp, ev.intensity);
                kind = 1;
                break;
            case DestructionEvent::ISLAND_DETACHED:
            case DestructionEvent::IMPACT_SHATTER:
                emit_signal("island_detached", wp, ev.intensity);
                kind = 2;
                break;
        }
        size_t mi = std::min<size_t>(static_cast<size_t>(ev.material), buckets.size() - 1u);
        if (ev.intensity > buckets[mi].max_energy) {
            buckets[mi].active = true;
            buckets[mi].pos = wp;
            buckets[mi].max_energy = ev.intensity;
            buckets[mi].kind = kind;
        }
    }

    for (size_t mi = 0; mi < buckets.size(); ++mi) {
        if (buckets[mi].active && audio_cooldown_[mi] <= 0.0f) {
            audio_cooldown_[mi] = 0.09f;
            emit_signal("audio_cue", buckets[mi].pos, static_cast<int>(mi), buckets[mi].max_energy, buckets[mi].kind);
            ++emitted_audio_cues_;
        }
    }

    update_palette_texture();
    update_rebar_multimesh();
    sync_godot_physics_colliders();
    bake_newly_settled_rubble();
    update_attached_nodes();
}

void XPBDDestructibleStructure3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs) {
        if (instance_rid_.is_valid()) rs->instance_set_transform(instance_rid_, get_global_transform());
        if (rebar_inst_rid_.is_valid()) rs->instance_set_transform(rebar_inst_rid_, get_global_transform());
    }
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (ps && static_body_rid_.is_valid()) {
        ps->body_set_state(static_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, get_global_transform());
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    Transform3D inv_xform = get_global_transform().affine_inverse();
    const uint64_t self_id = get_instance_id();
    if (world) {
        Vector3 g = inv_xform.basis.xform(world->get_gravity());
        solver_->config().gravity = {g.x, g.y, g.z};
        if (quality_override_ == QUALITY_AUTO_FROM_WORLD) {
            solver_->config().max_active_physical_islands = world->profile().destruction_quality.max_active_physical_islands;
        }
        // CRITICAL: Exclude our own exported transient colliders so falling roofs NEVER collide with their own 1-frame-lagged ghost boxes!
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_, self_id);
    } else {
        local_colliders_.clear();
    }
    solver_->set_colliders(local_colliders_);

    if (auto_collider_impacts_ && !local_colliders_.empty()) {
        collider_feedback_.clear();
        uint32_t hit_broken = solver_->process_dynamic_collider_impacts(impact_trigger_speed_, &collider_feedback_);
        if (world && !collider_feedback_.empty()) {
            world->apply_collider_feedback(get_global_transform(), collider_feedback_);
        }
        if (hit_broken > 0) {
            sync_visuals_and_debris();
        }
    }

    for (float& cd : audio_cooldown_) {
        if (cd > 0.0f) cd = std::max(0.0f, cd - static_cast<float>(delta));
    }
    flush_navigation_dirty(static_cast<float>(delta));

    // Tier-0 zero-cost fast path: untouched non-burning intact structures skip physics & GPU uploads!
    if (!solver_->needs_simulation()) {
        return;
    }

    solver_->step(static_cast<float>(delta));
    if (world) {
        world->report_node_step_ms(solver_->stats().total_ms);
        if (export_colliders_to_world_) {
            exported_colliders_.clear();
            solver_->export_active_colliders(exported_colliders_);
            if (!exported_colliders_.empty()) {
                world->push_transient_colliders(get_global_transform(), exported_colliders_, self_id);
            }
        }
    }

    sync_visuals_and_debris();
}

Dictionary XPBDDestructibleStructure3D::get_stats() const {
    Dictionary d;
    if (!solver_) return d;
    const auto& st = solver_->stats();
    d["intact"] = solver_->is_intact();
    d["total_chunks"] = st.total_chunks;
    d["structural_chunks"] = st.structural_chunks;
    d["visual_riders"] = st.visual_rider_chunks;
    d["intact_bonds"] = st.intact_bonds;
    d["broken_bonds"] = st.broken_bonds;
    d["overloaded_bonds"] = st.overloaded_bonds;
    d["active_islands"] = st.active_physical_islands;
    d["sleeping_islands"] = st.sleeping_islands;
    d["active_hinges"] = st.active_hinge_joints;
    d["static_crush_hits"] = st.static_crush_hits;
    d["burning_chunks"] = st.burning_chunks;
    d["attached_nodes"] = static_cast<uint64_t>(attachments_.size());
    d["audio_cues_emitted"] = static_cast<uint64_t>(emitted_audio_cues_);
    d["sdf_carved_voxels"] = static_cast<uint64_t>(sdf_carved_voxels_total_);
    d["baked_rubble_shapes"] = static_cast<uint64_t>(rubble_shape_rids_.size());
    d["static_physics_shapes_active"] = static_cast<uint64_t>(active_static_shapes_);
    d["kinematic_physics_bodies_active"] = static_cast<uint64_t>(active_kinematic_bodies_);
    d["quality_tier"] = (active_quality_tier_ == DestructionQualityTier::LOW_END)
        ? String("LOW_END")
        : (active_quality_tier_ == DestructionQualityTier::HIGH_ULTRA ? String("HIGH_ULTRA") : String("BALANCED"));
    d["demoted_visual"] = st.demoted_visual_chunks;
    d["rebar_stubs"] = st.rebar_stubs;
    d["analysis_ms"] = st.analysis_ms;
    d["physics_ms"] = st.physics_ms;
    d["total_ms"] = st.total_ms;
    return d;
}

void XPBDDestructibleStructure3D::free_rendering_resources() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs) {
        if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
        if (rebar_inst_rid_.is_valid()) { rs->free_rid(rebar_inst_rid_); rebar_inst_rid_ = RID(); }
        if (rebar_mm_rid_.is_valid()) { rs->free_rid(rebar_mm_rid_); rebar_mm_rid_ = RID(); }
    }
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (ps) {
        if (static_body_rid_.is_valid()) { ps->free_rid(static_body_rid_); static_body_rid_ = RID(); }
        for (const RID& s : static_shape_rids_) {
            if (s.is_valid()) ps->free_rid(s);
        }
        for (auto& k : kinematic_slots_) {
            if (k.body_rid.is_valid()) ps->free_rid(k.body_rid);
            if (k.shape_rid.is_valid()) ps->free_rid(k.shape_rid);
        }
        if (rubble_body_rid_.is_valid()) { ps->free_rid(rubble_body_rid_); rubble_body_rid_ = RID(); }
        for (const RID& s : rubble_shape_rids_) {
            if (s.is_valid()) ps->free_rid(s);
        }
    }
    static_shape_rids_.clear();
    static_chunk_shape_idx_.clear();
    static_chunk_disabled_.clear();
    active_static_shapes_ = 0;
    kinematic_slots_.clear();
    active_kinematic_bodies_ = 0;
    rubble_shape_rids_.clear();
    rubble_fifo_cursor_ = 0;
    unified_mesh_.unref();
    voronoi_shader_mat_.unref();
    glass_shader_mat_.unref();
    palette_image_.unref();
    palette_texture_.unref();
}

void XPBDDestructibleStructure3D::_bind_methods() {
    BIND_ENUM_CONSTANT(PRESET_WOODEN_BARREL);
    BIND_ENUM_CONSTANT(PRESET_BRICK_WALL);
    BIND_ENUM_CONSTANT(PRESET_TWO_STORY_BUILDING);
    BIND_ENUM_CONSTANT(PRESET_CUSTOM);
    BIND_ENUM_CONSTANT(PRESET_WOODEN_CRATE);
    BIND_ENUM_CONSTANT(PRESET_FANTASY_WATCHTOWER);

    BIND_ENUM_CONSTANT(MAT_WOOD);
    BIND_ENUM_CONSTANT(MAT_BRICK);
    BIND_ENUM_CONSTANT(MAT_CONCRETE);
    BIND_ENUM_CONSTANT(MAT_STEEL);
    BIND_ENUM_CONSTANT(MAT_GLASS);
    BIND_ENUM_CONSTANT(MAT_STONE);
    BIND_ENUM_CONSTANT(MAT_TIMBER_LOG);
    BIND_ENUM_CONSTANT(MAT_ICE);
    BIND_ENUM_CONSTANT(MAT_CRYSTAL);
    BIND_ENUM_CONSTANT(MAT_COBBLESTONE);

    BIND_ENUM_CONSTANT(DMG_GENERIC);
    BIND_ENUM_CONSTANT(DMG_BLUNT);
    BIND_ENUM_CONSTANT(DMG_SLASH);
    BIND_ENUM_CONSTANT(DMG_PIERCE);
    BIND_ENUM_CONSTANT(DMG_FIRE);
    BIND_ENUM_CONSTANT(DMG_FROST);
    BIND_ENUM_CONSTANT(DMG_EXPLOSIVE);
    BIND_ENUM_CONSTANT(DMG_ARCANE);

    BIND_ENUM_CONSTANT(QUALITY_AUTO_FROM_WORLD);
    BIND_ENUM_CONSTANT(QUALITY_LOW_END);
    BIND_ENUM_CONSTANT(QUALITY_BALANCED);
    BIND_ENUM_CONSTANT(QUALITY_HIGH_ULTRA);

    ClassDB::bind_method(D_METHOD("rebuild_structure"), &XPBDDestructibleStructure3D::rebuild_structure);
    ClassDB::bind_method(D_METHOD("add_chunk", "local_pos", "half_extents", "material_type", "chunk_role", "grounded", "parent_chunk"),
                         &XPBDDestructibleStructure3D::add_chunk, DEFVAL(2), DEFVAL(0), DEFVAL(false), DEFVAL(-1));
    ClassDB::bind_method(D_METHOD("build_bonds_auto", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::build_bonds_auto, DEFVAL(0.06f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("import_chunks_from_node", "source_root", "default_material", "ground_epsilon", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::import_chunks_from_node, DEFVAL(2), DEFVAL(0.08f), DEFVAL(0.06f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("import_prefractured_scene", "source_root", "default_material", "ground_epsilon", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::import_prefractured_scene, DEFVAL(5), DEFVAL(0.10f), DEFVAL(0.08f), DEFVAL(1.15f));
    ClassDB::bind_method(D_METHOD("bake_mesh_node", "source_root", "cells_per_mesh", "default_material", "fracture_pattern", "ground_epsilon", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::bake_mesh_node, DEFVAL(10), DEFVAL(5), DEFVAL(0), DEFVAL(0.10f), DEFVAL(0.08f), DEFVAL(1.15f));
    ClassDB::bind_method(D_METHOD("bake_to_file", "file_path"), &XPBDDestructibleStructure3D::bake_to_file);
    ClassDB::bind_method(D_METHOD("load_baked_file", "file_path"), &XPBDDestructibleStructure3D::load_baked_file);
    ClassDB::bind_method(D_METHOD("build_sdf_carvable_rock", "radii", "material_type"),
                         &XPBDDestructibleStructure3D::build_sdf_carvable_rock, DEFVAL(Vector3(0.95f, 0.80f, 0.85f)), DEFVAL(static_cast<int>(MAT_STONE)));
    ClassDB::bind_method(D_METHOD("carve_sdf_crater", "world_center", "radius", "noise_amp"),
                         &XPBDDestructibleStructure3D::carve_sdf_crater, DEFVAL(0.45f), DEFVAL(0.14f));
    ClassDB::bind_method(D_METHOD("raycast_world", "world_origin", "world_dir", "max_dist"),
                         &XPBDDestructibleStructure3D::raycast_world, DEFVAL(100.0f));
    ClassDB::bind_method(D_METHOD("query_impact_at_point", "world_pos", "radius"),
                         &XPBDDestructibleStructure3D::query_impact_at_point, DEFVAL(0.65f));
    ClassDB::bind_method(D_METHOD("set_material_properties", "material_type", "props"),
                         &XPBDDestructibleStructure3D::set_material_properties);
    ClassDB::bind_method(D_METHOD("get_material_properties", "material_type"),
                         &XPBDDestructibleStructure3D::get_material_properties);
    ClassDB::bind_method(D_METHOD("reset_material_overrides"),
                         &XPBDDestructibleStructure3D::reset_material_overrides);
    ClassDB::bind_method(D_METHOD("apply_blast", "world_center", "radius", "impulse_strength", "damage", "damage_type"),
                         &XPBDDestructibleStructure3D::apply_blast, DEFVAL(1.6f), DEFVAL(static_cast<int>(DMG_EXPLOSIVE)));
    ClassDB::bind_method(D_METHOD("apply_impact", "world_point", "world_impulse", "radius", "damage", "damage_type"),
                         &XPBDDestructibleStructure3D::apply_impact, DEFVAL(0.75f), DEFVAL(1.25f), DEFVAL(static_cast<int>(DMG_BLUNT)));
    ClassDB::bind_method(D_METHOD("ignite_at", "world_center", "radius", "intensity"),
                         &XPBDDestructibleStructure3D::ignite_at, DEFVAL(1.1f), DEFVAL(0.85f));
    ClassDB::bind_method(D_METHOD("attach_node_to_chunk", "node", "world_anchor_pos"),
                         &XPBDDestructibleStructure3D::attach_node_to_chunk);
    ClassDB::bind_method(D_METHOD("detach_node", "node"), &XPBDDestructibleStructure3D::detach_node);
    ClassDB::bind_method(D_METHOD("clear_attachments"), &XPBDDestructibleStructure3D::clear_attachments);
    ClassDB::bind_method(D_METHOD("serialize_destruction_state"), &XPBDDestructibleStructure3D::serialize_destruction_state);
    ClassDB::bind_method(D_METHOD("apply_destruction_state", "state"), &XPBDDestructibleStructure3D::apply_destruction_state);
    ClassDB::bind_method(D_METHOD("is_intact"), &XPBDDestructibleStructure3D::is_intact);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDDestructibleStructure3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_preset", "preset"), &XPBDDestructibleStructure3D::set_preset);
    ClassDB::bind_method(D_METHOD("get_preset"), &XPBDDestructibleStructure3D::get_preset);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "preset", PROPERTY_HINT_ENUM, "Wooden_Barrel,Brick_Wall,Two_Story_Building,Custom,Wooden_Crate,Fantasy_Watchtower"),
                 "set_preset", "get_preset");

    ClassDB::bind_method(D_METHOD("set_quality_override", "quality"), &XPBDDestructibleStructure3D::set_quality_override);
    ClassDB::bind_method(D_METHOD("get_quality_override"), &XPBDDestructibleStructure3D::get_quality_override);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "quality_override", PROPERTY_HINT_ENUM, "Auto_From_World,Low_End,Balanced_SteamDeck,High_Ultra"),
                 "set_quality_override", "get_quality_override");

    ClassDB::bind_method(D_METHOD("set_enable_walkable_rubble", "enabled"), &XPBDDestructibleStructure3D::set_enable_walkable_rubble);
    ClassDB::bind_method(D_METHOD("get_enable_walkable_rubble"), &XPBDDestructibleStructure3D::get_enable_walkable_rubble);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_walkable_rubble"),
                 "set_enable_walkable_rubble", "get_enable_walkable_rubble");

    ClassDB::bind_method(D_METHOD("set_enable_godot_physics_colliders", "enabled"), &XPBDDestructibleStructure3D::set_enable_godot_physics_colliders);
    ClassDB::bind_method(D_METHOD("get_enable_godot_physics_colliders"), &XPBDDestructibleStructure3D::get_enable_godot_physics_colliders);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_godot_physics_colliders"),
                 "set_enable_godot_physics_colliders", "get_enable_godot_physics_colliders");

    ClassDB::bind_method(D_METHOD("set_enable_active_kinematic_bodies", "enabled"), &XPBDDestructibleStructure3D::set_enable_active_kinematic_bodies);
    ClassDB::bind_method(D_METHOD("get_enable_active_kinematic_bodies"), &XPBDDestructibleStructure3D::get_enable_active_kinematic_bodies);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_active_kinematic_bodies"),
                 "set_enable_active_kinematic_bodies", "get_enable_active_kinematic_bodies");

    ClassDB::bind_method(D_METHOD("set_collision_layer", "layer"), &XPBDDestructibleStructure3D::set_collision_layer);
    ClassDB::bind_method(D_METHOD("get_collision_layer"), &XPBDDestructibleStructure3D::get_collision_layer);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_layer", PROPERTY_HINT_LAYERS_3D_PHYSICS),
                 "set_collision_layer", "get_collision_layer");

    ClassDB::bind_method(D_METHOD("set_collision_mask", "mask"), &XPBDDestructibleStructure3D::set_collision_mask);
    ClassDB::bind_method(D_METHOD("get_collision_mask"), &XPBDDestructibleStructure3D::get_collision_mask);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS),
                 "set_collision_mask", "get_collision_mask");

    ClassDB::bind_method(D_METHOD("set_max_baked_rubble_shapes", "count"), &XPBDDestructibleStructure3D::set_max_baked_rubble_shapes);
    ClassDB::bind_method(D_METHOD("get_max_baked_rubble_shapes"), &XPBDDestructibleStructure3D::get_max_baked_rubble_shapes);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "max_baked_rubble_shapes", PROPERTY_HINT_RANGE, "8,256,8"),
                 "set_max_baked_rubble_shapes", "get_max_baked_rubble_shapes");

    ClassDB::bind_method(D_METHOD("set_preview_in_editor", "preview"), &XPBDDestructibleStructure3D::set_preview_in_editor);
    ClassDB::bind_method(D_METHOD("get_preview_in_editor"), &XPBDDestructibleStructure3D::get_preview_in_editor);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "preview_in_editor"),
                 "set_preview_in_editor", "get_preview_in_editor");

    ClassDB::bind_method(D_METHOD("set_custom_albedo_texture", "tex"), &XPBDDestructibleStructure3D::set_custom_albedo_texture);
    ClassDB::bind_method(D_METHOD("get_custom_albedo_texture"), &XPBDDestructibleStructure3D::get_custom_albedo_texture);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "custom_albedo_texture", PROPERTY_HINT_RESOURCE_TYPE, "Texture2D"),
                 "set_custom_albedo_texture", "get_custom_albedo_texture");

    ClassDB::bind_method(D_METHOD("set_custom_normal_texture", "tex"), &XPBDDestructibleStructure3D::set_custom_normal_texture);
    ClassDB::bind_method(D_METHOD("get_custom_normal_texture"), &XPBDDestructibleStructure3D::get_custom_normal_texture);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "custom_normal_texture", PROPERTY_HINT_RESOURCE_TYPE, "Texture2D"),
                 "set_custom_normal_texture", "get_custom_normal_texture");

    ClassDB::bind_method(D_METHOD("set_baked_asset_path", "path"), &XPBDDestructibleStructure3D::set_baked_asset_path);
    ClassDB::bind_method(D_METHOD("get_baked_asset_path"), &XPBDDestructibleStructure3D::get_baked_asset_path);
    ADD_PROPERTY(PropertyInfo(Variant::STRING, "baked_asset_path", PROPERTY_HINT_FILE, "*.xpbd_dest"),
                 "set_baked_asset_path", "get_baked_asset_path");

    ClassDB::bind_method(D_METHOD("set_building_floors", "floors"), &XPBDDestructibleStructure3D::set_building_floors);
    ClassDB::bind_method(D_METHOD("get_building_floors"), &XPBDDestructibleStructure3D::get_building_floors);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "building_floors", PROPERTY_HINT_RANGE, "1,3,1"),
                 "set_building_floors", "get_building_floors");

    ClassDB::bind_method(D_METHOD("set_building_size", "size"), &XPBDDestructibleStructure3D::set_building_size);
    ClassDB::bind_method(D_METHOD("get_building_size"), &XPBDDestructibleStructure3D::get_building_size);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "building_size"), "set_building_size", "get_building_size");

    ClassDB::bind_method(D_METHOD("set_wall_grid", "grid"), &XPBDDestructibleStructure3D::set_wall_grid);
    ClassDB::bind_method(D_METHOD("get_wall_grid"), &XPBDDestructibleStructure3D::get_wall_grid);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR2I, "wall_grid"), "set_wall_grid", "get_wall_grid");

    ClassDB::bind_method(D_METHOD("set_barrel_radius", "r"), &XPBDDestructibleStructure3D::set_barrel_radius);
    ClassDB::bind_method(D_METHOD("get_barrel_radius"), &XPBDDestructibleStructure3D::get_barrel_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "barrel_radius", PROPERTY_HINT_RANGE, "0.2,1.0,0.02"),
                 "set_barrel_radius", "get_barrel_radius");

    ClassDB::bind_method(D_METHOD("set_barrel_height", "h"), &XPBDDestructibleStructure3D::set_barrel_height);
    ClassDB::bind_method(D_METHOD("get_barrel_height"), &XPBDDestructibleStructure3D::get_barrel_height);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "barrel_height", PROPERTY_HINT_RANGE, "0.45,2.0,0.02"),
                 "set_barrel_height", "get_barrel_height");

    ClassDB::bind_method(D_METHOD("set_enable_stress_analysis", "e"), &XPBDDestructibleStructure3D::set_enable_stress_analysis);
    ClassDB::bind_method(D_METHOD("get_enable_stress_analysis"), &XPBDDestructibleStructure3D::get_enable_stress_analysis);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_stress_analysis"),
                 "set_enable_stress_analysis", "get_enable_stress_analysis");

    ClassDB::bind_method(D_METHOD("set_show_stress_overlay", "s"), &XPBDDestructibleStructure3D::set_show_stress_overlay);
    ClassDB::bind_method(D_METHOD("get_show_stress_overlay"), &XPBDDestructibleStructure3D::get_show_stress_overlay);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "show_stress_overlay"),
                 "set_show_stress_overlay", "get_show_stress_overlay");

    ClassDB::bind_method(D_METHOD("set_load_scale", "s"), &XPBDDestructibleStructure3D::set_load_scale);
    ClassDB::bind_method(D_METHOD("get_load_scale"), &XPBDDestructibleStructure3D::get_load_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "load_scale", PROPERTY_HINT_RANGE, "0.2,4.0,0.05"),
                 "set_load_scale", "get_load_scale");

    ClassDB::bind_method(D_METHOD("set_export_colliders_to_world", "e"), &XPBDDestructibleStructure3D::set_export_colliders_to_world);
    ClassDB::bind_method(D_METHOD("get_export_colliders_to_world"), &XPBDDestructibleStructure3D::get_export_colliders_to_world);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "export_colliders_to_world"),
                 "set_export_colliders_to_world", "get_export_colliders_to_world");

    ClassDB::bind_method(D_METHOD("set_auto_collider_impacts", "e"), &XPBDDestructibleStructure3D::set_auto_collider_impacts);
    ClassDB::bind_method(D_METHOD("get_auto_collider_impacts"), &XPBDDestructibleStructure3D::get_auto_collider_impacts);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "auto_collider_impacts"),
                 "set_auto_collider_impacts", "get_auto_collider_impacts");

    ClassDB::bind_method(D_METHOD("set_impact_trigger_speed", "s"), &XPBDDestructibleStructure3D::set_impact_trigger_speed);
    ClassDB::bind_method(D_METHOD("get_impact_trigger_speed"), &XPBDDestructibleStructure3D::get_impact_trigger_speed);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "impact_trigger_speed", PROPERTY_HINT_RANGE, "1.0,25.0,0.25"),
                 "set_impact_trigger_speed", "get_impact_trigger_speed");

    ClassDB::bind_method(D_METHOD("set_intact_node_path", "path"), &XPBDDestructibleStructure3D::set_intact_node_path);
    ClassDB::bind_method(D_METHOD("get_intact_node_path"), &XPBDDestructibleStructure3D::get_intact_node_path);
    ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "intact_node_path"), "set_intact_node_path", "get_intact_node_path");

    ClassDB::bind_method(D_METHOD("set_debris_pool_path", "path"), &XPBDDestructibleStructure3D::set_debris_pool_path);
    ClassDB::bind_method(D_METHOD("get_debris_pool_path"), &XPBDDestructibleStructure3D::get_debris_pool_path);
    ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "debris_pool_path"), "set_debris_pool_path", "get_debris_pool_path");

    ClassDB::bind_method(D_METHOD("set_chunk_mesh", "mesh"), &XPBDDestructibleStructure3D::set_chunk_mesh);
    ClassDB::bind_method(D_METHOD("get_chunk_mesh"), &XPBDDestructibleStructure3D::get_chunk_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "chunk_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_chunk_mesh", "get_chunk_mesh");

    ClassDB::bind_method(D_METHOD("set_material", "mat"), &XPBDDestructibleStructure3D::set_material);
    ClassDB::bind_method(D_METHOD("get_material"), &XPBDDestructibleStructure3D::get_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material", PROPERTY_HINT_RESOURCE_TYPE, "Material"),
                 "set_material", "get_material");

    ADD_SIGNAL(MethodInfo("bond_broken",
                          PropertyInfo(Variant::VECTOR3, "world_pos"),
                          PropertyInfo(Variant::VECTOR3, "normal"),
                          PropertyInfo(Variant::FLOAT, "intensity"),
                          PropertyInfo(Variant::INT, "material")));
    ADD_SIGNAL(MethodInfo("stress_warning",
                          PropertyInfo(Variant::VECTOR3, "world_pos"),
                          PropertyInfo(Variant::FLOAT, "intensity")));
    ADD_SIGNAL(MethodInfo("island_detached",
                          PropertyInfo(Variant::VECTOR3, "world_pos"),
                          PropertyInfo(Variant::FLOAT, "intensity")));
    ADD_SIGNAL(MethodInfo("audio_cue",
                          PropertyInfo(Variant::VECTOR3, "world_pos"),
                          PropertyInfo(Variant::INT, "material"),
                          PropertyInfo(Variant::FLOAT, "energy"),
                          PropertyInfo(Variant::INT, "event_kind")));
    ADD_SIGNAL(MethodInfo("attachment_detached",
                          PropertyInfo(Variant::OBJECT, "node"),
                          PropertyInfo(Variant::INT, "chunk_index")));
    ADD_SIGNAL(MethodInfo("navigation_dirty",
                          PropertyInfo(Variant::AABB, "world_bounds")));
    ADD_SIGNAL(MethodInfo("structure_fractured"));
}

} // namespace xpbd
