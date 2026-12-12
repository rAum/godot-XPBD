#include "xpbd_destruction_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/box_mesh.hpp>
#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/cylinder_mesh.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/physics_direct_space_state3d.hpp>
#include <godot_cpp/classes/physics_ray_query_parameters3d.hpp>
#include <godot_cpp/classes/physics_server3d.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/viewport.hpp>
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
#include <limits>
#include <queue>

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

void XPBDDebrisPool3D::set_terrain_heightfield_data(
    const Vector2& origin_xz,
    const Vector2& cell_size,
    int width,
    int depth,
    const PackedFloat32Array& heights,
    float friction,
    float restitution
) {
    if (width < 2 || depth < 2 || cell_size.x <= 1e-5f || cell_size.y <= 1e-5f) return;
    const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(depth);
    if (static_cast<size_t>(heights.size()) < expected) return;

    TerrainHeightfield hf;
    hf.width = static_cast<uint32_t>(width);
    hf.depth = static_cast<uint32_t>(depth);
    hf.origin_x = origin_xz.x;
    hf.origin_z = origin_xz.y;
    hf.cell_size_x = cell_size.x;
    hf.cell_size_z = cell_size.y;
    hf.friction = std::clamp(friction, 0.05f, 1.0f);
    hf.restitution = std::clamp(restitution, 0.0f, 0.85f);
    hf.heights.assign(heights.ptr(), heights.ptr() + expected);
    local_terrain_ = std::move(hf);
    manual_terrain_ = true;
    gpu_terrain_dirty_ = true;
    gpu_terrain_clear_ = false;
    if (cpu_solver_) cpu_solver_->set_terrain_heightfield(local_terrain_);
}

void XPBDDebrisPool3D::clear_terrain_heightfield() {
    local_terrain_.clear();
    manual_terrain_ = false;
    gpu_terrain_dirty_ = false;
    gpu_terrain_clear_ = true;
    synced_world_terrain_version_ = 0;
    if (cpu_solver_) cpu_solver_->clear_terrain_heightfield();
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
    if (local_terrain_.valid()) {
        cpu_solver_->set_terrain_heightfield(local_terrain_);
    }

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
            rt_step_snap_.has_terrain_update = local_terrain_.valid();
            rt_step_snap_.clear_terrain = false;
            if (local_terrain_.valid()) {
                rt_step_snap_.terrain_update = local_terrain_;
            }
            gpu_terrain_dirty_ = false;
            gpu_terrain_clear_ = false;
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
        snap.has_terrain_update = rt_step_snap_.has_terrain_update;
        snap.clear_terrain = rt_step_snap_.clear_terrain;
        if (rt_step_snap_.has_terrain_update) {
            snap.terrain_update = rt_step_snap_.terrain_update;
            rt_step_snap_.has_terrain_update = false;
        }
        rt_step_snap_.clear_terrain = false;
    }
    gpu_compute_.step_on_render_thread(
        dt,
        snap.config,
        snap.spawns,
        snap.colliders,
        snap.has_terrain_update ? &snap.terrain_update : nullptr,
        snap.clear_terrain
    );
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
        if (!manual_terrain_ && world->has_terrain_heightfield() &&
            synced_world_terrain_version_ != world->terrain_version()) {
            XPBDWorld3D::transform_terrain_to_local(get_global_transform(), world->terrain_heightfield(), local_terrain_);
            cpu_solver_->set_terrain_heightfield(local_terrain_);
            gpu_terrain_dirty_ = true;
            gpu_terrain_clear_ = false;
            synced_world_terrain_version_ = world->terrain_version();
        }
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
            if (gpu_terrain_dirty_ && local_terrain_.valid()) {
                rt_step_snap_.terrain_update = local_terrain_;
                rt_step_snap_.has_terrain_update = true;
                rt_step_snap_.clear_terrain = false;
                gpu_terrain_dirty_ = false;
            } else if (gpu_terrain_clear_) {
                rt_step_snap_.has_terrain_update = false;
                rt_step_snap_.clear_terrain = true;
                gpu_terrain_clear_ = false;
            }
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

    ClassDB::bind_method(D_METHOD("set_terrain_heightfield_data", "origin_xz", "cell_size", "width", "depth", "heights", "friction", "restitution"),
                         &XPBDDebrisPool3D::set_terrain_heightfield_data, DEFVAL(0.72f), DEFVAL(0.08f));
    ClassDB::bind_method(D_METHOD("clear_terrain_heightfield"), &XPBDDebrisPool3D::clear_terrain_heightfield);
    ClassDB::bind_method(D_METHOD("has_terrain_heightfield"), &XPBDDebrisPool3D::has_terrain_heightfield);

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
    unregister_from_world();
    free_rendering_resources();
}

void XPBDDestructibleStructure3D::register_with_world() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    if (registered_world_ == world) return;
    unregister_from_world();
    if (world) {
        world->register_destructible_structure(this);
        registered_world_ = world;
    }
}

void XPBDDestructibleStructure3D::unregister_from_world() {
    if (registered_world_) {
        registered_world_->unregister_destructible_structure(this);
        registered_world_ = nullptr;
    }
}

void XPBDDestructibleStructure3D::_notification(int p_what) {
    if (p_what == NOTIFICATION_TRANSFORM_CHANGED) {
        if (Engine::get_singleton()->is_editor_hint() && show_foundation_gizmo_) {
            update_gizmos();
        }
    }
}

void XPBDDestructibleStructure3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) {
        set_notify_transform(true);
    } else {
        register_with_world();
    }

    if (!baked_asset_path_.is_empty() && FileAccess::file_exists(baked_asset_path_)) {
        if (!Engine::get_singleton()->is_editor_hint() || preview_in_editor_) {
            if (load_baked_file(baked_asset_path_)) {
                if (enable_terrain_collision_ && !Engine::get_singleton()->is_editor_hint() && !local_terrain_.valid()) {
                    sample_terrain_heightfield();
                }
                return;
            }
        }
    }
    if (Engine::get_singleton()->is_editor_hint()) {
        if (preview_in_editor_ && preset_ != PRESET_CUSTOM) {
            rebuild_structure();
        }
        update_gizmos();
        return;
    }
    rebuild_structure();
}

void XPBDDestructibleStructure3D::_exit_tree() {
    unregister_from_world();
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

void XPBDDestructibleStructure3D::set_custom_orm_texture(const Ref<Texture2D>& tex) {
    custom_orm_texture_ = tex;
    apply_custom_texture_uniforms();
}

void XPBDDestructibleStructure3D::set_custom_interior_albedo_texture(const Ref<Texture2D>& tex) {
    custom_interior_albedo_texture_ = tex;
    apply_custom_texture_uniforms();
}

void XPBDDestructibleStructure3D::set_shader_uv_scale(float s) { shader_uv_scale_ = std::clamp(s, 0.05f, 32.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_albedo_tint(const Color& c) { albedo_tint_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_interior_tint(const Color& c) { interior_tint_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_roughness_scale(float s) { roughness_scale_ = std::clamp(s, 0.05f, 3.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_metallic_override(float m) { metallic_override_ = std::clamp(m, -1.0f, 1.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_interior_bump_strength(float s) { interior_bump_strength_ = std::clamp(s, 0.0f, 2.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_scorch_strength(float s) { scorch_strength_ = std::clamp(s, 0.0f, 1.5f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_scorch_color(const Color& c) { scorch_color_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_crack_threshold(float t) { crack_threshold_ = std::clamp(t, 0.1f, 1.2f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_crack_intensity(float i) { crack_intensity_ = std::clamp(i, 0.0f, 1.5f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_fire_color_core(const Color& c) { fire_color_core_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_fire_color_edge(const Color& c) { fire_color_edge_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_fire_emission_strength(float s) { fire_emission_strength_ = std::clamp(s, 0.0f, 8.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_glass_tint(const Color& c) { glass_tint_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_glass_emission_tint(const Color& c) { glass_emission_tint_ = c; apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_glass_fresnel_power(float p) { glass_fresnel_power_ = std::clamp(p, 0.5f, 8.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_glass_alpha_scale(float a) { glass_alpha_scale_ = std::clamp(a, 0.1f, 2.0f); apply_visual_uniforms(); }
void XPBDDestructibleStructure3D::set_glass_roughness_override(float r) { glass_roughness_override_ = std::clamp(r, -1.0f, 1.0f); apply_visual_uniforms(); }

void XPBDDestructibleStructure3D::set_ground_y(float y) {
    ground_y_ = y;
    if (solver_) solver_->config().ground_y = ground_y_;
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
}
void XPBDDestructibleStructure3D::set_enable_terrain_collision(bool e) {
    enable_terrain_collision_ = e;
    if (!e && !manual_local_terrain_) {
        clear_terrain_heightfield();
    } else if (e && is_inside_tree() && !local_terrain_.valid()) {
        sample_terrain_heightfield();
    }
}
void XPBDDestructibleStructure3D::set_terrain_friction(float f) {
    terrain_friction_ = std::clamp(f, 0.05f, 1.0f);
    local_terrain_.friction = terrain_friction_;
    if (solver_ && local_terrain_.valid()) solver_->set_terrain_heightfield(local_terrain_);
}
void XPBDDestructibleStructure3D::set_terrain_restitution(float r) {
    terrain_restitution_ = std::clamp(r, 0.0f, 0.85f);
    local_terrain_.restitution = terrain_restitution_;
    if (solver_ && local_terrain_.valid()) solver_->set_terrain_heightfield(local_terrain_);
}
void XPBDDestructibleStructure3D::set_show_foundation_gizmo(bool show) {
    show_foundation_gizmo_ = show;
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
}
void XPBDDestructibleStructure3D::set_foundation_ground_epsilon(float eps) {
    foundation_ground_epsilon_ = std::clamp(eps, 0.01f, 1.0f);
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
}
void XPBDDestructibleStructure3D::set_solver_substeps(int s) {
    solver_substeps_ = std::clamp(s, 0, 12);
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_solver_equilibrium_iterations(int it) {
    solver_equilibrium_iterations_ = std::clamp(it, 0, 48);
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_solver_max_active_islands(int cap) {
    solver_max_active_islands_ = std::clamp(cap, 0, 256);
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_voronoi_detail_scale(float s) {
    voronoi_detail_scale_ = (s <= 0.01f) ? 0.0f : std::clamp(s, 0.35f, 1.6f);
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_stress_cascade_rate(float r) {
    stress_cascade_rate_ = std::clamp(r, 0.5f, 20.0f);
    if (solver_) solver_->config().stress_cascade_rate = stress_cascade_rate_;
}
void XPBDDestructibleStructure3D::set_impact_fracture_speed(float s) {
    impact_fracture_speed_ = std::clamp(s, 0.3f, 15.0f);
    if (solver_) solver_->config().impact_fracture_speed = impact_fracture_speed_;
}
void XPBDDestructibleStructure3D::set_sleep_delay(float d) {
    sleep_delay_ = std::clamp(d, 0.08f, 4.0f);
    if (solver_) solver_->config().sleep_delay = sleep_delay_;
}
void XPBDDestructibleStructure3D::set_interior_displacement_mode(int m) {
    interior_displacement_mode_ = static_cast<FeatureToggle>(std::clamp(m, 0, 2));
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_hinge_joints_mode(int m) {
    hinge_joints_mode_ = static_cast<FeatureToggle>(std::clamp(m, 0, 2));
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_static_crushing_mode(int m) {
    static_crushing_mode_ = static_cast<FeatureToggle>(std::clamp(m, 0, 2));
    if (solver_) apply_quality_to_solver();
}
void XPBDDestructibleStructure3D::set_rebar_spawning_mode(int m) {
    rebar_spawning_mode_ = static_cast<FeatureToggle>(std::clamp(m, 0, 2));
    if (solver_) apply_quality_to_solver();
}

void XPBDDestructibleStructure3D::apply_tuning_profile(const Dictionary& profile) {
    if (profile.has("quality_override")) set_quality_override(static_cast<int>(profile["quality_override"]));
    if (profile.has("ground_y")) set_ground_y(static_cast<float>(double(profile["ground_y"])));
    if (profile.has("auto_detect_ground_y")) set_auto_detect_ground_y(bool(profile["auto_detect_ground_y"]));
    if (profile.has("enable_terrain_collision")) set_enable_terrain_collision(bool(profile["enable_terrain_collision"]));
    if (profile.has("terrain_sample_radius")) set_terrain_sample_radius(static_cast<float>(double(profile["terrain_sample_radius"])));
    if (profile.has("terrain_grid_resolution")) set_terrain_grid_resolution(static_cast<int>(profile["terrain_grid_resolution"]));
    if (profile.has("solver_substeps")) set_solver_substeps(static_cast<int>(profile["solver_substeps"]));
    if (profile.has("solver_equilibrium_iterations")) set_solver_equilibrium_iterations(static_cast<int>(profile["solver_equilibrium_iterations"]));
    if (profile.has("solver_max_active_islands")) set_solver_max_active_islands(static_cast<int>(profile["solver_max_active_islands"]));
    if (profile.has("voronoi_detail_scale")) set_voronoi_detail_scale(static_cast<float>(double(profile["voronoi_detail_scale"])));
    if (profile.has("stress_cascade_rate")) set_stress_cascade_rate(static_cast<float>(double(profile["stress_cascade_rate"])));
    if (profile.has("impact_fracture_speed")) set_impact_fracture_speed(static_cast<float>(double(profile["impact_fracture_speed"])));
    if (profile.has("sleep_delay")) set_sleep_delay(static_cast<float>(double(profile["sleep_delay"])));
    if (profile.has("load_scale")) set_load_scale(static_cast<float>(double(profile["load_scale"])));
    if (profile.has("interior_displacement_mode")) set_interior_displacement_mode(static_cast<int>(profile["interior_displacement_mode"]));
    if (profile.has("hinge_joints_mode")) set_hinge_joints_mode(static_cast<int>(profile["hinge_joints_mode"]));
    if (profile.has("static_crushing_mode")) set_static_crushing_mode(static_cast<int>(profile["static_crushing_mode"]));
    if (profile.has("rebar_spawning_mode")) set_rebar_spawning_mode(static_cast<int>(profile["rebar_spawning_mode"]));
    if (profile.has("lod_distance_low")) set_lod_distance_low(static_cast<float>(double(profile["lod_distance_low"])));
    if (profile.has("lod_distance_sleep")) set_lod_distance_sleep(static_cast<float>(double(profile["lod_distance_sleep"])));
    if (profile.has("max_baked_rubble_shapes")) set_max_baked_rubble_shapes(static_cast<int>(profile["max_baked_rubble_shapes"]));
    if (profile.has("enable_walkable_rubble")) set_enable_walkable_rubble(bool(profile["enable_walkable_rubble"]));
    if (profile.has("sdf_concave_collision")) set_sdf_concave_collision(bool(profile["sdf_concave_collision"]));
    if (profile.has("sdf_auto_split_disconnected")) set_sdf_auto_split_disconnected(bool(profile["sdf_auto_split_disconnected"]));
}

float XPBDDestructibleStructure3D::detect_ground_y(float max_ray_dist) {
    Ref<World3D> w3d = get_world_3d();
    if (!w3d.is_valid()) return ground_y_;
    PhysicsDirectSpaceState3D* space = w3d->get_direct_space_state();
    if (!space) return ground_y_;

    Transform3D gx = get_global_transform();
    Vector3 start_w = gx.origin + Vector3(0.0f, 0.5f, 0.0f);
    Vector3 end_w = gx.origin - Vector3(0.0f, std::max(1.0f, max_ray_dist), 0.0f);

    Ref<PhysicsRayQueryParameters3D> query = PhysicsRayQueryParameters3D::create(start_w, end_w);
    if (query.is_valid()) {
        TypedArray<RID> excl;
        if (static_body_rid_.is_valid()) excl.push_back(static_body_rid_);
        if (rubble_body_rid_.is_valid()) excl.push_back(rubble_body_rid_);
        query->set_exclude(excl);
        Dictionary hit = space->intersect_ray(query);
        if (hit.has("position")) {
            Vector3 hit_w = hit["position"];
            Vector3 hit_l = gx.affine_inverse().xform(hit_w);
            set_ground_y(hit_l.y);
            return ground_y_;
        }
    }
    return ground_y_;
}

bool XPBDDestructibleStructure3D::sample_terrain_heightfield(
    float radius,
    int grid_resolution,
    float max_ray_height,
    float max_ray_depth
) {
    Ref<World3D> w3d = get_world_3d();
    if (!w3d.is_valid()) return false;
    PhysicsDirectSpaceState3D* space = w3d->get_direct_space_state();
    if (!space) return false;

    const float r = (radius > 0.5f) ? std::clamp(radius, 2.0f, 128.0f) : terrain_sample_radius_;
    const uint32_t res = static_cast<uint32_t>(
        std::clamp((grid_resolution >= 5) ? grid_resolution : terrain_grid_resolution_, 5, 97)
    );
    const float ray_up = std::max(1.0f, max_ray_height);
    const float ray_down = std::max(2.0f, max_ray_depth);

    const Transform3D gx = get_global_transform();
    const Transform3D inv_gx = gx.affine_inverse();
    const float cell = (2.0f * r) / static_cast<float>(res - 1u);

    TypedArray<RID> excl;
    if (static_body_rid_.is_valid()) excl.push_back(static_body_rid_);
    if (rubble_body_rid_.is_valid()) excl.push_back(rubble_body_rid_);
    for (const auto& ks : kinematic_slots_) {
        if (ks.body_rid.is_valid()) excl.push_back(ks.body_rid);
    }

    const size_t total = static_cast<size_t>(res) * static_cast<size_t>(res);
    std::vector<float> heights(total, ground_y_);
    std::vector<uint8_t> hit_mask(total, 0);
    uint32_t hit_count = 0;

    Ref<PhysicsRayQueryParameters3D> query = PhysicsRayQueryParameters3D::create(Vector3(), Vector3(), terrain_collision_mask_, excl);
    if (!query.is_valid()) return false;

    for (uint32_t iz = 0; iz < res; ++iz) {
        const float lz = -r + static_cast<float>(iz) * cell;
        for (uint32_t ix = 0; ix < res; ++ix) {
            const float lx = -r + static_cast<float>(ix) * cell;
            Vector3 start_w = gx.xform(Vector3(lx, ray_up, lz));
            Vector3 end_w = gx.xform(Vector3(lx, -ray_down, lz));
            query->set_from(start_w);
            query->set_to(end_w);
            Dictionary hit = space->intersect_ray(query);
            if (hit.has("position")) {
                Vector3 hit_w = hit["position"];
                Vector3 hit_l = inv_gx.xform(hit_w);
                if (std::isfinite(hit_l.y)) {
                    const size_t idx = static_cast<size_t>(iz) * res + ix;
                    heights[idx] = hit_l.y;
                    hit_mask[idx] = 1;
                    ++hit_count;
                }
            }
        }
    }

    if (hit_count == 0) {
        return false;
    }

    // Fill missed border/gap samples smoothly from nearest valid neighbors (multi-pass diffusion)
    if (hit_count < total) {
        std::vector<float> next_h = heights;
        std::vector<uint8_t> next_m = hit_mask;
        for (uint32_t pass = 0; pass < res; ++pass) {
            bool any_missing = false;
            bool any_filled = false;
            for (uint32_t iz = 0; iz < res; ++iz) {
                for (uint32_t ix = 0; ix < res; ++ix) {
                    const size_t idx = static_cast<size_t>(iz) * res + ix;
                    if (hit_mask[idx]) continue;
                    any_missing = true;
                    float sum = 0.0f;
                    int cnt = 0;
                    if (ix > 0 && hit_mask[idx - 1u]) { sum += heights[idx - 1u]; ++cnt; }
                    if (ix + 1u < res && hit_mask[idx + 1u]) { sum += heights[idx + 1u]; ++cnt; }
                    if (iz > 0 && hit_mask[idx - res]) { sum += heights[idx - res]; ++cnt; }
                    if (iz + 1u < res && hit_mask[idx + res]) { sum += heights[idx + res]; ++cnt; }
                    if (cnt > 0) {
                        next_h[idx] = sum / static_cast<float>(cnt);
                        next_m[idx] = 1;
                        any_filled = true;
                    }
                }
            }
            heights.swap(next_h);
            hit_mask.swap(next_m);
            if (!any_missing || !any_filled) break;
        }
    }

    TerrainHeightfield hf;
    hf.width = res;
    hf.depth = res;
    hf.origin_x = -r;
    hf.origin_z = -r;
    hf.cell_size_x = cell;
    hf.cell_size_z = cell;
    hf.friction = terrain_friction_;
    hf.restitution = terrain_restitution_;
    hf.heights = std::move(heights);

    // Sync center height to ground_y_ as fallback reference
    const size_t center_idx = static_cast<size_t>(res / 2u) * res + (res / 2u);
    ground_y_ = hf.heights[center_idx];

    local_terrain_ = std::move(hf);
    manual_local_terrain_ = true;
    if (solver_) {
        solver_->config().ground_y = ground_y_;
        solver_->set_terrain_heightfield(local_terrain_);
    }
    if (Engine::get_singleton()->is_editor_hint()) update_gizmos();
    return true;
}

void XPBDDestructibleStructure3D::set_terrain_heightfield_data(
    const Vector2& origin_xz,
    const Vector2& cell_size,
    int width,
    int depth,
    const PackedFloat32Array& heights,
    float friction,
    float restitution
) {
    if (width < 2 || depth < 2 || cell_size.x <= 1e-5f || cell_size.y <= 1e-5f) return;
    const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(depth);
    if (static_cast<size_t>(heights.size()) < expected) return;

    TerrainHeightfield hf;
    hf.width = static_cast<uint32_t>(width);
    hf.depth = static_cast<uint32_t>(depth);
    hf.origin_x = origin_xz.x;
    hf.origin_z = origin_xz.y;
    hf.cell_size_x = cell_size.x;
    hf.cell_size_z = cell_size.y;
    hf.friction = std::clamp(friction, 0.05f, 1.0f);
    hf.restitution = std::clamp(restitution, 0.0f, 0.85f);
    hf.heights.assign(heights.ptr(), heights.ptr() + expected);

    local_terrain_ = std::move(hf);
    manual_local_terrain_ = true;
    if (solver_) solver_->set_terrain_heightfield(local_terrain_);
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
}

void XPBDDestructibleStructure3D::clear_terrain_heightfield() {
    local_terrain_.clear();
    manual_local_terrain_ = false;
    synced_world_terrain_version_ = 0;
    if (solver_) solver_->clear_terrain_heightfield();
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
}

bool XPBDDestructibleStructure3D::has_terrain_heightfield() const {
    return (solver_ && solver_->has_terrain_heightfield()) || local_terrain_.valid();
}

Dictionary XPBDDestructibleStructure3D::sample_terrain_height(const Vector3& local_pos) const {
    Dictionary d;
    const TerrainHeightfield* hf = (solver_ && solver_->has_terrain_heightfield())
        ? &solver_->terrain_heightfield()
        : (local_terrain_.valid() ? &local_terrain_ : nullptr);
    if (!hf) {
        d["valid"] = false;
        d["height"] = ground_y_;
        d["normal"] = Vector3(0.0f, 1.0f, 0.0f);
        return d;
    }
    float hy = ground_y_;
    Vec3 hn{0.0f, 1.0f, 0.0f};
    hf->sample_or_flat(local_pos.x, local_pos.z, ground_y_, hy, hn);
    d["valid"] = true;
    d["height"] = hy;
    d["normal"] = Vector3(hn.x, hn.y, hn.z);
    return d;
}

Dictionary XPBDDestructibleStructure3D::get_terrain_preview_grid(int max_res) const {
    Dictionary d;
    const TerrainHeightfield* hf = (solver_ && solver_->has_terrain_heightfield())
        ? &solver_->terrain_heightfield()
        : (local_terrain_.valid() ? &local_terrain_ : nullptr);
    if (!hf || !hf->valid()) {
        d["valid"] = false;
        return d;
    }
    const uint32_t out_w = std::clamp(static_cast<uint32_t>(max_res), 4u, hf->width);
    const uint32_t out_d = std::clamp(static_cast<uint32_t>(max_res), 4u, hf->depth);
    PackedVector3Array pts;
    pts.resize(static_cast<int64_t>(out_w * out_d));

    const float span_x = static_cast<float>(hf->width - 1u) * hf->cell_size_x;
    const float span_z = static_cast<float>(hf->depth - 1u) * hf->cell_size_z;
    for (uint32_t iz = 0; iz < out_d; ++iz) {
        const float z = hf->origin_z + span_z * (static_cast<float>(iz) / static_cast<float>(out_d - 1u));
        for (uint32_t ix = 0; ix < out_w; ++ix) {
            const float x = hf->origin_x + span_x * (static_cast<float>(ix) / static_cast<float>(out_w - 1u));
            float y = ground_y_;
            Vec3 n{0, 1, 0};
            hf->sample_or_flat(x, z, ground_y_, y, n);
            pts[static_cast<int64_t>(iz * out_w + ix)] = Vector3(x, y, z);
        }
    }
    d["valid"] = true;
    d["width"] = static_cast<int>(out_w);
    d["depth"] = static_cast<int>(out_d);
    d["points"] = pts;
    return d;
}

void XPBDDestructibleStructure3D::sync_world_terrain_if_needed(XPBDWorld3D* world) {
    if (!solver_ || manual_local_terrain_ || !world || !world->has_terrain_heightfield()) return;
    if (synced_world_terrain_version_ == world->terrain_version()) return;
    XPBDWorld3D::transform_terrain_to_local(get_global_transform(), world->terrain_heightfield(), local_terrain_);
    solver_->set_terrain_heightfield(local_terrain_);
    synced_world_terrain_version_ = world->terrain_version();
}

int XPBDDestructibleStructure3D::recompute_grounded_chunks(float ground_epsilon, bool raycast_scene_floor) {
    if (!solver_ || solver_->chunks().empty()) return 0;
    const float eps = (ground_epsilon > 0.0f) ? ground_epsilon : foundation_ground_epsilon_;

    if (raycast_scene_floor && !solver_->has_terrain_heightfield() && is_inside_tree()) {
        Ref<World3D> w3d = get_world_3d();
        PhysicsDirectSpaceState3D* space = w3d.is_valid() ? w3d->get_direct_space_state() : nullptr;
        if (space) {
            const Transform3D gx = get_global_transform();
            const Transform3D inv_gx = gx.affine_inverse();
            TypedArray<RID> excl;
            if (static_body_rid_.is_valid()) excl.push_back(static_body_rid_);
            if (rubble_body_rid_.is_valid()) excl.push_back(rubble_body_rid_);
            Ref<PhysicsRayQueryParameters3D> query = PhysicsRayQueryParameters3D::create(Vector3(), Vector3(), terrain_collision_mask_, excl);
            if (query.is_valid()) {
                uint32_t grounded_cnt = 0;
                for (auto& ch : solver_->chunks()) {
                    if (ch.role == ChunkRole::VISUAL_ONLY) continue;
                    if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
                    Vector3 c_w = gx.xform(Vector3(ch.pos.x, ch.pos.y + ch.half_extents.y + 0.5f, ch.pos.z));
                    Vector3 e_w = gx.xform(Vector3(ch.pos.x, ch.pos.y - ch.half_extents.y - 30.0f, ch.pos.z));
                    query->set_from(c_w);
                    query->set_to(e_w);
                    Dictionary hit = space->intersect_ray(query);
                    float gy = ground_y_;
                    if (hit.has("position")) {
                        Vector3 hl = inv_gx.xform(Vector3(hit["position"]));
                        if (std::isfinite(hl.y)) gy = hl.y;
                    }
                    float min_y = ch.pos.y - ch.half_extents.y;
                    if (!ch.geometry.unique_verts.empty()) {
                        min_y = 1e30f;
                        for (const Vec3& v : ch.geometry.unique_verts) {
                            min_y = std::min(min_y, (ch.pos + ch.rot.rotate(v)).y);
                        }
                    }
                    if (min_y <= gy + eps) {
                        ch.flags |= CHUNK_GROUNDED;
                        ++grounded_cnt;
                    } else {
                        ch.flags &= ~CHUNK_GROUNDED;
                    }
                }
                solver_->analyze_structure();
                if (Engine::get_singleton()->is_editor_hint()) update_gizmos();
                return static_cast<int>(grounded_cnt);
            }
        }
    }

    uint32_t grounded_cnt = solver_->recompute_grounded_chunks(eps);
    if (Engine::get_singleton()->is_editor_hint()) update_gizmos();
    return static_cast<int>(grounded_cnt);
}

Dictionary XPBDDestructibleStructure3D::get_chunk_grounding_diagnostics(
    float ground_epsilon,
    bool raycast_scene_floor
) const {
    Dictionary out;
    const float eps = (ground_epsilon > 0.0f) ? ground_epsilon : foundation_ground_epsilon_;

    PackedVector3Array positions;
    PackedVector3Array half_extents;
    PackedFloat32Array rotations;
    PackedInt32Array states;
    PackedFloat32Array clearances;
    PackedFloat32Array stress_ratios;

    int grounded_count = 0;
    int supported_count = 0;
    int floating_count = 0;

    PhysicsDirectSpaceState3D* space = nullptr;
    Ref<PhysicsRayQueryParameters3D> ray_query;
    const Transform3D gx = is_inside_tree() ? get_global_transform() : Transform3D();
    const Transform3D inv_gx = gx.affine_inverse();

    if (raycast_scene_floor && is_inside_tree()) {
        Ref<World3D> w3d = get_world_3d();
        space = w3d.is_valid() ? w3d->get_direct_space_state() : nullptr;
        if (space) {
            TypedArray<RID> excl;
            if (static_body_rid_.is_valid()) excl.push_back(static_body_rid_);
            if (rubble_body_rid_.is_valid()) excl.push_back(rubble_body_rid_);
            ray_query = PhysicsRayQueryParameters3D::create(Vector3(), Vector3(), terrain_collision_mask_, excl);
        }
    }

    auto sample_scene_floor_y = [&](float lx, float ly_top, float lz, float fallback_y, bool& out_hit) -> float {
        out_hit = false;
        if (space && ray_query.is_valid()) {
            Vector3 from_w = gx.xform(Vector3(lx, ly_top + 0.35f, lz));
            Vector3 to_w = gx.xform(Vector3(lx, ly_top - 40.0f, lz));
            ray_query->set_from(from_w);
            ray_query->set_to(to_w);
            Dictionary hit = space->intersect_ray(ray_query);
            if (hit.has("position")) {
                Vector3 hit_l = inv_gx.xform(Vector3(hit["position"]));
                if (std::isfinite(hit_l.y)) {
                    out_hit = true;
                    return hit_l.y;
                }
            }
        }
        return fallback_y;
    };

    // Case A: Baked / imported / preset chunks exist in solver
    if (solver_ && !solver_->chunks().empty()) {
        const auto& chunks = solver_->chunks();
        std::vector<float> per_chunk_gy;
        bool any_scene_hit = false;

        if (space && ray_query.is_valid()) {
            per_chunk_gy.assign(chunks.size(), std::numeric_limits<float>::quiet_NaN());
            for (size_t i = 0; i < chunks.size(); ++i) {
                const auto& ch = chunks[i];
                if (ch.role == ChunkRole::VISUAL_ONLY) continue;
                if (ch.flags & (CHUNK_DESTROYED | CHUNK_DEMOTED)) continue;
                bool hit = false;
                float gy = sample_scene_floor_y(ch.pos.x, ch.pos.y + ch.half_extents.y, ch.pos.z, ground_y_, hit);
                if (hit) {
                    per_chunk_gy[i] = gy;
                    any_scene_hit = true;
                }
            }
        }

        std::vector<ChunkGroundingInfo> diag;
        solver_->compute_chunk_grounding_diagnostics(eps, diag, any_scene_hit ? &per_chunk_gy : nullptr);

        const int64_t m = static_cast<int64_t>(diag.size());
        positions.resize(m);
        half_extents.resize(m);
        rotations.resize(m * 4);
        states.resize(m);
        clearances.resize(m);
        stress_ratios.resize(m);

        for (int64_t k = 0; k < m; ++k) {
            const auto& info = diag[static_cast<size_t>(k)];
            const auto& ch = chunks[info.chunk_index];
            positions[k] = Vector3(ch.pos.x, ch.pos.y, ch.pos.z);
            half_extents[k] = Vector3(ch.half_extents.x, ch.half_extents.y, ch.half_extents.z);
            rotations[k * 4 + 0] = ch.rot.x;
            rotations[k * 4 + 1] = ch.rot.y;
            rotations[k * 4 + 2] = ch.rot.z;
            rotations[k * 4 + 3] = ch.rot.w;
            states[k] = static_cast<int32_t>(info.state);
            clearances[k] = info.ground_clearance;
            stress_ratios[k] = info.stress_ratio;
            if (info.state == ChunkGroundingState::GROUNDED_FOUNDATION) ++grounded_count;
            else if (info.state == ChunkGroundingState::SUPPORTED) ++supported_count;
            else ++floating_count;
        }
        out["source"] = String("solver");
    } else {
        // Case B: Artist placed unbaked custom .glb child MeshInstance3Ds under XPBDDestructibleStructure3D!
        struct ChildPreviewBox {
            Vector3 center;
            Vector3 half_extents;
            Vector3 aabb_min;
            Vector3 aabb_max;
            float clearance = 0.0f;
            bool grounded = false;
        };
        std::vector<ChildPreviewBox> boxes;

        std::vector<Node*> stack;
        for (int i = 0; i < get_child_count(); ++i) stack.push_back(get_child(i));
        while (!stack.empty()) {
            Node* cur = stack.back();
            stack.pop_back();
            for (int i = 0; i < cur->get_child_count(); ++i) stack.push_back(cur->get_child(i));

            auto* mi = Object::cast_to<MeshInstance3D>(cur);
            if (!mi || mi->get_mesh().is_null()) continue;

            godot::AABB mesh_aabb = mi->get_mesh()->get_aabb();
            Transform3D rel = is_inside_tree() ? (inv_gx * mi->get_global_transform()) : mi->get_transform();

            Vector3 bmin(1e30f, 1e30f, 1e30f);
            Vector3 bmax(-1e30f, -1e30f, -1e30f);
            for (int corner = 0; corner < 8; ++corner) {
                Vector3 c = mesh_aabb.position + Vector3(
                    (corner & 1) ? mesh_aabb.size.x : 0.0f,
                    (corner & 2) ? mesh_aabb.size.y : 0.0f,
                    (corner & 4) ? mesh_aabb.size.z : 0.0f
                );
                Vector3 lc = rel.xform(c);
                bmin.x = std::min(bmin.x, lc.x); bmin.y = std::min(bmin.y, lc.y); bmin.z = std::min(bmin.z, lc.z);
                bmax.x = std::max(bmax.x, lc.x); bmax.y = std::max(bmax.y, lc.y); bmax.z = std::max(bmax.z, lc.z);
            }
            if (bmin.x > bmax.x) continue;

            ChildPreviewBox b;
            b.aabb_min = bmin;
            b.aabb_max = bmax;
            b.center = (bmin + bmax) * 0.5f;
            b.half_extents = Vector3(
                std::max(0.02f, (bmax.x - bmin.x) * 0.5f),
                std::max(0.02f, (bmax.y - bmin.y) * 0.5f),
                std::max(0.02f, (bmax.z - bmin.z) * 0.5f)
            );
            float gy = ground_y_;
            if (local_terrain_.valid()) {
                Vec3 gn{0, 1, 0};
                local_terrain_.sample_or_flat(b.center.x, b.center.z, ground_y_, gy, gn);
            }
            bool hit = false;
            float ray_gy = sample_scene_floor_y(b.center.x, bmax.y, b.center.z, gy, hit);
            if (hit) gy = ray_gy;

            b.clearance = bmin.y - gy;
            b.grounded = (b.clearance <= eps);
            boxes.push_back(b);
        }

        // Propagate contact support across adjacent child meshes (mirrors build_bonds_auto gap_tolerance = 0.08)
        const size_t n = boxes.size();
        std::vector<uint8_t> reachable(n, 0);
        std::queue<size_t> q;
        for (size_t i = 0; i < n; ++i) {
            if (boxes[i].grounded) {
                reachable[i] = 1;
                q.push(i);
            }
        }
        constexpr float kTouchGap = 0.08f;
        while (!q.empty()) {
            size_t u = q.front();
            q.pop();
            const auto& bu = boxes[u];
            for (size_t v = 0; v < n; ++v) {
                if (reachable[v]) continue;
                const auto& bv = boxes[v];
                bool touch =
                    bu.aabb_min.x - kTouchGap <= bv.aabb_max.x && bu.aabb_max.x + kTouchGap >= bv.aabb_min.x &&
                    bu.aabb_min.y - kTouchGap <= bv.aabb_max.y && bu.aabb_max.y + kTouchGap >= bv.aabb_min.y &&
                    bu.aabb_min.z - kTouchGap <= bv.aabb_max.z && bu.aabb_max.z + kTouchGap >= bv.aabb_min.z;
                if (touch) {
                    reachable[v] = 1;
                    q.push(v);
                }
            }
        }

        const int64_t m = static_cast<int64_t>(n);
        positions.resize(m);
        half_extents.resize(m);
        rotations.resize(m * 4);
        states.resize(m);
        clearances.resize(m);
        stress_ratios.resize(m);

        for (int64_t k = 0; k < m; ++k) {
            const auto& b = boxes[static_cast<size_t>(k)];
            positions[k] = b.center;
            half_extents[k] = b.half_extents;
            rotations[k * 4 + 0] = 0.0f;
            rotations[k * 4 + 1] = 0.0f;
            rotations[k * 4 + 2] = 0.0f;
            rotations[k * 4 + 3] = 1.0f;
            clearances[k] = b.clearance;
            stress_ratios[k] = 0.0f;
            if (b.grounded) {
                states[k] = static_cast<int32_t>(ChunkGroundingState::GROUNDED_FOUNDATION);
                ++grounded_count;
            } else if (reachable[static_cast<size_t>(k)]) {
                states[k] = static_cast<int32_t>(ChunkGroundingState::SUPPORTED);
                ++supported_count;
            } else {
                states[k] = static_cast<int32_t>(ChunkGroundingState::FLOATING_OVERHANG);
                ++floating_count;
            }
        }
        out["source"] = String("child_meshes");
    }

    out["grounded_count"] = grounded_count;
    out["supported_count"] = supported_count;
    out["floating_overhang_count"] = floating_count;
    out["positions"] = positions;
    out["half_extents"] = half_extents;
    out["rotations"] = rotations;
    out["states"] = states;
    out["ground_clearances"] = clearances;
    out["stress_ratios"] = stress_ratios;
    return out;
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
    voronoi_shader_mat_->set_shader_parameter("use_custom_orm", custom_orm_texture_.is_valid());
    if (custom_orm_texture_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("custom_orm_texture", custom_orm_texture_);
    }
    voronoi_shader_mat_->set_shader_parameter("use_custom_interior_albedo", custom_interior_albedo_texture_.is_valid());
    if (custom_interior_albedo_texture_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("custom_interior_albedo_texture", custom_interior_albedo_texture_);
    }
}

void XPBDDestructibleStructure3D::apply_visual_uniforms() {
    if (voronoi_shader_mat_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("uv_scale", shader_uv_scale_);
        voronoi_shader_mat_->set_shader_parameter("albedo_tint", albedo_tint_);
        voronoi_shader_mat_->set_shader_parameter("interior_tint", interior_tint_);
        voronoi_shader_mat_->set_shader_parameter("roughness_scale", roughness_scale_);
        voronoi_shader_mat_->set_shader_parameter("metallic_override", metallic_override_);
        voronoi_shader_mat_->set_shader_parameter("interior_bump_strength", interior_bump_strength_);
        voronoi_shader_mat_->set_shader_parameter("scorch_strength", scorch_strength_);
        voronoi_shader_mat_->set_shader_parameter("scorch_color", scorch_color_);
        voronoi_shader_mat_->set_shader_parameter("crack_threshold", crack_threshold_);
        voronoi_shader_mat_->set_shader_parameter("crack_intensity", crack_intensity_);
        voronoi_shader_mat_->set_shader_parameter("fire_color_core", fire_color_core_);
        voronoi_shader_mat_->set_shader_parameter("fire_color_edge", fire_color_edge_);
        voronoi_shader_mat_->set_shader_parameter("fire_emission_strength", fire_emission_strength_);
    }
    if (glass_shader_mat_.is_valid()) {
        glass_shader_mat_->set_shader_parameter("glass_tint", glass_tint_);
        glass_shader_mat_->set_shader_parameter("glass_emission_tint", glass_emission_tint_);
        glass_shader_mat_->set_shader_parameter("glass_fresnel_power", glass_fresnel_power_);
        glass_shader_mat_->set_shader_parameter("glass_alpha_scale", glass_alpha_scale_);
        glass_shader_mat_->set_shader_parameter("glass_roughness_override", glass_roughness_override_);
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
    if (props.has("fire_spread_rate")) m.fire_spread_rate = std::clamp(static_cast<float>(double(props["fire_spread_rate"])), 0.0f, 20.0f);
    if (props.has("fire_bond_burn_rate")) m.fire_bond_burn_rate = std::clamp(static_cast<float>(double(props["fire_bond_burn_rate"])), 0.0f, 20.0f);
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
    d["fire_spread_rate"] = m.fire_spread_rate;
    d["fire_bond_burn_rate"] = m.fire_bond_burn_rate;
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
    solver_->config().ground_y = ground_y_;
    solver_->config().stress_cascade_rate = stress_cascade_rate_;
    solver_->config().impact_fracture_speed = impact_fracture_speed_;
    solver_->config().sleep_delay = sleep_delay_;
    solver_->config().wake_speed_threshold = wake_trigger_speed_;
    solver_->config().resting_roll_damping = rolling_resistance_;
    if (solver_substeps_ > 0) solver_->config().substeps = static_cast<uint32_t>(solver_substeps_);
    if (solver_equilibrium_iterations_ > 0) solver_->config().equilibrium_iterations = static_cast<uint32_t>(solver_equilibrium_iterations_);
    if (solver_max_active_islands_ > 0) solver_->config().max_active_physical_islands = static_cast<uint32_t>(solver_max_active_islands_);
    if (voronoi_detail_scale_ > 0.01f) solver_->config().voronoi_detail_scale = voronoi_detail_scale_;
    if (interior_displacement_mode_ != FEATURE_AUTO) solver_->config().displace_interior_faces = (interior_displacement_mode_ == FEATURE_ENABLED);
    if (hinge_joints_mode_ != FEATURE_AUTO) solver_->config().enable_hinge_joints = (hinge_joints_mode_ == FEATURE_ENABLED);
    if (static_crushing_mode_ != FEATURE_AUTO) solver_->config().enable_dynamic_static_crushing = (static_crushing_mode_ == FEATURE_ENABLED);
    if (rebar_spawning_mode_ != FEATURE_AUTO) solver_->config().enable_rebar_spawning = (rebar_spawning_mode_ == FEATURE_ENABLED);
    if (local_terrain_.valid()) {
        solver_->set_terrain_heightfield(local_terrain_);
    }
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
    sdf_split_chunks_total_ = 0;
    sdf_detached_opaque_verts_.clear();
    sdf_detached_opaque_indices_.clear();
    sdf_detached_glass_verts_.clear();
    sdf_detached_glass_indices_.clear();
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    audio_cooldown_.fill(0.0f);
    emitted_audio_cues_ = 0;
    palette_dirty_ = true;
    palette_uploads_ = 0;
    lod_culled_ = false;
    lod_low_active_ = false;
    nav_dirty_ = false;
    nav_emit_timer_ = 0.0f;
    if (enable_terrain_collision_ && is_inside_tree() && !Engine::get_singleton()->is_editor_hint() && !manual_local_terrain_) {
        sample_terrain_heightfield();
    } else if (auto_detect_ground_y_ && is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        detect_ground_y();
    }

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
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) {
        update_gizmos();
    }
}

int XPBDDestructibleStructure3D::add_chunk(
    const Vector3& local_pos,
    const Vector3& half_extents,
    int material_type,
    int chunk_role,
    bool grounded,
    int parent_chunk,
    const Quaternion& local_rotation
) {
    if (!solver_) {
        XPBDWorld3D* world = XPBDWorld3D::find_world(this);
        solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
        apply_quality_to_solver();
    }
    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    auto role = static_cast<ChunkRole>(std::clamp(chunk_role, 0, 2));
    uint16_t flags = grounded ? CHUNK_GROUNDED : CHUNK_NONE;
    Quaternion q = local_rotation.normalized();
    uint32_t id = solver_->add_chunk(
        {local_pos.x, local_pos.y, local_pos.z},
        Quat{static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)},
        {half_extents.x, half_extents.y, half_extents.z},
        mat, role, flags, parent_chunk
    );
    return static_cast<int>(id);
}

int XPBDDestructibleStructure3D::add_convex_chunk(
    const PackedVector3Array& local_points,
    int material_type,
    int chunk_role,
    bool grounded,
    int parent_chunk
) {
    if (local_points.size() < 4) return -1;
    if (!solver_) {
        XPBDWorld3D* world = XPBDWorld3D::find_world(this);
        solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
        apply_quality_to_solver();
    }
    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    auto role = static_cast<ChunkRole>(std::clamp(chunk_role, 0, 2));
    std::vector<Vec3> pts;
    pts.reserve(static_cast<size_t>(local_points.size()));
    for (int64_t i = 0; i < local_points.size(); ++i) {
        const Vector3& v = local_points[i];
        pts.push_back({static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)});
    }
    uint32_t id = solver_->add_convex_chunk(pts, mat, role, grounded ? CHUNK_GROUNDED : CHUNK_NONE, parent_chunk);
    return (id == UINT32_MAX) ? -1 : static_cast<int>(id);
}

int XPBDDestructibleStructure3D::add_bond(
    int chunk_a,
    int chunk_b,
    const Vector3& local_contact_point,
    float contact_area,
    float strength_scale
) {
    if (!solver_ || chunk_a < 0 || chunk_b < 0) return -1;
    const auto& chunks = solver_->chunks();
    if (chunk_a >= static_cast<int>(chunks.size()) || chunk_b >= static_cast<int>(chunks.size()) || chunk_a == chunk_b) return -1;
    Vec3 normal = (chunks[static_cast<size_t>(chunk_b)].rest_pos - chunks[static_cast<size_t>(chunk_a)].rest_pos).normalized();
    if (normal.length_sq() < 0.5f) normal = {0, 1, 0};
    uint32_t id = solver_->add_bond(
        static_cast<uint32_t>(chunk_a), static_cast<uint32_t>(chunk_b),
        {local_contact_point.x, local_contact_point.y, local_contact_point.z},
        normal, contact_area, strength_scale
    );
    return (id == UINT32_MAX) ? -1 : static_cast<int>(id);
}

void XPBDDestructibleStructure3D::commit_chunks() {
    if (!solver_) return;
    solver_->analyze_structure();
    if (!solver_->chunks().empty()) {
        free_rendering_resources();
        setup_voronoi_mesh_and_palette();
        setup_static_physics_body();
    }
    update_intact_visibility();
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
        // Keep the element's own orientation: a slanted rafter becomes a tight oriented box, not a fat AABB
        Quaternion elem_q = rel.basis.orthonormalized().get_rotation_quaternion();
        if (rel.basis.determinant() < 0.0f) elem_q = Quaternion(); // mirrored parts: fall back to axis-aligned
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
            ground_epsilon, strength_scale, seed_ctr++, 0u, 1.0f,
            Quat{static_cast<float>(elem_q.x), static_cast<float>(elem_q.y), static_cast<float>(elem_q.z), static_cast<float>(elem_q.w)}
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
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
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
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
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
    if (is_inside_tree() && Engine::get_singleton()->is_editor_hint()) update_gizmos();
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
    sdf_detached_opaque_verts_.clear();
    sdf_detached_opaque_indices_.clear();
    sdf_detached_glass_verts_.clear();
    sdf_detached_glass_indices_.clear();
    if (is_translucent_material(mat)) {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_glass_verts_, artist_glass_indices_);
    } else {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_opaque_verts_, artist_opaque_indices_);
    }

    sdf_carvable_mode_ = true;
    sdf_carved_voxels_total_ = 0;
    sdf_split_chunks_total_ = 0;
    use_prefractured_artist_mesh_ = true;
    preset_ = PRESET_CUSTOM;
    was_intact_ = true;

    setup_voronoi_mesh_and_palette();
    if (!Engine::get_singleton()->is_editor_hint()) {
        setup_static_physics_body();
        if (sdf_concave_collision_) sync_sdf_physics_collider();
    }
    update_intact_visibility();
}

void XPBDDestructibleStructure3D::build_sdf_carvable_box(const Vector3& half_extents, int material_type) {
    free_rendering_resources();
    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);
    apply_quality_to_solver();

    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, static_cast<int>(DestructionMaterialType::COUNT) - 1));
    uint32_t res = (active_quality_tier_ == DestructionQualityTier::LOW_END) ? 18u : 26u;
    live_sdf_.build_box_sdf({half_extents.x, half_extents.y, half_extents.z}, res, 0.14f);

    uint32_t cid = solver_->add_chunk({0.0f, half_extents.y, 0.0f}, Quat{}, {half_extents.x, half_extents.y, half_extents.z}, mat, ChunkRole::STRUCTURAL, CHUNK_GROUNDED, -1);
    const auto& ch = solver_->chunks()[cid];

    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    sdf_detached_opaque_verts_.clear();
    sdf_detached_opaque_indices_.clear();
    sdf_detached_glass_verts_.clear();
    sdf_detached_glass_indices_.clear();
    if (is_translucent_material(mat)) {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_glass_verts_, artist_glass_indices_);
    } else {
        live_sdf_.extract_surface_mesh(cid, ch.color, 0.9f, artist_opaque_verts_, artist_opaque_indices_);
    }

    sdf_carvable_mode_ = true;
    sdf_carved_voxels_total_ = 0;
    sdf_split_chunks_total_ = 0;
    use_prefractured_artist_mesh_ = true;
    preset_ = PRESET_CUSTOM;
    was_intact_ = true;

    setup_voronoi_mesh_and_palette();
    if (!Engine::get_singleton()->is_editor_hint()) {
        setup_static_physics_body();
        if (sdf_concave_collision_) sync_sdf_physics_collider();
    }
    update_intact_visibility();
}

void XPBDDestructibleStructure3D::sync_sdf_physics_collider() {
    if (!sdf_carvable_mode_ || !enable_godot_physics_colliders_ || !solver_ || solver_->chunks().empty()) return;
    if (Engine::get_singleton()->is_editor_hint()) return;
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    Ref<World3D> w3d = get_world_3d();
    if (!ps || !w3d.is_valid()) return;

    const auto& ch0 = solver_->chunks()[0];
    const auto& verts = is_translucent_material(ch0.material) ? artist_glass_verts_ : artist_opaque_verts_;
    const auto& indices = is_translucent_material(ch0.material) ? artist_glass_indices_ : artist_opaque_indices_;

    if (!static_body_rid_.is_valid()) {
        static_body_rid_ = ps->body_create();
        ps->body_set_mode(static_body_rid_, PhysicsServer3D::BODY_MODE_STATIC);
        ps->body_set_space(static_body_rid_, w3d->get_space());
        ps->body_set_collision_layer(static_body_rid_, collision_layer_);
        ps->body_set_collision_mask(static_body_rid_, collision_mask_);
        ps->body_attach_object_instance_id(static_body_rid_, get_instance_id());
        ps->body_set_state(static_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, get_global_transform());
    }

    // Replace existing static shapes with exact live carved concave trimesh so players & rays go THROUGH blasted tunnels!
    ps->body_clear_shapes(static_body_rid_);
    for (const RID& s : static_shape_rids_) {
        if (s.is_valid()) ps->free_rid(s);
    }
    static_shape_rids_.clear();
    static_chunk_shape_idx_.assign(solver_->chunks().size(), -1);
    static_chunk_disabled_.assign(solver_->chunks().size(), 0);
    active_static_shapes_ = 0;

    if (indices.size() >= 3u && !verts.empty()) {
        PackedVector3Array faces;
        faces.resize(static_cast<int64_t>(indices.size()));
        for (size_t i = 0; i < indices.size(); ++i) {
            uint32_t vi = indices[i];
            if (vi < verts.size()) {
                const Vec3& p = verts[vi].pos;
                faces[static_cast<int64_t>(i)] = Vector3(p.x, p.y, p.z);
            }
        }
        RID shape = ps->concave_polygon_shape_create();
        Dictionary data;
        data["faces"] = faces;
        data["backface_collision"] = true;
        ps->shape_set_data(shape, data);

        Transform3D local_x(Basis(), Vector3(ch0.rest_pos.x, ch0.rest_pos.y, ch0.rest_pos.z));
        ps->body_add_shape(static_body_rid_, shape, local_x);
        static_shape_rids_.push_back(shape);
        static_chunk_shape_idx_[0] = 0;
        active_static_shapes_ = 1;
    }
}

void XPBDDestructibleStructure3D::rebuild_sdf_mesh_and_collider(bool is_translucent) {
    const auto& base_v = is_translucent ? artist_glass_verts_ : artist_opaque_verts_;
    const auto& base_i = is_translucent ? artist_glass_indices_ : artist_opaque_indices_;
    const auto& det_v = is_translucent ? sdf_detached_glass_verts_ : sdf_detached_opaque_verts_;
    const auto& det_i = is_translucent ? sdf_detached_glass_indices_ : sdf_detached_opaque_indices_;

    RenderingServer* rs = RenderingServer::get_singleton();
    const size_t total_v = base_v.size() + det_v.size();
    const size_t total_i = base_i.size() + det_i.size();
    if (!rs || !instance_rid_.is_valid() || total_v == 0 || total_i == 0) return;

    PackedVector3Array pos_arr;
    PackedVector3Array norm_arr;
    PackedVector2Array uv_arr;
    PackedVector2Array uv2_arr;
    PackedColorArray col_arr;
    PackedInt32Array idx_arr;
    pos_arr.resize(static_cast<int64_t>(total_v));
    norm_arr.resize(static_cast<int64_t>(total_v));
    uv_arr.resize(static_cast<int64_t>(total_v));
    uv2_arr.resize(static_cast<int64_t>(total_v));
    col_arr.resize(static_cast<int64_t>(total_v));
    idx_arr.resize(static_cast<int64_t>(total_i));

    auto copy_v = [&](const std::vector<PackedChunkVertex>& src, size_t offset) {
        for (size_t i = 0; i < src.size(); ++i) {
            const auto& v = src[i];
            int64_t k = static_cast<int64_t>(offset + i);
            pos_arr[k] = Vector3(v.pos.x, v.pos.y, v.pos.z);
            norm_arr[k] = Vector3(v.normal.x, v.normal.y, v.normal.z);
            uv_arr[k] = Vector2(v.u, v.v);
            uv2_arr[k] = Vector2(static_cast<float>(v.chunk_id) + 0.5f, v.is_interior);
            col_arr[k] = Color(v.color[0], v.color[1], v.color[2], v.color[3]);
        }
    };
    copy_v(base_v, 0u);
    copy_v(det_v, base_v.size());

    for (size_t i = 0; i < base_i.size(); ++i) {
        idx_arr[static_cast<int64_t>(i)] = static_cast<int32_t>(base_i[i]);
    }
    const int32_t v_off = static_cast<int32_t>(base_v.size());
    for (size_t i = 0; i < det_i.size(); ++i) {
        idx_arr[static_cast<int64_t>(base_i.size() + i)] = static_cast<int32_t>(det_i[i]) + v_off;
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
    cached_mesh_aabb_ = compute_tight_local_aabb();
    fresh_mesh->set_custom_aabb(cached_mesh_aabb_);
    if (is_translucent && glass_shader_mat_.is_valid()) {
        fresh_mesh->surface_set_material(0, glass_material_.is_valid() ? glass_material_ : Ref<Material>(glass_shader_mat_));
    } else if (voronoi_shader_mat_.is_valid()) {
        fresh_mesh->surface_set_material(0, material_.is_valid() ? material_ : Ref<Material>(voronoi_shader_mat_));
    }
    rs->instance_set_base(instance_rid_, fresh_mesh->get_rid());
    unified_mesh_ = fresh_mesh;

    if (sdf_concave_collision_) {
        sync_sdf_physics_collider();
    }
}

int XPBDDestructibleStructure3D::carve_sdf_crater(const Vector3& world_center, float radius, float noise_amp) {
    if (!sdf_carvable_mode_ || !live_sdf_.valid() || !solver_ || solver_->chunks().empty()) return 0;

    const auto ch0_copy = solver_->chunks()[0];
    const bool is_trans = is_translucent_material(ch0_copy.material);
    Transform3D gx = get_global_transform();
    Vector3 local_p = gx.affine_inverse().xform(world_center);
    Vec3 sdf_c{local_p.x - ch0_copy.pos.x, local_p.y - ch0_copy.pos.y, local_p.z - ch0_copy.pos.z};

    std::vector<Vec3> carved_pts;
    uint32_t carved = live_sdf_.carve_crater(sdf_c, radius, noise_amp, &carved_pts);
    if (carved == 0) return 0;
    sdf_carved_voxels_total_ += carved;

    // Next-Gen SDF Cut-in-Half Splitting: detect completely severed floating pieces via 3D flood-fill
    // and promote them into real falling DynamicIslands in the exact same 1-draw-call GPU palette!
    if (sdf_auto_split_disconnected_) {
        std::vector<MeshSDF::DetachedComponent> detached;
        live_sdf_.extract_disconnected_components(detached, 8u, &carved_pts);
        for (auto& det : detached) {
            Vec3 world_local_pos = ch0_copy.pos + det.centroid;
            Vec3 away = (det.centroid - sdf_c);
            float al = away.length();
            Vec3 init_vel = (al > 1e-4f) ? (away * (1.8f / al)) + Vec3{0.0f, 0.9f, 0.0f} : Vec3{0.0f, 1.2f, 0.0f};
            Vec3 init_ang{0.9f, 0.4f, -0.7f};
            uint32_t new_cid = solver_->spawn_detached_dynamic_chunk(
                world_local_pos,
                det.half_extents,
                det.volume,
                det.hull_verts,
                ch0_copy.material,
                init_vel,
                init_ang
            );
            ++sdf_split_chunks_total_;

            auto& det_v = is_trans ? sdf_detached_glass_verts_ : sdf_detached_opaque_verts_;
            auto& det_i = is_trans ? sdf_detached_glass_indices_ : sdf_detached_opaque_indices_;
            const auto& new_ch = solver_->chunks()[new_cid];
            det.sdf.extract_surface_mesh(new_cid, new_ch.color, 0.9f, det_v, det_i);
        }
        if (!detached.empty()) {
            reallocate_palette_if_needed();
            palette_dirty_ = true;
            update_palette_texture();
        }
    }

    // Re-extract crisp Surface Nets mesh for remaining anchored base with craggy interior crater walls!
    artist_opaque_verts_.clear();
    artist_opaque_indices_.clear();
    artist_glass_verts_.clear();
    artist_glass_indices_.clear();
    if (is_trans) {
        live_sdf_.extract_surface_mesh(0u, ch0_copy.color, 0.9f, artist_glass_verts_, artist_glass_indices_);
    } else {
        live_sdf_.extract_surface_mesh(0u, ch0_copy.color, 0.9f, artist_opaque_verts_, artist_opaque_indices_);
    }

    // Emit physical visual rubble chunks from the carved volume into SharedDebrisPool!
    if (XPBDDebrisPool3D* pool = resolve_debris_pool()) {
        Color col(ch0_copy.color[0], ch0_copy.color[1], ch0_copy.color[2], ch0_copy.color[3]);
        for (size_t i = 0; i < std::min<size_t>(carved_pts.size(), 10u); ++i) {
            Vector3 wp = gx.xform(Vector3(ch0_copy.pos.x + carved_pts[i].x, ch0_copy.pos.y + carved_pts[i].y, ch0_copy.pos.z + carved_pts[i].z));
            Vector3 out_n = (wp - world_center).normalized();
            pool->spawn_burst(wp, out_n, 2, 2.2f, 6.4f, Vector3(0.08f, 0.06f, 0.09f), col, 4.2f);
        }
    }

    rebuild_sdf_mesh_and_collider(is_trans);
    record_scorch_spot(local_p, radius * 1.1f);
    mark_navigation_dirty(world_center, radius + 0.35f);
    emit_signal("audio_cue", world_center, static_cast<int>(ch0_copy.material), std::clamp(radius * 2.0f, 0.5f, 2.5f), 0);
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
        solver_->build_unified_chunk_mesh_split(opaque_verts, opaque_indices, glass_verts, glass_indices, mesh_uv_scale_);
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
    // Tight dynamic frustum-culling AABB (expands only when chunks move!)
    cached_mesh_aabb_ = compute_tight_local_aabb();
    unified_mesh_->set_custom_aabb(cached_mesh_aabb_);

    // 2. Allocate tiny 4 x chunk_count RGBAF GPU transform+stress palette texture (shared by opaque & glass!)
    palette_bytes_.resize(static_cast<int64_t>(chunk_count * 16u * sizeof(float)));
    solver_->pack_transform_palette_rgba32f(reinterpret_cast<float*>(palette_bytes_.ptrw()));
    palette_image_ = Image::create_from_data(
        4, static_cast<int32_t>(chunk_count), false, Image::FORMAT_RGBAF, palette_bytes_
    );
    palette_texture_ = ImageTexture::create_from_image(palette_image_);
    palette_dirty_ = false;
    palette_uploads_ = 1;

    for (int i = 0; i < 4; ++i) scorch_spots_[i] = Vector4(0.0f, 0.0f, 0.0f, 0.0f);
    scorch_cursor_ = 0;

    // 3. Bind SOTA procedural exterior/interior PBR Voronoi shader (Surface 0)
    //    Reuse existing ShaderMaterial if already loaded (avoids disk shader reloads on chunk split!)
    if (opaque_surf >= 0) {
        if (voronoi_shader_mat_.is_null() || voronoi_shader_mat_->get_shader().is_null()) {
            String sh_path = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_voronoi_structure.gdshader")
                ? String("res://addons/xpbd_physics/shaders/xpbd_voronoi_structure.gdshader")
                : String("res://shaders/xpbd_voronoi_structure.gdshader");
            Ref<Shader> shader = ResourceLoader::get_singleton()->load(sh_path);
            voronoi_shader_mat_.instantiate();
            if (shader.is_valid()) {
                voronoi_shader_mat_->set_shader(shader);
            }
        }
        if (voronoi_shader_mat_.is_valid() && voronoi_shader_mat_->get_shader().is_valid()) {
            voronoi_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
            voronoi_shader_mat_->set_shader_parameter("stress_overlay", show_stress_overlay_ ? 1.0f : 0.0f);
            upload_scorch_uniforms();
            apply_custom_texture_uniforms();
            apply_visual_uniforms();
        }
        unified_mesh_->surface_set_material(opaque_surf, material_.is_valid() ? material_ : Ref<Material>(voronoi_shader_mat_));
    }

    // 3b. Bind translucent Fresnel architectural glass shader (Surface 1, sharing chunk_palette!)
    if (glass_surf >= 0) {
        if (glass_shader_mat_.is_null() || glass_shader_mat_->get_shader().is_null()) {
            String gsh_path = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_voronoi_glass.gdshader")
                ? String("res://addons/xpbd_physics/shaders/xpbd_voronoi_glass.gdshader")
                : String("res://shaders/xpbd_voronoi_glass.gdshader");
            Ref<Shader> gshader = ResourceLoader::get_singleton()->load(gsh_path);
            glass_shader_mat_.instantiate();
            if (gshader.is_valid()) {
                glass_shader_mat_->set_shader(gshader);
            }
        }
        if (glass_shader_mat_.is_valid() && glass_shader_mat_->get_shader().is_valid()) {
            glass_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
            apply_visual_uniforms();
        }
        unified_mesh_->surface_set_material(glass_surf, glass_material_.is_valid() ? glass_material_ : Ref<Material>(glass_shader_mat_));
    }

    if (!instance_rid_.is_valid()) {
        instance_rid_ = rs->instance_create();
        if (get_world_3d().is_valid()) {
            rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
        }
    }
    rs->instance_set_base(instance_rid_, unified_mesh_->get_rid());
    rs->instance_set_transform(instance_rid_, get_global_transform());

    // 4. Setup lightweight MultiMesh for exposed bent Steel Rebar Rods (skipped on LOW_END tier or if already live!)
    if (!solver_->config().enable_rebar_spawning || rebar_inst_rid_.is_valid()) {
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
            if (sidx < 0) continue;
            const bool should_disable = (chunks[i].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) != 0;
            if (should_disable && !static_chunk_disabled_[i]) {
                ps->body_set_shape_disabled(static_body_rid_, sidx, true);
                static_chunk_disabled_[i] = 1;
                if (active_static_shapes_ > 0) --active_static_shapes_;
                Vector3 wp = gx.xform(Vector3(chunks[i].rest_pos.x, chunks[i].rest_pos.y, chunks[i].rest_pos.z));
                mark_navigation_dirty(wp, chunks[i].half_extents.length() + 0.4f);
            } else if (!should_disable && static_chunk_disabled_[i]) {
                ps->body_set_shape_disabled(static_body_rid_, sidx, false);
                static_chunk_disabled_[i] = 0;
                ++active_static_shapes_;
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

godot::AABB XPBDDestructibleStructure3D::compute_tight_local_aabb() const {
    if (!solver_ || solver_->chunks().empty()) {
        return godot::AABB(Vector3(-1.0f, -1.0f, -1.0f), Vector3(2.0f, 2.0f, 2.0f));
    }
    Vector3 bmin(1e20f, 1e20f, 1e20f);
    Vector3 bmax(-1e20f, -1e20f, -1e20f);
    bool any = false;
    for (const auto& ch : solver_->chunks()) {
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        float r = ch.half_extents.length() + 0.35f;
        bmin.x = std::min(bmin.x, ch.pos.x - r);
        bmin.y = std::min(bmin.y, ch.pos.y - r);
        bmin.z = std::min(bmin.z, ch.pos.z - r);
        bmax.x = std::max(bmax.x, ch.pos.x + r);
        bmax.y = std::max(bmax.y, ch.pos.y + r);
        bmax.z = std::max(bmax.z, ch.pos.z + r);
        any = true;
    }
    if (!any) {
        return godot::AABB(Vector3(-1.0f, -1.0f, -1.0f), Vector3(2.0f, 2.0f, 2.0f));
    }
    // Add modest padding so normal chunk tumble doesn't trigger per-frame AABB churn
    Vector3 pad(0.8f, 0.8f, 0.8f);
    return godot::AABB(bmin - pad, (bmax - bmin) + pad * 2.0f);
}

void XPBDDestructibleStructure3D::update_mesh_aabb(bool force) {
    if (!unified_mesh_.is_valid() || !solver_) return;
    if (!force) {
        bool out_of_bounds = false;
        for (const auto& ch : solver_->chunks()) {
            if ((ch.flags & CHUNK_DYNAMIC) == 0 || (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED))) continue;
            float r = ch.half_extents.length();
            if (!cached_mesh_aabb_.has_point(Vector3(ch.pos.x - r, ch.pos.y - r, ch.pos.z - r)) ||
                !cached_mesh_aabb_.has_point(Vector3(ch.pos.x + r, ch.pos.y + r, ch.pos.z + r))) {
                out_of_bounds = true;
                break;
            }
        }
        if (!out_of_bounds) return;
    }
    cached_mesh_aabb_ = compute_tight_local_aabb();
    unified_mesh_->set_custom_aabb(cached_mesh_aabb_);
}

void XPBDDestructibleStructure3D::reallocate_palette_if_needed() {
    if (!solver_) return;
    const uint32_t n = static_cast<uint32_t>(solver_->chunks().size());
    if (n == 0) return;
    const int64_t needed = static_cast<int64_t>(n * 16u * sizeof(float));
    if (palette_bytes_.size() == needed && palette_image_.is_valid() && palette_texture_.is_valid()) return;

    palette_bytes_.resize(needed);
    solver_->pack_transform_palette_rgba32f(reinterpret_cast<float*>(palette_bytes_.ptrw()));
    palette_image_ = Image::create_from_data(4, static_cast<int32_t>(n), false, Image::FORMAT_RGBAF, palette_bytes_);
    palette_texture_ = ImageTexture::create_from_image(palette_image_);
    if (voronoi_shader_mat_.is_valid()) {
        voronoi_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
    }
    if (glass_shader_mat_.is_valid()) {
        glass_shader_mat_->set_shader_parameter("chunk_palette", palette_texture_);
    }
    palette_dirty_ = false;
    ++palette_uploads_;
}

void XPBDDestructibleStructure3D::update_distance_lod() {
    if ((lod_distance_low_ <= 0.0f && lod_distance_sleep_ <= 0.0f) || !solver_) {
        lod_culled_ = false;
        lod_low_active_ = false;
        return;
    }
    if ((lod_frame_counter_++ % 12u) != 0u) return;

    Viewport* vp = get_viewport();
    Camera3D* cam = vp ? vp->get_camera_3d() : nullptr;
    if (!cam) return;

    float dist = cam->get_global_position().distance_to(get_global_position());
    lod_culled_ = (lod_distance_sleep_ > 0.0f && dist > lod_distance_sleep_);
    bool want_low = (lod_distance_low_ > 0.0f && dist > lod_distance_low_);
    if (want_low != lod_low_active_) {
        lod_low_active_ = want_low;
        if (lod_low_active_) {
            solver_->config().substeps = 2u;
            solver_->config().enable_hinge_joints = false;
            max_kinematic_physics_bodies_ = std::min<uint32_t>(max_kinematic_physics_bodies_, 4u);
        } else {
            apply_quality_to_solver();
        }
    }
}

void XPBDDestructibleStructure3D::update_palette_texture(bool already_packed) {
    if (!palette_dirty_ || !solver_) return;
    const uint32_t n = static_cast<uint32_t>(solver_->chunks().size());
    if (n == 0) return;
    const size_t needed_bytes = static_cast<size_t>(n) * 16u * sizeof(float);
    if (static_cast<size_t>(palette_bytes_.size()) != needed_bytes ||
        palette_image_.is_null() || palette_texture_.is_null()) {
        reallocate_palette_if_needed();
        return;
    }

    if (already_packed && scratch_palette_floats_.size() == static_cast<size_t>(n) * 16u) {
        std::memcpy(palette_bytes_.ptrw(), scratch_palette_floats_.data(), needed_bytes);
    } else {
        solver_->pack_transform_palette_rgba32f(reinterpret_cast<float*>(palette_bytes_.ptrw()));
    }
    palette_image_->set_data(4, static_cast<int32_t>(n), false, Image::FORMAT_RGBAF, palette_bytes_);
    palette_texture_->update(palette_image_);
    palette_dirty_ = false;
    ++palette_uploads_;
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
    palette_dirty_ = true;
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
    palette_dirty_ = true;
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

int XPBDDestructibleStructure3D::apply_cut(
    const Vector3& world_from,
    const Vector3& world_to,
    const Vector3& world_depth,
    float damage,
    int damage_type,
    float push_speed,
    bool split_chunks
) {
    if (!solver_ || (sdf_carvable_mode_ && live_sdf_.valid())) return 0;
    auto dt_enum = static_cast<DamageType>(std::clamp(damage_type, 0, 7));
    Transform3D inv = get_global_transform().affine_inverse();
    Vector3 lf = inv.xform(world_from);
    Vector3 lt = inv.xform(world_to);
    Vector3 ld = inv.basis.xform(world_depth);
    // Artist-authored chunk meshes cannot be re-cut: only hull-rendered chunks are split
    const bool can_split = split_chunks && !use_prefractured_artist_mesh_;
    const uint32_t prev_chunks = static_cast<uint32_t>(solver_->chunks().size());
    uint32_t broken = solver_->apply_cut(
        {lf.x, lf.y, lf.z}, {lt.x, lt.y, lt.z}, {ld.x, ld.y, ld.z}, damage, dt_enum, push_speed, can_split
    );
    if (solver_->last_cut_split_count() > 0) rebuild_after_chunk_split(prev_chunks);
    palette_dirty_ = true;
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

int XPBDDestructibleStructure3D::split_chunk(int chunk_id, const Vector3& world_plane_point, const Vector3& world_plane_normal) {
    if (!solver_ || chunk_id < 0 || use_prefractured_artist_mesh_ || (sdf_carvable_mode_ && live_sdf_.valid())) return -1;
    Transform3D gx = get_global_transform();
    Transform3D inv = gx.affine_inverse();
    Vector3 lp = inv.xform(world_plane_point);
    // Plane normals are covectors: transform via inverse-transpose (gx.basis^T) so non-uniform scale stays exact
    Vector3 ln = gx.basis.transposed().xform(world_plane_normal);
    const uint32_t prev_chunks = static_cast<uint32_t>(solver_->chunks().size());
    uint32_t created = solver_->split_chunk(static_cast<uint32_t>(chunk_id), {lp.x, lp.y, lp.z}, {ln.x, ln.y, ln.z});
    if (created == UINT32_MAX) return -1;
    rebuild_after_chunk_split(prev_chunks);
    palette_dirty_ = true;
    sync_visuals_and_debris();
    return static_cast<int>(created);
}

void XPBDDestructibleStructure3D::rebuild_after_chunk_split(uint32_t prev_chunk_count) {
    if (!solver_ || solver_->chunks().empty()) return;

    // 1. Rebuild only the unified mesh & palette texture while REUSING instance_rid_, rebar_inst_rid_,
    //    voronoi_shader_mat_, and glass_shader_mat_ (zero shader disk reloads, zero RS instance churn!)
    Vector4 saved_scorch[4];
    for (int i = 0; i < 4; ++i) saved_scorch[i] = scorch_spots_[i];
    const uint32_t saved_cursor = scorch_cursor_;
    setup_voronoi_mesh_and_palette();
    for (int i = 0; i < 4; ++i) scorch_spots_[i] = saved_scorch[i];
    scorch_cursor_ = saved_cursor;
    upload_scorch_uniforms();

    // 2. O(1) incremental static physics update: keep static_body_rid_ and all untouched shapes alive!
    //    Only disable the split source chunk's old shape and append convex shapes for the new halves.
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    const auto& chunks = solver_->chunks();
    if (!enable_godot_physics_colliders_ || !ps) return;
    if (!static_body_rid_.is_valid() || static_chunk_shape_idx_.size() != prev_chunk_count) {
        if (static_body_rid_.is_valid()) { ps->free_rid(static_body_rid_); static_body_rid_ = RID(); }
        for (const RID& sh : static_shape_rids_) {
            if (sh.is_valid()) ps->free_rid(sh);
        }
        static_shape_rids_.clear();
        static_chunk_shape_idx_.clear();
        static_chunk_disabled_.clear();
        active_static_shapes_ = 0;
        setup_static_physics_body();
        return;
    }

    static_chunk_shape_idx_.resize(chunks.size(), -1);
    static_chunk_disabled_.resize(chunks.size(), 0);

    // Gather modified original chunk IDs from pending CHUNK_SPLIT events + all newly appended chunks
    std::vector<uint32_t> dirty_ids;
    dirty_ids.reserve((chunks.size() - prev_chunk_count) * 2u);
    for (const auto& ev : solver_->peek_events()) {
        if (ev.type == DestructionEvent::CHUNK_SPLIT && ev.chunks.size() >= 2u && ev.chunks[1] >= prev_chunk_count) {
            dirty_ids.push_back(ev.chunks[0]);
            dirty_ids.push_back(ev.chunks[1]);
        }
    }
    for (uint32_t ci = prev_chunk_count; ci < static_cast<uint32_t>(chunks.size()); ++ci) {
        dirty_ids.push_back(ci);
    }
    std::sort(dirty_ids.begin(), dirty_ids.end());
    dirty_ids.erase(std::unique(dirty_ids.begin(), dirty_ids.end()), dirty_ids.end());

    for (uint32_t ci : dirty_ids) {
        if (ci >= chunks.size()) continue;
        // Disable replaced shape on original chunk if it had an active static shape
        if (ci < prev_chunk_count && static_chunk_shape_idx_[ci] >= 0) {
            if (!static_chunk_disabled_[ci]) {
                ps->body_set_shape_disabled(static_body_rid_, static_chunk_shape_idx_[ci], true);
                if (active_static_shapes_ > 0) --active_static_shapes_;
            }
            static_chunk_shape_idx_[ci] = -1;
            static_chunk_disabled_[ci] = 1;
        }
        const auto& ch = chunks[ci];
        if (ch.role == ChunkRole::VISUAL_ONLY || (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED))) {
            static_chunk_disabled_[ci] = 1;
            continue;
        }
        RID shape = create_chunk_physics_shape(ch);
        Quaternion q(ch.rest_rot.x, ch.rest_rot.y, ch.rest_rot.z, ch.rest_rot.w);
        Transform3D local_x(Basis(q.normalized()), Vector3(ch.rest_pos.x, ch.rest_pos.y, ch.rest_pos.z));
        const int32_t new_sidx = static_cast<int32_t>(static_shape_rids_.size());
        ps->body_add_shape(static_body_rid_, shape, local_x);
        static_shape_rids_.push_back(shape);
        static_chunk_shape_idx_[ci] = new_sidx;
        static_chunk_disabled_[ci] = 0;
        ++active_static_shapes_;
    }
}

bool XPBDDestructibleStructure3D::release_chunk(int chunk_id, const Vector3& world_velocity) {
    if (!solver_ || chunk_id < 0) return false;
    Vector3 lv = get_global_transform().affine_inverse().basis.xform(world_velocity);
    bool ok = solver_->release_chunk(static_cast<uint32_t>(chunk_id), {lv.x, lv.y, lv.z});
    if (ok) {
        palette_dirty_ = true;
        sync_visuals_and_debris();
    }
    return ok;
}

bool XPBDDestructibleStructure3D::destroy_chunk(int chunk_id, bool spawn_debris) {
    if (!solver_ || chunk_id < 0) return false;
    bool ok = solver_->destroy_chunk(static_cast<uint32_t>(chunk_id), spawn_debris);
    if (ok) {
        palette_dirty_ = true;
        sync_visuals_and_debris();
    }
    return ok;
}

static Transform3D chunk_local_transform(const DestructibleChunk& ch) {
    Quaternion q(ch.rot.x, ch.rot.y, ch.rot.z, ch.rot.w);
    float sag = (ch.flags & CHUNK_DYNAMIC) ? 0.0f : ch.plastic_sag;
    return Transform3D(Basis(q.normalized()), Vector3(ch.pos.x, ch.pos.y - sag, ch.pos.z));
}

TypedArray<Transform3D> XPBDDestructibleStructure3D::get_chunk_transforms(bool world_space) const {
    TypedArray<Transform3D> out;
    if (!solver_) return out;
    const auto& chunks = solver_->chunks();
    out.resize(static_cast<int64_t>(chunks.size()));
    const Transform3D gx = world_space ? get_global_transform() : Transform3D();
    for (size_t i = 0; i < chunks.size(); ++i) {
        Transform3D t = chunk_local_transform(chunks[i]);
        out[static_cast<int64_t>(i)] = world_space ? (gx * t) : t;
    }
    return out;
}

PackedInt32Array XPBDDestructibleStructure3D::get_chunk_states() const {
    PackedInt32Array out;
    if (!solver_) return out;
    const uint32_t n = static_cast<uint32_t>(solver_->chunks().size());
    out.resize(n);
    int32_t* w = out.ptrw();
    for (uint32_t i = 0; i < n; ++i) w[i] = static_cast<int32_t>(solver_->chunk_state(i));
    return out;
}

Transform3D XPBDDestructibleStructure3D::get_chunk_transform(int chunk_id, bool world_space) const {
    if (!solver_ || chunk_id < 0 || chunk_id >= static_cast<int>(solver_->chunks().size())) return Transform3D();
    Transform3D t = chunk_local_transform(solver_->chunks()[static_cast<size_t>(chunk_id)]);
    return world_space ? (get_global_transform() * t) : t;
}

int XPBDDestructibleStructure3D::get_chunk_state(int chunk_id) const {
    if (!solver_ || chunk_id < 0) return CHUNK_STATE_DESTROYED;
    return static_cast<int>(solver_->chunk_state(static_cast<uint32_t>(chunk_id)));
}

int XPBDDestructibleStructure3D::get_chunk_island(int chunk_id) const {
    if (!solver_ || chunk_id < 0 || chunk_id >= static_cast<int>(solver_->chunks().size())) return -1;
    return solver_->chunks()[static_cast<size_t>(chunk_id)].island_index;
}

int XPBDDestructibleStructure3D::ignite_at(const Vector3& world_center, float radius, float intensity) {
    if (!solver_) return 0;
    Vector3 local_c = get_global_transform().affine_inverse().xform(world_center);
    uint32_t ignited = solver_->ignite_at({local_c.x, local_c.y, local_c.z}, radius, intensity);
    if (ignited > 0) {
        record_scorch_spot(local_c, radius * 0.95f);
        emit_signal("audio_cue", world_center, static_cast<int>(DestructionMaterialType::WOOD), intensity, 3);
        ++emitted_audio_cues_;
        palette_dirty_ = true;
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
        palette_dirty_ = true;
        sync_visuals_and_debris();
        update_mesh_aabb(true);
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
                if (ev.type == DestructionEvent::ISLAND_DETACHED && !ev.chunks.empty()) {
                    PackedInt32Array ids;
                    ids.resize(static_cast<int64_t>(ev.chunks.size()));
                    for (size_t k = 0; k < ev.chunks.size(); ++k) ids[static_cast<int64_t>(k)] = static_cast<int32_t>(ev.chunks[k]);
                    emit_signal("chunks_released", ids, ev.island_index);
                }
                kind = 2;
                break;
            case DestructionEvent::ISLAND_SLEPT: {
                PackedInt32Array ids;
                ids.resize(static_cast<int64_t>(ev.chunks.size()));
                for (size_t k = 0; k < ev.chunks.size(); ++k) ids[static_cast<int64_t>(k)] = static_cast<int32_t>(ev.chunks[k]);
                emit_signal("island_slept", ev.island_index, ids);
                continue; // Bookkeeping only: no audio cue
            }
            case DestructionEvent::CHUNK_REMOVED:
                if (!ev.chunks.empty()) emit_signal("chunk_removed", static_cast<int>(ev.chunks[0]));
                continue;
            case DestructionEvent::CHUNK_SPLIT:
                if (ev.chunks.size() >= 2u) emit_signal("chunk_split", static_cast<int>(ev.chunks[0]), static_cast<int>(ev.chunks[1]));
                continue;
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

    update_palette_texture(parallel_palette_packed_);
    parallel_palette_packed_ = false;
    update_mesh_aabb(false);
    update_rebar_multimesh();
    sync_godot_physics_colliders();
    bake_newly_settled_rubble();
    update_attached_nodes();
}

bool XPBDDestructibleStructure3D::prepare_parallel_step(float dt, XPBDWorld3D* world) {
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return false;

    update_distance_lod();

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs) {
        if (instance_rid_.is_valid()) rs->instance_set_transform(instance_rid_, get_global_transform());
        if (rebar_inst_rid_.is_valid()) rs->instance_set_transform(rebar_inst_rid_, get_global_transform());
    }
    PhysicsServer3D* ps = PhysicsServer3D::get_singleton();
    if (ps && static_body_rid_.is_valid()) {
        ps->body_set_state(static_body_rid_, PhysicsServer3D::BODY_STATE_TRANSFORM, get_global_transform());
    }

    for (float& cd : audio_cooldown_) {
        if (cd > 0.0f) cd = std::max(0.0f, cd - dt);
    }
    flush_navigation_dirty(dt);

    if (lod_culled_) return false;

    sync_world_terrain_if_needed(world);

    Transform3D inv_xform = get_global_transform().affine_inverse();
    const uint64_t self_id = get_instance_id();
    if (world) {
        Vector3 g = inv_xform.basis.xform(world->get_gravity());
        solver_->config().gravity = {g.x, g.y, g.z};
        if (quality_override_ == QUALITY_AUTO_FROM_WORLD && solver_max_active_islands_ == 0) {
            solver_->config().max_active_physical_islands = world->profile().destruction_quality.max_active_physical_islands;
        }
        // CRITICAL: Exclude our own exported transient colliders so falling roofs NEVER collide with their own 1-frame-lagged ghost boxes!
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_, self_id);
    } else {
        local_colliders_.clear();
    }
    solver_->set_colliders(local_colliders_);

    const bool check_impacts = auto_collider_impacts_ && !local_colliders_.empty();
    const bool needs_sim = solver_->needs_simulation();
    if (!check_impacts && !needs_sim) {
        return false;
    }

    reallocate_palette_if_needed();
    const size_t n_floats = solver_->chunks().size() * 16u;
    if (scratch_palette_floats_.size() != n_floats) {
        scratch_palette_floats_.resize(n_floats);
    }

    parallel_hit_broken_ = 0;
    parallel_stepped_solver_ = false;
    parallel_palette_dirty_ = false;
    parallel_palette_packed_ = false;
    return true;
}

void XPBDDestructibleStructure3D::execute_parallel_step(float dt) {
    // Pure C++ worker-thread safe simulation kernel (ZERO Godot API / Variant / Server calls!)
    if (!solver_) return;

    if (auto_collider_impacts_ && !local_colliders_.empty()) {
        collider_feedback_.clear();
        parallel_hit_broken_ = solver_->process_dynamic_collider_impacts(impact_trigger_speed_, &collider_feedback_);
        if (parallel_hit_broken_ > 0) {
            parallel_palette_dirty_ = true;
        }
    }

    if (!solver_->needs_simulation()) {
        if (parallel_palette_dirty_ && !scratch_palette_floats_.empty() &&
            scratch_palette_floats_.size() == solver_->chunks().size() * 16u) {
            solver_->pack_transform_palette_rgba32f(scratch_palette_floats_.data());
            parallel_palette_packed_ = true;
        }
        return;
    }

    const bool had_motion = solver_->has_active_motion();
    solver_->step(dt);
    const bool still_moving = solver_->has_active_motion();
    parallel_stepped_solver_ = true;
    if (had_motion || still_moving) {
        parallel_palette_dirty_ = true;
    }

    if (export_colliders_to_world_) {
        exported_colliders_.clear();
        solver_->export_active_colliders(exported_colliders_);
    }

    if (parallel_palette_dirty_ && !scratch_palette_floats_.empty() &&
        scratch_palette_floats_.size() == solver_->chunks().size() * 16u) {
        solver_->pack_transform_palette_rgba32f(scratch_palette_floats_.data());
        parallel_palette_packed_ = true;
    }
}

void XPBDDestructibleStructure3D::append_physics_body_rids(TypedArray<RID>& out_rids) const {
    if (static_body_rid_.is_valid()) out_rids.push_back(static_body_rid_);
    if (rubble_body_rid_.is_valid()) out_rids.push_back(rubble_body_rid_);
    for (const auto& ks : kinematic_slots_) {
        if (ks.body_rid.is_valid()) out_rids.push_back(ks.body_rid);
    }
}

void XPBDDestructibleStructure3D::commit_parallel_step(XPBDWorld3D* world) {
    if (!solver_) return;

    if (world && !collider_feedback_.empty()) {
        world->apply_collider_feedback(get_global_transform(), collider_feedback_);
        collider_feedback_.clear();
    }

    if (world && parallel_stepped_solver_ && export_colliders_to_world_ && !exported_colliders_.empty()) {
        world->push_transient_colliders(get_global_transform(), exported_colliders_, get_instance_id());
    }

    if (parallel_palette_dirty_) {
        palette_dirty_ = true;
    }

    if (parallel_stepped_solver_ || parallel_hit_broken_ > 0) {
        sync_visuals_and_debris();
    }
}

void XPBDDestructibleStructure3D::_physics_process(double delta) {
    if (stepped_by_world_) {
        stepped_by_world_ = false;
        return;
    }
    if (Engine::get_singleton()->is_editor_hint() || !solver_) return;

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    const float dt = static_cast<float>(delta);
    if (!prepare_parallel_step(dt, world)) return;
    execute_parallel_step(dt);
    if (world && parallel_stepped_solver_) {
        world->report_node_step_ms(solver_->stats().total_ms);
    }
    commit_parallel_step(world);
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
    d["sdf_split_chunks"] = static_cast<uint64_t>(sdf_split_chunks_total_);
    d["palette_uploads"] = static_cast<uint64_t>(palette_uploads_);
    d["lod_low_active"] = lod_low_active_;
    d["lod_culled"] = lod_culled_;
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
    d["has_terrain_heightfield"] = has_terrain_heightfield();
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

    BIND_ENUM_CONSTANT(FEATURE_AUTO);
    BIND_ENUM_CONSTANT(FEATURE_DISABLED);
    BIND_ENUM_CONSTANT(FEATURE_ENABLED);

    ClassDB::bind_method(D_METHOD("rebuild_structure"), &XPBDDestructibleStructure3D::rebuild_structure);
    BIND_ENUM_CONSTANT(CHUNK_STATE_STATIC);
    BIND_ENUM_CONSTANT(CHUNK_STATE_FALLING);
    BIND_ENUM_CONSTANT(CHUNK_STATE_SLEEPING);
    BIND_ENUM_CONSTANT(CHUNK_STATE_DESTROYED);

    ClassDB::bind_method(D_METHOD("add_chunk", "local_pos", "half_extents", "material_type", "chunk_role", "grounded", "parent_chunk", "local_rotation"),
                         &XPBDDestructibleStructure3D::add_chunk, DEFVAL(2), DEFVAL(0), DEFVAL(false), DEFVAL(-1), DEFVAL(Quaternion()));
    ClassDB::bind_method(D_METHOD("add_convex_chunk", "local_points", "material_type", "chunk_role", "grounded", "parent_chunk"),
                         &XPBDDestructibleStructure3D::add_convex_chunk, DEFVAL(2), DEFVAL(0), DEFVAL(false), DEFVAL(-1));
    ClassDB::bind_method(D_METHOD("add_bond", "chunk_a", "chunk_b", "local_contact_point", "contact_area", "strength_scale"),
                         &XPBDDestructibleStructure3D::add_bond, DEFVAL(0.25f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("commit_chunks"), &XPBDDestructibleStructure3D::commit_chunks);
    ClassDB::bind_method(D_METHOD("apply_cut", "world_from", "world_to", "world_depth", "damage", "damage_type", "push_speed", "split_chunks"),
                         &XPBDDestructibleStructure3D::apply_cut, DEFVAL(Vector3()), DEFVAL(1.25f), DEFVAL(static_cast<int>(DMG_SLASH)), DEFVAL(0.0f), DEFVAL(false));
    ClassDB::bind_method(D_METHOD("split_chunk", "chunk_id", "world_plane_point", "world_plane_normal"),
                         &XPBDDestructibleStructure3D::split_chunk);
    ClassDB::bind_method(D_METHOD("release_chunk", "chunk_id", "world_velocity"),
                         &XPBDDestructibleStructure3D::release_chunk, DEFVAL(Vector3()));
    ClassDB::bind_method(D_METHOD("destroy_chunk", "chunk_id", "spawn_debris"),
                         &XPBDDestructibleStructure3D::destroy_chunk, DEFVAL(true));
    ClassDB::bind_method(D_METHOD("get_chunk_count"), &XPBDDestructibleStructure3D::get_chunk_count);
    ClassDB::bind_method(D_METHOD("get_chunk_transforms", "world_space"),
                         &XPBDDestructibleStructure3D::get_chunk_transforms, DEFVAL(false));
    ClassDB::bind_method(D_METHOD("get_chunk_states"), &XPBDDestructibleStructure3D::get_chunk_states);
    ClassDB::bind_method(D_METHOD("get_chunk_transform", "chunk_id", "world_space"),
                         &XPBDDestructibleStructure3D::get_chunk_transform, DEFVAL(false));
    ClassDB::bind_method(D_METHOD("get_chunk_state", "chunk_id"), &XPBDDestructibleStructure3D::get_chunk_state);
    ClassDB::bind_method(D_METHOD("get_chunk_island", "chunk_id"), &XPBDDestructibleStructure3D::get_chunk_island);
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
    ClassDB::bind_method(D_METHOD("build_sdf_carvable_box", "half_extents", "material_type"),
                         &XPBDDestructibleStructure3D::build_sdf_carvable_box, DEFVAL(Vector3(0.65f, 1.35f, 0.65f)), DEFVAL(static_cast<int>(MAT_STONE)));
    ClassDB::bind_method(D_METHOD("carve_sdf_crater", "world_center", "radius", "noise_amp"),
                         &XPBDDestructibleStructure3D::carve_sdf_crater, DEFVAL(0.45f), DEFVAL(0.14f));
    ClassDB::bind_method(D_METHOD("apply_tuning_profile", "profile"), &XPBDDestructibleStructure3D::apply_tuning_profile);
    ClassDB::bind_method(D_METHOD("detect_ground_y", "max_ray_dist"), &XPBDDestructibleStructure3D::detect_ground_y, DEFVAL(20.0f));
    ClassDB::bind_method(D_METHOD("sample_terrain_heightfield", "radius", "grid_resolution", "max_ray_height", "max_ray_depth"),
                         &XPBDDestructibleStructure3D::sample_terrain_heightfield, DEFVAL(-1.0f), DEFVAL(-1), DEFVAL(25.0f), DEFVAL(60.0f));
    ClassDB::bind_method(D_METHOD("set_terrain_heightfield_data", "origin_xz", "cell_size", "width", "depth", "heights", "friction", "restitution"),
                         &XPBDDestructibleStructure3D::set_terrain_heightfield_data, DEFVAL(0.72f), DEFVAL(0.08f));
    ClassDB::bind_method(D_METHOD("clear_terrain_heightfield"), &XPBDDestructibleStructure3D::clear_terrain_heightfield);
    ClassDB::bind_method(D_METHOD("has_terrain_heightfield"), &XPBDDestructibleStructure3D::has_terrain_heightfield);
    ClassDB::bind_method(D_METHOD("sample_terrain_height", "local_pos"), &XPBDDestructibleStructure3D::sample_terrain_height);
    ClassDB::bind_method(D_METHOD("get_terrain_preview_grid", "max_res"), &XPBDDestructibleStructure3D::get_terrain_preview_grid, DEFVAL(25));
    ClassDB::bind_method(D_METHOD("recompute_grounded_chunks", "ground_epsilon", "raycast_scene_floor"),
                         &XPBDDestructibleStructure3D::recompute_grounded_chunks, DEFVAL(-1.0f), DEFVAL(true));
    ClassDB::bind_method(D_METHOD("get_chunk_grounding_diagnostics", "ground_epsilon", "raycast_scene_floor"),
                         &XPBDDestructibleStructure3D::get_chunk_grounding_diagnostics, DEFVAL(-1.0f), DEFVAL(true));
    ClassDB::bind_method(D_METHOD("get_opaque_shader_material"), &XPBDDestructibleStructure3D::get_opaque_shader_material);
    ClassDB::bind_method(D_METHOD("get_glass_shader_material"), &XPBDDestructibleStructure3D::get_glass_shader_material);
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

    ClassDB::bind_method(D_METHOD("set_wake_trigger_speed", "s"), &XPBDDestructibleStructure3D::set_wake_trigger_speed);
    ClassDB::bind_method(D_METHOD("get_wake_trigger_speed"), &XPBDDestructibleStructure3D::get_wake_trigger_speed);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "wake_trigger_speed", PROPERTY_HINT_RANGE, "0.0,25.0,0.05"),
                 "set_wake_trigger_speed", "get_wake_trigger_speed");

    ClassDB::bind_method(D_METHOD("set_rolling_resistance", "r"), &XPBDDestructibleStructure3D::set_rolling_resistance);
    ClassDB::bind_method(D_METHOD("get_rolling_resistance"), &XPBDDestructibleStructure3D::get_rolling_resistance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "rolling_resistance", PROPERTY_HINT_RANGE, "0.0,1.0,0.005"),
                 "set_rolling_resistance", "get_rolling_resistance");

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

    ADD_GROUP("Visual Appearance", "");
    ClassDB::bind_method(D_METHOD("set_glass_material", "mat"), &XPBDDestructibleStructure3D::set_glass_material);
    ClassDB::bind_method(D_METHOD("get_glass_material"), &XPBDDestructibleStructure3D::get_glass_material);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "glass_material", PROPERTY_HINT_RESOURCE_TYPE, "Material"),
                 "set_glass_material", "get_glass_material");

    ClassDB::bind_method(D_METHOD("set_custom_orm_texture", "tex"), &XPBDDestructibleStructure3D::set_custom_orm_texture);
    ClassDB::bind_method(D_METHOD("get_custom_orm_texture"), &XPBDDestructibleStructure3D::get_custom_orm_texture);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "custom_orm_texture", PROPERTY_HINT_RESOURCE_TYPE, "Texture2D"),
                 "set_custom_orm_texture", "get_custom_orm_texture");

    ClassDB::bind_method(D_METHOD("set_custom_interior_albedo_texture", "tex"), &XPBDDestructibleStructure3D::set_custom_interior_albedo_texture);
    ClassDB::bind_method(D_METHOD("get_custom_interior_albedo_texture"), &XPBDDestructibleStructure3D::get_custom_interior_albedo_texture);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "custom_interior_albedo_texture", PROPERTY_HINT_RESOURCE_TYPE, "Texture2D"),
                 "set_custom_interior_albedo_texture", "get_custom_interior_albedo_texture");

    ClassDB::bind_method(D_METHOD("set_mesh_uv_scale", "scale"), &XPBDDestructibleStructure3D::set_mesh_uv_scale);
    ClassDB::bind_method(D_METHOD("get_mesh_uv_scale"), &XPBDDestructibleStructure3D::get_mesh_uv_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "mesh_uv_scale", PROPERTY_HINT_RANGE, "0.1,8.0,0.05"),
                 "set_mesh_uv_scale", "get_mesh_uv_scale");

    ClassDB::bind_method(D_METHOD("set_shader_uv_scale", "scale"), &XPBDDestructibleStructure3D::set_shader_uv_scale);
    ClassDB::bind_method(D_METHOD("get_shader_uv_scale"), &XPBDDestructibleStructure3D::get_shader_uv_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "shader_uv_scale", PROPERTY_HINT_RANGE, "0.1,16.0,0.05"),
                 "set_shader_uv_scale", "get_shader_uv_scale");

    ClassDB::bind_method(D_METHOD("set_albedo_tint", "color"), &XPBDDestructibleStructure3D::set_albedo_tint);
    ClassDB::bind_method(D_METHOD("get_albedo_tint"), &XPBDDestructibleStructure3D::get_albedo_tint);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "albedo_tint"), "set_albedo_tint", "get_albedo_tint");

    ClassDB::bind_method(D_METHOD("set_interior_tint", "color"), &XPBDDestructibleStructure3D::set_interior_tint);
    ClassDB::bind_method(D_METHOD("get_interior_tint"), &XPBDDestructibleStructure3D::get_interior_tint);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "interior_tint"), "set_interior_tint", "get_interior_tint");

    ClassDB::bind_method(D_METHOD("set_roughness_scale", "scale"), &XPBDDestructibleStructure3D::set_roughness_scale);
    ClassDB::bind_method(D_METHOD("get_roughness_scale"), &XPBDDestructibleStructure3D::get_roughness_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "roughness_scale", PROPERTY_HINT_RANGE, "0.1,2.5,0.05"),
                 "set_roughness_scale", "get_roughness_scale");

    ClassDB::bind_method(D_METHOD("set_metallic_override", "metallic"), &XPBDDestructibleStructure3D::set_metallic_override);
    ClassDB::bind_method(D_METHOD("get_metallic_override"), &XPBDDestructibleStructure3D::get_metallic_override);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "metallic_override", PROPERTY_HINT_RANGE, "-1.0,1.0,0.05"),
                 "set_metallic_override", "get_metallic_override");

    ClassDB::bind_method(D_METHOD("set_interior_bump_strength", "strength"), &XPBDDestructibleStructure3D::set_interior_bump_strength);
    ClassDB::bind_method(D_METHOD("get_interior_bump_strength"), &XPBDDestructibleStructure3D::get_interior_bump_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "interior_bump_strength", PROPERTY_HINT_RANGE, "0.0,1.5,0.05"),
                 "set_interior_bump_strength", "get_interior_bump_strength");

    ClassDB::bind_method(D_METHOD("set_scorch_strength", "strength"), &XPBDDestructibleStructure3D::set_scorch_strength);
    ClassDB::bind_method(D_METHOD("get_scorch_strength"), &XPBDDestructibleStructure3D::get_scorch_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "scorch_strength", PROPERTY_HINT_RANGE, "0.0,1.2,0.05"),
                 "set_scorch_strength", "get_scorch_strength");

    ClassDB::bind_method(D_METHOD("set_scorch_color", "color"), &XPBDDestructibleStructure3D::set_scorch_color);
    ClassDB::bind_method(D_METHOD("get_scorch_color"), &XPBDDestructibleStructure3D::get_scorch_color);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "scorch_color"), "set_scorch_color", "get_scorch_color");

    ClassDB::bind_method(D_METHOD("set_crack_threshold", "threshold"), &XPBDDestructibleStructure3D::set_crack_threshold);
    ClassDB::bind_method(D_METHOD("get_crack_threshold"), &XPBDDestructibleStructure3D::get_crack_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "crack_threshold", PROPERTY_HINT_RANGE, "0.1,1.2,0.02"),
                 "set_crack_threshold", "get_crack_threshold");

    ClassDB::bind_method(D_METHOD("set_crack_intensity", "intensity"), &XPBDDestructibleStructure3D::set_crack_intensity);
    ClassDB::bind_method(D_METHOD("get_crack_intensity"), &XPBDDestructibleStructure3D::get_crack_intensity);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "crack_intensity", PROPERTY_HINT_RANGE, "0.0,1.2,0.05"),
                 "set_crack_intensity", "get_crack_intensity");

    ClassDB::bind_method(D_METHOD("set_fire_color_core", "color"), &XPBDDestructibleStructure3D::set_fire_color_core);
    ClassDB::bind_method(D_METHOD("get_fire_color_core"), &XPBDDestructibleStructure3D::get_fire_color_core);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "fire_color_core"), "set_fire_color_core", "get_fire_color_core");

    ClassDB::bind_method(D_METHOD("set_fire_color_edge", "color"), &XPBDDestructibleStructure3D::set_fire_color_edge);
    ClassDB::bind_method(D_METHOD("get_fire_color_edge"), &XPBDDestructibleStructure3D::get_fire_color_edge);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "fire_color_edge"), "set_fire_color_edge", "get_fire_color_edge");

    ClassDB::bind_method(D_METHOD("set_fire_emission_strength", "strength"), &XPBDDestructibleStructure3D::set_fire_emission_strength);
    ClassDB::bind_method(D_METHOD("get_fire_emission_strength"), &XPBDDestructibleStructure3D::get_fire_emission_strength);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "fire_emission_strength", PROPERTY_HINT_RANGE, "0.0,8.0,0.1"),
                 "set_fire_emission_strength", "get_fire_emission_strength");

    ClassDB::bind_method(D_METHOD("set_glass_tint", "color"), &XPBDDestructibleStructure3D::set_glass_tint);
    ClassDB::bind_method(D_METHOD("get_glass_tint"), &XPBDDestructibleStructure3D::get_glass_tint);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "glass_tint"), "set_glass_tint", "get_glass_tint");

    ClassDB::bind_method(D_METHOD("set_glass_emission_tint", "color"), &XPBDDestructibleStructure3D::set_glass_emission_tint);
    ClassDB::bind_method(D_METHOD("get_glass_emission_tint"), &XPBDDestructibleStructure3D::get_glass_emission_tint);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "glass_emission_tint"), "set_glass_emission_tint", "get_glass_emission_tint");

    ClassDB::bind_method(D_METHOD("set_glass_fresnel_power", "power"), &XPBDDestructibleStructure3D::set_glass_fresnel_power);
    ClassDB::bind_method(D_METHOD("get_glass_fresnel_power"), &XPBDDestructibleStructure3D::get_glass_fresnel_power);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "glass_fresnel_power", PROPERTY_HINT_RANGE, "0.5,8.0,0.1"),
                 "set_glass_fresnel_power", "get_glass_fresnel_power");

    ClassDB::bind_method(D_METHOD("set_glass_alpha_scale", "scale"), &XPBDDestructibleStructure3D::set_glass_alpha_scale);
    ClassDB::bind_method(D_METHOD("get_glass_alpha_scale"), &XPBDDestructibleStructure3D::get_glass_alpha_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "glass_alpha_scale", PROPERTY_HINT_RANGE, "0.1,2.0,0.05"),
                 "set_glass_alpha_scale", "get_glass_alpha_scale");

    ClassDB::bind_method(D_METHOD("set_glass_roughness_override", "roughness"), &XPBDDestructibleStructure3D::set_glass_roughness_override);
    ClassDB::bind_method(D_METHOD("get_glass_roughness_override"), &XPBDDestructibleStructure3D::get_glass_roughness_override);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "glass_roughness_override", PROPERTY_HINT_RANGE, "-1.0,1.0,0.05"),
                 "set_glass_roughness_override", "get_glass_roughness_override");

    ADD_GROUP("Solver Tradeoffs & LOD", "");
    ClassDB::bind_method(D_METHOD("set_ground_y", "y"), &XPBDDestructibleStructure3D::set_ground_y);
    ClassDB::bind_method(D_METHOD("get_ground_y"), &XPBDDestructibleStructure3D::get_ground_y);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "ground_y", PROPERTY_HINT_RANGE, "-100.0,100.0,0.05"),
                 "set_ground_y", "get_ground_y");

    ClassDB::bind_method(D_METHOD("set_auto_detect_ground_y", "enabled"), &XPBDDestructibleStructure3D::set_auto_detect_ground_y);
    ClassDB::bind_method(D_METHOD("get_auto_detect_ground_y"), &XPBDDestructibleStructure3D::get_auto_detect_ground_y);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "auto_detect_ground_y"),
                 "set_auto_detect_ground_y", "get_auto_detect_ground_y");

    ADD_GROUP("Terrain & Foundation Gizmo", "");
    ClassDB::bind_method(D_METHOD("set_enable_terrain_collision", "enabled"), &XPBDDestructibleStructure3D::set_enable_terrain_collision);
    ClassDB::bind_method(D_METHOD("get_enable_terrain_collision"), &XPBDDestructibleStructure3D::get_enable_terrain_collision);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enable_terrain_collision"),
                 "set_enable_terrain_collision", "get_enable_terrain_collision");

    ClassDB::bind_method(D_METHOD("set_terrain_sample_radius", "meters"), &XPBDDestructibleStructure3D::set_terrain_sample_radius);
    ClassDB::bind_method(D_METHOD("get_terrain_sample_radius"), &XPBDDestructibleStructure3D::get_terrain_sample_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "terrain_sample_radius", PROPERTY_HINT_RANGE, "2.0,128.0,1.0"),
                 "set_terrain_sample_radius", "get_terrain_sample_radius");

    ClassDB::bind_method(D_METHOD("set_terrain_grid_resolution", "samples"), &XPBDDestructibleStructure3D::set_terrain_grid_resolution);
    ClassDB::bind_method(D_METHOD("get_terrain_grid_resolution"), &XPBDDestructibleStructure3D::get_terrain_grid_resolution);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "terrain_grid_resolution", PROPERTY_HINT_RANGE, "5,97,2"),
                 "set_terrain_grid_resolution", "get_terrain_grid_resolution");

    ClassDB::bind_method(D_METHOD("set_terrain_collision_mask", "mask"), &XPBDDestructibleStructure3D::set_terrain_collision_mask);
    ClassDB::bind_method(D_METHOD("get_terrain_collision_mask"), &XPBDDestructibleStructure3D::get_terrain_collision_mask);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "terrain_collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS),
                 "set_terrain_collision_mask", "get_terrain_collision_mask");

    ClassDB::bind_method(D_METHOD("set_terrain_friction", "friction"), &XPBDDestructibleStructure3D::set_terrain_friction);
    ClassDB::bind_method(D_METHOD("get_terrain_friction"), &XPBDDestructibleStructure3D::get_terrain_friction);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "terrain_friction", PROPERTY_HINT_RANGE, "0.05,1.0,0.02"),
                 "set_terrain_friction", "get_terrain_friction");

    ClassDB::bind_method(D_METHOD("set_terrain_restitution", "restitution"), &XPBDDestructibleStructure3D::set_terrain_restitution);
    ClassDB::bind_method(D_METHOD("get_terrain_restitution"), &XPBDDestructibleStructure3D::get_terrain_restitution);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "terrain_restitution", PROPERTY_HINT_RANGE, "0.0,0.85,0.02"),
                 "set_terrain_restitution", "get_terrain_restitution");

    ClassDB::bind_method(D_METHOD("set_show_foundation_gizmo", "show"), &XPBDDestructibleStructure3D::set_show_foundation_gizmo);
    ClassDB::bind_method(D_METHOD("get_show_foundation_gizmo"), &XPBDDestructibleStructure3D::get_show_foundation_gizmo);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "show_foundation_gizmo"),
                 "set_show_foundation_gizmo", "get_show_foundation_gizmo");

    ClassDB::bind_method(D_METHOD("set_foundation_ground_epsilon", "meters"), &XPBDDestructibleStructure3D::set_foundation_ground_epsilon);
    ClassDB::bind_method(D_METHOD("get_foundation_ground_epsilon"), &XPBDDestructibleStructure3D::get_foundation_ground_epsilon);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "foundation_ground_epsilon", PROPERTY_HINT_RANGE, "0.01,1.0,0.01"),
                 "set_foundation_ground_epsilon", "get_foundation_ground_epsilon");

    ClassDB::bind_method(D_METHOD("set_solver_substeps", "substeps"), &XPBDDestructibleStructure3D::set_solver_substeps);
    ClassDB::bind_method(D_METHOD("get_solver_substeps"), &XPBDDestructibleStructure3D::get_solver_substeps);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_substeps", PROPERTY_HINT_RANGE, "0,12,1"),
                 "set_solver_substeps", "get_solver_substeps");

    ClassDB::bind_method(D_METHOD("set_solver_equilibrium_iterations", "iters"), &XPBDDestructibleStructure3D::set_solver_equilibrium_iterations);
    ClassDB::bind_method(D_METHOD("get_solver_equilibrium_iterations"), &XPBDDestructibleStructure3D::get_solver_equilibrium_iterations);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_equilibrium_iterations", PROPERTY_HINT_RANGE, "0,48,2"),
                 "set_solver_equilibrium_iterations", "get_solver_equilibrium_iterations");

    ClassDB::bind_method(D_METHOD("set_solver_max_active_islands", "cap"), &XPBDDestructibleStructure3D::set_solver_max_active_islands);
    ClassDB::bind_method(D_METHOD("get_solver_max_active_islands"), &XPBDDestructibleStructure3D::get_solver_max_active_islands);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_max_active_islands", PROPERTY_HINT_RANGE, "0,256,4"),
                 "set_solver_max_active_islands", "get_solver_max_active_islands");

    ClassDB::bind_method(D_METHOD("set_voronoi_detail_scale", "scale"), &XPBDDestructibleStructure3D::set_voronoi_detail_scale);
    ClassDB::bind_method(D_METHOD("get_voronoi_detail_scale"), &XPBDDestructibleStructure3D::get_voronoi_detail_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "voronoi_detail_scale", PROPERTY_HINT_RANGE, "0.0,1.6,0.05"),
                 "set_voronoi_detail_scale", "get_voronoi_detail_scale");

    ClassDB::bind_method(D_METHOD("set_stress_cascade_rate", "rate"), &XPBDDestructibleStructure3D::set_stress_cascade_rate);
    ClassDB::bind_method(D_METHOD("get_stress_cascade_rate"), &XPBDDestructibleStructure3D::get_stress_cascade_rate);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stress_cascade_rate", PROPERTY_HINT_RANGE, "0.5,20.0,0.25"),
                 "set_stress_cascade_rate", "get_stress_cascade_rate");

    ClassDB::bind_method(D_METHOD("set_impact_fracture_speed", "speed"), &XPBDDestructibleStructure3D::set_impact_fracture_speed);
    ClassDB::bind_method(D_METHOD("get_impact_fracture_speed"), &XPBDDestructibleStructure3D::get_impact_fracture_speed);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "impact_fracture_speed", PROPERTY_HINT_RANGE, "0.3,15.0,0.1"),
                 "set_impact_fracture_speed", "get_impact_fracture_speed");

    ClassDB::bind_method(D_METHOD("set_sleep_delay", "seconds"), &XPBDDestructibleStructure3D::set_sleep_delay);
    ClassDB::bind_method(D_METHOD("get_sleep_delay"), &XPBDDestructibleStructure3D::get_sleep_delay);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "sleep_delay", PROPERTY_HINT_RANGE, "0.08,4.0,0.05"),
                 "set_sleep_delay", "get_sleep_delay");

    ClassDB::bind_method(D_METHOD("set_interior_displacement_mode", "mode"), &XPBDDestructibleStructure3D::set_interior_displacement_mode);
    ClassDB::bind_method(D_METHOD("get_interior_displacement_mode"), &XPBDDestructibleStructure3D::get_interior_displacement_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "interior_displacement_mode", PROPERTY_HINT_ENUM, "Auto,Disabled,Enabled"),
                 "set_interior_displacement_mode", "get_interior_displacement_mode");

    ClassDB::bind_method(D_METHOD("set_hinge_joints_mode", "mode"), &XPBDDestructibleStructure3D::set_hinge_joints_mode);
    ClassDB::bind_method(D_METHOD("get_hinge_joints_mode"), &XPBDDestructibleStructure3D::get_hinge_joints_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "hinge_joints_mode", PROPERTY_HINT_ENUM, "Auto,Disabled,Enabled"),
                 "set_hinge_joints_mode", "get_hinge_joints_mode");

    ClassDB::bind_method(D_METHOD("set_static_crushing_mode", "mode"), &XPBDDestructibleStructure3D::set_static_crushing_mode);
    ClassDB::bind_method(D_METHOD("get_static_crushing_mode"), &XPBDDestructibleStructure3D::get_static_crushing_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "static_crushing_mode", PROPERTY_HINT_ENUM, "Auto,Disabled,Enabled"),
                 "set_static_crushing_mode", "get_static_crushing_mode");

    ClassDB::bind_method(D_METHOD("set_rebar_spawning_mode", "mode"), &XPBDDestructibleStructure3D::set_rebar_spawning_mode);
    ClassDB::bind_method(D_METHOD("get_rebar_spawning_mode"), &XPBDDestructibleStructure3D::get_rebar_spawning_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "rebar_spawning_mode", PROPERTY_HINT_ENUM, "Auto,Disabled,Enabled"),
                 "set_rebar_spawning_mode", "get_rebar_spawning_mode");

    ClassDB::bind_method(D_METHOD("set_lod_distance_low", "meters"), &XPBDDestructibleStructure3D::set_lod_distance_low);
    ClassDB::bind_method(D_METHOD("get_lod_distance_low"), &XPBDDestructibleStructure3D::get_lod_distance_low);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lod_distance_low", PROPERTY_HINT_RANGE, "0.0,250.0,1.0"),
                 "set_lod_distance_low", "get_lod_distance_low");

    ClassDB::bind_method(D_METHOD("set_lod_distance_sleep", "meters"), &XPBDDestructibleStructure3D::set_lod_distance_sleep);
    ClassDB::bind_method(D_METHOD("get_lod_distance_sleep"), &XPBDDestructibleStructure3D::get_lod_distance_sleep);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lod_distance_sleep", PROPERTY_HINT_RANGE, "0.0,400.0,2.0"),
                 "set_lod_distance_sleep", "get_lod_distance_sleep");

    ADD_GROUP("SDF Carving", "");
    ClassDB::bind_method(D_METHOD("set_sdf_concave_collision", "enabled"), &XPBDDestructibleStructure3D::set_sdf_concave_collision);
    ClassDB::bind_method(D_METHOD("get_sdf_concave_collision"), &XPBDDestructibleStructure3D::get_sdf_concave_collision);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "sdf_concave_collision"),
                 "set_sdf_concave_collision", "get_sdf_concave_collision");

    ClassDB::bind_method(D_METHOD("set_sdf_auto_split_disconnected", "enabled"), &XPBDDestructibleStructure3D::set_sdf_auto_split_disconnected);
    ClassDB::bind_method(D_METHOD("get_sdf_auto_split_disconnected"), &XPBDDestructibleStructure3D::get_sdf_auto_split_disconnected);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "sdf_auto_split_disconnected"),
                 "set_sdf_auto_split_disconnected", "get_sdf_auto_split_disconnected");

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
    ADD_SIGNAL(MethodInfo("chunks_released",
                          PropertyInfo(Variant::PACKED_INT32_ARRAY, "chunk_ids"),
                          PropertyInfo(Variant::INT, "island_id")));
    ADD_SIGNAL(MethodInfo("island_slept",
                          PropertyInfo(Variant::INT, "island_id"),
                          PropertyInfo(Variant::PACKED_INT32_ARRAY, "chunk_ids")));
    ADD_SIGNAL(MethodInfo("chunk_removed",
                          PropertyInfo(Variant::INT, "chunk_id")));
    ADD_SIGNAL(MethodInfo("chunk_split",
        PropertyInfo(Variant::INT, "chunk_id"), PropertyInfo(Variant::INT, "new_chunk_id")));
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
