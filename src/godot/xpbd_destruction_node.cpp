#include "xpbd_destruction_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/box_mesh.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <algorithm>
#include <cmath>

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

    if (debris_mesh_.is_null()) {
        Ref<BoxMesh> box;
        box.instantiate();
        box->set_size(Vector3(1.0f, 1.0f, 1.0f));
        Ref<StandardMaterial3D> mat;
        if (material_.is_valid()) {
            box->set_material(material_);
        } else {
            mat.instantiate();
            mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
            mat->set_roughness(0.76f);
            mat->set_metallic(0.08f);
            box->set_material(mat);
        }
        debris_mesh_ = box;
    }

    multimesh_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(
        multimesh_rid_,
        static_cast<int32_t>(count),
        RenderingServer::MULTIMESH_TRANSFORM_3D,
        true,  // COLOR (16 floats/instance)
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

    // Drain any unused GPU update queue so it doesn't grow in CPU mode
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
// XPBDDestructibleStructure3D
// =============================================================================

XPBDDestructibleStructure3D::~XPBDDestructibleStructure3D() {
    free_rendering_resources();
}

void XPBDDestructibleStructure3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    rebuild_structure();
}

void XPBDDestructibleStructure3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDDestructibleStructure3D::set_preset(int p) {
    preset_ = static_cast<StructurePreset>(std::clamp(p, 0, 4));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        rebuild_structure();
    }
}

void XPBDDestructibleStructure3D::rebuild_structure() {
    free_rendering_resources();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    solver_ = std::make_unique<StructuralDestructionSolver>(world ? world->job_system() : nullptr);

    auto& cfg = solver_->config();
    cfg.enable_stress_analysis = enable_stress_analysis_;
    cfg.load_scale = load_scale_;
    if (world) {
        cfg.max_active_physical_islands = world->profile().max_active_destruction_islands;
    }

    switch (preset_) {
        case PRESET_WOODEN_BARREL:
            solver_->build_wooden_barrel({0, 0, 0}, barrel_radius_, barrel_height_, 10);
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
        case PRESET_CUSTOM:
            break;
    }

    was_intact_ = true;
    const uint32_t count = static_cast<uint32_t>(solver_->chunks().size());
    if (count > 0) {
        setup_multimesh(count);
        mm_buffer_.resize(static_cast<int64_t>(count * 16u));
        solver_->pack_multimesh_buffer(mm_buffer_.ptrw(), true, show_stress_overlay_);
        if (RenderingServer::get_singleton() && multimesh_rid_.is_valid()) {
            RenderingServer::get_singleton()->multimesh_set_buffer(multimesh_rid_, mm_buffer_);
        }
    }
    update_intact_visibility();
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
    solver_->config().enable_stress_analysis = enable_stress_analysis_;
    solver_->config().load_scale = load_scale_;
    if (world) {
        solver_->config().max_active_physical_islands = world->profile().max_active_destruction_islands;
    }

    const Transform3D inv_self = get_global_transform().affine_inverse();
    auto base_mat = static_cast<DestructionMaterialType>(std::clamp(default_material, 0, 4));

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
        Quat rot = basis_to_quat(rel.basis);

        String lname = mi->get_name().to_lower();
        DestructionMaterialType mat = base_mat;
        ChunkRole role = ChunkRole::STRUCTURAL;
        if (lname.contains("glass") || lname.contains("window")) {
            mat = DestructionMaterialType::GLASS;
            role = ChunkRole::VISUAL_ONLY;
        } else if (lname.contains("visual") || lname.contains("trim") || lname.contains("hoop") || lname.contains("shingle")) {
            role = ChunkRole::VISUAL_ONLY;
        } else if (lname.contains("wood") || lname.contains("plank") || lname.contains("stave")) {
            mat = DestructionMaterialType::WOOD;
            role = ChunkRole::PHYSICAL_DEBRIS;
        } else if (lname.contains("brick") || lname.contains("wall")) {
            mat = DestructionMaterialType::BRICK;
            role = ChunkRole::PHYSICAL_DEBRIS;
        } else if (lname.contains("steel") || lname.contains("metal") || lname.contains("beam")) {
            mat = DestructionMaterialType::STEEL;
            role = ChunkRole::STRUCTURAL;
        }

        bool is_grounded = (center.y - he.y) <= ground_epsilon || lname.contains("ground") || lname.contains("foundation");
        uint16_t flags = (is_grounded && role != ChunkRole::VISUAL_ONLY) ? CHUNK_GROUNDED : CHUNK_NONE;

        solver_->add_chunk({center.x, center.y, center.z}, rot, {he.x, he.y, he.z}, mat, role, flags, -1);
        ++imported;
    }

    source_root->set_visible(false);
    preset_ = PRESET_CUSTOM;
    was_intact_ = true;
    build_bonds_auto(gap_tolerance, strength_scale);
    return imported;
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
    auto mat = static_cast<DestructionMaterialType>(std::clamp(material_type, 0, 4));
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

    const uint32_t count = static_cast<uint32_t>(solver_->chunks().size());
    if (count > 0) {
        free_rendering_resources();
        setup_multimesh(count);
        mm_buffer_.resize(static_cast<int64_t>(count * 16u));
        solver_->pack_multimesh_buffer(mm_buffer_.ptrw(), true, show_stress_overlay_);
        if (RenderingServer::get_singleton() && multimesh_rid_.is_valid()) {
            RenderingServer::get_singleton()->multimesh_set_buffer(multimesh_rid_, mm_buffer_);
        }
    }
    update_intact_visibility();
    return static_cast<int>(bonds);
}

void XPBDDestructibleStructure3D::setup_multimesh(uint32_t count) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || count == 0) return;

    if (chunk_mesh_.is_null()) {
        Ref<BoxMesh> box;
        box.instantiate();
        box->set_size(Vector3(1.0f, 1.0f, 1.0f));
        if (material_.is_valid()) {
            box->set_material(material_);
        } else {
            Ref<StandardMaterial3D> mat;
            mat.instantiate();
            mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
            mat->set_roughness(0.78f);
            mat->set_metallic(0.06f);
            box->set_material(mat);
        }
        chunk_mesh_ = box;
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
    rs->multimesh_set_mesh(multimesh_rid_, chunk_mesh_->get_rid());
    rs->multimesh_set_custom_aabb(
        multimesh_rid_,
        godot::AABB(Vector3(-30.0f, -5.0f, -30.0f), Vector3(60.0f, 40.0f, 60.0f))
    );

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, multimesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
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
        // Hide fractured MultiMesh while intact if an artist intact mesh is provided (Tier-0 optimization!)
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
    float damage
) {
    if (!solver_) return 0;
    Vector3 local_c = get_global_transform().affine_inverse().xform(world_center);
    uint32_t broken = solver_->apply_blast({local_c.x, local_c.y, local_c.z}, radius, impulse_strength, damage);
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

int XPBDDestructibleStructure3D::apply_impact(
    const Vector3& world_point,
    const Vector3& world_impulse,
    float radius,
    float damage
) {
    if (!solver_) return 0;
    Transform3D inv = get_global_transform().affine_inverse();
    Vector3 lp = inv.xform(world_point);
    Vector3 li = inv.basis.xform(world_impulse);
    uint32_t broken = solver_->apply_impact({lp.x, lp.y, lp.z}, {li.x, li.y, li.z}, radius, damage);
    sync_visuals_and_debris();
    return static_cast<int>(broken);
}

void XPBDDestructibleStructure3D::sync_visuals_and_debris() {
    if (!solver_) return;

    // 1. Intact -> Fractured transition signal + Tier-0 swap
    if (was_intact_ && !solver_->is_intact()) {
        was_intact_ = false;
        update_intact_visibility();
        emit_signal("structure_fractured");
    } else if (!intact_node_path_.is_empty()) {
        update_intact_visibility();
    }

    // 2. Forward Layer-2 visual debris spawns to shared XPBDDebrisPool3D!
    scratch_debris_.clear();
    solver_->drain_debris_requests(scratch_debris_);
    if (!scratch_debris_.empty()) {
        if (XPBDDebrisPool3D* pool = resolve_debris_pool()) {
            pool->enqueue_world_debris(get_global_transform(), scratch_debris_);
        }
    }

    // 3. Emit Godot gameplay/audio/VFX signals for snapped bonds & stress creaks
    scratch_events_.clear();
    solver_->drain_events(scratch_events_);
    const Transform3D gx = get_global_transform();
    for (const auto& ev : scratch_events_) {
        Vector3 wp = gx.xform(Vector3(ev.pos.x, ev.pos.y, ev.pos.z));
        Vector3 wn = gx.basis.xform(Vector3(ev.normal.x, ev.normal.y, ev.normal.z)).normalized();
        switch (ev.type) {
            case DestructionEvent::BOND_BROKEN:
                emit_signal("bond_broken", wp, wn, ev.intensity, static_cast<int>(ev.material));
                break;
            case DestructionEvent::STRESS_CREAK:
                emit_signal("stress_warning", wp, ev.intensity);
                break;
            case DestructionEvent::ISLAND_DETACHED:
            case DestructionEvent::IMPACT_SHATTER:
                emit_signal("island_detached", wp, ev.intensity);
                break;
        }
    }

    // 4. Update single-draw-call chunk MultiMesh buffer
    if (RenderingServer::get_singleton() && multimesh_rid_.is_valid() && !solver_->chunks().empty()) {
        if (static_cast<size_t>(mm_buffer_.size()) != solver_->chunks().size() * 16u) {
            mm_buffer_.resize(static_cast<int64_t>(solver_->chunks().size() * 16u));
        }
        solver_->pack_multimesh_buffer(mm_buffer_.ptrw(), true, show_stress_overlay_);
        RenderingServer::get_singleton()->multimesh_set_buffer(multimesh_rid_, mm_buffer_);
    }
}

void XPBDDestructibleStructure3D::_physics_process(double delta) {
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
        solver_->config().max_active_physical_islands = world->profile().max_active_destruction_islands;
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_);
    } else {
        local_colliders_.clear();
    }
    solver_->set_colliders(local_colliders_);

    // Check high-speed RigidBody3D / cannonball impacts even while intact!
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

    // Tier-0 zero-cost fast path: untouched intact structure skips rigid-body island physics!
    if (solver_->is_intact()) {
        if (show_stress_overlay_ && rs && multimesh_rid_.is_valid()) {
            solver_->pack_multimesh_buffer(mm_buffer_.ptrw(), true, true);
            rs->multimesh_set_buffer(multimesh_rid_, mm_buffer_);
        }
        return;
    }

    solver_->step(static_cast<float>(delta));
    if (world) {
        world->report_node_step_ms(solver_->stats().total_ms);
        if (export_colliders_to_world_) {
            exported_colliders_.clear();
            solver_->export_active_colliders(exported_colliders_);
            if (!exported_colliders_.empty()) {
                world->push_transient_colliders(get_global_transform(), exported_colliders_);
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
    d["demoted_visual"] = st.demoted_visual_chunks;
    d["analysis_ms"] = st.analysis_ms;
    d["physics_ms"] = st.physics_ms;
    d["total_ms"] = st.total_ms;
    return d;
}

void XPBDDestructibleStructure3D::free_rendering_resources() {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs) {
        if (instance_rid_.is_valid()) { rs->free_rid(instance_rid_); instance_rid_ = RID(); }
        if (multimesh_rid_.is_valid()) { rs->free_rid(multimesh_rid_); multimesh_rid_ = RID(); }
    }
}

void XPBDDestructibleStructure3D::_bind_methods() {
    BIND_ENUM_CONSTANT(PRESET_WOODEN_BARREL);
    BIND_ENUM_CONSTANT(PRESET_BRICK_WALL);
    BIND_ENUM_CONSTANT(PRESET_TWO_STORY_BUILDING);
    BIND_ENUM_CONSTANT(PRESET_CUSTOM);
    BIND_ENUM_CONSTANT(PRESET_WOODEN_CRATE);

    ClassDB::bind_method(D_METHOD("rebuild_structure"), &XPBDDestructibleStructure3D::rebuild_structure);
    ClassDB::bind_method(D_METHOD("add_chunk", "local_pos", "half_extents", "material_type", "chunk_role", "grounded", "parent_chunk"),
                         &XPBDDestructibleStructure3D::add_chunk, DEFVAL(2), DEFVAL(0), DEFVAL(false), DEFVAL(-1));
    ClassDB::bind_method(D_METHOD("build_bonds_auto", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::build_bonds_auto, DEFVAL(0.06f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("import_chunks_from_node", "source_root", "default_material", "ground_epsilon", "gap_tolerance", "strength_scale"),
                         &XPBDDestructibleStructure3D::import_chunks_from_node, DEFVAL(2), DEFVAL(0.08f), DEFVAL(0.06f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("raycast_world", "world_origin", "world_dir", "max_dist"),
                         &XPBDDestructibleStructure3D::raycast_world, DEFVAL(100.0f));
    ClassDB::bind_method(D_METHOD("apply_blast", "world_center", "radius", "impulse_strength", "damage"),
                         &XPBDDestructibleStructure3D::apply_blast, DEFVAL(1.6f));
    ClassDB::bind_method(D_METHOD("apply_impact", "world_point", "world_impulse", "radius", "damage"),
                         &XPBDDestructibleStructure3D::apply_impact, DEFVAL(0.75f), DEFVAL(1.25f));
    ClassDB::bind_method(D_METHOD("is_intact"), &XPBDDestructibleStructure3D::is_intact);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDDestructibleStructure3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_preset", "preset"), &XPBDDestructibleStructure3D::set_preset);
    ClassDB::bind_method(D_METHOD("get_preset"), &XPBDDestructibleStructure3D::get_preset);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "preset", PROPERTY_HINT_ENUM, "Wooden_Barrel,Brick_Wall,Two_Story_Building,Custom,Wooden_Crate"),
                 "set_preset", "get_preset");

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
    ADD_SIGNAL(MethodInfo("structure_fractured"));
}

} // namespace xpbd
