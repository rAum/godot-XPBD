#include "xpbd_fluid_node.hpp"
#include "xpbd_world.hpp"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/sphere_mesh.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable.hpp>

using namespace godot;

namespace xpbd {

XPBDFluid3D::~XPBDFluid3D() {
    free_rendering_resources();
}

void XPBDFluid3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    reset_fluid();
}

void XPBDFluid3D::_exit_tree() {
    free_rendering_resources();
}

void XPBDFluid3D::set_backend(int mode) {
    backend_ = static_cast<BackendMode>(std::clamp(mode, 0, 1));
    if (is_inside_tree() && !Engine::get_singleton()->is_editor_hint()) {
        reset_fluid();
    }
}

void XPBDFluid3D::reset_fluid() {
    free_rendering_resources();

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    cpu_solver_ = std::make_unique<PBFFluidSolver>(world ? world->job_system() : nullptr);

    RenderingServer* rs = RenderingServer::get_singleton();
    bool wants_gpu = (backend_ == BACKEND_GPU_COMPUTE && rs && rs->get_rendering_device() != nullptr);

    uint32_t nx = static_cast<uint32_t>(grid_counts_.x);
    uint32_t ny = static_cast<uint32_t>(grid_counts_.y);
    uint32_t nz = static_cast<uint32_t>(grid_counts_.z);

    if (world) {
        const auto& prof = world->profile();
        cpu_solver_->config().substeps = prof.fluid_substeps;
        cpu_solver_->config().solver_iterations = prof.fluid_iterations;
        uint32_t max_p = wants_gpu ? prof.max_gpu_fluid_particles : prof.max_cpu_fluid_particles;
        while (nx * ny * nz > max_p && ny > 4) {
            if (nx >= ny && nx >= nz && nx > 4) nx--;
            else if (ny >= nz && ny > 4) ny--;
            else if (nz > 4) nz--;
            else break;
        }
    }

    auto& cfg = cpu_solver_->config();
    cfg.smoothing_radius = spacing_ * 1.9f;
    cfg.bounds_min = {-domain_size_.x * 0.5f, 0.0f, -domain_size_.z * 0.5f};
    cfg.bounds_max = { domain_size_.x * 0.5f, domain_size_.y, domain_size_.z * 0.5f};

    // Dam-break block positioned at -X corner of container
    Vec3 dam_origin{
        cfg.bounds_min.x + spacing_ * 1.5f,
        cfg.bounds_min.y + spacing_ * 1.5f,
        cfg.bounds_min.z + spacing_ * 1.5f
    };
    cpu_solver_->init_dam_break(nx, ny, nz, dam_origin, spacing_);

    const uint32_t count = cpu_solver_->particles().count;
    setup_multimesh(count);

    // Upload initial frame to CPU MultiMesh buffer so particles are immediately visible on frame 0
    cpu_mm_buffer_.resize(static_cast<int64_t>(count * 16u));
    cpu_solver_->pack_multimesh_buffer(cpu_mm_buffer_.ptrw(), particle_scale_, true);
    if (rs && multimesh_rid_.is_valid()) {
        rs->multimesh_set_buffer(multimesh_rid_, cpu_mm_buffer_);
    }

    gpu_active_ = wants_gpu;
    if (gpu_active_ && rs) {
        auto snap = std::make_shared<GpuInitSnapshot>();
        snap->particles = cpu_solver_->particles();
        snap->config = cpu_solver_->config();
        snap->multimesh_rid = multimesh_rid_;
        uint64_t gen = ++gpu_generation_;
        {
            std::lock_guard<std::mutex> lock(rt_mutex_);
            rt_init_snap_ = snap;
            rt_step_snap_.config = cpu_solver_->config();
            rt_step_snap_.particle_scale = particle_scale_;
            rt_step_snap_.colliders.clear();
        }
        rs->call_on_render_thread(Callable(this, "_rt_init_gpu").bind(gen));
    }
}

void XPBDFluid3D::setup_multimesh(uint32_t count) {
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;

    if (particle_mesh_.is_null()) {
        Ref<SphereMesh> sphere;
        sphere.instantiate();
        sphere->set_radius(1.0f);
        sphere->set_height(2.0f);
        // Low-poly icosphere-like segment count tuned for 16k instanced particles on Steam Deck RDNA 2
        sphere->set_radial_segments(8);
        sphere->set_rings(5);

        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        mat->set_roughness(0.12f);
        mat->set_metallic(0.05f);
        sphere->set_material(mat);
        particle_mesh_ = sphere;
    }

    multimesh_rid_ = rs->multimesh_create();
    rs->multimesh_allocate_data(
        multimesh_rid_,
        static_cast<int32_t>(count),
        RenderingServer::MULTIMESH_TRANSFORM_3D,
        true,  // color_format -> 4 extra floats per instance (16 floats total)
        false, // custom_data_format
        false  // use_indirect
    );
    rs->multimesh_set_mesh(multimesh_rid_, particle_mesh_->get_rid());
    rs->multimesh_set_custom_aabb(
        multimesh_rid_,
        godot::AABB(Vector3(-domain_size_.x, -0.5f, -domain_size_.z),
                    Vector3(domain_size_.x * 2.0f, domain_size_.y + 1.0f, domain_size_.z * 2.0f))
    );

    instance_rid_ = rs->instance_create();
    rs->instance_set_base(instance_rid_, multimesh_rid_);
    if (get_world_3d().is_valid()) {
        rs->instance_set_scenario(instance_rid_, get_world_3d()->get_scenario());
    }
    rs->instance_set_transform(instance_rid_, get_global_transform());
}

void XPBDFluid3D::_rt_init_gpu(uint64_t gen) {
    if (gen != gpu_generation_.load(std::memory_order_acquire)) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    std::shared_ptr<GpuInitSnapshot> snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_init_snap_;
    }
    if (!rs || !snap || !snap->multimesh_rid.is_valid()) {
        gpu_active_ = false;
        return;
    }
    RID mm_rd_buf = rs->multimesh_get_buffer_rd_rid(snap->multimesh_rid);
    if (!mm_rd_buf.is_valid()) {
        gpu_active_ = false;
        return;
    }
    String sdir = FileAccess::file_exists("res://addons/xpbd_physics/shaders/xpbd_fluid_clear_grid.glsl")
        ? String("res://addons/xpbd_physics/shaders")
        : String("res://shaders");
    if (!gpu_compute_.initialize_on_render_thread(
            snap->particles,
            snap->config,
            mm_rd_buf,
            true,
            sdir
        )) {
        gpu_active_ = false;
    }
}

void XPBDFluid3D::_rt_step_gpu(uint64_t gen, float dt) {
    if (gen != gpu_generation_.load(std::memory_order_acquire) || !gpu_compute_.is_initialized()) return;
    GpuStepSnapshot snap;
    {
        std::lock_guard<std::mutex> lock(rt_mutex_);
        snap = rt_step_snap_;
    }
    gpu_compute_.step_on_render_thread(dt, snap.config, snap.particle_scale, snap.colliders);
}

void XPBDFluid3D::_rt_cleanup_gpu() {
    gpu_compute_.cleanup_on_render_thread();
}

void XPBDFluid3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint() || !cpu_solver_) return;

    RenderingServer* rs = RenderingServer::get_singleton();
    if (rs && instance_rid_.is_valid()) {
        rs->instance_set_transform(instance_rid_, get_global_transform());
    }

    XPBDWorld3D* world = XPBDWorld3D::find_world(this);
    Transform3D inv_xform = get_global_transform().affine_inverse();
    if (world) {
        Vector3 g = inv_xform.basis.xform(world->get_gravity());
        cpu_solver_->config().gravity = {g.x, g.y, g.z};
        XPBDWorld3D::transform_colliders_to_local(inv_xform, world->colliders(), local_colliders_);
    } else {
        local_colliders_.clear();
    }

    if (gpu_active_) {
        if (rs) {
            {
                std::lock_guard<std::mutex> lock(rt_mutex_);
                rt_step_snap_.config = cpu_solver_->config();
                rt_step_snap_.particle_scale = particle_scale_;
                rt_step_snap_.colliders = local_colliders_;
            }
            rs->call_on_render_thread(
                Callable(this, "_rt_step_gpu").bind(gpu_generation_.load(std::memory_order_acquire), static_cast<float>(delta))
            );
        }
        return;
    }

    cpu_solver_->set_colliders(local_colliders_);
    cpu_solver_->step(static_cast<float>(delta));
    if (world) world->report_node_step_ms(cpu_solver_->stats().total_ms);

    cpu_solver_->pack_multimesh_buffer(cpu_mm_buffer_.ptrw(), particle_scale_, true);
    if (rs && multimesh_rid_.is_valid()) {
        rs->multimesh_set_buffer(multimesh_rid_, cpu_mm_buffer_);
    }
}

Dictionary XPBDFluid3D::get_stats() const {
    Dictionary d;
    d["backend"] = gpu_active_ ? "GPU Compute (MultiMesh RD Zero-Readback)" : "CPU Multi-Threaded PBF";
    if (cpu_solver_) {
        d["particles"] = cpu_solver_->particles().count;
        d["total_ms"] = gpu_active_ ? 0.0 : cpu_solver_->stats().total_ms;
    }
    return d;
}

void XPBDFluid3D::free_rendering_resources() {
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

void XPBDFluid3D::_bind_methods() {
    BIND_ENUM_CONSTANT(BACKEND_GPU_COMPUTE);
    BIND_ENUM_CONSTANT(BACKEND_CPU_MULTITHREADED);

    ClassDB::bind_method(D_METHOD("_rt_init_gpu", "gen"), &XPBDFluid3D::_rt_init_gpu);
    ClassDB::bind_method(D_METHOD("_rt_step_gpu", "gen", "dt"), &XPBDFluid3D::_rt_step_gpu);
    ClassDB::bind_method(D_METHOD("_rt_cleanup_gpu"), &XPBDFluid3D::_rt_cleanup_gpu);

    ClassDB::bind_method(D_METHOD("reset_fluid"), &XPBDFluid3D::reset_fluid);
    ClassDB::bind_method(D_METHOD("get_stats"), &XPBDFluid3D::get_stats);

    ClassDB::bind_method(D_METHOD("set_backend", "mode"), &XPBDFluid3D::set_backend);
    ClassDB::bind_method(D_METHOD("get_backend"), &XPBDFluid3D::get_backend);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "GPU_Compute,CPU_MultiThreaded"),
                 "set_backend", "get_backend");

    ClassDB::bind_method(D_METHOD("set_grid_counts", "counts"), &XPBDFluid3D::set_grid_counts);
    ClassDB::bind_method(D_METHOD("get_grid_counts"), &XPBDFluid3D::get_grid_counts);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3I, "grid_counts"), "set_grid_counts", "get_grid_counts");

    ClassDB::bind_method(D_METHOD("set_particle_spacing", "spacing"), &XPBDFluid3D::set_particle_spacing);
    ClassDB::bind_method(D_METHOD("get_particle_spacing"), &XPBDFluid3D::get_particle_spacing);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "particle_spacing", PROPERTY_HINT_RANGE, "0.03,0.4,0.005"),
                 "set_particle_spacing", "get_particle_spacing");

    ClassDB::bind_method(D_METHOD("set_particle_scale", "scale"), &XPBDFluid3D::set_particle_scale);
    ClassDB::bind_method(D_METHOD("get_particle_scale"), &XPBDFluid3D::get_particle_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "particle_scale", PROPERTY_HINT_RANGE, "0.01,0.25,0.005"),
                 "set_particle_scale", "get_particle_scale");

    ClassDB::bind_method(D_METHOD("set_domain_size", "size"), &XPBDFluid3D::set_domain_size);
    ClassDB::bind_method(D_METHOD("get_domain_size"), &XPBDFluid3D::get_domain_size);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "domain_size"), "set_domain_size", "get_domain_size");

    ClassDB::bind_method(D_METHOD("set_particle_mesh", "mesh"), &XPBDFluid3D::set_particle_mesh);
    ClassDB::bind_method(D_METHOD("get_particle_mesh"), &XPBDFluid3D::get_particle_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "particle_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"),
                 "set_particle_mesh", "get_particle_mesh");
}

} // namespace xpbd
