#include "xpbd_world.hpp"
#include "xpbd_destruction_node.hpp"

#include <godot_cpp/classes/box_shape3d.hpp>
#include <godot_cpp/classes/capsule_shape3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/height_map_shape3d.hpp>
#include <godot_cpp/classes/physics_direct_space_state3d.hpp>
#include <godot_cpp/classes/physics_ray_query_parameters3d.hpp>
#include <godot_cpp/classes/rigid_body3d.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/shape3d.hpp>
#include <godot_cpp/classes/sphere_shape3d.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/classes/world_boundary_shape3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/quaternion.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace godot;

namespace xpbd {

XPBDWorld3D::XPBDWorld3D() {
    rebuild_job_system(profile_.max_worker_threads);
}

XPBDWorld3D::~XPBDWorld3D() {
    for (XPBDDestructibleStructure3D* s : registered_structures_) {
        if (s) s->on_world_detached();
    }
    registered_structures_.clear();
}

void XPBDWorld3D::_ready() {
    if (Engine::get_singleton()->is_editor_hint()) return;
    // Process world collider sync BEFORE child XPBD nodes step!
    set_physics_process_priority(-10);
    if (!auto_sync_group_.is_empty()) {
        scan_group_colliders(auto_sync_group_);
    }
    sync_all_colliders(1.0f / 60.0f);
}

void XPBDWorld3D::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    const float dt = static_cast<float>(delta);
    sync_all_colliders(dt);
    step_registered_structures(dt);
}

void XPBDWorld3D::rebuild_job_system(uint32_t thread_count) {
    uint32_t actual = JobSystem::recommended_steamdeck_threads(thread_count);
    jobs_ = std::make_unique<JobSystem>(actual);
}

void XPBDWorld3D::set_performance_profile(int preset) {
    auto tier = static_cast<PerformanceTier>(std::clamp(preset, 0, 2));
    profile_ = PerformanceProfile::from_tier(tier);
    rebuild_job_system(profile_.max_worker_threads);
}

void XPBDWorld3D::set_worker_threads(int count) {
    uint32_t capped = static_cast<uint32_t>(std::clamp(count, 1, 32));
    profile_.max_worker_threads = capped;
    jobs_ = std::make_unique<JobSystem>(capped);
}

int XPBDWorld3D::get_worker_threads() const {
    return jobs_ ? static_cast<int>(jobs_->thread_count()) : 1;
}

int XPBDWorld3D::scan_group_colliders(const StringName& group_name) {
    SceneTree* tree = get_tree();
    if (!tree) return 0;
    StringName target = group_name.is_empty() ? auto_sync_group_ : group_name;
    if (target.is_empty()) return 0;

    TypedArray<Node> nodes = tree->get_nodes_in_group(target);
    int added = 0;
    for (int i = 0; i < nodes.size(); ++i) {
        Node* n = Object::cast_to<Node>(nodes[i]);
        if (!n) continue;
        if (auto* cs = Object::cast_to<CollisionShape3D>(n)) {
            register_collision_shape(cs, 0.3f, two_way_coupling_);
            added++;
        } else {
            // If a PhysicsBody3D/CharacterBody3D/RigidBody3D is in the group, register all its child CollisionShape3Ds!
            int child_count = n->get_child_count();
            for (int c = 0; c < child_count; ++c) {
                if (auto* cs = Object::cast_to<CollisionShape3D>(n->get_child(c))) {
                    register_collision_shape(cs, 0.3f, two_way_coupling_);
                    added++;
                }
            }
        }
    }
    return added;
}

void XPBDWorld3D::register_collision_shape(CollisionShape3D* shape, float friction, bool enable_two_way, float strength) {
    if (!shape) return;
    uint64_t sid = shape->get_instance_id();
    for (auto& e : synced_shapes_) {
        if (e.shape_id == sid) {
            e.strength = std::clamp(strength, 0.0f, 1.0f);
            return;
        }
    }

    SyncedShapeEntry entry;
    entry.shape_id = sid;
    entry.friction = std::clamp(friction, 0.0f, 1.0f);
    entry.strength = std::clamp(strength, 0.0f, 1.0f);
    entry.enable_two_way = enable_two_way;

    // Walk up parent chain to detect owning RigidBody3D for two-way impulse coupling
    Node* parent = shape->get_parent();
    if (auto* rb = Object::cast_to<RigidBody3D>(parent)) {
        entry.rigid_body_id = rb->get_instance_id();
    }

    synced_shapes_.push_back(entry);
}

void XPBDWorld3D::set_shape_collider_strength(CollisionShape3D* shape, float strength) {
    if (!shape) return;
    uint64_t sid = shape->get_instance_id();
    float s = std::clamp(strength, 0.0f, 1.0f);
    for (auto& e : synced_shapes_) {
        if (e.shape_id == sid) {
            e.strength = s;
            e.cached_collider.strength = s;
            return;
        }
    }
}

void XPBDWorld3D::unregister_collision_shape(CollisionShape3D* shape) {
    if (!shape) return;
    uint64_t sid = shape->get_instance_id();
    synced_shapes_.erase(
        std::remove_if(synced_shapes_.begin(), synced_shapes_.end(),
                       [sid](const SyncedShapeEntry& e) { return e.shape_id == sid; }),
        synced_shapes_.end()
    );
}

bool XPBDWorld3D::extract_shape_collider(SyncedShapeEntry& entry, float dt) {
    Object* obj = ObjectDB::get_instance(entry.shape_id);
    auto* cs = Object::cast_to<CollisionShape3D>(obj);
    if (!cs || !cs->is_inside_tree() || cs->is_disabled()) return false;

    Ref<Shape3D> shape = cs->get_shape();
    if (shape.is_null()) return false;

    Transform3D gx = cs->get_global_transform();
    Vector3 scale = gx.basis.get_scale();
    float max_scale = std::max({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z), 1e-4f});
    Quaternion q = gx.basis.orthonormalized().get_rotation_quaternion();

    Collider next = entry.cached_collider;
    if (entry.initialized) {
        next.prev_pos_a = entry.cached_collider.pos_a;
        next.prev_pos_b = entry.cached_collider.pos_b;
        next.prev_rot = entry.cached_collider.rot;
        next.has_prev_pose = true;
    } else {
        next.has_prev_pose = false;
    }

    next.friction = entry.friction;
    float eff_strength = entry.strength;
    if (cs->has_meta("xpbd_collider_strength")) {
        eff_strength = std::clamp(static_cast<float>(double(cs->get_meta("xpbd_collider_strength"))), 0.0f, 1.0f);
    }
    next.strength = eff_strength;
    next.body_instance_id = (two_way_coupling_ && entry.enable_two_way) ? entry.rigid_body_id : 0;

    if (auto* sph = Object::cast_to<SphereShape3D>(shape.ptr())) {
        float sx = std::abs(scale.x), sy = std::abs(scale.y), sz = std::abs(scale.z);
        float min_s = std::min({sx, sy, sz});
        float r = std::max(0.005f, sph->get_radius());
        if (max_scale - min_s > 1e-3f * max_scale) {
            // Non-uniformly scaled SphereShape3D acts as an exact oriented ellipsoid!
            next.type = ColliderType::ELLIPSOID;
            next.pos_a = {gx.origin.x, gx.origin.y, gx.origin.z};
            next.pos_b = {
                std::max(0.005f, r * sx),
                std::max(0.005f, r * sy),
                std::max(0.005f, r * sz)
            };
            next.rot = Quat{q.x, q.y, q.z, q.w}.normalized();
            next.radius = r * max_scale;
        } else {
            next.type = ColliderType::SPHERE;
            next.pos_a = {gx.origin.x, gx.origin.y, gx.origin.z};
            next.radius = std::max(0.01f, r * max_scale);
        }
    } else if (auto* cap = Object::cast_to<CapsuleShape3D>(shape.ptr())) {
        next.type = ColliderType::CAPSULE;
        float r = std::max(0.01f, cap->get_radius() * std::max(std::abs(scale.x), std::abs(scale.z)));
        float half_seg = std::max(0.0f, (cap->get_height() * std::abs(scale.y) * 0.5f) - r);
        Vector3 up_axis = gx.basis.get_column(1).normalized();
        Vector3 pa = gx.origin - up_axis * half_seg;
        Vector3 pb = gx.origin + up_axis * half_seg;
        next.pos_a = {pa.x, pa.y, pa.z};
        next.pos_b = {pb.x, pb.y, pb.z};
        next.radius = r;
    } else if (auto* box = Object::cast_to<BoxShape3D>(shape.ptr())) {
        next.type = ColliderType::BOX;
        Vector3 sz = box->get_size();
        next.pos_a = {gx.origin.x, gx.origin.y, gx.origin.z};
        next.pos_b = {
            std::max(0.01f, sz.x * std::abs(scale.x) * 0.5f),
            std::max(0.01f, sz.y * std::abs(scale.y) * 0.5f),
            std::max(0.01f, sz.z * std::abs(scale.z) * 0.5f)
        };
        next.rot = Quat{q.x, q.y, q.z, q.w}.normalized();
    } else if (auto* wb = Object::cast_to<WorldBoundaryShape3D>(shape.ptr())) {
        next.type = ColliderType::PLANE;
        Plane pl = wb->get_plane();
        Vector3 wn = gx.basis.xform(pl.normal).normalized();
        Vector3 wpt = gx.xform(pl.normal * pl.d);
        next.pos_a = {wn.x, wn.y, wn.z};
        next.radius = wn.dot(wpt);
    } else if (Object::cast_to<HeightMapShape3D>(shape.ptr())) {
        if (!manual_world_terrain_ && world_terrain_shape_id_ != entry.shape_id) {
            extract_heightmap_terrain(cs, entry.friction);
            world_terrain_shape_id_ = entry.shape_id;
        }
        return false; // Represented via TerrainHeightfield, not analytical Collider list
    } else {
        return false;
    }

    // Compute velocity from RigidBody3D or finite difference from previous frame
    if (entry.rigid_body_id != 0) {
        if (auto* rb = Object::cast_to<RigidBody3D>(ObjectDB::get_instance(entry.rigid_body_id))) {
            Vector3 lv = rb->get_linear_velocity();
            next.velocity = {lv.x, lv.y, lv.z};
        }
    } else if (next.has_prev_pose && dt > 1e-5f) {
        next.velocity = (next.pos_a - next.prev_pos_a) / dt;
    } else {
        next.velocity = {0, 0, 0};
    }

    if (!entry.initialized) {
        next.prev_pos_a = next.pos_a;
        next.prev_pos_b = next.pos_b;
        next.prev_rot = next.rot;
        entry.initialized = true;
    }

    entry.cached_collider = next;
    return true;
}

void XPBDWorld3D::extract_heightmap_terrain(CollisionShape3D* cs, float friction) {
    if (!cs) return;
    Ref<Shape3D> shape = cs->get_shape();
    auto* hm = Object::cast_to<HeightMapShape3D>(shape.ptr());
    if (!hm) return;

    const int w = hm->get_map_width();
    const int d = hm->get_map_depth();
    PackedFloat32Array data = hm->get_map_data();
    if (w < 2 || d < 2 || data.size() < static_cast<int64_t>(w) * static_cast<int64_t>(d)) return;

    const Transform3D gx = cs->get_global_transform();
    const Vector3 scale = gx.basis.get_scale();
    const float sx = std::max(1e-4f, std::abs(scale.x));
    const float sy = scale.y;
    const float sz = std::max(1e-4f, std::abs(scale.z));

    TerrainHeightfield hf;
    hf.width = static_cast<uint32_t>(w);
    hf.depth = static_cast<uint32_t>(d);
    hf.cell_size_x = sx;
    hf.cell_size_z = sz;
    hf.origin_x = gx.origin.x - 0.5f * static_cast<float>(w - 1) * sx;
    hf.origin_z = gx.origin.z - 0.5f * static_cast<float>(d - 1) * sz;
    hf.friction = std::clamp(friction, 0.05f, 1.0f);
    hf.restitution = 0.08f;
    hf.heights.resize(static_cast<size_t>(w) * static_cast<size_t>(d));
    const float* ptr = data.ptr();
    for (size_t i = 0; i < hf.heights.size(); ++i) {
        hf.heights[i] = gx.origin.y + ptr[i] * sy;
    }
    world_terrain_ = std::move(hf);
    world_terrain_version_++;
}

bool XPBDWorld3D::sample_terrain_heightfield(
    const Vector3& center,
    float radius,
    int grid_resolution,
    float max_ray_height,
    float max_ray_depth,
    uint32_t collision_mask,
    float friction,
    float restitution
) {
    Ref<World3D> w3d = get_world_3d();
    if (!w3d.is_valid()) return false;
    PhysicsDirectSpaceState3D* space = w3d->get_direct_space_state();
    if (!space) return false;

    const float r = std::clamp(radius, 2.0f, 512.0f);
    const uint32_t res = static_cast<uint32_t>(std::clamp(grid_resolution, 5, 129));
    const float ray_up = std::max(1.0f, max_ray_height);
    const float ray_down = std::max(2.0f, max_ray_depth);
    const float cell = (2.0f * r) / static_cast<float>(res - 1u);

    TypedArray<RID> excl;
    for (XPBDDestructibleStructure3D* s : registered_structures_) {
        if (s) s->append_physics_body_rids(excl);
    }

    Ref<PhysicsRayQueryParameters3D> query = PhysicsRayQueryParameters3D::create(Vector3(), Vector3(), collision_mask, excl);
    if (!query.is_valid()) return false;

    const size_t total = static_cast<size_t>(res) * static_cast<size_t>(res);
    std::vector<float> heights(total, center.y);
    std::vector<uint8_t> hit_mask(total, 0);
    uint32_t hit_count = 0;

    const float origin_x = center.x - r;
    const float origin_z = center.z - r;
    for (uint32_t iz = 0; iz < res; ++iz) {
        const float wz = origin_z + static_cast<float>(iz) * cell;
        for (uint32_t ix = 0; ix < res; ++ix) {
            const float wx = origin_x + static_cast<float>(ix) * cell;
            query->set_from(Vector3(wx, center.y + ray_up, wz));
            query->set_to(Vector3(wx, center.y - ray_down, wz));
            Dictionary hit = space->intersect_ray(query);
            if (hit.has("position")) {
                Vector3 hp = hit["position"];
                if (std::isfinite(hp.y)) {
                    const size_t idx = static_cast<size_t>(iz) * res + ix;
                    heights[idx] = hp.y;
                    hit_mask[idx] = 1;
                    ++hit_count;
                }
            }
        }
    }

    if (hit_count == 0) return false;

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
    hf.origin_x = origin_x;
    hf.origin_z = origin_z;
    hf.cell_size_x = cell;
    hf.cell_size_z = cell;
    hf.friction = std::clamp(friction, 0.05f, 1.0f);
    hf.restitution = std::clamp(restitution, 0.0f, 0.85f);
    hf.heights = std::move(heights);
    world_terrain_ = std::move(hf);
    manual_world_terrain_ = true;
    world_terrain_version_++;
    return true;
}

void XPBDWorld3D::set_terrain_heightfield_data(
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
    world_terrain_ = std::move(hf);
    manual_world_terrain_ = true;
    world_terrain_version_++;
}

void XPBDWorld3D::clear_terrain_heightfield() {
    world_terrain_.clear();
    manual_world_terrain_ = false;
    world_terrain_shape_id_ = 0;
    world_terrain_version_++;
}

void XPBDWorld3D::transform_terrain_to_local(
    const Transform3D& node_to_world,
    const TerrainHeightfield& world_hf,
    TerrainHeightfield& out_local
) {
    if (!world_hf.valid()) {
        out_local.clear();
        return;
    }

    // Fast path: axis-aligned unrotated node (pure translation / scale) — exact O(N) height remap
    const Basis& b = node_to_world.basis;
    const bool axis_aligned =
        std::abs(b.rows[0][1]) < 1e-4f && std::abs(b.rows[0][2]) < 1e-4f &&
        std::abs(b.rows[1][0]) < 1e-4f && std::abs(b.rows[1][2]) < 1e-4f &&
        std::abs(b.rows[2][0]) < 1e-4f && std::abs(b.rows[2][1]) < 1e-4f &&
        b.rows[0][0] > 1e-4f && b.rows[1][1] > 1e-4f && b.rows[2][2] > 1e-4f;

    if (axis_aligned) {
        const float inv_sx = 1.0f / b.rows[0][0];
        const float inv_sy = 1.0f / b.rows[1][1];
        const float inv_sz = 1.0f / b.rows[2][2];
        out_local = world_hf;
        out_local.origin_x = (world_hf.origin_x - node_to_world.origin.x) * inv_sx;
        out_local.origin_z = (world_hf.origin_z - node_to_world.origin.z) * inv_sz;
        out_local.cell_size_x = world_hf.cell_size_x * inv_sx;
        out_local.cell_size_z = world_hf.cell_size_z * inv_sz;
        for (float& h : out_local.heights) {
            h = (h - node_to_world.origin.y) * inv_sy;
        }
        return;
    }

    // General rotated node: resample a local-space grid covering the rotated footprint around node origin
    const Transform3D inv_xform = node_to_world.affine_inverse();
    const float w_span_x = static_cast<float>(world_hf.width - 1u) * world_hf.cell_size_x;
    const float w_span_z = static_cast<float>(world_hf.depth - 1u) * world_hf.cell_size_z;
    const float corners_x[2] = {world_hf.origin_x, world_hf.origin_x + w_span_x};
    const float corners_z[2] = {world_hf.origin_z, world_hf.origin_z + w_span_z};
    float min_lx = 1e30f, max_lx = -1e30f, min_lz = 1e30f, max_lz = -1e30f;
    for (int cx = 0; cx < 2; ++cx) {
        for (int cz = 0; cz < 2; ++cz) {
            float hy = 0.0f;
            Vec3 hn{0, 1, 0};
            world_hf.sample_or_flat(corners_x[cx], corners_z[cz], 0.0f, hy, hn);
            Vector3 lp = inv_xform.xform(Vector3(corners_x[cx], hy, corners_z[cz]));
            min_lx = std::min(min_lx, lp.x);
            max_lx = std::max(max_lx, lp.x);
            min_lz = std::min(min_lz, lp.z);
            max_lz = std::max(max_lz, lp.z);
        }
    }

    const uint32_t res_x = std::clamp(world_hf.width, 2u, 129u);
    const uint32_t res_z = std::clamp(world_hf.depth, 2u, 129u);
    out_local.width = res_x;
    out_local.depth = res_z;
    out_local.origin_x = min_lx;
    out_local.origin_z = min_lz;
    out_local.cell_size_x = std::max(1e-3f, (max_lx - min_lx) / static_cast<float>(res_x - 1u));
    out_local.cell_size_z = std::max(1e-3f, (max_lz - min_lz) / static_cast<float>(res_z - 1u));
    out_local.friction = world_hf.friction;
    out_local.restitution = world_hf.restitution;
    out_local.heights.resize(static_cast<size_t>(res_x) * static_cast<size_t>(res_z));

    for (uint32_t iz = 0; iz < res_z; ++iz) {
        const float lz = out_local.origin_z + static_cast<float>(iz) * out_local.cell_size_z;
        for (uint32_t ix = 0; ix < res_x; ++ix) {
            const float lx = out_local.origin_x + static_cast<float>(ix) * out_local.cell_size_x;
            Vector3 wp = node_to_world.xform(Vector3(lx, 0.0f, lz));
            float wy = 0.0f;
            Vec3 wn{0, 1, 0};
            world_hf.sample_or_flat(wp.x, wp.z, 0.0f, wy, wn);
            Vector3 lp = inv_xform.xform(Vector3(wp.x, wy, wp.z));
            out_local.heights[static_cast<size_t>(iz) * res_x + ix] = lp.y;
        }
    }
}

void XPBDWorld3D::register_destructible_structure(XPBDDestructibleStructure3D* structure) {
    if (!structure) return;
    if (std::find(registered_structures_.begin(), registered_structures_.end(), structure) == registered_structures_.end()) {
        registered_structures_.push_back(structure);
    }
}

void XPBDWorld3D::unregister_destructible_structure(XPBDDestructibleStructure3D* structure) {
    if (!structure) return;
    registered_structures_.erase(
        std::remove(registered_structures_.begin(), registered_structures_.end(), structure),
        registered_structures_.end()
    );
}

void XPBDWorld3D::step_registered_structures(float dt) {
    last_parallel_stepped_structures_ = 0;
    last_parallel_batch_ms_ = 0.0;
    if (!parallel_structure_stepping_ || registered_structures_.empty()) return;

    // Phase 1 (Main Thread): Prepare Godot transforms, LOD, world->local colliders, and filter active structures.
    active_structure_batch_.clear();
    active_structure_batch_.reserve(registered_structures_.size());
    for (XPBDDestructibleStructure3D* s : registered_structures_) {
        if (!s || !s->is_inside_tree()) continue;
        if (s->prepare_parallel_step(dt, this)) {
            active_structure_batch_.push_back(s);
        }
        s->mark_stepped_by_world();
    }

    const size_t active_count = active_structure_batch_.size();
    if (active_count == 0) return;

    // Phase 2 (Parallel via JobSystem when active_count >= threshold): Pure C++ physics + impact + palette pack.
    auto t0 = std::chrono::steady_clock::now();
    if (jobs_ && active_count >= static_cast<size_t>(parallel_structure_threshold_)) {
        jobs_->parallel_for(static_cast<uint32_t>(active_count), 1u, [&](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                active_structure_batch_[i]->execute_parallel_step(dt);
            }
        });
    } else {
        for (size_t i = 0; i < active_count; ++i) {
            active_structure_batch_[i]->execute_parallel_step(dt);
        }
    }
    const double batch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // Phase 3 (Main Thread): Commit Godot RigidBody3D feedback, transient colliders, GPU palette upload & PhysicsServer3D sync.
    for (size_t i = 0; i < active_count; ++i) {
        active_structure_batch_[i]->commit_parallel_step(this);
    }

    last_parallel_stepped_structures_ = static_cast<uint32_t>(active_count);
    last_parallel_batch_ms_ = batch_ms;
    report_node_step_ms(batch_ms);
}

void XPBDWorld3D::push_transient_colliders(
    const Transform3D& node_to_world,
    const std::vector<Collider>& local_colliders,
    uint64_t source_node_id
) {
    if (local_colliders.empty()) return;
    constexpr size_t kMaxTransient = 48;
    if (next_transient_colliders_.size() >= kMaxTransient) return;

    Quaternion q = node_to_world.basis.orthonormalized().get_rotation_quaternion();
    Quat wq{q.x, q.y, q.z, q.w};
    Vector3 sc = node_to_world.basis.get_scale();

    for (const auto& lc : local_colliders) {
        if (next_transient_colliders_.size() >= kMaxTransient) break;
        Collider wc = lc;
        wc.source_node_id = source_node_id;
        Vector3 wp = node_to_world.xform(Vector3(lc.pos_a.x, lc.pos_a.y, lc.pos_a.z));
        Vector3 wv = node_to_world.basis.xform(Vector3(lc.velocity.x, lc.velocity.y, lc.velocity.z));
        wc.pos_a = {wp.x, wp.y, wp.z};
        wc.prev_pos_a = wc.pos_a;
        wc.velocity = {wv.x, wv.y, wv.z};
        if (wc.type == ColliderType::BOX) {
            wc.pos_b = {
                lc.pos_b.x * std::abs(sc.x),
                lc.pos_b.y * std::abs(sc.y),
                lc.pos_b.z * std::abs(sc.z)
            };
            wc.prev_pos_b = wc.pos_b;
            wc.rot = (wq * lc.rot).normalized();
            wc.prev_rot = wc.rot;
        }
        wc.has_prev_pose = false;
        next_transient_colliders_.push_back(wc);
    }
}

void XPBDWorld3D::sync_all_colliders(float dt) {
    transient_colliders_.swap(next_transient_colliders_);
    next_transient_colliders_.clear();

    combined_colliders_.clear();
    combined_colliders_.reserve(manual_colliders_.size() + synced_shapes_.size() + transient_colliders_.size());

    for (const auto& mc : manual_colliders_) {
        combined_colliders_.push_back(mc);
    }

    // Prune freed shapes and append active synced CollisionShape3Ds
    for (auto it = synced_shapes_.begin(); it != synced_shapes_.end(); ) {
        if (!ObjectDB::get_instance(it->shape_id)) {
            it = synced_shapes_.erase(it);
            continue;
        }
        if (extract_shape_collider(*it, dt)) {
            combined_colliders_.push_back(it->cached_collider);
        }
        ++it;
    }

    // Append active transient colliders (e.g. falling building slabs & barrels)
    for (const auto& tc : transient_colliders_) {
        combined_colliders_.push_back(tc);
    }
}

void XPBDWorld3D::apply_collider_feedback(
    const Transform3D& node_to_world,
    const std::vector<ColliderImpulseFeedback>& feedback
) {
    if (!two_way_coupling_ || feedback.empty()) return;

    for (const auto& fb : feedback) {
        if (fb.body_instance_id == 0 || fb.hit_count == 0) continue;
        auto* rb = Object::cast_to<RigidBody3D>(ObjectDB::get_instance(fb.body_instance_id));
        if (!rb || !rb->is_inside_tree()) continue;

        Vector3 w_imp = node_to_world.basis.xform(Vector3(fb.impulse.x, fb.impulse.y, fb.impulse.z));
        // Clamp aggregate reaction impulse per step so soft cloth never launches a heavy rigid body
        float mag = w_imp.length();
        if (!std::isfinite(mag) || mag < 1e-5f) continue;
        if (mag > 12.0f) w_imp *= (12.0f / mag);

        Vector3 w_pt = node_to_world.xform(Vector3(fb.local_point.x, fb.local_point.y, fb.local_point.z));
        Vector3 offset = w_pt - rb->get_global_position();
        rb->apply_impulse(w_imp, offset);
        total_feedback_impulses_++;
    }
}

void XPBDWorld3D::transform_colliders_to_local(
    const Transform3D& inv_xform,
    const std::vector<Collider>& world_cols,
    std::vector<Collider>& out_local,
    uint64_t exclude_source_node_id
) {
    Quaternion inv_q = inv_xform.basis.orthonormalized().get_rotation_quaternion();
    Quat iq{inv_q.x, inv_q.y, inv_q.z, inv_q.w};

    auto mul_quat = [](const Quat& a, const Quat& b) -> Quat {
        return Quat{
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
        }.normalized();
    };

    out_local.clear();
    out_local.reserve(world_cols.size());
    for (size_t i = 0; i < world_cols.size(); ++i) {
        if (exclude_source_node_id != 0 && world_cols[i].source_node_id == exclude_source_node_id) {
            continue;
        }
        Collider c = world_cols[i];
        Vector3 lv = inv_xform.basis.xform(Vector3(c.velocity.x, c.velocity.y, c.velocity.z));
        c.velocity = {lv.x, lv.y, lv.z};

        if (c.type == ColliderType::PLANE) {
            Vector3 n(c.pos_a.x, c.pos_a.y, c.pos_a.z);
            Vector3 ln = inv_xform.basis.xform(n).normalized();
            Vector3 lpt = inv_xform.xform(n * c.radius);
            c.pos_a = {ln.x, ln.y, ln.z};
            c.radius = ln.dot(lpt);
            c.prev_pos_a = c.pos_a;
        } else if (c.type == ColliderType::SPHERE) {
            Vector3 lp = inv_xform.xform(Vector3(c.pos_a.x, c.pos_a.y, c.pos_a.z));
            Vector3 lpp = inv_xform.xform(Vector3(c.prev_pos_a.x, c.prev_pos_a.y, c.prev_pos_a.z));
            c.pos_a = {lp.x, lp.y, lp.z};
            c.prev_pos_a = {lpp.x, lpp.y, lpp.z};
        } else if (c.type == ColliderType::CAPSULE) {
            Vector3 la = inv_xform.xform(Vector3(c.pos_a.x, c.pos_a.y, c.pos_a.z));
            Vector3 lb = inv_xform.xform(Vector3(c.pos_b.x, c.pos_b.y, c.pos_b.z));
            Vector3 lpa = inv_xform.xform(Vector3(c.prev_pos_a.x, c.prev_pos_a.y, c.prev_pos_a.z));
            Vector3 lpb = inv_xform.xform(Vector3(c.prev_pos_b.x, c.prev_pos_b.y, c.prev_pos_b.z));
            c.pos_a = {la.x, la.y, la.z};
            c.pos_b = {lb.x, lb.y, lb.z};
            c.prev_pos_a = {lpa.x, lpa.y, lpa.z};
            c.prev_pos_b = {lpb.x, lpb.y, lpb.z};
        } else if (c.type == ColliderType::BOX || c.type == ColliderType::ELLIPSOID) {
            Vector3 lp = inv_xform.xform(Vector3(c.pos_a.x, c.pos_a.y, c.pos_a.z));
            Vector3 lpp = inv_xform.xform(Vector3(c.prev_pos_a.x, c.prev_pos_a.y, c.prev_pos_a.z));
            c.pos_a = {lp.x, lp.y, lp.z};
            c.prev_pos_a = {lpp.x, lpp.y, lpp.z};
            c.rot = mul_quat(iq, c.rot);
            c.prev_rot = mul_quat(iq, c.prev_rot);
        }
        out_local.push_back(c);
    }
}

int XPBDWorld3D::add_plane_collider(const Vector3& normal, float offset, float friction) {
    Vector3 n = normal.normalized();
    Collider c;
    c.type = ColliderType::PLANE;
    c.pos_a = {n.x, n.y, n.z};
    c.prev_pos_a = c.pos_a;
    c.radius = offset;
    c.friction = friction;
    manual_colliders_.push_back(c);
    sync_all_colliders(1.0f / 60.0f);
    return static_cast<int>(manual_colliders_.size() - 1);
}

int XPBDWorld3D::add_sphere_collider(const Vector3& center, float radius, float friction) {
    Collider c;
    c.type = ColliderType::SPHERE;
    c.pos_a = {center.x, center.y, center.z};
    c.prev_pos_a = c.pos_a;
    c.radius = std::max(0.01f, radius);
    c.friction = friction;
    manual_colliders_.push_back(c);
    sync_all_colliders(1.0f / 60.0f);
    return static_cast<int>(manual_colliders_.size() - 1);
}

int XPBDWorld3D::add_capsule_collider(const Vector3& point_a, const Vector3& point_b, float radius, float friction) {
    Collider c;
    c.type = ColliderType::CAPSULE;
    c.pos_a = {point_a.x, point_a.y, point_a.z};
    c.pos_b = {point_b.x, point_b.y, point_b.z};
    c.prev_pos_a = c.pos_a;
    c.prev_pos_b = c.pos_b;
    c.radius = std::max(0.01f, radius);
    c.friction = friction;
    manual_colliders_.push_back(c);
    sync_all_colliders(1.0f / 60.0f);
    return static_cast<int>(manual_colliders_.size() - 1);
}

int XPBDWorld3D::add_box_collider(const Vector3& center, const Vector3& half_extents, float friction) {
    Collider c;
    c.type = ColliderType::BOX;
    c.pos_a = {center.x, center.y, center.z};
    c.pos_b = {std::abs(half_extents.x), std::abs(half_extents.y), std::abs(half_extents.z)};
    c.prev_pos_a = c.pos_a;
    c.prev_pos_b = c.pos_b;
    c.friction = friction;
    manual_colliders_.push_back(c);
    sync_all_colliders(1.0f / 60.0f);
    return static_cast<int>(manual_colliders_.size() - 1);
}

int XPBDWorld3D::add_ellipsoid_collider(
    const Vector3& center,
    const Vector3& radii,
    const Quaternion& rotation,
    float friction,
    float strength
) {
    Collider c;
    c.type = ColliderType::ELLIPSOID;
    c.pos_a = {center.x, center.y, center.z};
    c.pos_b = {
        std::max(0.005f, std::abs(radii.x)),
        std::max(0.005f, std::abs(radii.y)),
        std::max(0.005f, std::abs(radii.z))
    };
    c.rot = Quat{rotation.x, rotation.y, rotation.z, rotation.w}.normalized();
    c.prev_pos_a = c.pos_a;
    c.prev_pos_b = c.pos_b;
    c.prev_rot = c.rot;
    c.radius = std::max({c.pos_b.x, c.pos_b.y, c.pos_b.z});
    c.friction = std::clamp(friction, 0.0f, 1.0f);
    c.strength = std::clamp(strength, 0.0f, 1.0f);
    manual_colliders_.push_back(c);
    sync_all_colliders(1.0f / 60.0f);
    return static_cast<int>(manual_colliders_.size() - 1);
}

void XPBDWorld3D::set_collider_strength(int index, float strength) {
    if (index < 0 || static_cast<size_t>(index) >= manual_colliders_.size()) return;
    float s = std::clamp(strength, 0.0f, 1.0f);
    manual_colliders_[index].strength = s;
    if (static_cast<size_t>(index) < combined_colliders_.size()) {
        combined_colliders_[index].strength = s;
    }
}

void XPBDWorld3D::update_sphere_collider(int index, const Vector3& center, float radius) {
    if (index < 0 || static_cast<size_t>(index) >= manual_colliders_.size()) return;
    Collider& c = manual_colliders_[index];
    c.prev_pos_a = c.pos_a;
    c.has_prev_pose = true;
    c.type = ColliderType::SPHERE;
    c.pos_a = {center.x, center.y, center.z};
    c.velocity = (c.pos_a - c.prev_pos_a) * 60.0f;
    c.radius = std::max(0.01f, radius);
    if (static_cast<size_t>(index) < combined_colliders_.size()) {
        combined_colliders_[index] = c;
    }
}

void XPBDWorld3D::report_node_step_ms(double ms) {
    frame_accum_ms_ += ms;
}

void XPBDWorld3D::_process(double /*delta*/) {
    last_frame_ms_ = frame_accum_ms_;
    ema_ms_ = (ema_ms_ <= 0.0) ? last_frame_ms_ : (ema_ms_ * 0.9 + last_frame_ms_ * 0.1);
    frame_accum_ms_ = 0.0;
}

Dictionary XPBDWorld3D::get_telemetry() const {
    Dictionary d;
    d["last_frame_ms"] = last_frame_ms_;
    d["ema_ms"] = ema_ms_;
    d["budget_ms"] = profile_.target_frame_budget_ms;
    d["within_steamdeck_budget"] = (ema_ms_ <= profile_.target_frame_budget_ms);
    d["worker_threads"] = get_worker_threads();
    d["collider_count"] = get_collider_count();
    d["synced_shapes"] = get_synced_shape_count();
    d["two_way_impulses"] = total_feedback_impulses_;
    d["profile_tier"] = static_cast<int>(profile_.tier);
    d["registered_structures"] = get_registered_structure_count();
    d["parallel_stepped_structures"] = last_parallel_stepped_structures_;
    d["parallel_structure_batch_ms"] = last_parallel_batch_ms_;
    d["parallel_structure_stepping"] = parallel_structure_stepping_;
    d["has_terrain_heightfield"] = has_terrain_heightfield();
    return d;
}

XPBDWorld3D* XPBDWorld3D::find_world(Node* node) {
    Node* cur = node ? node->get_parent() : nullptr;
    while (cur) {
        if (auto* w = Object::cast_to<XPBDWorld3D>(cur)) {
            return w;
        }
        cur = cur->get_parent();
    }
    return nullptr;
}

void XPBDWorld3D::_bind_methods() {
    BIND_ENUM_CONSTANT(PROFILE_STEAM_DECK_60FPS);
    BIND_ENUM_CONSTANT(PROFILE_STEAM_DECK_90FPS);
    BIND_ENUM_CONSTANT(PROFILE_DESKTOP_HIGH);

    ClassDB::bind_method(D_METHOD("set_performance_profile", "preset"), &XPBDWorld3D::set_performance_profile);
    ClassDB::bind_method(D_METHOD("get_performance_profile"), &XPBDWorld3D::get_performance_profile);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "performance_profile", PROPERTY_HINT_ENUM, "SteamDeck60FPS,SteamDeck90FPS,DesktopHigh"),
                 "set_performance_profile", "get_performance_profile");

    ClassDB::bind_method(D_METHOD("set_worker_threads", "count"), &XPBDWorld3D::set_worker_threads);
    ClassDB::bind_method(D_METHOD("get_worker_threads"), &XPBDWorld3D::get_worker_threads);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "worker_threads", PROPERTY_HINT_RANGE, "1,32,1"),
                 "set_worker_threads", "get_worker_threads");

    ClassDB::bind_method(D_METHOD("set_gravity", "gravity"), &XPBDWorld3D::set_gravity);
    ClassDB::bind_method(D_METHOD("get_gravity"), &XPBDWorld3D::get_gravity);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "gravity"), "set_gravity", "get_gravity");

    ClassDB::bind_method(D_METHOD("set_wind", "wind"), &XPBDWorld3D::set_wind);
    ClassDB::bind_method(D_METHOD("get_wind"), &XPBDWorld3D::get_wind);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "wind"), "set_wind", "get_wind");

    ClassDB::bind_method(D_METHOD("set_auto_sync_group", "group_name"), &XPBDWorld3D::set_auto_sync_group);
    ClassDB::bind_method(D_METHOD("get_auto_sync_group"), &XPBDWorld3D::get_auto_sync_group);
    ADD_PROPERTY(PropertyInfo(Variant::STRING_NAME, "auto_sync_group"), "set_auto_sync_group", "get_auto_sync_group");

    ClassDB::bind_method(D_METHOD("set_two_way_coupling_enabled", "enabled"), &XPBDWorld3D::set_two_way_coupling_enabled);
    ClassDB::bind_method(D_METHOD("get_two_way_coupling_enabled"), &XPBDWorld3D::get_two_way_coupling_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "two_way_coupling_enabled"), "set_two_way_coupling_enabled", "get_two_way_coupling_enabled");

    ClassDB::bind_method(D_METHOD("set_parallel_structure_stepping", "enabled"), &XPBDWorld3D::set_parallel_structure_stepping);
    ClassDB::bind_method(D_METHOD("get_parallel_structure_stepping"), &XPBDWorld3D::get_parallel_structure_stepping);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "parallel_structure_stepping"),
                 "set_parallel_structure_stepping", "get_parallel_structure_stepping");

    ClassDB::bind_method(D_METHOD("set_parallel_structure_threshold", "threshold"), &XPBDWorld3D::set_parallel_structure_threshold);
    ClassDB::bind_method(D_METHOD("get_parallel_structure_threshold"), &XPBDWorld3D::get_parallel_structure_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "parallel_structure_threshold", PROPERTY_HINT_RANGE, "2,64,1"),
                 "set_parallel_structure_threshold", "get_parallel_structure_threshold");

    ClassDB::bind_method(D_METHOD("sample_terrain_heightfield", "center", "radius", "grid_resolution", "max_ray_height", "max_ray_depth", "collision_mask", "friction", "restitution"),
                         &XPBDWorld3D::sample_terrain_heightfield,
                         DEFVAL(Vector3()), DEFVAL(64.0f), DEFVAL(65), DEFVAL(60.0f), DEFVAL(120.0f), DEFVAL(1u), DEFVAL(0.72f), DEFVAL(0.08f));
    ClassDB::bind_method(D_METHOD("set_terrain_heightfield_data", "origin_xz", "cell_size", "width", "depth", "heights", "friction", "restitution"),
                         &XPBDWorld3D::set_terrain_heightfield_data, DEFVAL(0.72f), DEFVAL(0.08f));
    ClassDB::bind_method(D_METHOD("clear_terrain_heightfield"), &XPBDWorld3D::clear_terrain_heightfield);
    ClassDB::bind_method(D_METHOD("has_terrain_heightfield"), &XPBDWorld3D::has_terrain_heightfield);
    ClassDB::bind_method(D_METHOD("get_registered_structure_count"), &XPBDWorld3D::get_registered_structure_count);

    ClassDB::bind_method(D_METHOD("scan_group_colliders", "group_name"), &XPBDWorld3D::scan_group_colliders, DEFVAL(StringName()));
    ClassDB::bind_method(D_METHOD("register_collision_shape", "shape", "friction", "enable_two_way", "strength"),
                         &XPBDWorld3D::register_collision_shape, DEFVAL(0.3f), DEFVAL(true), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("set_shape_collider_strength", "shape", "strength"), &XPBDWorld3D::set_shape_collider_strength);
    ClassDB::bind_method(D_METHOD("unregister_collision_shape", "shape"), &XPBDWorld3D::unregister_collision_shape);
    ClassDB::bind_method(D_METHOD("clear_synced_shapes"), &XPBDWorld3D::clear_synced_shapes);

    ClassDB::bind_method(D_METHOD("clear_colliders"), &XPBDWorld3D::clear_colliders);
    ClassDB::bind_method(D_METHOD("add_plane_collider", "normal", "offset", "friction"), &XPBDWorld3D::add_plane_collider, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("add_sphere_collider", "center", "radius", "friction"), &XPBDWorld3D::add_sphere_collider, DEFVAL(0.25f));
    ClassDB::bind_method(D_METHOD("add_capsule_collider", "point_a", "point_b", "radius", "friction"), &XPBDWorld3D::add_capsule_collider, DEFVAL(0.25f));
    ClassDB::bind_method(D_METHOD("add_box_collider", "center", "half_extents", "friction"), &XPBDWorld3D::add_box_collider, DEFVAL(0.3f));
    ClassDB::bind_method(D_METHOD("add_ellipsoid_collider", "center", "radii", "rotation", "friction", "strength"),
                         &XPBDWorld3D::add_ellipsoid_collider, DEFVAL(Quaternion()), DEFVAL(0.25f), DEFVAL(1.0f));
    ClassDB::bind_method(D_METHOD("update_sphere_collider", "index", "center", "radius"), &XPBDWorld3D::update_sphere_collider);
    ClassDB::bind_method(D_METHOD("set_collider_strength", "index", "strength"), &XPBDWorld3D::set_collider_strength);
    ClassDB::bind_method(D_METHOD("get_collider_count"), &XPBDWorld3D::get_collider_count);
    ClassDB::bind_method(D_METHOD("get_synced_shape_count"), &XPBDWorld3D::get_synced_shape_count);
    ClassDB::bind_method(D_METHOD("get_telemetry"), &XPBDWorld3D::get_telemetry);
}

} // namespace xpbd
