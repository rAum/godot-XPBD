#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace xpbd {

// -----------------------------------------------------------------------------
// SIMD-friendly aligned allocator (32-byte aligned for AVX2 on Steam Deck Zen 2
// and 16-byte aligned for NEON on ARM64).
// -----------------------------------------------------------------------------
template <typename T, std::size_t Alignment = 32>
struct AlignedAllocator {
    using value_type = T;
    static constexpr std::size_t alignment = Alignment;

    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        std::size_t bytes = n * sizeof(T);
        std::size_t padded = (bytes + Alignment - 1) & ~(Alignment - 1);
#if defined(_MSC_VER)
        void* p = _aligned_malloc(padded, Alignment);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        void* p = nullptr;
        if (posix_memalign(&p, Alignment, padded) != 0 || !p) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(p);
#endif
    }

    void deallocate(T* p, std::size_t) noexcept {
        if (!p) return;
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    template <typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept { return false; }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T, 32>>;

// -----------------------------------------------------------------------------
// Compact math primitives with numeric safety helpers
// -----------------------------------------------------------------------------
struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }
    Vec3 operator-() const { return {-x, -y, -z}; }

    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }

    float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    float length_sq() const { return x * x + y * y + z * z; }
    float length() const { return std::sqrt(length_sq()); }
    bool is_finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
    Vec3 normalized(float eps = 1e-8f) const {
        float l = length();
        if (l <= eps || !std::isfinite(l)) return {0.0f, 1.0f, 0.0f};
        return (*this) / l;
    }
};

inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline Vec3 lerp_vec3(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() = default;
    constexpr Quat(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}

    Quat normalized() const {
        float l2 = x * x + y * y + z * z + w * w;
        if (l2 < 1e-12f || !std::isfinite(l2)) return {0.0f, 0.0f, 0.0f, 1.0f};
        float inv = 1.0f / std::sqrt(l2);
        return {x * inv, y * inv, z * inv, w * inv};
    }

    Quat conjugate() const { return {-x, -y, -z, w}; }
    bool is_finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(w); }

    Quat operator*(const Quat& b) const {
        return {
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w,
            w * b.w - x * b.x - y * b.y - z * b.z
        };
    }

    static Quat from_axis_angle(const Vec3& axis, float angle) {
        float half = angle * 0.5f;
        float s = std::sin(half);
        Vec3 a = axis.normalized();
        return Quat{a.x * s, a.y * s, a.z * s, std::cos(half)}.normalized();
    }

    static Quat from_to(const Vec3& from_dir, const Vec3& to_dir) {
        Vec3 u = from_dir.normalized();
        Vec3 v = to_dir.normalized();
        float d = std::max(-1.0f, std::min(1.0f, u.dot(v)));
        if (d > 0.99999f) return {0.0f, 0.0f, 0.0f, 1.0f};
        if (d < -0.99999f) {
            Vec3 ortho = (std::abs(u.x) < 0.9f) ? Vec3{1, 0, 0}.cross(u) : Vec3{0, 1, 0}.cross(u);
            ortho = ortho.normalized();
            return {ortho.x, ortho.y, ortho.z, 0.0f};
        }
        Vec3 c = u.cross(v);
        return Quat{c.x, c.y, c.z, 1.0f + d}.normalized();
    }

    // Fast quaternion-vector rotation: v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
    Vec3 rotate(const Vec3& v) const {
        Vec3 qv{x, y, z};
        Vec3 t = qv.cross(v) * 2.0f;
        return v + t * w + qv.cross(t);
    }

    Vec3 inv_rotate(const Vec3& v) const {
        return conjugate().rotate(v);
    }

    static Quat nlerp(const Quat& a, const Quat& b, float t) {
        float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        float s = (d < 0.0f) ? -1.0f : 1.0f;
        Quat q{
            a.x + (s * b.x - a.x) * t,
            a.y + (s * b.y - a.y) * t,
            a.z + (s * b.z - a.z) * t,
            a.w + (s * b.w - a.w) * t
        };
        return q.normalized();
    }
};

struct AABB {
    Vec3 min_pt{1e30f, 1e30f, 1e30f};
    Vec3 max_pt{-1e30f, -1e30f, -1e30f};

    void reset() {
        min_pt = {1e30f, 1e30f, 1e30f};
        max_pt = {-1e30f, -1e30f, -1e30f};
    }

    void expand(const Vec3& p) {
        min_pt.x = std::min(min_pt.x, p.x);
        min_pt.y = std::min(min_pt.y, p.y);
        min_pt.z = std::min(min_pt.z, p.z);
        max_pt.x = std::max(max_pt.x, p.x);
        max_pt.y = std::max(max_pt.y, p.y);
        max_pt.z = std::max(max_pt.z, p.z);
    }

    bool valid() const { return min_pt.x <= max_pt.x; }
};

// -----------------------------------------------------------------------------
// Steam Deck minspec performance profiles
// Steam Deck: AMD Zen 2 (4C/8T) + RDNA 2 (8 CU), 16 GB LPDDR5, 1280x800 @ 60/90Hz
// -----------------------------------------------------------------------------
enum class PerformanceTier : uint8_t {
    STEAM_DECK_60FPS = 0, // Balanced 60 Hz minspec (<= 3.5 ms total physics budget)
    STEAM_DECK_90FPS = 1, // Steam Deck OLED 90 Hz (<= 2.2 ms total physics budget)
    DESKTOP_HIGH     = 2  // High-density desktop preset
};

enum class DestructionQualityTier : uint8_t {
    LOW_END    = 0, // Low-end PC / Steam Deck 90Hz: coarser Voronoi, flat caps, no hinges/static-crush, aggressive visual spillover
    BALANCED   = 1, // Steam Deck 60 FPS: rough interiors, XPBD hinges, dynamic-static crushing, walkable rubble, rebar
    HIGH_ULTRA = 2  // Desktop High: dense Voronoi, full hinges, crushing, walkable rubble, rebar, 4k GPU debris
};

struct DestructionQualitySettings {
    DestructionQualityTier tier = DestructionQualityTier::BALANCED;
    float voronoi_detail_scale = 0.85f;         // Scales chunk counts in procedural/imported Voronoi fracture
    bool displace_interior_faces = true;        // Subdivide + FBM-displace interior fracture faces for jagged rock/wood
    bool enable_hinge_joints = true;            // Compliant breakable XPBD structural hinges for tipping/sagging
    bool enable_dynamic_static_crushing = true; // Falling roofs crush intact lower floors/walls via SAT
    bool enable_walkable_rubble_colliders = true; // Bake settled heavy rubble into PhysicsServer3D static cover
    bool enable_rebar_spawning = true;
    bool use_convex_physics_shapes = true;        // Tight Voronoi convex hulls in PhysicsServer3D (boxes on LOW_END)
    uint32_t max_kinematic_physics_bodies = 16;   // Active falling islands mirrored into PhysicsServer3D for players/enemies
    uint32_t equilibrium_iterations = 18;
    uint32_t max_active_physical_islands = 88;
    uint32_t max_visual_debris = 2048;

    static DestructionQualitySettings from_tier(DestructionQualityTier q) {
        DestructionQualitySettings s;
        s.tier = q;
        switch (q) {
            case DestructionQualityTier::LOW_END:
                s.voronoi_detail_scale = 0.55f;
                s.displace_interior_faces = false;
                s.enable_hinge_joints = false;
                s.enable_dynamic_static_crushing = false;
                s.enable_walkable_rubble_colliders = false;
                s.enable_rebar_spawning = false;
                s.use_convex_physics_shapes = false;
                s.max_kinematic_physics_bodies = 4;
                s.equilibrium_iterations = 10;
                s.max_active_physical_islands = 40;
                s.max_visual_debris = 768;
                break;
            case DestructionQualityTier::BALANCED:
                s.voronoi_detail_scale = 0.85f;
                s.displace_interior_faces = true;
                s.enable_hinge_joints = true;
                s.enable_dynamic_static_crushing = true;
                s.enable_walkable_rubble_colliders = true;
                s.enable_rebar_spawning = true;
                s.use_convex_physics_shapes = true;
                s.max_kinematic_physics_bodies = 16;
                s.equilibrium_iterations = 18;
                s.max_active_physical_islands = 88;
                s.max_visual_debris = 2048;
                break;
            case DestructionQualityTier::HIGH_ULTRA:
                s.voronoi_detail_scale = 1.15f;
                s.displace_interior_faces = true;
                s.enable_hinge_joints = true;
                s.enable_dynamic_static_crushing = true;
                s.enable_walkable_rubble_colliders = true;
                s.enable_rebar_spawning = true;
                s.use_convex_physics_shapes = true;
                s.max_kinematic_physics_bodies = 32;
                s.equilibrium_iterations = 24;
                s.max_active_physical_islands = 192;
                s.max_visual_debris = 4096;
                break;
        }
        return s;
    }
};

struct PerformanceProfile {
    PerformanceTier tier = PerformanceTier::STEAM_DECK_60FPS;
    uint32_t max_worker_threads = 6;       // Leave 2 threads for Godot main + render/audio on 8T Zen 2
    uint32_t cloth_substeps = 6;           // Macklin et al. 2019 small-step XPBD
    uint32_t cloth_iterations = 1;
    uint32_t rope_substeps = 8;
    uint32_t fluid_substeps = 2;
    uint32_t fluid_iterations = 3;
    uint32_t max_gpu_fluid_particles = 16384;
    uint32_t max_cpu_fluid_particles = 2048; // Verified <= 3.5 ms on Steam Deck Zen 2 CPU fallback
    uint32_t max_gpu_cloth_resolution = 128; // 128x128 = 16,384 verts on RDNA 2
    uint32_t max_cpu_cloth_resolution = 48;  // 48x48 = 2,304 verts on Zen 2 CPU
    uint32_t max_active_destruction_islands = 88; // Layer 1 physical rigid islands cap
    uint32_t max_visual_debris = 2048;            // Layer 2 GPU/CPU ballistic visual debris pool
    DestructionQualitySettings destruction_quality = DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED);
    bool enable_self_collision = false;
    float target_frame_budget_ms = 3.5f;

    static PerformanceProfile from_tier(PerformanceTier t) {
        PerformanceProfile p;
        p.tier = t;
        switch (t) {
            case PerformanceTier::STEAM_DECK_60FPS:
                p.max_worker_threads = 6;
                p.cloth_substeps = 6;
                p.cloth_iterations = 1;
                p.rope_substeps = 8;
                p.fluid_substeps = 2;
                p.fluid_iterations = 3;
                p.max_gpu_fluid_particles = 16384;
                p.max_cpu_fluid_particles = 2048;
                p.max_gpu_cloth_resolution = 128;
                p.max_cpu_cloth_resolution = 48;
                p.destruction_quality = DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED);
                p.max_active_destruction_islands = p.destruction_quality.max_active_physical_islands;
                p.max_visual_debris = p.destruction_quality.max_visual_debris;
                p.enable_self_collision = false;
                p.target_frame_budget_ms = 3.5f;
                break;
            case PerformanceTier::STEAM_DECK_90FPS:
                p.max_worker_threads = 6;
                p.cloth_substeps = 4;
                p.cloth_iterations = 1;
                p.rope_substeps = 6;
                p.fluid_substeps = 2;
                p.fluid_iterations = 2;
                p.max_gpu_fluid_particles = 8192;
                p.max_cpu_fluid_particles = 1024;
                p.max_gpu_cloth_resolution = 96;
                p.max_cpu_cloth_resolution = 36;
                p.destruction_quality = DestructionQualitySettings::from_tier(DestructionQualityTier::LOW_END);
                p.max_active_destruction_islands = p.destruction_quality.max_active_physical_islands;
                p.max_visual_debris = p.destruction_quality.max_visual_debris;
                p.enable_self_collision = false;
                p.target_frame_budget_ms = 2.2f;
                break;
            case PerformanceTier::DESKTOP_HIGH:
                p.max_worker_threads = 12;
                p.cloth_substeps = 8;
                p.cloth_iterations = 2;
                p.rope_substeps = 10;
                p.fluid_substeps = 3;
                p.fluid_iterations = 4;
                p.max_gpu_fluid_particles = 65536;
                p.max_cpu_fluid_particles = 8192;
                p.max_gpu_cloth_resolution = 256;
                p.max_cpu_cloth_resolution = 80;
                p.destruction_quality = DestructionQualitySettings::from_tier(DestructionQualityTier::HIGH_ULTRA);
                p.max_active_destruction_islands = p.destruction_quality.max_active_physical_islands;
                p.max_visual_debris = p.destruction_quality.max_visual_debris;
                p.enable_self_collision = true;
                p.target_frame_budget_ms = 5.0f;
                break;
        }
        return p;
    }
};

// -----------------------------------------------------------------------------
// Analytical world colliders with OBB orientation, substep continuous interpolation,
// and optional two-way RigidBody3D impulse feedback!
// -----------------------------------------------------------------------------
enum class ColliderType : uint32_t {
    PLANE     = 0,
    SPHERE    = 1,
    CAPSULE   = 2,
    BOX       = 3, // Full Oriented Bounding Box (OBB) using `rot` quaternion!
    ELLIPSOID = 4  // Oriented Ellipsoid: center=pos_a, radii=pos_b, orientation=rot!
};

// Compact 48-byte GPU layout (3 x vec4) uploaded directly to Vulkan compute shaders
struct alignas(16) GPUCollider {
    uint32_t type = 1;
    float friction = 0.25f;
    float restitution = 0.05f;
    float radius = 0.5f;
    Vec3 pos_a{0, 0, 0};
    float pad0 = 0.0f;
    Vec3 pos_b{0, 1, 0};
    float pad1 = 0.0f;
};

struct alignas(16) Collider {
    ColliderType type = ColliderType::SPHERE;
    float friction = 0.25f;
    float restitution = 0.05f;
    float radius = 0.5f;         // Sphere/Capsule radius, or Plane offset d (n.p = d)

    Vec3 pos_a{0, 0, 0};         // Center (Sphere/OBB), Point A (Capsule), Normal (Plane)
    Vec3 pos_b{0, 1, 0};         // Point B (Capsule), Half-extents (OBB)
    Quat rot{0, 0, 0, 1};        // OBB orientation quaternion

    // Previous-frame pose for continuous substep interpolation (prevents fast-motion tunneling!)
    Vec3 prev_pos_a{0, 0, 0};
    Vec3 prev_pos_b{0, 1, 0};
    Quat prev_rot{0, 0, 0, 1};
    bool has_prev_pose = false;

    // Linear velocity & two-way RigidBody3D coupling metadata
    Vec3 velocity{0, 0, 0};
    uint64_t body_instance_id = 0; // Non-zero when synced from a dynamic RigidBody3D
    uint64_t source_node_id = 0;   // Non-zero for transient colliders exported by an XPBD node (prevents self-collision!)
    float feedback_scale = 0.35f;  // Scales two-way reaction impulse for stability
    float strength = 1.0f;         // [0..1] push-out strength (0 = ignored, 1 = full push, allows smooth fade-in!)

    GPUCollider to_gpu() const {
        GPUCollider g;
        g.type = static_cast<uint32_t>(type);
        g.friction = friction;
        g.restitution = restitution;
        g.radius = radius;
        g.pos_a = pos_a;
        g.pos_b = pos_b;
        return g;
    }

    Collider interpolated(float t) const {
        if (!has_prev_pose) return *this;
        Collider c = *this;
        c.pos_a = lerp_vec3(prev_pos_a, pos_a, t);
        c.pos_b = lerp_vec3(prev_pos_b, pos_b, t);
        if (type == ColliderType::PLANE) {
            c.pos_a = c.pos_a.normalized();
        } else if (type == ColliderType::BOX || type == ColliderType::ELLIPSOID) {
            c.rot = Quat::nlerp(prev_rot, rot, t);
        }
        return c;
    }
};

// Two-way impulse emitted when XPBD particles collide with a dynamic RigidBody3D collider
struct ColliderImpulseFeedback {
    uint64_t body_instance_id = 0;
    Vec3 impulse{0, 0, 0};
    Vec3 local_point{0, 0, 0};
    uint32_t hit_count = 0;
};

// -----------------------------------------------------------------------------
// Fast, read-only 2D Terrain Heightfield for Sloped / Mountain Collisions
//
// Evaluated with exact two-triangle cell interpolation (matching Godot's
// HeightMapShape3D triangulation) and analytic surface normals so angular
// Voronoi rubble & debris genuinely tumble and roll down steep hillsides.
// Lock-free and 100% thread-safe during parallel multi-structure stepping.
// -----------------------------------------------------------------------------
struct TerrainHeightfield {
    uint32_t width = 0;          // Sample columns along +X (>= 2)
    uint32_t depth = 0;          // Sample rows along +Z (>= 2)
    float origin_x = 0.0f;       // Local X coordinate of sample (0, 0)
    float origin_z = 0.0f;       // Local Z coordinate of sample (0, 0)
    float cell_size_x = 1.0f;    // Spacing between adjacent X samples (> 0)
    float cell_size_z = 1.0f;    // Spacing between adjacent Z samples (> 0)
    float friction = 0.72f;
    float restitution = 0.08f;
    std::vector<float> heights;  // Row-major [iz * width + ix]

    bool valid() const {
        return width >= 2u && depth >= 2u &&
               cell_size_x > 1e-5f && cell_size_z > 1e-5f &&
               heights.size() == static_cast<size_t>(width) * static_cast<size_t>(depth);
    }

    void clear() {
        width = 0;
        depth = 0;
        heights.clear();
    }

    // Exact two-triangle terrain height & outward unit surface normal at (x, z).
    // Returns false if invalid or outside bounds when clamp_edges == false.
    bool sample(float x, float z, float& out_height, Vec3& out_normal, bool clamp_edges = true) const {
        if (!valid()) return false;

        const float max_fx = static_cast<float>(width - 1u);
        const float max_fz = static_cast<float>(depth - 1u);
        float fx = (x - origin_x) / cell_size_x;
        float fz = (z - origin_z) / cell_size_z;

        const bool outside = (fx < 0.0f || fz < 0.0f || fx > max_fx || fz > max_fz);
        if (outside && !clamp_edges) return false;

        fx = std::clamp(fx, 0.0f, max_fx);
        fz = std::clamp(fz, 0.0f, max_fz);

        const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(fx)), width - 2u);
        const uint32_t iz = std::min(static_cast<uint32_t>(std::floor(fz)), depth - 2u);
        const float u = std::clamp(fx - static_cast<float>(ix), 0.0f, 1.0f);
        const float v = std::clamp(fz - static_cast<float>(iz), 0.0f, 1.0f);

        const size_t row0 = static_cast<size_t>(iz) * static_cast<size_t>(width);
        const size_t row1 = row0 + static_cast<size_t>(width);
        const float h00 = heights[row0 + ix];
        const float h10 = heights[row0 + ix + 1u];
        const float h01 = heights[row1 + ix];
        const float h11 = heights[row1 + ix + 1u];

        float dh_x = 0.0f;
        float dh_z = 0.0f;
        if (u + v <= 1.0f) {
            out_height = h00 + u * (h10 - h00) + v * (h01 - h00);
            dh_x = h10 - h00;
            dh_z = h01 - h00;
        } else {
            const float u1 = 1.0f - u;
            const float v1 = 1.0f - v;
            out_height = h11 + u1 * (h01 - h11) + v1 * (h10 - h11);
            dh_x = h11 - h01;
            dh_z = h11 - h10;
        }

        if (!std::isfinite(out_height)) return false;

        if (outside) {
            // Smooth flat shelf outside sampled footprint to avoid runaway edge normals
            out_normal = {0.0f, 1.0f, 0.0f};
        } else {
            out_normal = Vec3{
                -cell_size_z * dh_x,
                cell_size_x * cell_size_z,
                -cell_size_x * dh_z
            }.normalized();
        }
        return true;
    }

    // Convenience helper: samples heightfield when valid, otherwise returns flat fallback_y.
    void sample_or_flat(float x, float z, float fallback_y, float& out_height, Vec3& out_normal) const {
        if (!sample(x, z, out_height, out_normal, true)) {
            out_height = fallback_y;
            out_normal = {0.0f, 1.0f, 0.0f};
        }
    }
};

// -----------------------------------------------------------------------------
// Structure-of-Arrays (SoA) Particle Storage for SIMD & Cache Locality
// -----------------------------------------------------------------------------
struct ParticleSystemSoA {
    uint32_t count = 0;
    uint32_t capacity = 0;

    AlignedVector<float> pos_x, pos_y, pos_z;
    AlignedVector<float> prev_x, prev_y, prev_z;
    AlignedVector<float> vel_x, vel_y, vel_z;
    AlignedVector<float> inv_mass;
    AlignedVector<float> rest_x, rest_y, rest_z;

    void reserve(uint32_t cap) {
        capacity = cap;
        pos_x.reserve(cap); pos_y.reserve(cap); pos_z.reserve(cap);
        prev_x.reserve(cap); prev_y.reserve(cap); prev_z.reserve(cap);
        vel_x.reserve(cap); vel_y.reserve(cap); vel_z.reserve(cap);
        inv_mass.reserve(cap);
        rest_x.reserve(cap); rest_y.reserve(cap); rest_z.reserve(cap);
    }

    void resize(uint32_t n) {
        count = n;
        if (n > capacity) capacity = n;
        pos_x.resize(n, 0.0f); pos_y.resize(n, 0.0f); pos_z.resize(n, 0.0f);
        prev_x.resize(n, 0.0f); prev_y.resize(n, 0.0f); prev_z.resize(n, 0.0f);
        vel_x.resize(n, 0.0f); vel_y.resize(n, 0.0f); vel_z.resize(n, 0.0f);
        inv_mass.resize(n, 1.0f);
        rest_x.resize(n, 0.0f); rest_y.resize(n, 0.0f); rest_z.resize(n, 0.0f);
    }

    void clear() {
        count = 0;
        pos_x.clear(); pos_y.clear(); pos_z.clear();
        prev_x.clear(); prev_y.clear(); prev_z.clear();
        vel_x.clear(); vel_y.clear(); vel_z.clear();
        inv_mass.clear();
        rest_x.clear(); rest_y.clear(); rest_z.clear();
    }

    uint32_t add_particle(const Vec3& pos, float inv_m, const Vec3& vel = {0, 0, 0}) {
        uint32_t idx = count++;
        if (count > capacity) capacity = count;
        pos_x.push_back(pos.x); pos_y.push_back(pos.y); pos_z.push_back(pos.z);
        prev_x.push_back(pos.x); prev_y.push_back(pos.y); prev_z.push_back(pos.z);
        vel_x.push_back(vel.x); vel_y.push_back(vel.y); vel_z.push_back(vel.z);
        inv_mass.push_back(inv_m);
        rest_x.push_back(pos.x); rest_y.push_back(pos.y); rest_z.push_back(pos.z);
        return idx;
    }

    inline Vec3 get_pos(uint32_t i) const { return {pos_x[i], pos_y[i], pos_z[i]}; }
    inline Vec3 get_prev(uint32_t i) const { return {prev_x[i], prev_y[i], prev_z[i]}; }
    inline Vec3 get_vel(uint32_t i) const { return {vel_x[i], vel_y[i], vel_z[i]}; }

    inline void set_pos(uint32_t i, const Vec3& p) { pos_x[i] = p.x; pos_y[i] = p.y; pos_z[i] = p.z; }
    inline void set_prev(uint32_t i, const Vec3& p) { prev_x[i] = p.x; prev_y[i] = p.y; prev_z[i] = p.z; }
    inline void set_vel(uint32_t i, const Vec3& v) { vel_x[i] = v.x; vel_y[i] = v.y; vel_z[i] = v.z; }
};

// -----------------------------------------------------------------------------
// Constraint types
// -----------------------------------------------------------------------------
struct DistanceConstraint {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    float rest_length = 0.0f;
    float compliance = 0.0f;
    float lambda = 0.0f;
    float break_strain = 0.0f;
    uint8_t active = 1;
};

struct BendingConstraint {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    uint32_t i2 = 0;
    uint32_t i3 = 0;
    float rest_angle = 0.0f;
    float rest_distance = 0.0f;
    float compliance = 0.01f;
    float lambda = 0.0f;
    uint8_t active = 1;
};

struct VolumeConstraint {
    uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    float rest_volume = 0.0f;
    float compliance = 0.0005f;
    float lambda = 0.0f;
    uint8_t active = 1;
};

// Stable Neo-Hookean FEM tetrahedral constraint (Macklin & Müller 2021).
// Hydrostatic + deviatoric energy with exact zero-stress rest shift (gamma = 1 + mu/lambda),
// 100% inversion-safe even under complete 0-volume crushing, plus optional plastic denting.
struct NeoHookeanConstraint {
    uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    float inv_dm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // Column-major 3x3 D_m^{-1}
    float rest_volume = 0.0f;
    float lambda_compliance = 0.0f; // 1 / (lambda * V0)
    float mu_compliance = 0.0f;     // 1 / (mu * V0)
    float gamma = 1.0f;             // 1 + mu / lambda
    float lambda_h = 0.0f;
    float lambda_d = 0.0f;
    float plastic_yield = 0.0f;     // 0 = purely elastic; > 0 = deviatoric yield threshold
    float plastic_rate = 0.0f;      // Plastic flow rate (1/s)
    uint8_t active = 1;
};

struct PinConstraint {
    uint32_t particle = 0;
    Vec3 target{0, 0, 0};
    float compliance = 0.0f;
};

// Havok / Unreal Chaos-style per-vertex skinned cloth tether, backstop, hem rise cap,
// and standing rest-pose collider relief constraint.
// Limits maximum deviation from an animated Skeleton3D pose while pushing cloth forward
// off a virtual backstop sphere behind the skinned surface so limbs never clip through clothes.
struct SkinnedTetherConstraint {
    uint32_t particle = 0;
    Vec3 target_pos{0, 0, 0};
    Vec3 prev_target_pos{0, 0, 0};
    Vec3 target_normal{0, 0, 1};
    float max_distance = -1.0f;           // 0 = hard pin to bone, > 0 = max tether sphere radius, < 0 = free
    float backstop_radius = 0.0f;         // > 0 activates backstop sphere behind skinned surface
    float backstop_offset = 0.04f;        // Distance behind skinned surface before backstop begins
    float max_rise_height = -1.0f;        // >= 0 caps upward rise (p - target).dot(up) <= max_rise_height; < 0 disabled
    float rest_collider_clearance = 0.0f; // >= 0 discounts rest-pose collider overlap so standing pose stays clean
    bool has_prev = false;
};

// Compact 4-bone linear-blend skinning weights per welded physics particle
struct SkinWeight4 {
    uint16_t bone[4] = {0, 0, 0, 0};
    float weight[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool valid = false;
};

struct ColorBatch {
    uint32_t offset = 0;
    uint32_t count = 0;
};

struct SolverStats {
    double predict_ms = 0.0;
    double constraints_ms = 0.0;
    double collision_ms = 0.0;
    double integrate_ms = 0.0;
    double total_ms = 0.0;
    uint32_t active_particles = 0;
    uint32_t active_constraints = 0;
    uint32_t broken_constraints = 0;
    uint32_t worker_threads = 1;
    uint32_t sanitized_nan_count = 0;
};

} // namespace xpbd
