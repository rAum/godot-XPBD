#include "core/debris_pool.hpp"
#include "core/job_system.hpp"
#include "core/mesh_generators.hpp"
#include "core/pbf_fluid_solver.hpp"
#include "core/structural_destruction.hpp"
#include "core/vertex_packer.hpp"
#include "core/xpbd_solver.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace xpbd;
using Clock = std::chrono::steady_clock;

static double bench_cloth(JobSystem& jobs, uint32_t cols, uint32_t rows, uint32_t substeps, int frames) {
    XPBDSolver solver(&jobs);
    solver.config().substeps = substeps;
    solver.config().iterations = 1;
    solver.config().wind_velocity = {3.5f, 0.2f, 1.2f};
    solver.config().wind_drag = 0.025f;

    build_cloth_grid(solver, cols, rows, 3.0f, 2.2f, {0, 3.0f, 0}, true, true, false, 0.0001f, 0.02f);

    Collider sphere;
    sphere.type = ColliderType::SPHERE;
    sphere.pos_a = {0, 1.5f, 0.3f};
    sphere.radius = 0.65f;
    solver.set_colliders({sphere});

    AlignedVector<float> nx, ny, nz;
    MeshVertexLayout layout;
    layout.vertex_count = cols * rows;
    layout.vertex_stride = 12;
    layout.normal_tangent_stride = 4;
    layout.pos_offset = 0;
    layout.normal_offset = layout.vertex_count * 12;
    layout.total_vertex_bytes = layout.vertex_count * 16;
    std::vector<uint8_t> vb(layout.total_vertex_bytes);

    // Warmup
    for (int i = 0; i < 10; ++i) solver.step(1.0f / 60.0f);

    auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        solver.step(1.0f / 60.0f);
        compute_smooth_normals(solver.particles(), solver.triangles(), solver.triangle_active(), nx, ny, nz, &jobs);
        pack_rendering_server_vertex_buffer(solver.particles(), nx, ny, nz, layout, vb.data(), &jobs);
    }
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return total_ms / frames;
}

static double bench_destructible(JobSystem& jobs, uint32_t sub, int frames) {
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().iterations = 2;
    solver.config().enable_tearing = true;

    build_destructible_tet_box(solver, sub, sub, sub, {0, 1.5f, 0}, {1.2f, 1.2f, 1.2f}, 0.0008f, 0.0004f, 0.35f);
    Collider floor_plane;
    floor_plane.type = ColliderType::PLANE;
    floor_plane.pos_a = {0, 1, 0};
    floor_plane.radius = 0.0f;
    solver.set_colliders({floor_plane});

    for (int i = 0; i < 5; ++i) solver.step(1.0f / 60.0f);

    auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        solver.step(1.0f / 60.0f);
    }
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return total_ms / frames;
}

static double bench_cpu_fluid(JobSystem& jobs, uint32_t nx, uint32_t ny, uint32_t nz, int frames) {
    PBFFluidSolver fluid(&jobs);
    fluid.config().substeps = 2;
    fluid.config().solver_iterations = 3;
    fluid.config().smoothing_radius = 0.14f;
    fluid.config().bounds_min = {-1.5f, 0.0f, -1.0f};
    fluid.config().bounds_max = {1.5f, 2.5f, 1.0f};
    fluid.init_dam_break(nx, ny, nz, {-1.3f, 0.1f, -0.6f}, 0.075f);

    std::vector<float> mm(fluid.particles().count * 16);
    for (int i = 0; i < 5; ++i) fluid.step(1.0f / 60.0f);

    auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        fluid.step(1.0f / 60.0f);
        fluid.pack_multimesh_buffer(mm.data(), 0.04f, true);
    }
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return total_ms / frames;
}

struct BuildingBenchResult {
    double ms_per_frame = 0.0;
    size_t chunks = 0;
    size_t triangles = 0;
};

static BuildingBenchResult bench_structural_building_collapse(
    JobSystem& jobs,
    DestructionQualityTier tier,
    int frames
) {
    StructuralDestructionSolver solver(&jobs);
    solver.config().apply_quality(DestructionQualitySettings::from_tier(tier));
    solver.build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);

    std::vector<PackedChunkVertex> ov, gv;
    std::vector<uint32_t> oi, gi;
    solver.build_unified_chunk_mesh_split(ov, oi, gv, gi);

    // Blast 3 ground columns so the building actively collapses during benchmark
    solver.apply_blast({-2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
    solver.apply_blast({ 2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
    solver.apply_blast({-2.36f, 1.1f,  1.96f}, 1.75f, 7.2f, 2.8f);

    std::vector<float> palette(solver.chunks().size() * 16u, 0.0f);
    std::vector<DebrisSpawnRequest> scratch;
    auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        solver.step(1.0f / 60.0f);
        solver.drain_debris_requests(scratch);
        scratch.clear();
        solver.pack_transform_palette_rgba32f(palette.data());
    }
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return {total_ms / frames, solver.chunks().size(), (oi.size() + gi.size()) / 3u};
}

static std::pair<double, double> bench_24_buildings_simultaneous_collapse(
    JobSystem& jobs,
    int frames
) {
    constexpr size_t kBuildings = 24;
    auto run_set = [&](JobSystem* pool) -> double {
        std::vector<std::unique_ptr<StructuralDestructionSolver>> solvers;
        std::vector<StructuralDestructionSolver*> ptrs(kBuildings);
        solvers.reserve(kBuildings);
        auto q = DestructionQualitySettings::from_tier(DestructionQualityTier::BALANCED);
        for (size_t i = 0; i < kBuildings; ++i) {
            auto s = std::make_unique<StructuralDestructionSolver>(pool);
            s->config().apply_quality(q);
            s->build_multi_story_building({0, 0, 0}, 2, 5.2f, 4.4f, 2.4f);
            s->apply_blast({-2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
            s->apply_blast({ 2.36f, 1.1f, -1.96f}, 1.75f, 7.2f, 2.8f);
            s->apply_blast({-2.36f, 1.1f,  1.96f}, 1.75f, 7.2f, 2.8f);
            ptrs[i] = s.get();
            solvers.push_back(std::move(s));
        }
        auto t0 = Clock::now();
        for (int f = 0; f < frames; ++f) {
            StructuralDestructionSolver::step_batch(pool, ptrs.data(), kBuildings, 1.0f / 60.0f, 4u);
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / frames;
    };

    double serial_ms = run_set(nullptr);
    double parallel_ms = run_set(&jobs);
    return {serial_ms, parallel_ms};
}

static double bench_visual_debris_pool(JobSystem& jobs, uint32_t count, int frames) {
    DebrisPoolSolver pool(&jobs);
    pool.init(count);
    for (uint32_t i = 0; i < count; ++i) {
        DebrisSpawnRequest req;
        req.pos = {static_cast<float>(i % 32) * 0.2f - 3.2f, 1.2f + static_cast<float>(i % 16) * 0.15f, static_cast<float>((i / 32) % 32) * 0.2f - 3.2f};
        req.vel = {2.0f, 3.5f, -1.5f};
        req.ang_vel = {8.0f, -6.0f, 5.0f};
        req.scale = {0.09f, 0.06f, 0.14f};
        req.lifetime = 8.0f;
        pool.spawn(req);
    }
    std::vector<float> mm(count * 16u, 0.0f);
    auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        pool.step(1.0f / 60.0f);
        pool.pack_multimesh_buffer(mm.data(), true);
    }
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return total_ms / frames;
}

int main() {
    auto profile = PerformanceProfile::from_tier(PerformanceTier::STEAM_DECK_60FPS);
    uint32_t threads = JobSystem::recommended_steamdeck_threads(profile.max_worker_threads);
    JobSystem jobs(threads);

    std::printf("===================================================================\n");
    std::printf(" XPBD Physics Benchmark (Steam Deck 60 FPS Minspec Profile)\n");
    std::printf(" Worker Threads: %u (Budget Target: <= %.2f ms/frame)\n", threads, profile.target_frame_budget_ms);
    std::printf("===================================================================\n");

    double cloth32 = bench_cloth(jobs, 32, 32, 6, 120);
    std::printf(" CPU Cloth 32x32 (1,024 verts, 6 substeps + normals + RS pack): %.3f ms/frame\n", cloth32);

    double cloth48 = bench_cloth(jobs, 48, 48, 6, 120);
    std::printf(" CPU Cloth 48x48 (2,304 verts, 6 substeps + normals + RS pack): %.3f ms/frame\n", cloth48);

    double dest5 = bench_destructible(jobs, 5, 120);
    std::printf(" CPU Destructible Tet Box 5x5x5 (216 verts, 625 tets, 6 sub):   %.3f ms/frame\n", dest5);

    double fluid2k = bench_cpu_fluid(jobs, 16, 8, 16, 60);
    std::printf(" CPU PBF Fluid Fallback (2,048 particles, 2 sub x 3 iters):     %.3f ms/frame\n", fluid2k);

    double fluid4k = bench_cpu_fluid(jobs, 16, 16, 16, 40);
    std::printf(" CPU PBF Fluid Fallback (4,096 particles, 2 sub x 3 iters):     %.3f ms/frame\n", fluid4k);

    auto bldg_low  = bench_structural_building_collapse(jobs, DestructionQualityTier::LOW_END, 120);
    std::printf(" CPU Building Collapse [LOW_END    %3zu cells, %5zu tris]:     %.3f ms/frame\n",
                bldg_low.chunks, bldg_low.triangles, bldg_low.ms_per_frame);

    auto bldg_med  = bench_structural_building_collapse(jobs, DestructionQualityTier::BALANCED, 120);
    std::printf(" CPU Building Collapse [BALANCED   %3zu cells, %5zu tris]:     %.3f ms/frame\n",
                bldg_med.chunks, bldg_med.triangles, bldg_med.ms_per_frame);

    auto bldg_high = bench_structural_building_collapse(jobs, DestructionQualityTier::HIGH_ULTRA, 120);
    std::printf(" CPU Building Collapse [HIGH_ULTRA %3zu cells, %5zu tris]:     %.3f ms/frame\n",
                bldg_high.chunks, bldg_high.triangles, bldg_high.ms_per_frame);

    auto [bldg24_ser, bldg24_par] = bench_24_buildings_simultaneous_collapse(jobs, 60);
    std::printf(" CPU 24 Buildings Simultaneous Collapse (Serial -> %uT JobSys): %.3f -> %.3f ms/frame (%.2fx)\n",
                threads, bldg24_ser, bldg24_par, bldg24_ser / std::max(0.001, bldg24_par));

    double debris2k = bench_visual_debris_pool(jobs, 2048, 120);
    std::printf(" CPU Visual Debris Pool Fallback (2,048 3D spinning + MM pack): %.3f ms/frame\n", debris2k);

    std::printf("-------------------------------------------------------------------\n");
    std::printf(" Note: On Steam Deck Vulkan (Forward+/Mobile), High-Res Cloth (128x128)\n");
    std::printf("       and Fluid (16,384 particles) execute via RD GPU Compute with\n");
    std::printf("       zero CPU readback (Texture2DRD + MultiMesh RD buffer).\n");
    std::printf("===================================================================\n");
    return 0;
}
