#include "core/job_system.hpp"
#include "core/mesh_generators.hpp"
#include "core/pbf_fluid_solver.hpp"
#include "core/vertex_packer.hpp"
#include "core/xpbd_solver.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace xpbd;
using Clock = std::chrono::steady_clock;

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_failures++;                                                           \
        }                                                                           \
    } while (0)

// 1. Test Arbitrary ArrayMesh Import + UV-Seam Welding + Mapped RenderingServer Packing
static void test_arbitrary_array_mesh_uv_welding() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);

    // Create a 2-panel cape with an intentional duplicated UV seam down the middle column!
    const uint32_t cols = 10;
    const uint32_t rows = 12;
    std::vector<Vec3> render_verts;
    std::vector<float> pin_weights;
    std::vector<uint32_t> indices;

    // Duplicate column 5 to simulate a UV seam split in an imported GLTF mesh
    for (uint32_t panel = 0; panel < 2; ++panel) {
        uint32_t c_start = (panel == 0) ? 0 : 5;
        uint32_t c_end   = (panel == 0) ? 6 : cols;
        uint32_t pcols   = c_end - c_start;
        uint32_t base    = static_cast<uint32_t>(render_verts.size());

        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = c_start; c < c_end; ++c) {
                float u = static_cast<float>(c) / static_cast<float>(cols - 1);
                float v = static_cast<float>(r) / static_cast<float>(rows - 1);
                render_verts.push_back({(u - 0.5f) * 1.2f, 2.0f - v * 1.4f, 0.0f});
                pin_weights.push_back(r == 0 ? 1.0f : 0.0f);
            }
        }
        for (uint32_t r = 0; r < rows - 1; ++r) {
            for (uint32_t lc = 0; lc < pcols - 1; ++lc) {
                uint32_t i00 = base + r * pcols + lc;
                uint32_t i10 = i00 + 1;
                uint32_t i01 = base + (r + 1) * pcols + lc;
                uint32_t i11 = i01 + 1;
                indices.push_back(i00); indices.push_back(i10); indices.push_back(i01);
                indices.push_back(i10); indices.push_back(i11); indices.push_back(i01);
            }
        }
    }

    const uint32_t un_welded = static_cast<uint32_t>(render_verts.size());
    EXPECT_TRUE(un_welded == cols * rows + rows, "Test mesh has duplicated UV seam vertices");

    ImportedMeshResult res = import_arbitrary_cloth_mesh(
        solver, render_verts.data(), un_welded, indices.data(),
        static_cast<uint32_t>(indices.size()), pin_weights.data(), 0.05f, 0.0001f, 0.02f
    );

    EXPECT_TRUE(res.welded_particle_count == cols * rows, "UV seam vertices welded cleanly into unique particles");
    EXPECT_TRUE(res.pinned_particle_count == cols, "Vertex-color Red pinned exact shoulder row");
    EXPECT_TRUE(res.bending_edge_count > 100, "Shared interior edges extracted bending constraints across seam");

    solver.config().wind_velocity = {2.5f, 0.0f, 3.0f};
    for (int f = 0; f < 60; ++f) solver.step(1.0f / 60.0f);

    // Pack mapped vertex buffer and verify duplicated seam render vertices receive identical positions
    AlignedVector<float> nx, ny, nz;
    compute_smooth_normals(solver.particles(), solver.triangles(), solver.triangle_active(), nx, ny, nz, &jobs);

    MeshVertexLayout layout;
    layout.vertex_count = un_welded;
    layout.vertex_stride = 12;
    layout.normal_tangent_stride = 4;
    layout.pos_offset = 0;
    layout.normal_offset = un_welded * 12;
    layout.total_vertex_bytes = un_welded * 16;
    std::vector<uint8_t> vb(layout.total_vertex_bytes, 0);

    pack_rendering_server_vertex_buffer_mapped(
        solver.particles(), nx, ny, nz, res.render_to_particle, layout, vb.data(), &jobs
    );

    // Compare seam vertex at row 6 on panel 0 (idx = 6*6 + 5) vs panel 1 (idx = 6*12 + 6*5 + 0)
    uint32_t seam_a = 6 * 6 + 5;
    uint32_t seam_b = 6 * rows + 6 * 5;
    float pa[3], pb[3];
    std::memcpy(pa, vb.data() + seam_a * 12, 12);
    std::memcpy(pb, vb.data() + seam_b * 12, 12);
    float seam_gap = Vec3{pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]}.length();
    EXPECT_TRUE(seam_gap < 1e-6f, "Split UV seam stays 100% watertight after simulation");

    std::printf("[PASS] test_arbitrary_array_mesh_uv_welding (render=%u -> welded=%u, bend_edges=%u, seam_gap=%.1e)\n",
                un_welded, res.welded_particle_count, res.bending_edge_count, seam_gap);
}

// 2. Real-Game 10-Second Character Dash + Rotating OBB + Capsule Continuous Collision Soak Test
static void test_real_usecase_character_cape_dash_soak() {
    JobSystem jobs(6);
    XPBDSolver cape(&jobs);
    cape.config().substeps = 6;
    cape.config().iterations = 1;
    cape.config().constraint_damping = 0.06f;
    cape.config().interpolate_colliders = true;
    cape.config().particle_radius = 0.025f;
    cape.config().wind_velocity = {1.5f, 0.1f, 2.0f};

    const uint32_t cols = 16, rows = 20;
    build_cloth_grid(cape, cols, rows, 0.9f, 1.35f, {0.0f, 1.5f, 0.35f}, true, false, true, 0.0001f, 0.02f);

    // Record local pin offsets relative to hero origin
    std::vector<Vec3> pin_offsets;
    for (uint32_t c = 0; c < cols; ++c) {
        pin_offsets.push_back(cape.particles().get_pos(c) - Vec3{0.0f, 0.9f, 0.0f});
    }

    Collider floor_col;
    floor_col.type = ColliderType::PLANE;
    floor_col.pos_a = {0, 1, 0};
    floor_col.radius = 0.0f;

    Collider torso;
    torso.type = ColliderType::CAPSULE;
    torso.radius = 0.34f;
    torso.friction = 0.25f;

    Collider obb_shield;
    obb_shield.type = ColliderType::BOX;
    obb_shield.pos_b = {0.4f, 0.4f, 0.4f};
    obb_shield.body_instance_id = 424242ull; // Simulated dynamic RigidBody3D for two-way feedback!
    obb_shield.friction = 0.3f;

    Vec3 hero_pos{0.0f, 0.9f, 0.0f};
    double max_frame_ms = 0.0;
    double sum_frame_ms = 0.0;
    uint32_t two_way_events = 0;

    // 600 frames = 10 full seconds including 12 m/s sprints, sharp turns, and rotating OBB collision!
    for (int f = 0; f < 600; ++f) {
        float t = f / 60.0f;
        float speed = (f >= 120 && f < 240) ? 12.0f : 5.5f; // Dash burst!
        Vec3 prev_hero = hero_pos;
        hero_pos.x += std::cos(t * 1.3f) * speed * (1.0f / 60.0f);
        hero_pos.z += std::sin(t * 1.1f) * speed * (1.0f / 60.0f);

        // Update hero torso capsule with previous-frame pose for continuous substep interpolation
        torso.prev_pos_a = prev_hero - Vec3{0, 0.45f, 0};
        torso.prev_pos_b = prev_hero + Vec3{0, 0.45f, 0};
        torso.pos_a = hero_pos - Vec3{0, 0.45f, 0};
        torso.pos_b = hero_pos + Vec3{0, 0.45f, 0};
        torso.has_prev_pose = (f > 0);
        torso.velocity = (hero_pos - prev_hero) * 60.0f;

        // Rotating dynamic OBB colliding near hero path
        float ang = t * 2.5f;
        Quat prev_q = obb_shield.rot;
        obb_shield.prev_pos_a = obb_shield.pos_a;
        obb_shield.prev_rot = prev_q;
        obb_shield.pos_a = hero_pos + Vec3{0.0f, -0.15f, 0.65f};
        obb_shield.rot = Quat{0.0f, std::sin(ang * 0.5f), 0.0f, std::cos(ang * 0.5f)}.normalized();
        obb_shield.has_prev_pose = (f > 0);

        for (uint32_t c = 0; c < cols; ++c) {
            cape.update_pin_target(c, hero_pos + pin_offsets[c]);
        }

        cape.set_colliders({floor_col, torso, obb_shield});

        auto t0 = Clock::now();
        cape.step(1.0f / 60.0f);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        sum_frame_ms += ms;
        max_frame_ms = std::max(max_frame_ms, ms);

        for (const auto& fb : cape.collider_feedback()) {
            if (fb.body_instance_id == 424242ull && fb.hit_count > 0) {
                EXPECT_TRUE(fb.impulse.is_finite(), "Two-way OBB reaction impulse must be finite");
                two_way_events++;
            }
        }
    }

    // Verify zero NaNs, zero floor clipping, and cape stayed attached within physical reach of hero
    bool all_finite = true;
    bool no_floor_pen = true;
    float max_reach = 0.0f;
    for (uint32_t i = 0; i < cape.particles().count; ++i) {
        Vec3 p = cape.particles().get_pos(i);
        if (!p.is_finite()) all_finite = false;
        if (p.y < -0.02f) no_floor_pen = false;
        max_reach = std::max(max_reach, (p - hero_pos).length());
    }

    EXPECT_TRUE(all_finite, "600-frame 12 m/s dash cape soak produces zero NaNs");
    EXPECT_TRUE(no_floor_pen, "Cape never clips below floor across 600 frames");
    EXPECT_TRUE(max_reach < 2.6f, "Cape stays physically attached to hero without explosion");
    EXPECT_TRUE(two_way_events > 0, "Two-way OBB RigidBody3D collider received reaction impulses");
    EXPECT_TRUE(cape.stats().sanitized_nan_count == 0, "Zero NaN sanitizations needed during normal dash soak");

    std::printf("[PASS] test_real_usecase_character_cape_dash_soak (avg=%.3fms, max=%.3fms, reach=%.2fm, 2way_hits=%u)\n",
                sum_frame_ms / 600.0, max_frame_ms, max_reach, two_way_events);
}

// 3. Adversarial Numeric Stability Test (NaN injection, dt spikes, 500x blast, degenerate tris, crushed tets)
static void test_adversarial_numeric_stability() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().iterations = 2;
    solver.config().enable_tearing = true;

    build_destructible_tet_box(solver, 4, 4, 4, {0, 1.0f, 0}, {1.0f, 1.0f, 1.0f}, 0.0005f, 0.0002f, 0.5f);

    Collider floor_col;
    floor_col.type = ColliderType::PLANE;
    floor_col.pos_a = {0, 1, 0};
    floor_col.radius = 0.0f;
    solver.set_colliders({floor_col});

    // Inject extreme 500 m/s shock impulse + corrupted NaN particle + wild dt spikes!
    solver.apply_radial_impulse({0, 1.5f, 0}, 2.0f, 500.0f);
    solver.particles().pos_x[10] = std::numeric_limits<float>::quiet_NaN();

    const float wild_dts[] = {1.0f / 10.0f, 1.0f / 144.0f, 0.0f, -0.05f, 1.0f / 20.0f, 1.0f / 60.0f};
    for (int f = 0; f < 60; ++f) {
        solver.step(wild_dts[f % 6]);
    }

    bool all_finite = true;
    for (uint32_t i = 0; i < solver.particles().count; ++i) {
        Vec3 p = solver.particles().get_pos(i);
        Vec3 v = solver.particles().get_vel(i);
        if (!p.is_finite() || !v.is_finite()) all_finite = false;
    }
    EXPECT_TRUE(all_finite, "Solver recovers from injected NaN, 500x impulse, and dt spikes with 0 remaining NaNs");
    std::printf("[PASS] test_adversarial_numeric_stability (all %u particles finite after NaN + 500x blast + dt spikes)\n",
                solver.particles().count);
}

// 4. Bucket-Sorted PBF Fluid + Moving Rotating OBB Crate Soak Test
static void test_sorted_pbf_fluid_with_moving_obb() {
    JobSystem jobs(6);
    PBFFluidSolver fluid(&jobs);
    fluid.config().substeps = 2;
    fluid.config().solver_iterations = 3;
    fluid.config().smoothing_radius = 0.14f;
    fluid.config().bounds_min = {-1.4f, 0.0f, -1.0f};
    fluid.config().bounds_max = {1.4f, 2.2f, 1.0f};
    fluid.init_dam_break(16, 8, 16, {-1.2f, 0.1f, -0.6f}, 0.075f); // 2,048 particles (Steam Deck CPU cap)

    Collider crate;
    crate.type = ColliderType::BOX;
    crate.pos_a = {0.2f, 0.6f, 0.0f};
    crate.pos_b = {0.35f, 0.35f, 0.35f};

    double sum_ms = 0.0;
    for (int f = 0; f < 60; ++f) {
        float t = f / 60.0f;
        crate.prev_pos_a = crate.pos_a;
        crate.prev_rot = crate.rot;
        crate.pos_a = {0.2f + std::sin(t * 3.0f) * 0.5f, 0.35f, std::cos(t * 2.0f) * 0.3f};
        crate.rot = Quat{0.0f, std::sin(t), 0.0f, std::cos(t)}.normalized();
        crate.has_prev_pose = (f > 0);
        fluid.set_colliders({crate});

        fluid.step(1.0f / 60.0f);
        sum_ms += fluid.stats().total_ms;
    }

    bool all_ok = true;
    for (uint32_t i = 0; i < fluid.particles().count; ++i) {
        Vec3 p = fluid.particles().get_pos(i);
        if (!p.is_finite() || p.x < -1.41f || p.x > 1.41f || p.y < -0.01f || p.y > 2.21f) {
            all_ok = false;
        }
    }
    EXPECT_TRUE(all_ok, "Bucket-sorted 2,048-particle PBF fluid stays finite & bounded with moving OBB crate");
    std::printf("[PASS] test_sorted_pbf_fluid_with_moving_obb (2,048 particles avg=%.3f ms/frame)\n", sum_ms / 60.0);
}

// 5. Skinned Tether (Max-Distance + Backstop Sphere), Teleport Guard, Normal+Tangent Packing, and Chain Links
static void test_skinned_tethers_teleport_tangents_and_chains() {
    JobSystem jobs(4);
    XPBDSolver cloth(&jobs);
    cloth.config().substeps = 6;
    cloth.config().wind_velocity = {0.0f, 0.0f, -15.0f}; // Push cloth backwards toward backstop!

    GeneratedMesh gm = build_cloth_grid(cloth, 8, 8, 1.0f, 1.0f, {0, 2.0f, 0}, true, false, true, 0.0001f, 0.02f);

    std::vector<SkinnedTetherConstraint> tethers;
    for (uint32_t i = 0; i < cloth.particles().count; ++i) {
        SkinnedTetherConstraint t;
        t.particle = i;
        t.target_pos = cloth.particles().get_pos(i);
        t.prev_target_pos = t.target_pos;
        t.target_normal = {0.0f, 0.0f, 1.0f}; // Forward (+Z)
        t.max_distance = (cloth.particles().inv_mass[i] <= 0.0f) ? 0.0f : 0.25f;
        t.backstop_radius = (cloth.particles().inv_mass[i] <= 0.0f) ? 0.0f : 0.15f;
        t.backstop_offset = 0.02f;
        t.has_prev = true;
        tethers.push_back(t);
    }
    cloth.set_skinned_tethers(tethers);

    for (int f = 0; f < 45; ++f) cloth.step(1.0f / 60.0f);

    float max_dev = 0.0f;
    float min_z = 100.0f;
    for (uint32_t i = 0; i < cloth.particles().count; ++i) {
        Vec3 p = cloth.particles().get_pos(i);
        Vec3 tgt = cloth.skinned_tethers()[i].target_pos;
        max_dev = std::max(max_dev, (p - tgt).length());
        min_z = std::min(min_z, p.z);
    }
    EXPECT_TRUE(max_dev <= 0.26f, "Skinned max_distance tether strictly caps deviation from animated pose");
    EXPECT_TRUE(min_z >= -0.05f, "Backstop sphere prevents cloth from penetrating behind skinned surface");

    // Teleport 50 meters across map -> verify zero stretch & instant velocity zeroing
    cloth.teleport_offset({50.0f, 0.0f, -30.0f});
    cloth.step(1.0f / 60.0f);
    Vec3 p_after = cloth.particles().get_pos(0);
    EXPECT_TRUE(std::abs(p_after.x - 49.5f) < 1.0f && p_after.is_finite(), "Teleport shifts cloth cleanly without stretching");

    // Normal + Octahedral Tangent 8-byte packing
    AlignedVector<float> nx, ny, nz, tx, ty, tz, tsign;
    compute_smooth_normals_and_tangents(
        cloth.particles(), cloth.triangles(), cloth.triangle_active(), gm.uvs,
        nx, ny, nz, tx, ty, tz, tsign, &jobs
    );
    for (uint32_t i = 0; i < cloth.particles().count; ++i) {
        Vec3 n{nx[i], ny[i], nz[i]};
        Vec3 t{tx[i], ty[i], tz[i]};
        EXPECT_TRUE(std::abs(n.dot(t)) < 1e-4f, "Gram-Schmidt tangent is orthogonal to smooth vertex normal");
    }

    MeshVertexLayout layout;
    layout.vertex_count = cloth.particles().count;
    layout.vertex_stride = 12;
    layout.normal_tangent_stride = 8;
    layout.pos_offset = 0;
    layout.normal_offset = layout.vertex_count * 12;
    layout.total_vertex_bytes = layout.vertex_count * 20;
    layout.normal_is_octahedral_u16 = true;
    layout.has_tangents = true;
    std::vector<uint8_t> vb(layout.total_vertex_bytes, 0);
    pack_rendering_server_vertex_buffer_mapped(
        cloth.particles(), nx, ny, nz, {}, layout, vb.data(), &jobs, &tx, &ty, &tz, &tsign
    );
    uint16_t packed_t[2];
    std::memcpy(packed_t, vb.data() + layout.normal_offset + 4, 4);
    EXPECT_TRUE(packed_t[0] != 0 || packed_t[1] != 0, "Octahedral tangent packed into bytes 4..7 of normal_tangent slot");

    // Chain-link MultiMesh alternating 90-degree Bishop frame test
    XPBDSolver chain(&jobs);
    build_rope_chain(chain, 12, {0, 3, 0}, {0, 0.5f, 0}, true, false, 0.0f, 0.01f);
    for (int f = 0; f < 30; ++f) chain.step(1.0f / 60.0f);
    std::vector<float> mm(12 * 12, 0.0f);
    pack_chain_links_multimesh_buffer(chain.particles(), 0.06f, 0.75f, mm.data());
    Vec3 link0_x{mm[0], mm[4], mm[8]};
    Vec3 link1_x{mm[12], mm[16], mm[20]};
    float ortho_dot = std::abs(link0_x.normalized().dot(link1_x.normalized()));
    EXPECT_TRUE(ortho_dot < 0.15f, "Consecutive chain links alternate 90 degrees around segment tangent");

    std::printf("[PASS] test_skinned_tethers_teleport_tangents_and_chains (max_dev=%.3fm, min_z=%.3fm, link_dot=%.3f)\n",
                max_dev, min_z, ortho_dot);
}

// 6. CoatCloth Parity Tests: Boundary-Straddling Welding, Multi-Panel Skirt Joins w/ Slit,
//    Hem Max-Rise Cap, and Standing-Safe Rest-Pose + Velocity-Gated Colliders!
static void test_coat_skirt_garment_parity() {
    JobSystem jobs(4);

    // 6a. Boundary-straddling UV-seam welding (two coincident verts straddling a quantization cell boundary)
    {
        XPBDSolver s(&jobs);
        const float eps = 1e-4f;
        // Place seam right across x = 0.00005 (cell boundary for eps = 1e-4), 0.02 mm apart!
        std::vector<Vec3> verts = {
            {0.00004f, 1.0f, 0.0f}, {0.5f, 1.0f, 0.0f}, {0.00004f, 0.5f, 0.0f},
            {0.00006f, 1.0f, 0.0f}, {-0.5f, 1.0f, 0.0f}, {0.00006f, 0.5f, 0.0f}
        };
        std::vector<uint32_t> idx = {0, 1, 2, 3, 5, 4};
        ImportedMeshResult res = import_arbitrary_cloth_mesh(
            s, verts.data(), static_cast<uint32_t>(verts.size()),
            idx.data(), static_cast<uint32_t>(idx.size()),
            nullptr, 0.1f, 0.0001f, 0.02f, 0.0f, eps
        );
        EXPECT_TRUE(res.welded_particle_count == 4, "3x3x3 spatial-hash welding merges vertices across cell boundaries");
        EXPECT_TRUE(res.render_to_particle[0] == res.render_to_particle[3], "Top seam vertices welded to same particle");
        EXPECT_TRUE(res.render_to_particle[2] == res.render_to_particle[5], "Bottom seam vertices welded to same particle");
        EXPECT_TRUE(res.physics_triangles.size() == idx.size(), "physics_triangles stays 1:1 with render indices");
    }

    // 6b. Multi-panel skirt with 1.5 cm gap + lower coat slit (panel_join_min_y_ratio = 0.4)
    {
        XPBDSolver skirt(&jobs);
        skirt.config().substeps = 6;
        skirt.config().wind_velocity = {4.0f, 0.0f, 5.0f};

        const uint32_t pcols = 5, rows = 8;
        std::vector<Vec3> verts;
        std::vector<float> pins;
        std::vector<uint32_t> idx;

        // Left panel: x in [-0.40, -0.0075], Right panel: x in [+0.0075, +0.40] (1.5 cm seam gap)
        for (int panel = 0; panel < 2; ++panel) {
            uint32_t base = static_cast<uint32_t>(verts.size());
            float x0 = (panel == 0) ? -0.40f : 0.0075f;
            float x1 = (panel == 0) ? -0.0075f : 0.40f;
            for (uint32_t r = 0; r < rows; ++r) {
                float v = static_cast<float>(r) / static_cast<float>(rows - 1);
                for (uint32_t c = 0; c < pcols; ++c) {
                    float u = static_cast<float>(c) / static_cast<float>(pcols - 1);
                    verts.push_back({x0 + (x1 - x0) * u, 1.0f - v * 0.8f, 0.0f});
                    pins.push_back(r == 0 ? 1.0f : 0.0f);
                }
            }
            for (uint32_t r = 0; r < rows - 1; ++r) {
                for (uint32_t c = 0; c < pcols - 1; ++c) {
                    uint32_t a = base + r * pcols + c;
                    idx.push_back(a); idx.push_back(a + 1); idx.push_back(a + pcols);
                    idx.push_back(a + 1); idx.push_back(a + pcols + 1); idx.push_back(a + pcols);
                }
            }
        }

        ImportedMeshResult res = import_arbitrary_cloth_mesh(
            skirt, verts.data(), static_cast<uint32_t>(verts.size()),
            idx.data(), static_cast<uint32_t>(idx.size()),
            pins.data(), 0.05f, 0.0001f, 0.02f, 0.0f, 0.0005f,
            /*panel_join_distance=*/0.025f, /*panel_join_compliance=*/0.00005f,
            /*panel_join_min_y_ratio=*/0.4f
        );
        EXPECT_TRUE(res.panel_join_count > 0, "Panel joins created across adjacent coat/skirt panel seams");

        // Push left & right panels apart laterally via opposite impulses; upper stitched seam must stay closed!
        skirt.apply_radial_impulse({-0.25f, 0.6f, 0.0f}, 0.3f, 2.0f);
        skirt.apply_radial_impulse({0.25f, 0.6f, 0.0f}, 0.3f, 2.0f);
        for (int f = 0; f < 45; ++f) skirt.step(1.0f / 60.0f);

        // Row 2 (upper seam, y = 0.77 -> ratio 0.71 >= 0.4) left inner edge vs right inner edge
        uint32_t upper_l = res.render_to_particle[2 * pcols + (pcols - 1)];
        uint32_t upper_r = res.render_to_particle[pcols * rows + 2 * pcols + 0];
        float upper_gap = (skirt.particles().get_pos(upper_l) - skirt.particles().get_pos(upper_r)).length();
        EXPECT_TRUE(upper_gap < 0.03f, "Stitched upper panel seam stays tightly joined under load");
    }

    // 6c. Hem Max-Rise Cap (prevents skirt hem from flipping upward on jump/updraft!)
    {
        XPBDSolver skirt(&jobs);
        skirt.config().substeps = 6;
        skirt.config().wind_velocity = {0.0f, 18.0f, 14.0f}; // Strong updraft + horizontal gust!
        build_cloth_grid(skirt, 8, 8, 1.0f, 0.8f, {0.0f, 1.0f, 0.0f}, true, false, true, 0.0001f, 0.02f);

        const float max_rise = 0.05f;
        std::vector<SkinnedTetherConstraint> tethers;
        for (uint32_t i = 0; i < skirt.particles().count; ++i) {
            SkinnedTetherConstraint t;
            t.particle = i;
            t.target_pos = skirt.particles().get_pos(i);
            t.prev_target_pos = t.target_pos;
            t.max_distance = (skirt.particles().inv_mass[i] <= 0.0f) ? 0.0f : 0.45f;
            t.max_rise_height = (skirt.particles().inv_mass[i] <= 0.0f) ? -1.0f : max_rise;
            t.has_prev = true;
            tethers.push_back(t);
        }
        skirt.set_skinned_tethers(tethers);

        for (int f = 0; f < 45; ++f) skirt.step(1.0f / 60.0f);

        float worst_rise = -10.0f;
        float max_horiz_swing = 0.0f;
        for (uint32_t i = 0; i < skirt.particles().count; ++i) {
            Vec3 p = skirt.particles().get_pos(i);
            Vec3 tgt = skirt.skinned_tethers()[i].target_pos;
            worst_rise = std::max(worst_rise, p.y - tgt.y);
            max_horiz_swing = std::max(max_horiz_swing, std::abs(p.z - tgt.z));
        }
        EXPECT_TRUE(worst_rise <= max_rise + 0.005f, "Hem max-rise cap strictly prevents upward skirt flip");
        EXPECT_TRUE(max_horiz_swing > 0.12f, "Skirt hem still swings freely horizontally under wind");
    }

    // 6d. Standing-Safe Colliders (rest-pose collider relief prevents standing puffing, moving leg still deflects!)
    {
        XPBDSolver skirt(&jobs);
        skirt.config().substeps = 6;
        skirt.config().particle_radius = 0.01f;
        skirt.config().standing_collider_scale = 0.85f;
        skirt.config().standing_speed_threshold = 0.2f;
        build_cloth_grid(skirt, 8, 8, 0.8f, 0.8f, {0.0f, 1.0f, 0.12f}, true, false, true, 0.0001f, 0.02f);

        // Thigh capsule centered at z=0.0 with radius=0.14 overlaps standing skirt at z=0.12 by 3 cm (0.14+0.01 - 0.12)!
        Collider thigh;
        thigh.type = ColliderType::CAPSULE;
        thigh.pos_a = {0.0f, 0.2f, 0.0f};
        thigh.pos_b = {0.0f, 0.9f, 0.0f};
        thigh.prev_pos_a = thigh.pos_a;
        thigh.prev_pos_b = thigh.pos_b;
        thigh.radius = 0.14f;
        thigh.velocity = {0.0f, 0.0f, 0.0f};

        skirt.capture_rest_collider_clearance({thigh}, 0.0f);
        skirt.set_colliders({thigh});

        // Standing idle for 30 frames: skirt must NOT be puffed outward past its rest z=0.12!
        for (int f = 0; f < 30; ++f) skirt.step(1.0f / 60.0f);
        float standing_max_z = -10.0f;
        for (uint32_t i = 0; i < skirt.particles().count; ++i) {
            standing_max_z = std::max(standing_max_z, skirt.particles().pos_z[i]);
        }
        EXPECT_TRUE(standing_max_z < 0.125f, "Standing rest-pose relief keeps thigh capsule from puffing skirt outward");

        // Now stride the thigh forward +0.12 m in Z at 1.2 m/s: skirt must deflect outward!
        for (int f = 0; f < 10; ++f) {
            thigh.prev_pos_a = thigh.pos_a;
            thigh.prev_pos_b = thigh.pos_b;
            thigh.pos_a.z += 0.012f;
            thigh.pos_b.z += 0.012f;
            thigh.has_prev_pose = true;
            thigh.velocity = {0.0f, 0.0f, 0.72f};
            skirt.set_colliders({thigh});
            skirt.step(1.0f / 60.0f);
        }
        float stride_max_z = -10.0f;
        for (uint32_t i = 0; i < skirt.particles().count; ++i) {
            stride_max_z = std::max(stride_max_z, skirt.particles().pos_z[i]);
        }
        EXPECT_TRUE(stride_max_z > 0.20f, "Moving leg capsule smoothly engages and deflects skirt during stride");
    }

    std::printf("[PASS] test_coat_skirt_garment_parity (3x3x3 weld, panel joins + slit, hem max-rise cap, standing-safe colliders)\n");
}

static void test_cloth_vertex_color_resolution() {
    // 1. Green-only tether painting (R=0 everywhere, G=0 at waist/belt -> G=1 at hem):
    //    MUST NOT be discarded! G<=0.005 pins (inv_mass=0), G>0.005 preserves exact tether slack!
    {
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g[4] = {0.0f, 0.1f, 0.5f, 1.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 4);
        EXPECT_TRUE(res.has_explicit_painting, "Green-only map is detected as explicit painting");
        EXPECT_TRUE(!res.has_red_pins && res.has_green_tether, "Green-only flags set cleanly");
        EXPECT_TRUE(res.pinned_vertex_count == 1, "G=0 vertex is pinned even without Red");
        EXPECT_TRUE(res.pin_weights[0] > 0.5f && res.pin_weights[1] < 0.5f && res.pin_weights[3] < 0.5f, "Pin mask matches G<=0.005");
        EXPECT_TRUE(std::abs(res.tether_weights[0] - 0.0f) < 1e-5f, "G=0 -> tether 0.0");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.1f) < 1e-5f, "G=0.1 -> tether 0.1 (not discarded to 1.0!)");
        EXPECT_TRUE(std::abs(res.tether_weights[2] - 0.5f) < 1e-5f, "G=0.5 -> tether 0.5");
        EXPECT_TRUE(std::abs(res.tether_weights[3] - 1.0f) < 1e-5f, "G=1.0 -> tether 1.0");
    }

    // 2. Green-only non-zero gradient (R=0, G in [0.05..1.0], no zero vertices):
    //    Still explicit painting so auto_pin_top_band does NOT hijack the garment, and exact G tethers apply!
    {
        float r[3] = {0.0f, 0.0f, 0.0f};
        float g[3] = {0.05f, 0.3f, 1.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 3);
        EXPECT_TRUE(res.has_explicit_painting, "Non-zero Green-only gradient is detected as explicit painting");
        EXPECT_TRUE(res.pinned_vertex_count == 0, "No vertices falsely pinned when min G > 0.005");
        EXPECT_TRUE(std::abs(res.tether_weights[0] - 0.05f) < 1e-5f, "G=0.05 preserved");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.3f) < 1e-5f, "G=0.3 preserved");
    }

    // 3. Red + Green channel-packed mask (R=1 pins, G=tether)
    {
        float r[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float g[4] = {0.0f, 0.2f, 0.6f, 1.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 4);
        EXPECT_TRUE(res.has_explicit_painting && res.has_red_pins && res.has_green_tether, "Red+Green detected");
        EXPECT_TRUE(res.pinned_vertex_count == 1 && res.pin_weights[0] > 0.5f, "Red vertex pinned");
        EXPECT_TRUE(std::abs(res.tether_weights[0] - 0.0f) < 1e-5f, "Red pin tether = 0");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.2f) < 1e-5f, "G=0.2 tether preserved");
        EXPECT_TRUE(std::abs(res.tether_weights[3] - 1.0f) < 1e-5f, "G=1.0 tether preserved");
    }

    // 4. Red-only on black canvas (R in [0..1], G=0 everywhere): R>0.5 pins, tether = 1 - R
    {
        float r[3] = {1.0f, 0.25f, 0.0f};
        float g[3] = {0.0f, 0.0f, 0.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 3);
        EXPECT_TRUE(res.has_explicit_painting && res.has_red_pins && !res.has_green_tether, "Red-only on black detected");
        EXPECT_TRUE(res.pinned_vertex_count == 1 && res.pin_weights[0] > 0.5f, "R=1 pinned, R=0.25/0 free");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.75f) < 1e-5f, "Red-only tether = 1 - R");
        EXPECT_TRUE(std::abs(res.tether_weights[2] - 1.0f) < 1e-5f, "R=0 tether = 1.0");
    }

    // 5. Red painted on default white (1,1,1) canvas: waist (1,0,0), skirt (1,1,1)
    {
        float r[3] = {1.0f, 1.0f, 1.0f};
        float g[3] = {0.0f, 0.4f, 1.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 3);
        EXPECT_TRUE(res.has_explicit_painting && !res.has_red_pins && res.has_green_tether, "Red on white uses G channel without pinning white skirt");
        EXPECT_TRUE(res.pinned_vertex_count == 1 && res.pin_weights[0] > 0.5f && res.pin_weights[2] < 0.5f, "Only red waist pinned, white skirt stays free");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.4f) < 1e-5f, "Mid blend tether = 0.4");
    }

    // 6. Grayscale weight map (R == G in [0..1], 0 = pinned waist, 1 = free hem): must NOT invert!
    {
        float r[3] = {0.0f, 0.35f, 1.0f};
        float g[3] = {0.0f, 0.35f, 1.0f};
        auto res = resolve_cloth_vertex_colors(r, g, 3);
        EXPECT_TRUE(res.has_explicit_painting && !res.has_red_pins && res.has_green_tether, "Grayscale mask treated as G tether, not inverted Red pins");
        EXPECT_TRUE(res.pinned_vertex_count == 1 && res.pin_weights[0] > 0.5f && res.pin_weights[2] < 0.5f, "Black waist pinned, white hem free");
        EXPECT_TRUE(std::abs(res.tether_weights[1] - 0.35f) < 1e-5f, "Grayscale 0.35 tether preserved");
    }

    // 7. Unpainted uniform white (1,1,1) and uniform black (0,0,0) GLTF defaults: ignored
    {
        float rw[3] = {1.0f, 1.0f, 1.0f};
        float gw[3] = {1.0f, 1.0f, 1.0f};
        auto resw = resolve_cloth_vertex_colors(rw, gw, 3);
        EXPECT_TRUE(!resw.has_explicit_painting && resw.pinned_vertex_count == 0, "Uniform white GLTF default ignored");

        float rb[3] = {0.0f, 0.0f, 0.0f};
        float gb[3] = {0.0f, 0.0f, 0.0f};
        auto resb = resolve_cloth_vertex_colors(rb, gb, 3);
        EXPECT_TRUE(!resb.has_explicit_painting && resb.pinned_vertex_count == 0, "Uniform black GLTF default ignored");
    }

    // 8. End-to-end Green-only flap tether slack verification:
    //    Upper flap particle painted G=0.1 with max_distance_scale=0.35m MUST stay within 0.035m
    //    (NOT get discarded to 0.35m!), and G=0 belt pins MUST follow animated skinned pose cleanly.
    {
        XPBDSolver solver;
        solver.config().substeps = 6;
        solver.config().gravity = {0.0f, -9.81f, 0.0f};

        // 3-row x 2-col vertical front flap: row 0 = belt (G=0), row 1 = upper flap (G=0.1), row 2 = hem (G=1.0)
        std::vector<Vec3> verts = {
            {-0.15f, 1.0f, 0.0f}, {0.15f, 1.0f, 0.0f},
            {-0.15f, 0.7f, 0.0f}, {0.15f, 0.7f, 0.0f},
            {-0.15f, 0.3f, 0.0f}, {0.15f, 0.3f, 0.0f}
        };
        std::vector<uint32_t> idx = {
            0, 1, 2,  1, 3, 2,
            2, 3, 4,  3, 5, 4
        };
        float r[6] = {0, 0, 0, 0, 0, 0};
        float g[6] = {0.0f, 0.0f, 0.1f, 0.1f, 1.0f, 1.0f};
        auto vcol = resolve_cloth_vertex_colors(r, g, 6);
        EXPECT_TRUE(vcol.has_explicit_painting && vcol.pinned_vertex_count == 2, "Flap belt pinned via G=0");

        auto imp = import_arbitrary_cloth_mesh(
            solver, verts.data(), 6, idx.data(), static_cast<uint32_t>(idx.size()),
            vcol.pin_weights.data(), 0.0f, 0.0001f, 0.02f
        );
        EXPECT_TRUE(imp.pinned_particle_count == 2, "Importer pins 2 belt particles");

        // Skeleton-driven: clear static rest pins and install skinned tethers with max_distance_scale=0.35
        solver.clear_pins();
        std::vector<SkinnedTetherConstraint> tethers;
        for (uint32_t i = 0; i < solver.particles().count; ++i) {
            SkinnedTetherConstraint t;
            t.particle = i;
            t.target_pos = solver.particles().get_pos(i);
            t.prev_target_pos = t.target_pos;
            t.max_distance = (solver.particles().inv_mass[i] <= 0.0f) ? 0.0f : (vcol.tether_weights[i] * 0.35f);
            tethers.push_back(t);
        }
        solver.set_skinned_tethers(std::move(tethers));

        // Blow strong horizontal wind + shift skeleton forward by +0.4m over 20 frames
        solver.config().wind_velocity = {0.0f, 0.0f, 12.0f};
        solver.config().wind_drag = 0.08f;
        for (int f = 1; f <= 20; ++f) {
            float z_shift = 0.02f * static_cast<float>(f);
            for (uint32_t k = 0; k < 6; ++k) {
                Vec3 tp = verts[k] + Vec3{0.0f, 0.0f, z_shift};
                solver.update_skinned_target(k, tp, {0.0f, 0.0f, 1.0f});
            }
            solver.step(1.0f / 60.0f);
        }

        // Belt pins (0, 1) must match animated target (z = 0.40) within 1e-4m!
        Vec3 belt0 = solver.particles().get_pos(0);
        Vec3 belt0_target = verts[0] + Vec3{0.0f, 0.0f, 0.40f};
        EXPECT_TRUE((belt0 - belt0_target).length() < 1e-4f, "Skinned belt pin tracks animated target with zero static-pin tug-of-war");

        // Upper flap (2, 3) has G=0.1 -> max slack 0.035m (must NOT swing out to 0.35m!)
        Vec3 flap2 = solver.particles().get_pos(2);
        Vec3 flap2_target = verts[2] + Vec3{0.0f, 0.0f, 0.40f};
        float flap_slack = (flap2 - flap2_target).length();
        EXPECT_TRUE(flap_slack <= 0.036f, "Upper flap (G=0.1) stays clamped within 0.035m tether instead of swinging open to 0.35m");
    }

    std::printf("[PASS] test_cloth_vertex_color_resolution (Green-only, non-zero G, R+G, R-only, R-on-white, grayscale, uniform defaults, skinned flap)\n");
}

static void test_cloth_pin_strength_ellipsoid_strength_and_motion_carry() {
    JobSystem jobs(4);

    // 1. Dynamic pin_strength (0 = free, 0.5 = smooth pull, 1 = rigid pin, plus per-particle override — zero rebuild!)
    {
        XPBDSolver cloth(&jobs);
        cloth.config().substeps = 6;
        build_cloth_grid(cloth, 6, 6, 1.0f, 1.0f, {0.0f, 2.0f, 0.0f}, true, false, true, 0.0001f, 0.02f);

        std::vector<SkinnedTetherConstraint> tethers;
        for (uint32_t i = 0; i < cloth.particles().count; ++i) {
            SkinnedTetherConstraint t;
            t.particle = i;
            t.target_pos = cloth.particles().get_pos(i);
            t.prev_target_pos = t.target_pos;
            t.max_distance = (cloth.particles().inv_mass[i] <= 0.0f) ? 0.0f : -1.0f;
            t.has_prev = true;
            tethers.push_back(t);
        }
        cloth.set_skinned_tethers(tethers);

        Vec3 pin0_rest = cloth.particles().get_pos(0);
        Vec3 pin5_rest = cloth.particles().get_pos(5);

        // At pin_strength = 1.0: top edge stays rigidly locked
        cloth.set_pin_strength(1.0f);
        for (int f = 0; f < 10; ++f) cloth.step(1.0f / 60.0f);
        EXPECT_TRUE((cloth.particles().get_pos(0) - pin0_rest).length() < 1e-4f, "pin_strength=1.0 holds pinned particle rigidly");

        // Drop pin_strength to 0.0 (no rebuild!): pin 0 falls freely under gravity while far corner pin 5 stays locked!
        cloth.set_pin_strength(0.0f);
        cloth.set_particle_pin_strength(5, 1.0f);
        for (int f = 0; f < 25; ++f) cloth.step(1.0f / 60.0f);
        float drop_y = pin0_rest.y - cloth.particles().get_pos(0).y;
        EXPECT_TRUE(drop_y > 0.45f, "pin_strength=0.0 releases pinned particle to fall freely without rebuild");
        EXPECT_TRUE((cloth.particles().get_pos(5) - pin5_rest).length() < 1e-4f, "Per-particle pin_strength=1.0 overrides global 0.0");

        // Ramp pin_strength to 0.5: pin 0 smoothly pulls back toward pin0_rest
        float dist_before = (cloth.particles().get_pos(0) - pin0_rest).length();
        cloth.set_pin_strength(0.5f);
        cloth.step(1.0f / 60.0f);
        float dist_after = (cloth.particles().get_pos(0) - pin0_rest).length();
        EXPECT_TRUE(dist_after < dist_before * 0.72f, "pin_strength=0.5 pulls loosened pin smoothly toward target each step");

        // Ramp back to 1.0: snaps cleanly onto target with finite velocity
        cloth.set_pin_strength(1.0f);
        cloth.step(1.0f / 60.0f);
        EXPECT_TRUE((cloth.particles().get_pos(0) - pin0_rest).length() < 1e-4f, "pin_strength=1.0 cleanly re-glues to target");
        EXPECT_TRUE(cloth.particles().get_vel(0).is_finite(), "Re-glued particle velocity is finite");
    }

    // 2. Oriented Ellipsoid collider & per-collider strength fade [0..1]
    {
        XPBDSolver cloth(&jobs);
        cloth.config().substeps = 4;
        cloth.config().gravity = {0.0f, 0.0f, 0.0f};
        cloth.config().particle_radius = 0.02f;
        uint32_t p0 = cloth.particles().add_particle({0.35f, 0.05f, 0.10f}, 1.0f);

        Collider ellip;
        ellip.type = ColliderType::ELLIPSOID;
        ellip.pos_a = {0.0f, 0.0f, 0.0f};
        ellip.pos_b = {0.80f, 0.35f, 0.50f}; // Oval hump/trunk radii
        ellip.rot = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, 0.52f);
        ellip.prev_pos_a = ellip.pos_a;
        ellip.prev_pos_b = ellip.pos_b;
        ellip.prev_rot = ellip.rot;
        ellip.friction = 0.0f;

        // Strength = 0.0 -> collider completely ignored
        ellip.strength = 0.0f;
        cloth.set_colliders({ellip});
        cloth.step(1.0f / 60.0f);
        EXPECT_TRUE((cloth.particles().get_pos(p0) - Vec3{0.35f, 0.05f, 0.10f}).length() < 1e-5f,
                    "Ellipsoid collider with strength=0.0 does not move particle");

        // Strength = 0.2 -> partial smooth push-out (still inside or partially out after 1 substep, not flung!)
        ellip.strength = 0.2f;
        cloth.set_colliders({ellip});
        cloth.step(1.0f / 60.0f);
        Vec3 p_partial = cloth.particles().get_pos(p0);
        EXPECT_TRUE((p_partial - Vec3{0.35f, 0.05f, 0.10f}).length() > 0.05f,
                    "Ellipsoid collider with strength=0.2 gently pushes particle outward");

        // Strength = 1.0 -> full smooth push-out directly onto ellipsoid surface (|q| >= 1, no overshoot)
        cloth.config().substeps = 1;
        cloth.particles().set_pos(p0, {0.35f, 0.05f, 0.10f});
        cloth.particles().set_prev(p0, {0.35f, 0.05f, 0.10f});
        cloth.particles().set_vel(p0, {0.0f, 0.0f, 0.0f});
        ellip.strength = 1.0f;
        cloth.set_colliders({ellip});
        cloth.step(1.0f / 60.0f);
        Vec3 p_out = cloth.particles().get_pos(p0);
        Vec3 loc = ellip.rot.inv_rotate(p_out - ellip.pos_a);
        Vec3 R = ellip.pos_b + Vec3{0.02f, 0.02f, 0.02f};
        float q_norm = Vec3{loc.x / R.x, loc.y / R.y, loc.z / R.z}.length();
        EXPECT_TRUE(q_norm >= 0.99f && q_norm <= 1.08f, "Ellipsoid collider with strength=1.0 pushes cleanly onto oval surface");
    }

    // 3. Motion carry (translation + rotation for free particles, no velocity spike, leaves rigid pins untouched)
    {
        XPBDSolver cloth(&jobs);
        uint32_t pinned = cloth.particles().add_particle({0.0f, 1.0f, 0.0f}, 0.0f);
        uint32_t free_p = cloth.particles().add_particle({1.0f, 1.0f, 0.0f}, 1.0f);

        Vec3 pivot{0.0f, 1.0f, 0.0f};
        Vec3 delta_pos{2.0f, 0.0f, 0.0f};
        Quat delta_rot = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, 1.5707963f); // +90 deg around Y: (1,0,0) -> (0,0,-1)
        cloth.apply_motion_carry(pivot, delta_pos, delta_rot);

        EXPECT_TRUE((cloth.particles().get_pos(pinned) - Vec3{0.0f, 1.0f, 0.0f}).length() < 1e-5f,
                    "Motion carry does not disturb rigidly pinned particles");
        Vec3 expected_free{2.0f, 1.0f, -1.0f};
        EXPECT_TRUE((cloth.particles().get_pos(free_p) - expected_free).length() < 1e-4f,
                    "Motion carry applies exact translation + rotation around pivot to free particles");
        EXPECT_TRUE((cloth.particles().get_prev(free_p) - expected_free).length() < 1e-4f,
                    "Motion carry updates prev_pos alongside pos so no artificial velocity spike is injected");
    }

    std::printf("[PASS] test_cloth_pin_strength_ellipsoid_strength_and_motion_carry\n");
}

int main() {
    std::printf("=== Running Stability & Real-Game Use-Case Soak Tests ===\n");
    test_arbitrary_array_mesh_uv_welding();
    test_real_usecase_character_cape_dash_soak();
    test_adversarial_numeric_stability();
    test_sorted_pbf_fluid_with_moving_obb();
    test_skinned_tethers_teleport_tangents_and_chains();
    test_coat_skirt_garment_parity();
    test_cloth_vertex_color_resolution();
    test_cloth_pin_strength_ellipsoid_strength_and_motion_carry();

    if (g_failures == 0) {
        std::printf("\nALL STABILITY & REAL-USE-CASE TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d FAILURE(S)!\n", g_failures);
    return 1;
}
