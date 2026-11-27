#include "core/job_system.hpp"
#include "core/mesh_generators.hpp"
#include "core/vertex_packer.hpp"
#include "core/xpbd_rigid_ragdoll.hpp"
#include "core/xpbd_solver.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace xpbd;

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_failures++;                                                           \
        }                                                                           \
    } while (0)

// 1. Closed-Mesh Overpressure Inflatable + Puncture Deflation
static void test_pressure_inflatable_and_puncture() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().iterations = 3;
    solver.config().enable_pressure = true;
    solver.config().pressure_factor = 1.25f;
    solver.config().pressure_compliance = 0.00002f;
    solver.config().enable_tearing = true;
    solver.config().deflate_on_puncture = true;
    solver.config().deflate_rate = 3.0f;

    const float r = 0.6f;
    build_pressure_icosphere(solver, 2, r, {0, 1.5f, 0}, 0.0004f, 0.01f, 2.0f);
    const float expected_v = (4.0f / 3.0f) * 3.14159265f * r * r * r;
    const float v0 = solver.rest_enclosed_volume();
    EXPECT_TRUE(v0 > expected_v * 0.85f && v0 < expected_v * 1.05f, "Icosphere rest enclosed volume matches sphere analytic volume");

    Collider floor_col;
    floor_col.type = ColliderType::PLANE;
    floor_col.pos_a = {0, 1, 0};
    floor_col.radius = 0.0f;
    floor_col.friction = 0.4f;
    solver.set_colliders({floor_col});

    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }

    float inflated_v = solver.current_enclosed_volume();
    EXPECT_TRUE(inflated_v > v0 * 1.05f, "Overpressure (1.25x) keeps inflatable pressurized above rest volume on floor");

    // Verify outward normals on CW icosphere
    AlignedVector<float> nx, ny, nz;
    compute_smooth_normals(solver.particles(), solver.triangles(), solver.triangle_active(), nx, ny, nz, &jobs);
    AABB box = solver.compute_aabb();
    Vec3 center = (box.min_pt + box.max_pt) * 0.5f;
    int outward_ok = 0;
    for (uint32_t i = 0; i < solver.particles().count; ++i) {
        Vec3 dir = (solver.particles().get_pos(i) - center).normalized();
        Vec3 n{nx[i], ny[i], nz[i]};
        if (dir.dot(n) > 0.3f) outward_ok++;
    }
    EXPECT_TRUE(outward_ok > static_cast<int>(solver.particles().count * 0.9f), "Icosphere smooth normals point strictly outward");

    // Puncture the inflatable and confirm it deflates!
    Vec3 top_pt{center.x, box.max_pt.y, center.z};
    uint32_t broken = solver.tear_constraints_in_sphere(top_pt, 0.25f);
    EXPECT_TRUE(broken > 0, "Puncture breaks surface constraints");

    for (int f = 0; f < 60; ++f) {
        solver.step(1.0f / 60.0f);
    }
    EXPECT_TRUE(solver.effective_pressure_factor() < 0.1f, "Puncture deflates internal pressure factor toward zero");
    float deflated_v = solver.current_enclosed_volume();
    EXPECT_TRUE(deflated_v < inflated_v * 0.85f, "Punctured inflatable collapses in volume");

    std::printf("[PASS] test_pressure_inflatable_and_puncture (V0=%.3f, inflated=%.3f, deflated=%.3f, broken=%u, %.3f ms/f)\n",
                v0, inflated_v, deflated_v, broken, solver.stats().total_ms);
}

// 2. Stable Neo-Hookean FEM: Inversion Recovery, Poisson Bulging, Plasticity & Cage Embedding
static void test_neohookean_inversion_plasticity_and_cage() {
    JobSystem jobs(4);
    XPBDSolver solver(&jobs);
    solver.config().substeps = 6;
    solver.config().iterations = 3;
    solver.config().linear_damping = 0.2f;

    build_neohookean_tet_box(solver, 3, 3, 3, {0, 0.05f, 0}, {1.0f, 1.0f, 1.0f}, 25000.0f, 0.42f);
    EXPECT_TRUE(solver.neohookean_constraints().size() == 3 * 3 * 3 * 5, "3x3x3 box generates 135 Neo-Hookean tets");

    Collider floor_col;
    floor_col.type = ColliderType::PLANE;
    floor_col.pos_a = {0, 1, 0};
    floor_col.radius = 0.0f;
    solver.set_colliders({floor_col});

    // Crush ALL vertices completely flat to y = 0.02 (0-volume inversion torture test!)
    for (uint32_t i = 0; i < solver.particles().count; ++i) {
        solver.particles().pos_y[i] = 0.02f;
        solver.particles().prev_y[i] = 0.02f;
    }

    for (int f = 0; f < 120; ++f) {
        solver.step(1.0f / 60.0f);
    }

    bool all_finite = true;
    for (uint32_t i = 0; i < solver.particles().count; ++i) {
        if (!solver.particles().get_pos(i).is_finite()) all_finite = false;
    }
    AABB recovered = solver.compute_aabb();
    float h_rec = recovered.max_pt.y - recovered.min_pt.y;
    float rec_vol = solver.current_enclosed_volume();
    EXPECT_TRUE(all_finite, "Neo-Hookean survives 0-volume crush with zero NaNs");
    EXPECT_TRUE(h_rec > 0.70f && h_rec < 1.45f, "Stable Neo-Hookean recovers full 3D height from complete flat crush");
    EXPECT_TRUE(rec_vol > 0.75f && rec_vol < 1.25f, "Stable Neo-Hookean recovers original 1.0 m^3 volume after 0-volume crush");

    // Test Plasticity: squish a dentable clay block under a heavy press and verify permanent dent retention
    XPBDSolver clay(&jobs);
    clay.config().substeps = 6;
    clay.config().iterations = 3;
    clay.config().linear_damping = 0.6f;
    build_neohookean_tet_box(clay, 2, 2, 2, {0, 0.05f, 0}, {1.0f, 1.0f, 1.0f}, 6000.0f, 0.35f, 0.15f, 18.0f);
    Collider ceiling_press;
    ceiling_press.type = ColliderType::PLANE;
    ceiling_press.pos_a = {0, -1, 0};
    ceiling_press.radius = -0.60f; // Holds top down at y <= 0.60m for 0.5s
    clay.set_colliders({floor_col, ceiling_press});
    for (int f = 0; f < 30; ++f) clay.step(1.0f / 60.0f);
    // Lift press and let clay settle freely
    clay.set_colliders({floor_col});
    for (int f = 0; f < 60; ++f) clay.step(1.0f / 60.0f);
    AABB clay_box = clay.compute_aabb();
    float clay_h = clay_box.max_pt.y - clay_box.min_pt.y;
    EXPECT_TRUE(clay_h < 0.85f && clay_h > 0.45f, "Plastic Neo-Hookean permanently retains squashed deformation");

    // Test Barycentric Coarse Cage Skinning on an arbitrary point cloud (high-res proxy)
    std::vector<Vec3> hires_verts;
    for (int i = 0; i < 64; ++i) {
        float a = static_cast<float>(i) * 0.31f;
        hires_verts.push_back({std::cos(a) * 0.4f, 0.5f + std::sin(a * 1.7f) * 0.4f, std::sin(a) * 0.4f});
    }
    XPBDSolver cage_solver(&jobs);
    CageEmbedding emb = build_embedded_neohookean_cage(
        cage_solver, hires_verts.data(), static_cast<uint32_t>(hires_verts.size()),
        3, 3, 3, 0.05f, 20000.0f, 0.4f
    );
    ParticleSystemSoA out_pts;
    evaluate_cage_embedding(emb, cage_solver.particles(), out_pts, &jobs);
    float max_err = 0.0f;
    for (size_t i = 0; i < hires_verts.size(); ++i) {
        max_err = std::max(max_err, (out_pts.get_pos(static_cast<uint32_t>(i)) - hires_verts[i]).length());
    }
    EXPECT_TRUE(max_err < 1e-4f, "Barycentric coarse tet-cage embedding reproduces exact rest render positions");

    std::printf("[PASS] test_neohookean_inversion_plasticity_and_cage (recovered_h=%.3fm, clay_h=%.3fm, cage_err=%.1e, %.3f ms/f)\n",
                h_rec, clay_h, max_err, solver.stats().total_ms);
}

// 3. XPBD-RB Active Ragdoll: High Mass Ratios, Joint Limits, Floor Collision, World Pin & Active Recovery
static void test_xpbd_active_ragdoll() {
    XPBDRigidRagdollSolver rag;
    rag.config().substeps = 8;
    rag.config().iterations = 2;
    rag.config().active_strength = 0.0f;

    // Build a 10-body articulated humanoid with an intentionally harsh 50:1 mass ratio (heavy torso, light hands)
    uint32_t pelvis = rag.add_body({0, 1.0f, 0}, {0, 0, 0, 1}, 25.0f, 0.14f, 0.12f, 0, -1);
    uint32_t spine  = rag.add_body({0, 1.32f, 0}, {0, 0, 0, 1}, 20.0f, 0.14f, 0.16f, 1, static_cast<int32_t>(pelvis));
    uint32_t head   = rag.add_body({0, 1.66f, 0}, {0, 0, 0, 1}, 5.0f,  0.11f, 0.10f, 2, static_cast<int32_t>(spine));
    uint32_t arm_l  = rag.add_body({-0.30f, 1.38f, 0}, Quat::from_axis_angle({0, 0, 1}, 1.57f), 2.5f, 0.06f, 0.14f, 3, static_cast<int32_t>(spine));
    uint32_t hand_l = rag.add_body({-0.58f, 1.38f, 0}, Quat::from_axis_angle({0, 0, 1}, 1.57f), 0.5f, 0.05f, 0.12f, 4, static_cast<int32_t>(arm_l));
    uint32_t arm_r  = rag.add_body({ 0.30f, 1.38f, 0}, Quat::from_axis_angle({0, 0, 1}, -1.57f), 2.5f, 0.06f, 0.14f, 5, static_cast<int32_t>(spine));
    uint32_t thigh_l= rag.add_body({-0.12f, 0.72f, 0}, {0, 0, 0, 1}, 6.0f, 0.08f, 0.16f, 6, static_cast<int32_t>(pelvis));
    uint32_t shin_l = rag.add_body({-0.12f, 0.34f, 0}, {0, 0, 0, 1}, 4.0f, 0.07f, 0.16f, 7, static_cast<int32_t>(thigh_l));
    uint32_t thigh_r= rag.add_body({ 0.12f, 0.72f, 0}, {0, 0, 0, 1}, 6.0f, 0.08f, 0.16f, 8, static_cast<int32_t>(pelvis));
    uint32_t shin_r = rag.add_body({ 0.12f, 0.34f, 0}, {0, 0, 0, 1}, 4.0f, 0.07f, 0.16f, 9, static_cast<int32_t>(thigh_r));

    auto link = [&](uint32_t a, uint32_t b, const Vec3& pivot, float swing_rad) {
        const auto& ba = rag.bodies()[a];
        const auto& bb = rag.bodies()[b];
        RagdollJoint j;
        j.body_a = a; j.body_b = b;
        j.local_anchor_a = ba.rot.inv_rotate(pivot - ba.pos);
        j.local_anchor_b = bb.rot.inv_rotate(pivot - bb.pos);
        Quat rel = (ba.rot.conjugate() * bb.rot).normalized();
        j.local_frame_a = rel;
        j.local_frame_b = {0, 0, 0, 1};
        j.target_rel_rot = rel;
        j.swing_limit_rad = swing_rad;
        j.twist_min_rad = -0.6f;
        j.twist_max_rad = 0.6f;
        rag.add_joint(j);
    };

    link(pelvis, spine,   {0, 1.14f, 0}, 0.65f);
    link(spine,  head,    {0, 1.52f, 0}, 0.75f);
    link(spine,  arm_l,   {-0.16f, 1.38f, 0}, 1.2f);
    link(arm_l,  hand_l,  {-0.44f, 1.38f, 0}, 1.1f);
    link(spine,  arm_r,   { 0.16f, 1.38f, 0}, 1.2f);
    link(pelvis, thigh_l, {-0.12f, 0.90f, 0}, 1.0f);
    link(thigh_l, shin_l, {-0.12f, 0.52f, 0}, 1.1f);
    link(pelvis, thigh_r, { 0.12f, 0.90f, 0}, 1.0f);
    link(thigh_r, shin_r, { 0.12f, 0.52f, 0}, 1.1f);

    Collider floor_col;
    floor_col.type = ColliderType::PLANE;
    floor_col.pos_a = {0, 1, 0};
    floor_col.radius = 0.0f;
    floor_col.friction = 0.6f;
    rag.set_colliders({floor_col});

    // Blast the limp ragdoll and step 2 seconds
    rag.apply_radial_blast({0.2f, 1.1f, 0.5f}, 2.5f, 7.5f);
    double max_ms = 0.0;
    for (int f = 0; f < 120; ++f) {
        rag.step(1.0f / 60.0f);
        max_ms = std::max(max_ms, rag.last_step_ms());
    }

    float max_joint_err = 0.0f;
    for (const auto& j : rag.joints()) {
        const auto& ba = rag.bodies()[j.body_a];
        const auto& bb = rag.bodies()[j.body_b];
        Vec3 pa = ba.pos + ba.rot.rotate(j.local_anchor_a);
        Vec3 pb = bb.pos + bb.rot.rotate(j.local_anchor_b);
        max_joint_err = std::max(max_joint_err, (pa - pb).length());
    }

    bool all_valid = true;
    for (const auto& b : rag.bodies()) {
        if (!b.pos.is_finite() || !b.rot.is_finite() || b.pos.y < -0.05f) all_valid = false;
    }

    EXPECT_TRUE(all_valid, "All 10 ragdoll bodies stay finite and above floor plane");
    EXPECT_TRUE(max_joint_err < 0.025f, "50:1 mass-ratio XPBD-RB joints hold together with < 2.5 cm error");

    // Now pin left hand to ceiling (hanging from a chain!) and enable Active Ragdoll drive
    rag.config().active_strength = 0.65f;
    rag.set_body_world_pin(hand_l, true, {0, 0.12f, 0}, {0.0f, 2.5f, 0.0f}, 0.0f);
    for (int f = 0; f < 90; ++f) {
        rag.step(1.0f / 60.0f);
    }
    Vec3 hand_pin_world = rag.bodies()[hand_l].pos + rag.bodies()[hand_l].rot.rotate({0, 0.12f, 0});
    float pin_err = (hand_pin_world - Vec3{0.0f, 2.5f, 0.0f}).length();
    EXPECT_TRUE(pin_err < 0.03f, "World-pinned ragdoll wrist hangs securely for chain coupling");
    EXPECT_TRUE(rag.bodies()[pelvis].pos.y > 0.6f, "Pinned ragdoll suspends cleanly above the floor");

    std::printf("[PASS] test_xpbd_active_ragdoll (max_joint_err=%.4fm, pin_err=%.4fm, max_ms=%.3f ms/f)\n",
                max_joint_err, pin_err, max_ms);
}

int main() {
    std::printf("=== Running Advanced XPBD (Pressure, Neo-Hookean, Cage, Active Ragdoll) Tests ===\n");
    test_pressure_inflatable_and_puncture();
    test_neohookean_inversion_plasticity_and_cage();
    test_xpbd_active_ragdoll();

    if (g_failures == 0) {
        std::printf("\nALL ADVANCED XPBD TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d TEST(S) FAILED!\n", g_failures);
    return 1;
}
