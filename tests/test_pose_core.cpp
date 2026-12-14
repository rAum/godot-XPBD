#include "core/job_system.hpp"
#include "core/pose_clip.hpp"
#include "core/pose_math.hpp"
#include "core/pose_rig.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace xpbd;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

bool near_f(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

bool near_v3(const Vec3& a, const Vec3& b, float eps = 1e-4f) {
    return near_f(a.x, b.x, eps) && near_f(a.y, b.y, eps) && near_f(a.z, b.z, eps);
}

bool is_unit_quat(const Quat& q, float eps = 1e-4f) {
    const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return std::isfinite(len) && std::abs(len - 1.0f) <= eps;
}

// Build a realistic 64-bone humanoid hierarchy (parents strictly < child index).
void build_humanoid_64(PoseRigCore& rig,
                       std::vector<int32_t>& out_parents,
                       std::vector<Vec3>& out_rest_o,
                       std::vector<Quat>& out_rest_q,
                       std::vector<std::string>& out_names) {
    constexpr int32_t N = 64;
    out_parents.assign(N, 0);
    out_rest_o.assign(N, Vec3{0.0f, 0.0f, 0.0f});
    out_rest_q.assign(N, Quat{});
    out_names.resize(N);

    // Core spine: 0=hips, 1=spine, 2=chest, 3=neck, 4=head
    out_parents[0] = -1; out_rest_o[0] = {0.0f, 0.95f, 0.0f}; out_names[0] = "hips";
    out_parents[1] = 0;  out_rest_o[1] = {0.0f, 1.15f, 0.0f}; out_names[1] = "spine";
    out_parents[2] = 1;  out_rest_o[2] = {0.0f, 1.38f, 0.0f}; out_names[2] = "chest";
    out_parents[3] = 2;  out_rest_o[3] = {0.0f, 1.54f, 0.0f}; out_names[3] = "neck";
    out_parents[4] = 3;  out_rest_o[4] = {0.0f, 1.66f, 0.0f}; out_names[4] = "head";

    // Left leg: 5=l_hip, 6=l_knee, 7=l_foot
    out_parents[5] = 0; out_rest_o[5] = {-0.10f, 0.90f, 0.0f}; out_names[5] = "l_hip";
    out_parents[6] = 5; out_rest_o[6] = {-0.10f, 0.48f, 0.02f}; out_names[6] = "l_knee";
    out_parents[7] = 6; out_rest_o[7] = {-0.10f, 0.06f, 0.0f}; out_names[7] = "l_foot";

    // Right leg: 8=r_hip, 9=r_knee, 10=r_foot
    out_parents[8] = 0;  out_rest_o[8]  = {0.10f, 0.90f, 0.0f}; out_names[8]  = "r_hip";
    out_parents[9] = 8;  out_rest_o[9]  = {0.10f, 0.48f, 0.02f}; out_names[9]  = "r_knee";
    out_parents[10] = 9; out_rest_o[10] = {0.10f, 0.06f, 0.0f}; out_names[10] = "r_foot";

    // Left arm: 11=l_shoulder, 12=l_upper, 13=l_lower, 14=l_hand
    out_parents[11] = 2;  out_rest_o[11] = {-0.14f, 1.44f, 0.0f}; out_names[11] = "l_shoulder";
    out_parents[12] = 11; out_rest_o[12] = {-0.22f, 1.42f, 0.0f}; out_names[12] = "l_upper";
    out_parents[13] = 12; out_rest_o[13] = {-0.50f, 1.42f, 0.0f}; out_names[13] = "l_lower";
    out_parents[14] = 13; out_rest_o[14] = {-0.76f, 1.42f, 0.0f}; out_names[14] = "l_hand";

    // Right arm: 15=r_shoulder, 16=r_upper, 17=r_lower, 18=r_hand
    out_parents[15] = 2;  out_rest_o[15] = {0.14f, 1.44f, 0.0f}; out_names[15] = "r_shoulder";
    out_parents[16] = 15; out_rest_o[16] = {0.22f, 1.42f, 0.0f}; out_names[16] = "r_upper";
    out_parents[17] = 16; out_rest_o[17] = {0.50f, 1.42f, 0.0f}; out_names[17] = "r_lower";
    out_parents[18] = 17; out_rest_o[18] = {0.76f, 1.42f, 0.0f}; out_names[18] = "r_hand";

    // Remaining 45 bones: fingers + cloak/gear attachments
    for (int32_t i = 19; i < N; ++i) {
        const int32_t p = (i < 34) ? 14 : ((i < 49) ? 18 : 2);
        out_parents[i] = p;
        out_rest_o[i] = out_rest_o[p] + Vec3{0.02f * float(i % 5), -0.03f, 0.01f * float(i % 3)};
        out_rest_q[i] = pose_quat_from_axis_angle({0.0f, 1.0f, 0.0f}, 0.05f * float(i % 7));
        out_names[i] = "aux_" + std::to_string(i);
    }

    // Give non-trivial rest rotations to test rest_q conjugation properly.
    out_rest_q[0] = pose_quat_from_axis_angle({0.0f, 1.0f, 0.0f}, 0.1f);
    out_rest_q[2] = pose_quat_from_axis_angle({1.0f, 0.0f, 0.0f}, -0.05f);
    out_rest_q[5] = pose_quat_from_axis_angle({0.0f, 0.0f, 1.0f}, 0.08f);
    out_rest_q[8] = pose_quat_from_axis_angle({0.0f, 0.0f, 1.0f}, -0.08f);

    rig.init_from_rest(out_parents, out_rest_o, out_rest_q, out_names);

    // Rest directions & across vectors for primary bones
    for (int32_t i = 0; i <= 4; ++i) {
        rig.set_rest_dir(i, {0.0f, 1.0f, 0.0f});
        rig.set_rest_across(i, {1.0f, 0.0f, 0.0f});
        rig.set_group(i, 0); // torso
    }
    for (int32_t i = 5; i <= 7; ++i) {
        rig.set_rest_dir(i, {0.0f, -1.0f, 0.0f});
        rig.set_group(i, 1); // left leg
    }
    for (int32_t i = 8; i <= 10; ++i) {
        rig.set_rest_dir(i, {0.0f, -1.0f, 0.0f});
        rig.set_group(i, 2); // right leg
    }
    for (int32_t i = 11; i <= 14; ++i) {
        rig.set_rest_dir(i, {-1.0f, 0.0f, 0.0f});
        rig.set_rest_across(i, {0.0f, 1.0f, 0.0f});
        rig.set_group(i, 3); // left arm
    }
    for (int32_t i = 15; i <= 18; ++i) {
        rig.set_rest_dir(i, {1.0f, 0.0f, 0.0f});
        rig.set_rest_across(i, {0.0f, 1.0f, 0.0f});
        rig.set_group(i, 4); // right arm
    }

    rig.add_leg(5, 6, 7, PoseRigCore::LEG_FRAME, {0.0f, 0.0f, 1.0f});
    rig.add_leg(8, 9, 10, PoseRigCore::LEG_FRAME, {0.0f, 0.0f, 1.0f});
    rig.set_action_untwist(0, 0.5f);
    rig.set_action_untwist(1, 0.3f);
    rig.set_action_untwist(2, 0.3f);
}

PoseClipData build_test_clip(uint32_t frames, float fps, float phase_offset, bool with_across) {
    PoseClipData clip;
    clip.reset(fps, frames);

    const char* names[16] = {
        "hips", "spine", "chest", "neck", "head",
        "l_hip", "l_knee", "r_hip", "r_knee",
        "l_upper", "l_lower", "l_hand",
        "r_upper", "r_lower", "r_hand", "l_shoulder"
    };

    std::vector<Vec3> root(frames);
    std::vector<Vec3> blade(frames);
    for (uint32_t f = 0; f < frames; ++f) {
        const float a = (float(f) / float(frames)) * 2.0f * kPosePi + phase_offset;
        root[f] = {0.02f * std::sin(a), 0.04f * std::cos(2.0f * a), 0.0f};
        blade[f] = Vec3{std::cos(a), 0.5f * std::sin(a), std::sin(a)}.normalized();
    }
    clip.set_root_offsets(root);
    clip.add_extra_track("blade", blade);
    clip.add_extra_track("sword.dir", blade);

    for (int b = 0; b < 16; ++b) {
        std::vector<Vec3> dirs(frames);
        std::vector<Vec3> across(frames);
        for (uint32_t f = 0; f < frames; ++f) {
            const float a = (float(f) / float(frames)) * 2.0f * kPosePi + phase_offset + 0.2f * float(b);
            dirs[f] = Vec3{0.25f * std::sin(a), (b >= 5 && b <= 8) ? -1.0f : 1.0f, 0.25f * std::cos(a)}.normalized();
            across[f] = Vec3{std::cos(0.3f * a), 0.0f, std::sin(0.3f * a)}.normalized();
        }
        clip.add_bone_track(names[b], dirs, with_across ? &across : nullptr);
    }

    clip.finalize();
    return clip;
}

void test_math_primitives() {
    // 1. pose_arc: general, parallel, antiparallel
    const Vec3 a = Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 b = Vec3{1.0f, 1.0f, 0.5f}.normalized();
    const Quat q = pose_arc(a, b);
    CHECK(is_unit_quat(q));
    CHECK(near_v3(q.rotate(a), b, 1e-5f));

    const Quat q_id = pose_arc(a, a);
    CHECK(near_v3(q_id.rotate(a), a, 1e-5f));

    const Quat q_anti = pose_arc(a, {-a.x, -a.y, -a.z});
    CHECK(is_unit_quat(q_anti));
    CHECK(near_v3(q_anti.rotate(a), {-a.x, -a.y, -a.z}, 1e-4f));

    // Near-180 deg shortest arc (d ~ -0.9991 > -0.9995) maintains full float32 precision
    const Vec3 near_anti = Vec3{0.04f, -1.0f, 0.01f}.normalized();
    const Quat q_near_anti = pose_arc(a, near_anti);
    CHECK(is_unit_quat(q_near_anti, 1e-6f));
    CHECK(near_v3(q_near_anti.rotate(a), near_anti, 1e-6f));

    // 2. pose_make_frame & pose_quat_from_mat3 round-trip
    const Mat3 m = pose_make_frame(Vec3{0.3f, 0.9f, -0.2f}, Vec3{1.0f, 0.1f, 0.2f});
    CHECK(near_f(m.x.dot(m.y), 0.0f, 1e-5f));
    CHECK(near_f(m.y.dot(m.z), 0.0f, 1e-5f));
    CHECK(near_f(m.x.dot(m.z), 0.0f, 1e-5f));
    CHECK(near_v3(m.x.cross(m.y), m.z, 1e-5f));

    const Quat qm = pose_quat_from_mat3(m);
    CHECK(is_unit_quat(qm));
    const Vec3 test_v{0.4f, -0.7f, 0.5f};
    CHECK(near_v3(qm.rotate(test_v), m.mul(test_v), 1e-5f));

    // 3. pose_slerp & pose_slerp_identity accuracy vs double-precision reference (< 1e-5 rad)
    const Quat rot = pose_quat_from_axis_angle(Vec3{0.2f, 0.8f, -0.5f}.normalized(), 1.7f);
    for (float t : {0.0f, 0.25f, 0.5f, 0.85f, 1.0f}) {
        const Quat s1 = pose_slerp(Quat{}, rot, t);
        const Quat s2 = pose_slerp_identity(rot, t);
        CHECK(pose_quat_angle_diff(s1, s2) < 1e-5f);
    }
    for (int i = 1; i < 100; ++i) {
        const float ang = (float(i) / 100.0f) * kPosePi;
        const Quat qa = pose_quat_from_axis_angle(Vec3{0.3f, 0.7f, -0.6f}.normalized(), 0.4f);
        const Quat qb = pose_quat_from_axis_angle(Vec3{-0.5f, 0.2f, 0.8f}.normalized(), ang);
        for (float t : {0.1f, 0.37f, 0.5f, 0.79f}) {
            const Quat got = pose_slerp(qa, qb, t);
            double dot = double(qa.x)*qb.x + double(qa.y)*qb.y + double(qa.z)*qb.z + double(qa.w)*qb.w;
            double sx = qb.x, sy = qb.y, sz = qb.z, sw = qb.w;
            if (dot < 0.0) { dot = -dot; sx = -sx; sy = -sy; sz = -sz; sw = -sw; }
            const double om = std::acos(std::clamp(dot, -1.0, 1.0));
            double s0 = 1.0 - t, s1 = t;
            if (om > 1e-5) {
                s0 = std::sin((1.0 - t) * om) / std::sin(om);
                s1 = std::sin(t * om) / std::sin(om);
            }
            const Quat ref{float(s0*qa.x + s1*sx), float(s0*qa.y + s1*sy), float(s0*qa.z + s1*sz), float(s0*qa.w + s1*sw)};
            CHECK(pose_quat_angle_diff(got, ref) < 1e-5f);
        }
    }

    // 4. rotate_y_sc matches pose_mat3_from_axis_angle(UP, angle)
    const float ang = 0.73f;
    const Vec3 rv1 = rotate_y(test_v, ang);
    const Vec3 rv2 = pose_mat3_from_axis_angle({0.0f, 1.0f, 0.0f}, ang).mul(test_v);
    CHECK(near_v3(rv1, rv2, 1e-5f));
}

void test_clip_sampling() {
    const PoseClipData clip = build_test_clip(30, 30.0f, 0.0f, true);
    CHECK(clip.frame_count() == 30);
    CHECK(near_f(clip.fps(), 30.0f));
    CHECK(clip.has_track("blade"));
    CHECK(clip.has_track("sword.dir"));
    CHECK(!clip.has_track("missing"));

    // Looping wraps cleanly (frame-based per spec 4.1)
    const Vec3 r0 = clip.sample_root(0.0f, true);
    const Vec3 r1 = clip.sample_root(30.0f, true); // frame 30 wraps to frame 0
    CHECK(near_v3(r0, r1, 1e-5f));

    // Clamping holds last frame past end & sample_track normalizes output
    const Vec3 b_end = clip.sample_track("blade", 29.0f, false);
    const Vec3 b_past = clip.sample_track("blade", 150.0f, false);
    CHECK(near_v3(b_end, b_past, 1e-5f));
    CHECK(near_f(b_end.length(), 1.0f, 1e-5f));

    // Negative frame wraps cleanly in loop mode
    const Vec3 r_neg = clip.sample_root(-1.0f, true);
    const Vec3 r_29 = clip.sample_root(29.0f, true);
    CHECK(near_v3(r_neg, r_29, 1e-5f));

    // Non-looping cross-length clip blending hits exact endpoint (frame / (N - 1))
    PoseRigCore rig;
    rig.init_from_rest({-1, 0}, {{0, 0, 0}, {0, 1, 0}}, {Quat{}, Quat{}}, {"hips", "spine"});
    // Verify aim-child rest_dir auto-capture: hips -> spine = (0,1,0), leaf spine inherits (0,1,0)
    CHECK(near_v3(rig.get_rest_dir(0), {0.0f, 1.0f, 0.0f}, 1e-5f));
    CHECK(near_v3(rig.get_rest_dir(1), {0.0f, 1.0f, 0.0f}, 1e-5f));

    PoseClipData c10, c20;
    c10.reset(30.0f, 10);
    c20.reset(30.0f, 20);
    std::vector<Vec3> d10(10, Vec3{0, 1, 0}), d20(20, Vec3{0, 1, 0});
    d10[9] = Vec3{1, 0, 0};
    d20[19] = Vec3{0, 0, 1};
    c10.add_bone_track("spine", d10); c10.finalize();
    c20.add_bone_track("spine", d20); c20.finalize();
    rig.sample_clip_layer(c10, 9.0f, false, 0.0f, 0u, &c20, 0.5f, 0.0f);
    CHECK(near_v3(rig.get_clip_dir(1), Vec3{1.0f, 0.0f, 1.0f}.normalized(), 1e-5f));
}

void test_human_300_frames_and_carries() {
    PoseRigCore rig;
    std::vector<int32_t> parents;
    std::vector<Vec3> rest_o;
    std::vector<Quat> rest_q;
    std::vector<std::string> names;
    build_humanoid_64(rig, parents, rest_o, rest_q, names);

    const PoseClipData walk = build_test_clip(32, 30.0f, 0.0f, false);
    const PoseClipData run = build_test_clip(24, 30.0f, 1.1f, false); // different frame count!
    const PoseClipData slash = build_test_clip(20, 30.0f, 0.4f, true);

    rig.bind_clip(walk);
    rig.bind_clip(run);
    rig.bind_clip(slash);

    rig.set_clip_weight(0, 0.7f);
    rig.set_clip_weight(1, 0.4f);
    rig.set_clip_weight(2, 0.4f);
    rig.set_clip_weight(3, 0.8f);
    rig.set_clip_weight(4, 0.8f);
    rig.set_action_group(1, false); // legs excluded from slash action

    constexpr float dt = 1.0f / 60.0f;
    Quat prev_chest_tot{};
    Quat prev_lhip_tot{};

    for (int frame = 0; frame < 300; ++frame) {
        const float t = float(frame) * dt;
        const float clip_f = t * walk.fps();
        rig.begin_frame();
        rig.set_root_offset(walk.sample_root(clip_f, true));
        rig.turn_axis(1, {0.0f, 1.0f, 0.0f}, 0.25f * std::sin(t * 2.0f));
        rig.turn_axis(4, {0.0f, 1.0f, 0.0f}, 0.4f * std::cos(t * 1.5f));

        rig.ik_weight = 1.0f;
        rig.leg_twist = 0.12f * std::sin(t);
        rig.set_leg_target(0, {-0.12f, 0.05f, 0.18f * std::sin(t * 4.0f)});
        rig.set_leg_target(1, {0.12f, 0.05f, -0.18f * std::sin(t * 4.0f)});

        rig.sample_clip_layer(walk, clip_f, true, 0.2f * std::sin(t), 0x1Fu, &run, 0.35f, -0.1f);

        if (frame == 100) {
            // Sudden state change + body handover: must remain continuous on frame 100!
            rig.body_handover();
            rig.turn(2, pose_quat_from_axis_angle({1.0f, 0.0f, 0.0f}, 0.9f));
        }
        if (frame == 150) {
            rig.leg_handover(0);
            rig.set_leg_target(0, {-0.15f, 0.25f, 0.35f});
        }
        if (frame >= 120 && frame < 180) {
            rig.action_weight = 0.85f;
            if (frame == 145) {
                rig.push_action_prev();
                rig.clear_action_layer(); // must preserve action_prev!
                rig.action_fade = 0.6f;
            } else {
                rig.action_fade = std::max(0.0f, rig.action_fade - dt * 4.0f);
            }
            rig.sample_action_layer(slash, float(frame - 120) * dt * slash.fps(), 0.3f);
            if (frame == 155) {
                rig.clear_action(4); // drop single bone from action layer
            }
        } else {
            rig.action_weight = 0.0f;
        }
        if (frame == 200) {
            rig.set_severed(14, true); // sever left hand
        }

        rig.compute(dt);

        // On handover frame 100, body carry holds chest orientation continuous with frame 99!
        if (frame == 100) {
            CHECK(pose_quat_angle_diff(rig.get_tot(2), prev_chest_tot) < 1e-4f);
        }
        // On leg handover frame 150, leg carry holds hip orientation continuous with frame 149!
        if (frame == 150) {
            CHECK(pose_quat_angle_diff(rig.get_tot(5), prev_lhip_tot) < 1e-4f);
        }
        // After severing bone 14 (parent 13), tot[14] == tot[13] once body carry decays
        if (frame >= 260) {
            CHECK(pose_quat_angle_diff(rig.get_tot(14), rig.get_tot(13)) < 1e-3f);
        }

        // Verify all 64 bones are finite, unit quaternions, and local matches spec formula
        for (int32_t i = 0; i < 64; ++i) {
            const Quat loc = rig.get_local(i);
            const Quat tot = rig.get_tot(i);
            CHECK(is_unit_quat(loc));
            CHECK(is_unit_quat(tot));
            const int32_t p = parents[i];
            const Quat pq = (p < 0) ? Quat{} : rig.get_tot(p);
            const Quat parent_rest = (p < 0) ? Quat{} : rest_q[p];
            const Quat expected_local = (pq * parent_rest).conjugate() * tot * rest_q[i];
            CHECK(pose_quat_angle_diff(loc, expected_local) < 1e-4f);
        }

        prev_chest_tot = rig.get_tot(2);
        prev_lhip_tot = rig.get_tot(5);
    }

    // Phase 2 ground correction check
    const Vec3 hip0_before = rig.get_pos(5);
    const Vec3 goal0{-0.10f, 0.14f, 0.08f};
    const Vec3 goal1{0.10f, 0.02f, -0.05f};
    const Vec3 goals[2] = {goal0, goal1};
    const Vec3 normals[2] = {Vec3{0.15f, 0.98f, 0.0f}.normalized(), Vec3{0.0f, 1.0f, 0.0f}};
    const float tilts[2] = {0.8f, 0.0f};
    const float body_shift = -0.04f;

    rig.ground_legs_to(body_shift, goals, normals, tilts, 2);
    CHECK(near_f(rig.get_pos(5).y, hip0_before.y + body_shift, 1e-5f));
    // Verify bone lengths preserved after ground_legs_to
    const float l1 = (rest_o[6] - rest_o[5]).length();
    const float l2 = (rest_o[7] - rest_o[6]).length();
    CHECK(near_f((rig.get_pos(6) - rig.get_pos(5)).length(), l1, 1e-4f));
    CHECK(near_f((rig.get_pos(7) - rig.get_pos(6)).length(), l2, 1e-4f));
    CHECK(near_v3(rig.get_pos(7), goal0, 1e-3f));
}

void test_creature_leg_arc_guards() {
    PoseRigCore rig;
    // Simple 4-bone creature leg rig: 0=root, 1=hip, 2=knee, 3=foot (asymmetric l1 != l2)
    const std::vector<int32_t> parents = {-1, 0, 1, 2};
    const std::vector<Vec3> rest_o = {
        {0.0f, 0.8f, 0.0f},
        {0.0f, 0.7f, 0.0f},
        {0.0f, 0.35f, 0.05f},
        {0.0f, 0.0f, 0.0f}
    };
    const std::vector<Quat> rest_q(4, Quat{});
    const std::vector<std::string> names = {"root", "hip", "knee", "foot"};
    rig.init_from_rest(parents, rest_o, rest_q, names);
    const int32_t leg = rig.add_leg(1, 2, 3, PoseRigCore::LEG_ARC, {0.0f, -0.8f, 0.2f});
    CHECK(leg == 0);

    // Case 1: Fold guard (target almost on top of hip)
    rig.begin_frame();
    rig.set_leg_target(0, {0.0f, 0.69f, 0.001f});
    const Quat custom_foot = pose_quat_from_axis_angle({1.0f, 0.0f, 0.0f}, 0.3f);
    rig.set_leg_foot_abs(0, custom_foot);
    rig.compute(1.0f / 60.0f);
    CHECK(is_unit_quat(rig.get_local(1)));
    CHECK(is_unit_quat(rig.get_local(2)));
    CHECK(pose_quat_angle_diff(rig.get_tot(3), custom_foot) < 1e-4f);

    // Case 2: Floor knee mirror guard (pole points downward below floor)
    rig.begin_frame();
    rig.set_leg_target(0, {0.0f, 0.45f, 0.55f});
    rig.compute(1.0f / 60.0f);
    const Vec3 knee = rig.get_pos(2);
    const float floor_y = std::min(rig.get_pos(1).y, 0.45f) + 0.01f;
    CHECK(knee.y >= floor_y - 1e-3f);
}

void test_parallel_batch_bit_exact() {
    constexpr uint32_t kRigs = 64;
    std::vector<PoseRigCore> seq_rigs(kRigs);
    std::vector<PoseRigCore> par_rigs(kRigs);

    const PoseClipData clip = build_test_clip(30, 30.0f, 0.2f, true);
    for (uint32_t r = 0; r < kRigs; ++r) {
        std::vector<int32_t> p;
        std::vector<Vec3> ro;
        std::vector<Quat> rq;
        std::vector<std::string> nm;
        build_humanoid_64(seq_rigs[r], p, ro, rq, nm);
        build_humanoid_64(par_rigs[r], p, ro, rq, nm);

        for (PoseRigCore* rig : {&seq_rigs[r], &par_rigs[r]}) {
            rig->bind_clip(clip);
            rig->set_clip_weight(0, 0.6f);
            rig->action_weight = 0.5f;
            rig->begin_frame();
            rig->set_leg_target(0, {-0.1f, 0.05f, 0.1f * std::sin(float(r))});
            rig->set_leg_target(1, {0.1f, 0.05f, -0.1f * std::sin(float(r))});
            rig->sample_clip_layer(clip, 0.03f * float(r), true, 0.1f * float(r), 0x1Fu);
            rig->sample_action_layer(clip, 0.02f * float(r), 0.05f * float(r));
        }
    }

    for (uint32_t r = 0; r < kRigs; ++r) {
        seq_rigs[r].compute(1.0f / 60.0f);
    }

    JobSystem pool(4);
    pool.parallel_for(kRigs, 1u, [&](uint32_t begin, uint32_t end) {
        for (uint32_t r = begin; r < end; ++r) {
            par_rigs[r].compute(1.0f / 60.0f);
        }
    });

    for (uint32_t r = 0; r < kRigs; ++r) {
        for (int32_t b = 0; b < 64; ++b) {
            CHECK(near_v3(seq_rigs[r].get_pos(b), par_rigs[r].get_pos(b), 0.0f));
            const Quat qa = seq_rigs[r].get_local(b);
            const Quat qb = par_rigs[r].get_local(b);
            CHECK(qa.x == qb.x && qa.y == qb.y && qa.z == qb.z && qa.w == qb.w);
        }
    }
}

void test_bounds_safety() {
    PoseRigCore rig;
    rig.init_from_rest({-1, 0}, {{0, 0, 0}, {0, 1, 0}}, {Quat{}, Quat{}}, {"root", "child"});
    rig.set_own(-1, Quat{});
    rig.set_own(999, Quat{});
    rig.set_abs(-5, Quat{});
    rig.set_group(50, 0);
    rig.set_group(0, 99);
    rig.set_clip_weight(-1, 1.0f);
    rig.set_clip_weight(64, 1.0f);
    rig.set_leg_target(-1, {0, 0, 0});
    rig.set_leg_target(10, {0, 0, 0});
    rig.leg_handover(5);
    CHECK(rig.add_leg(-1, 0, 1, PoseRigCore::LEG_FRAME, {0, 0, 1}) == -1);
    rig.compute(1.0f / 60.0f);
    CHECK(near_v3(rig.get_pos(999), {0, 0, 0}));
}

} // namespace

int main() {
    test_math_primitives();
    test_clip_sampling();
    test_human_300_frames_and_carries();
    test_creature_leg_arc_guards();
    test_parallel_batch_bit_exact();
    test_bounds_safety();

    if (g_failures == 0) {
        std::printf("[PASS] All Pose Kernel core unit tests passed.\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) in Pose Kernel core unit tests.\n", g_failures);
    return 1;
}
