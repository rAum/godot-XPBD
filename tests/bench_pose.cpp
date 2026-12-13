#include "core/job_system.hpp"
#include "core/pose_clip.hpp"
#include "core/pose_math.hpp"
#include "core/pose_rig.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace xpbd;

namespace {

PoseRigCore make_64bone_rig() {
    constexpr int32_t N = 64;
    std::vector<int32_t> parents(N, 0);
    std::vector<Vec3> rest_o(N, {0, 0, 0});
    std::vector<Quat> rest_q(N, Quat{});
    std::vector<std::string> names(N);

    parents[0] = -1; rest_o[0] = {0.0f, 0.95f, 0.0f}; names[0] = "hips";
    parents[1] = 0;  rest_o[1] = {0.0f, 1.15f, 0.0f}; names[1] = "spine";
    parents[2] = 1;  rest_o[2] = {0.0f, 1.38f, 0.0f}; names[2] = "chest";
    parents[3] = 2;  rest_o[3] = {0.0f, 1.54f, 0.0f}; names[3] = "neck";
    parents[4] = 3;  rest_o[4] = {0.0f, 1.66f, 0.0f}; names[4] = "head";

    parents[5] = 0; rest_o[5] = {-0.10f, 0.90f, 0.0f}; names[5] = "l_hip";
    parents[6] = 5; rest_o[6] = {-0.10f, 0.48f, 0.02f}; names[6] = "l_knee";
    parents[7] = 6; rest_o[7] = {-0.10f, 0.06f, 0.0f}; names[7] = "l_foot";

    parents[8] = 0;  rest_o[8]  = {0.10f, 0.90f, 0.0f}; names[8]  = "r_hip";
    parents[9] = 8;  rest_o[9]  = {0.10f, 0.48f, 0.02f}; names[9]  = "r_knee";
    parents[10] = 9; rest_o[10] = {0.10f, 0.06f, 0.0f}; names[10] = "r_foot";

    parents[11] = 2;  rest_o[11] = {-0.14f, 1.44f, 0.0f}; names[11] = "l_shoulder";
    parents[12] = 11; rest_o[12] = {-0.22f, 1.42f, 0.0f}; names[12] = "l_upper";
    parents[13] = 12; rest_o[13] = {-0.50f, 1.42f, 0.0f}; names[13] = "l_lower";
    parents[14] = 13; rest_o[14] = {-0.76f, 1.42f, 0.0f}; names[14] = "l_hand";

    parents[15] = 2;  rest_o[15] = {0.14f, 1.44f, 0.0f}; names[15] = "r_shoulder";
    parents[16] = 15; rest_o[16] = {0.22f, 1.42f, 0.0f}; names[16] = "r_upper";
    parents[17] = 16; rest_o[17] = {0.50f, 1.42f, 0.0f}; names[17] = "r_lower";
    parents[18] = 17; rest_o[18] = {0.76f, 1.42f, 0.0f}; names[18] = "r_hand";

    for (int32_t i = 19; i < N; ++i) {
        parents[i] = (i < 34) ? 14 : ((i < 49) ? 18 : 2);
        rest_o[i] = rest_o[parents[i]] + Vec3{0.02f, -0.02f, 0.01f};
        names[i] = "aux_" + std::to_string(i);
    }

    PoseRigCore rig;
    rig.init_from_rest(parents, rest_o, rest_q, names);
    for (int32_t i = 0; i <= 4; ++i) {
        rig.set_rest_dir(i, {0, 1, 0});
        rig.set_rest_across(i, {1, 0, 0});
        rig.set_group(i, 0);
    }
    for (int32_t i = 5; i <= 10; ++i) {
        rig.set_rest_dir(i, {0, -1, 0});
        rig.set_group(i, (i <= 7) ? 1 : 2);
    }
    for (int32_t i = 11; i <= 18; ++i) {
        rig.set_rest_dir(i, {(i <= 14) ? -1.0f : 1.0f, 0, 0});
        rig.set_rest_across(i, {0, 1, 0});
        rig.set_group(i, (i <= 14) ? 3 : 4);
    }
    rig.add_leg(5, 6, 7, PoseRigCore::LEG_FRAME, {0, 0, 1});
    rig.add_leg(8, 9, 10, PoseRigCore::LEG_FRAME, {0, 0, 1});
    rig.set_action_untwist(0, 0.5f);
    rig.set_action_untwist(1, 0.3f);
    rig.set_action_untwist(2, 0.3f);
    return rig;
}

PoseClipData make_16bone_clip(bool with_across, float phase_shift) {
    constexpr uint32_t F = 32;
    PoseClipData clip;
    clip.reset(30.0f, F);
    const char* names[16] = {
        "hips", "spine", "chest", "neck", "head",
        "l_hip", "l_knee", "r_hip", "r_knee",
        "l_upper", "l_lower", "l_hand",
        "r_upper", "r_lower", "r_hand", "l_shoulder"
    };
    for (int b = 0; b < 16; ++b) {
        std::vector<Vec3> dirs(F), across(F);
        for (uint32_t f = 0; f < F; ++f) {
            const float a = (float(f) / float(F)) * 2.0f * kPosePi + phase_shift + 0.17f * float(b);
            dirs[f] = Vec3{0.2f * std::sin(a), 1.0f, 0.2f * std::cos(a)}.normalized();
            across[f] = Vec3{std::cos(a * 0.5f), 0.0f, std::sin(a * 0.5f)}.normalized();
        }
        clip.add_bone_track(names[b], dirs, with_across ? &across : nullptr);
    }
    clip.finalize();
    return clip;
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;

    PoseRigCore rig = make_64bone_rig();
    PoseClipData walk = make_16bone_clip(false, 0.0f);
    PoseClipData run = make_16bone_clip(false, 1.0f);
    PoseClipData slash = make_16bone_clip(true, 0.5f);

    rig.bind_clip(walk);
    rig.bind_clip(run);
    rig.bind_clip(slash);
    for (int g = 0; g < 5; ++g) rig.set_clip_weight(g, 0.7f);
    rig.action_weight = 0.8f;
    rig.action_fade = 0.3f;
    rig.ik_weight = 1.0f;
    rig.leg_twist = 0.15f;

    rig.begin_frame();
    rig.set_leg_target(0, {-0.11f, 0.05f, 0.15f});
    rig.set_leg_target(1, {0.11f, 0.05f, -0.15f});
    rig.sample_clip_layer(walk, 0.25f, true, 0.2f, 0x1Fu, &run, 0.4f, -0.1f);
    rig.sample_action_layer(slash, 0.2f, 0.3f);
    rig.push_action_prev();
    rig.sample_action_layer(slash, 0.3f, 0.3f);
    rig.compute(1.0f / 60.0f);

    constexpr int kIters = 50000;
    volatile float sink = 0.0f;

    // 1. Single-core compute (64 bones, both layers active, 2 LEG_FRAME legs)
    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rig.compute(1.0f / 60.0f);
        sink += rig.get_local(18).w;
    }
    auto t1 = Clock::now();
    const double compute_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

    // 2. sample_clip_layer (16 clip bones, single clip)
    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rig.sample_clip_layer(walk, 0.001f * float(i & 1023), true, 0.2f, 0x1Fu);
    }
    t1 = Clock::now();
    const double sample_clip_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

    // 3. sample_clip_layer (16 clip bones, blended with prev_clip)
    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rig.sample_clip_layer(walk, 0.001f * float(i & 1023), true, 0.2f, 0x1Fu, &run, 0.4f, -0.1f);
    }
    t1 = Clock::now();
    const double sample_clip_blend_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

    // 4. sample_action_layer (16 clip bones, with across + untwist)
    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rig.sample_action_layer(slash, 0.001f * float(i & 1023), 0.3f);
    }
    t1 = Clock::now();
    const double sample_action_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

    // 5. 64-rig batch: sequential vs JobSystem parallel_for
    constexpr uint32_t kBatch = 64;
    std::vector<PoseRigCore> rigs;
    rigs.reserve(kBatch);
    for (uint32_t r = 0; r < kBatch; ++r) {
        rigs.push_back(rig);
    }
    constexpr int kBatchIters = 2000;
    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        for (uint32_t r = 0; r < kBatch; ++r) {
            rigs[r].compute(1.0f / 60.0f);
        }
    }
    t1 = Clock::now();
    const double batch_seq_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kBatchIters;

    JobSystem pool(JobSystem::recommended_steamdeck_threads());
    const uint32_t grain = std::max(8u, (kBatch + pool.thread_count() - 1u) / pool.thread_count());
    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        pool.parallel_for(kBatch, grain, [&](uint32_t begin, uint32_t end) {
            for (uint32_t r = begin; r < end; ++r) {
                rigs[r].compute(1.0f / 60.0f);
            }
        });
    }
    t1 = Clock::now();
    const double batch_par_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kBatchIters;

    std::printf("=== Pose Kernel Benchmark (64-bone rig, 16-bone clips, 2 LEG_FRAME legs) ===\n");
    std::printf("  compute() [both layers + 2 legs]:  %.3f us/rig   (target < 5.0 us on M-series)\n", compute_us);
    std::printf("  sample_clip_layer() [16 bones]:    %.3f us/call  (target < 1.0 us)\n", sample_clip_us);
    std::printf("  sample_clip_layer() [+prev blend]: %.3f us/call\n", sample_clip_blend_us);
    std::printf("  sample_action_layer() [16 bones]:  %.3f us/call  (target < 1.0 us)\n", sample_action_us);
    std::printf("  64-rig batch sequential:           %.2f us total (%.3f us/rig)\n", batch_seq_us, batch_seq_us / kBatch);
    std::printf("  64-rig batch parallel (%u threads): %.2f us total (%.3f us/rig, %.2fx speedup)\n",
                pool.thread_count(), batch_par_us, batch_par_us / kBatch, batch_seq_us / batch_par_us);
    (void)sink;
    return 0;
}
