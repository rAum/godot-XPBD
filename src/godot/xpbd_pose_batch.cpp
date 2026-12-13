#include "xpbd_pose_batch.hpp"

#include "../core/job_system.hpp"

#include <godot_cpp/core/class_db.hpp>

#include <vector>

namespace xpbd {

namespace {

JobSystem& pose_job_system() {
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t target = (hw > 2u) ? (hw - 2u) : 1u;
    static JobSystem s_pool(target);
    return s_pool;
}

} // namespace

void XPBDPoseBatch::compute_all(const godot::TypedArray<XPBDPoseRig>& rigs, const godot::PackedFloat32Array& dts) {
    const int64_t n = rigs.size();
    if (n <= 0) return;

    const int64_t dt_count = dts.size();
    const float* dt_ptr = (dt_count > 0) ? dts.ptr() : nullptr;

    constexpr size_t kStackMax = 256;
    PoseRigCore* stack_cores[kStackMax];
    float stack_dts[kStackMax];

    thread_local std::vector<PoseRigCore*> heap_cores;
    thread_local std::vector<float> heap_dts;

    PoseRigCore** cores = stack_cores;
    float* rig_dts = stack_dts;
    if (static_cast<size_t>(n) > kStackMax) {
        heap_cores.resize(static_cast<size_t>(n));
        heap_dts.resize(static_cast<size_t>(n));
        cores = heap_cores.data();
        rig_dts = heap_dts.data();
    }

    uint32_t valid_count = 0;
    for (int64_t i = 0; i < n; ++i) {
        godot::Object* obj = rigs[i];
        XPBDPoseRig* rig = godot::Object::cast_to<XPBDPoseRig>(obj);
        if (!rig) continue;
        cores[valid_count] = &rig->core();
        float dt = 1.0f / 60.0f;
        if (dt_ptr) {
            dt = (dt_count == 1) ? dt_ptr[0] : ((i < dt_count) ? dt_ptr[i] : dt_ptr[dt_count - 1]);
        }
        rig_dts[valid_count] = dt;
        ++valid_count;
    }

    if (valid_count == 0) return;

    // Small batches run inline to avoid wake-up latency; larger batches fan out across cores.
    if (valid_count < 16u) {
        for (uint32_t i = 0; i < valid_count; ++i) {
            cores[i]->compute(rig_dts[i]);
        }
        return;
    }

    auto& pool = pose_job_system();
    const uint32_t grain = std::max(8u, (valid_count + pool.thread_count() - 1u) / pool.thread_count());
    pool.parallel_for(valid_count, grain, [cores, rig_dts](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            cores[i]->compute(rig_dts[i]);
        }
    });
}

void XPBDPoseBatch::write_all(const godot::TypedArray<XPBDPoseRig>& rigs) {
    const int64_t n = rigs.size();
    for (int64_t i = 0; i < n; ++i) {
        godot::Object* obj = rigs[i];
        XPBDPoseRig* rig = godot::Object::cast_to<XPBDPoseRig>(obj);
        if (rig) {
            rig->write_skeleton();
        }
    }
}

void XPBDPoseBatch::solve_all(const godot::TypedArray<XPBDPoseRig>& rigs, const godot::PackedFloat32Array& dts) {
    compute_all(rigs, dts);
    write_all(rigs);
}

int32_t XPBDPoseBatch::get_thread_count() {
    return static_cast<int32_t>(pose_job_system().thread_count());
}

void XPBDPoseBatch::_bind_methods() {
    using namespace godot;
    ClassDB::bind_static_method("XPBDPoseBatch", D_METHOD("compute_all", "rigs", "dts"), &XPBDPoseBatch::compute_all);
    ClassDB::bind_static_method("XPBDPoseBatch", D_METHOD("write_all", "rigs"), &XPBDPoseBatch::write_all);
    ClassDB::bind_static_method("XPBDPoseBatch", D_METHOD("solve_all", "rigs", "dts"), &XPBDPoseBatch::solve_all);
    ClassDB::bind_static_method("XPBDPoseBatch", D_METHOD("get_thread_count"), &XPBDPoseBatch::get_thread_count);
}

} // namespace xpbd
