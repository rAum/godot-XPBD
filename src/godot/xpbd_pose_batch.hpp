#pragma once

#include "xpbd_pose_rig.hpp"

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>

namespace xpbd {

class XPBDPoseBatch : public godot::RefCounted {
    GDCLASS(XPBDPoseBatch, godot::RefCounted)

public:
    XPBDPoseBatch() = default;
    ~XPBDPoseBatch() override = default;

    // Parallel compute across all rigs on the shared JobSystem thread pool.
    // `dts` may contain 1 shared dt or 1 dt per rig.
    static void compute_all(const godot::TypedArray<XPBDPoseRig>& rigs, const godot::PackedFloat32Array& dts);

    // Main-thread write_skeleton() across all rigs.
    static void write_all(const godot::TypedArray<XPBDPoseRig>& rigs);

    // Convenience: compute_all followed by write_all.
    static void solve_all(const godot::TypedArray<XPBDPoseRig>& rigs, const godot::PackedFloat32Array& dts);

    static int32_t get_thread_count();

protected:
    static void _bind_methods();
};

} // namespace xpbd
