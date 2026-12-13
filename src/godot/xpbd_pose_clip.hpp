#pragma once

#include "../core/pose_clip.hpp"

#include <godot_cpp/classes/ref.hpp>
#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/string_name.hpp>
#include <godot_cpp/variant/vector3.hpp>

namespace xpbd {

class XPBDPoseClip : public godot::RefCounted {
    GDCLASS(XPBDPoseClip, godot::RefCounted)

public:
    XPBDPoseClip() = default;
    ~XPBDPoseClip() override = default;

    static godot::Ref<XPBDPoseClip> from_dict(const godot::Dictionary& data);

    int32_t get_frame_count() const;
    float get_fps() const;
    bool has_track(const godot::StringName& name) const;
    godot::Vector3 sample_track(const godot::StringName& name, float frame, bool loop = false) const;
    godot::Vector3 sample_track_time(const godot::StringName& name, float time_sec, bool loop = false) const;
    godot::Vector3 sample_root(float frame, bool loop = true) const;
    godot::Vector3 sample_root_time(float time_sec, bool loop = true) const;
    godot::PackedStringArray get_bone_names() const;

    const PoseClipData& core() const { return core_; }

protected:
    static void _bind_methods();

private:
    PoseClipData core_;
};

} // namespace xpbd
