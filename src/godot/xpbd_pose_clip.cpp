#include "xpbd_pose_clip.hpp"

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/string.hpp>
#include <godot_cpp/variant/variant.hpp>

#include <algorithm>
#include <string>
#include <vector>

namespace xpbd {

namespace {

std::string to_std_string(const godot::String& s) {
    godot::CharString cs = s.utf8();
    return std::string(cs.get_data(), static_cast<size_t>(cs.length()));
}

bool parse_vec3_track(const godot::Variant& val, std::vector<Vec3>& out) {
    out.clear();
    const godot::Variant::Type t = val.get_type();
    if (t == godot::Variant::PACKED_VECTOR3_ARRAY) {
        const godot::PackedVector3Array arr = val;
        const int64_t n = arr.size();
        if (n <= 0) return false;
        out.resize(static_cast<size_t>(n));
        const godot::Vector3* ptr = arr.ptr();
        for (int64_t i = 0; i < n; ++i) {
            out[i] = {ptr[i].x, ptr[i].y, ptr[i].z};
        }
        return true;
    }
    if (t == godot::Variant::ARRAY) {
        const godot::Array arr = val;
        const int64_t n = arr.size();
        if (n <= 0) return false;
        out.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const godot::Variant& elem = arr[i];
            if (elem.get_type() == godot::Variant::VECTOR3) {
                const godot::Vector3 v = elem;
                out[i] = {v.x, v.y, v.z};
            } else if (elem.get_type() == godot::Variant::ARRAY) {
                const godot::Array tup = elem;
                if (tup.size() >= 3) {
                    out[i] = {
                        static_cast<float>(double(tup[0])),
                        static_cast<float>(double(tup[1])),
                        static_cast<float>(double(tup[2]))
                    };
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return false;
}

uint32_t infer_frame_count(const godot::Dictionary& data) {
    if (data.has("frames")) {
        const int64_t f = int64_t(data["frames"]);
        if (f > 0) return static_cast<uint32_t>(f);
    }
    uint32_t max_frames = 0;
    if (data.has("bones") && data["bones"].get_type() == godot::Variant::DICTIONARY) {
        const godot::Dictionary bones = data["bones"];
        const godot::Array keys = bones.keys();
        for (int64_t i = 0; i < keys.size(); ++i) {
            const godot::Variant v = bones[keys[i]];
            if (v.get_type() == godot::Variant::PACKED_VECTOR3_ARRAY) {
                max_frames = std::max<uint32_t>(max_frames, static_cast<uint32_t>(godot::PackedVector3Array(v).size()));
            } else if (v.get_type() == godot::Variant::ARRAY) {
                max_frames = std::max<uint32_t>(max_frames, static_cast<uint32_t>(godot::Array(v).size()));
            }
        }
    }
    if (max_frames == 0 && data.has("root")) {
        const godot::Variant v = data["root"];
        if (v.get_type() == godot::Variant::PACKED_VECTOR3_ARRAY) {
            max_frames = static_cast<uint32_t>(godot::PackedVector3Array(v).size());
        } else if (v.get_type() == godot::Variant::ARRAY) {
            max_frames = static_cast<uint32_t>(godot::Array(v).size());
        }
    }
    return max_frames;
}

} // namespace

godot::Ref<XPBDPoseClip> XPBDPoseClip::from_dict(const godot::Dictionary& data) {
    godot::Ref<XPBDPoseClip> clip;
    clip.instantiate();

    const float fps = data.has("fps") ? static_cast<float>(double(data["fps"])) : 30.0f;
    const uint32_t frame_count = infer_frame_count(data);
    clip->core_.reset(fps, frame_count);

    // Optional root track
    if (data.has("root")) {
        std::vector<Vec3> root_samples;
        if (parse_vec3_track(data["root"], root_samples)) {
            clip->core_.set_root_offsets(std::move(root_samples));
        }
    }

    // Optional across dictionary
    godot::Dictionary across_dict;
    const bool has_across_dict = data.has("across") && data["across"].get_type() == godot::Variant::DICTIONARY;
    if (has_across_dict) {
        across_dict = data["across"];
    }

    // Bone direction tracks (+ paired across tracks if present)
    if (data.has("bones") && data["bones"].get_type() == godot::Variant::DICTIONARY) {
        const godot::Dictionary bones = data["bones"];
        const godot::Array keys = bones.keys();
        std::vector<Vec3> dirs;
        std::vector<Vec3> across;
        for (int64_t i = 0; i < keys.size(); ++i) {
            const godot::Variant& k = keys[i];
            const godot::String bname = k;
            if (!parse_vec3_track(bones[k], dirs)) continue;

            const std::vector<Vec3>* across_ptr = nullptr;
            if (has_across_dict && across_dict.has(k)) {
                if (parse_vec3_track(across_dict[k], across)) {
                    across_ptr = &across;
                }
            }
            clip->core_.add_bone_track(to_std_string(bname), dirs, across_ptr);
        }
    }

    // Arbitrary named extra Vec3 tracks (supports flat tracks like "blade", "fist"
    // as well as nested dictionaries like "sword": {"dir": [...], "edge": [...]} -> "sword.dir", "sword.edge").
    const godot::Array top_keys = data.keys();
    std::vector<Vec3> extra_samples;
    for (int64_t i = 0; i < top_keys.size(); ++i) {
        const godot::Variant& k = top_keys[i];
        const godot::String kstr = k;
        if (kstr == "fps" || kstr == "frames" || kstr == "bones" || kstr == "across" || kstr == "root") {
            continue;
        }
        const godot::Variant val = data[k];
        if (parse_vec3_track(val, extra_samples)) {
            clip->core_.add_extra_track(to_std_string(kstr), extra_samples);
        } else if (val.get_type() == godot::Variant::DICTIONARY) {
            const godot::Dictionary sub = val;
            const godot::Array sub_keys = sub.keys();
            const std::string prefix = to_std_string(kstr) + ".";
            for (int64_t j = 0; j < sub_keys.size(); ++j) {
                const godot::Variant& sk = sub_keys[j];
                if (parse_vec3_track(sub[sk], extra_samples)) {
                    clip->core_.add_extra_track(prefix + to_std_string(godot::String(sk)), extra_samples);
                }
            }
        }
    }

    clip->core_.finalize();
    return clip;
}

int32_t XPBDPoseClip::get_frame_count() const {
    return static_cast<int32_t>(core_.frame_count());
}

float XPBDPoseClip::get_fps() const {
    return core_.fps();
}

bool XPBDPoseClip::has_track(const godot::StringName& name) const {
    return core_.has_track(to_std_string(godot::String(name)));
}

godot::Vector3 XPBDPoseClip::sample_track(const godot::StringName& name, float frame, bool loop) const {
    const Vec3 v = core_.sample_track(to_std_string(godot::String(name)), frame, loop);
    return godot::Vector3(v.x, v.y, v.z);
}

godot::Vector3 XPBDPoseClip::sample_track_time(const godot::StringName& name, float time_sec, bool loop) const {
    const Vec3 v = core_.sample_track_time(to_std_string(godot::String(name)), time_sec, loop);
    return godot::Vector3(v.x, v.y, v.z);
}

godot::Vector3 XPBDPoseClip::sample_root(float frame, bool loop) const {
    const Vec3 v = core_.sample_root(frame, loop);
    return godot::Vector3(v.x, v.y, v.z);
}

godot::Vector3 XPBDPoseClip::sample_root_time(float time_sec, bool loop) const {
    const Vec3 v = core_.sample_root_time(time_sec, loop);
    return godot::Vector3(v.x, v.y, v.z);
}

godot::PackedStringArray XPBDPoseClip::get_bone_names() const {
    godot::PackedStringArray out;
    const auto& names = core_.bone_names();
    out.resize(static_cast<int64_t>(names.size()));
    for (size_t i = 0; i < names.size(); ++i) {
        out[static_cast<int64_t>(i)] = godot::String::utf8(names[i].c_str());
    }
    return out;
}

void XPBDPoseClip::_bind_methods() {
    godot::ClassDB::bind_static_method("XPBDPoseClip", godot::D_METHOD("from_dict", "data"), &XPBDPoseClip::from_dict);
    godot::ClassDB::bind_method(godot::D_METHOD("get_frame_count"), &XPBDPoseClip::get_frame_count);
    godot::ClassDB::bind_method(godot::D_METHOD("get_fps"), &XPBDPoseClip::get_fps);
    godot::ClassDB::bind_method(godot::D_METHOD("has_track", "name"), &XPBDPoseClip::has_track);
    godot::ClassDB::bind_method(godot::D_METHOD("sample_track", "name", "frame", "loop"), &XPBDPoseClip::sample_track, DEFVAL(false));
    godot::ClassDB::bind_method(godot::D_METHOD("sample_track_time", "name", "time_sec", "loop"), &XPBDPoseClip::sample_track_time, DEFVAL(false));
    godot::ClassDB::bind_method(godot::D_METHOD("sample_root", "frame", "loop"), &XPBDPoseClip::sample_root, DEFVAL(true));
    godot::ClassDB::bind_method(godot::D_METHOD("sample_root_time", "time_sec", "loop"), &XPBDPoseClip::sample_root_time, DEFVAL(true));
    godot::ClassDB::bind_method(godot::D_METHOD("get_bone_names"), &XPBDPoseClip::get_bone_names);
}

} // namespace xpbd
