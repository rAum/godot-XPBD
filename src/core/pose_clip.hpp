#pragma once

#include "xpbd_types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Immutable, cache-friendly baked animation clip (pure C++20, zero Godot deps).
//
// Frame-major layout for bone directions and across vectors:
//   bone_dirs_[frame * bone_count_ + clip_bone_idx]
//   across_dirs_[frame * across_count_ + across_idx]
// Sampling all bones at (i0, i1) reads two sequential cache lines per frame.
// -----------------------------------------------------------------------------
class PoseClipData {
public:
    PoseClipData();

    // Unique monotonic ID used for safe clip-to-rig binding cache lookups.
    uint64_t id() const { return id_; }

    float fps() const { return fps_; }
    uint32_t frame_count() const { return frame_count_; }
    uint32_t bone_count() const { return static_cast<uint32_t>(bone_names_.size()); }
    uint32_t across_count() const { return across_count_; }
    bool has_root() const { return !root_offsets_.empty(); }

    const std::vector<std::string>& bone_names() const { return bone_names_; }
    const std::vector<int32_t>& bone_to_across() const { return bone_to_across_; }

    // Builder API (called once at clip load time, never per frame).
    void reset(float fps, uint32_t frame_count);
    void set_root_offsets(std::vector<Vec3> offsets);
    void add_bone_track(const std::string& bone_name,
                        const std::vector<Vec3>& dirs,
                        const std::vector<Vec3>* across = nullptr);
    void add_extra_track(const std::string& track_name, const std::vector<Vec3>& samples);
    void finalize();

    // Compute frame indices (i0, i1) and interpolation factor frac in [0, 1] from a frame index (spec 4.1).
    void compute_frame_indices(float frame, bool loop, uint32_t& i0, uint32_t& i1, float& frac) const;

    // Compute frame indices from a normalized phase in [0, 1] (for cross-length clip blending).
    void compute_phase_indices(float phase01, bool loop, uint32_t& i0, uint32_t& i1, float& frac) const;

    // Raw frame row pointers (valid after finalize(); frame < frame_count_).
    inline const Vec3* bone_frame_ptr(uint32_t frame) const {
        return bone_dirs_.data() + static_cast<size_t>(frame) * bone_count_;
    }

    inline const Vec3* across_frame_ptr(uint32_t frame) const {
        return across_dirs_.data() + static_cast<size_t>(frame) * across_count_;
    }

    // Sample optional root offset track at `frame` or `time_sec` (lerped, not normalized).
    Vec3 sample_root(float frame, bool loop = true) const;
    Vec3 sample_root_time(float time_sec, bool loop = true) const { return sample_root(time_sec * fps_, loop); }

    // Query and sample arbitrary named extra Vec3 tracks at `frame` or `time_sec` (lerped, normalized).
    bool has_track(const std::string& name) const;
    int32_t find_track_index(const std::string& name) const;
    Vec3 sample_track(const std::string& name, float frame, bool loop = false) const;
    Vec3 sample_track_time(const std::string& name, float time_sec, bool loop = false) const {
        return sample_track(name, time_sec * fps_, loop);
    }
    Vec3 sample_track_by_index(int32_t track_idx, float frame, bool loop = false) const;

private:
    struct TempBoneTrack {
        std::string name;
        std::vector<Vec3> dirs;
        std::vector<Vec3> across;
        bool has_across = false;
    };

    uint64_t id_ = 0;
    float fps_ = 30.0f;
    uint32_t frame_count_ = 0;
    uint32_t bone_count_ = 0;
    uint32_t across_count_ = 0;

    // Staging data populated before finalize(), cleared on finalize().
    std::vector<TempBoneTrack> staging_bones_;

    // Finalized contiguous storage.
    std::vector<std::string> bone_names_;
    std::vector<int32_t> bone_to_across_; // [clip_bone_idx] -> across_idx or -1
    std::vector<Vec3> bone_dirs_;         // [frame * bone_count_ + clip_bone_idx]
    std::vector<Vec3> across_dirs_;       // [frame * across_count_ + across_idx]
    std::vector<Vec3> root_offsets_;      // [frame]

    // Named extra Vec3 tracks (track-major: [track_idx * frame_count_ + frame]).
    std::unordered_map<std::string, uint32_t> track_map_;
    std::vector<Vec3> extra_tracks_;
};

} // namespace xpbd
