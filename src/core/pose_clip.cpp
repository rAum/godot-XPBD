#include "pose_clip.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace xpbd {

namespace {
std::atomic<uint64_t> g_next_clip_id{1};

Vec3 fetch_clamped(const std::vector<Vec3>& src, uint32_t frame) {
    if (src.empty()) return {0.0f, 0.0f, 0.0f};
    if (frame < src.size()) return src[frame];
    return src.back();
}
} // namespace

PoseClipData::PoseClipData() : id_(g_next_clip_id.fetch_add(1, std::memory_order_relaxed)) {}

void PoseClipData::reset(float fps, uint32_t frame_count) {
    fps_ = (fps > 0.0f) ? fps : 30.0f;
    frame_count_ = frame_count;
    bone_count_ = 0;
    across_count_ = 0;
    staging_bones_.clear();
    bone_names_.clear();
    bone_to_across_.clear();
    bone_dirs_.clear();
    across_dirs_.clear();
    root_offsets_.clear();
    track_map_.clear();
    extra_tracks_.clear();
}

void PoseClipData::set_root_offsets(std::vector<Vec3> offsets) {
    if (offsets.empty() || frame_count_ == 0) {
        root_offsets_.clear();
        return;
    }
    root_offsets_.resize(frame_count_);
    for (uint32_t f = 0; f < frame_count_; ++f) {
        root_offsets_[f] = fetch_clamped(offsets, f);
    }
}

void PoseClipData::add_bone_track(const std::string& bone_name,
                                  const std::vector<Vec3>& dirs,
                                  const std::vector<Vec3>* across) {
    if (bone_name.empty() || dirs.empty()) return;
    TempBoneTrack track;
    track.name = bone_name;
    track.dirs = dirs;
    if (across && !across->empty()) {
        track.across = *across;
        track.has_across = true;
    }
    staging_bones_.push_back(std::move(track));
}

void PoseClipData::add_extra_track(const std::string& track_name, const std::vector<Vec3>& samples) {
    if (track_name.empty() || samples.empty() || frame_count_ == 0) return;
    auto it = track_map_.find(track_name);
    uint32_t idx = 0;
    if (it != track_map_.end()) {
        idx = it->second;
    } else {
        idx = static_cast<uint32_t>(track_map_.size());
        track_map_[track_name] = idx;
        extra_tracks_.resize(static_cast<size_t>(idx + 1u) * frame_count_);
    }
    Vec3* dst = extra_tracks_.data() + static_cast<size_t>(idx) * frame_count_;
    for (uint32_t f = 0; f < frame_count_; ++f) {
        dst[f] = fetch_clamped(samples, f);
    }
}

void PoseClipData::finalize() {
    bone_count_ = static_cast<uint32_t>(staging_bones_.size());
    bone_names_.resize(bone_count_);
    bone_to_across_.assign(bone_count_, -1);

    across_count_ = 0;
    for (uint32_t b = 0; b < bone_count_; ++b) {
        bone_names_[b] = staging_bones_[b].name;
        if (staging_bones_[b].has_across) {
            bone_to_across_[b] = static_cast<int32_t>(across_count_++);
        }
    }

    bone_dirs_.assign(static_cast<size_t>(frame_count_) * bone_count_, Vec3{0.0f, 1.0f, 0.0f});
    across_dirs_.assign(static_cast<size_t>(frame_count_) * across_count_, Vec3{1.0f, 0.0f, 0.0f});

    for (uint32_t f = 0; f < frame_count_; ++f) {
        Vec3* dir_row = bone_dirs_.data() + static_cast<size_t>(f) * bone_count_;
        Vec3* across_row = across_dirs_.data() + static_cast<size_t>(f) * across_count_;
        for (uint32_t b = 0; b < bone_count_; ++b) {
            dir_row[b] = fetch_clamped(staging_bones_[b].dirs, f);
            const int32_t aidx = bone_to_across_[b];
            if (aidx >= 0) {
                across_row[aidx] = fetch_clamped(staging_bones_[b].across, f);
            }
        }
    }

    staging_bones_.clear();
    staging_bones_.shrink_to_fit();
}

void PoseClipData::compute_frame_indices(float time, bool loop, uint32_t& i0, uint32_t& i1, float& frac) const {
    if (frame_count_ <= 1u) {
        i0 = 0;
        i1 = 0;
        frac = 0.0f;
        return;
    }
    const float raw = time * fps_;
    if (loop) {
        const float fc = static_cast<float>(frame_count_);
        float f = std::fmod(raw, fc);
        if (f < 0.0f) f += fc;
        const float fl = std::floor(f);
        i0 = static_cast<uint32_t>(fl) % frame_count_;
        i1 = (i0 + 1u) % frame_count_;
        frac = f - fl;
    } else {
        const float max_f = static_cast<float>(frame_count_ - 1u);
        const float f = std::clamp(raw, 0.0f, max_f);
        i0 = static_cast<uint32_t>(f);
        i1 = std::min(i0 + 1u, frame_count_ - 1u);
        frac = f - static_cast<float>(i0);
    }
}

void PoseClipData::compute_phase_indices(float phase01, bool loop, uint32_t& i0, uint32_t& i1, float& frac) const {
    if (frame_count_ <= 1u) {
        i0 = 0;
        i1 = 0;
        frac = 0.0f;
        return;
    }
    if (loop) {
        const float fc = static_cast<float>(frame_count_);
        float f = std::fmod(phase01 * fc, fc);
        if (f < 0.0f) f += fc;
        const float fl = std::floor(f);
        i0 = static_cast<uint32_t>(fl) % frame_count_;
        i1 = (i0 + 1u) % frame_count_;
        frac = f - fl;
    } else {
        const float max_f = static_cast<float>(frame_count_ - 1u);
        const float f = std::clamp(phase01 * max_f, 0.0f, max_f);
        i0 = static_cast<uint32_t>(f);
        i1 = std::min(i0 + 1u, frame_count_ - 1u);
        frac = f - static_cast<float>(i0);
    }
}

Vec3 PoseClipData::sample_root(float time, bool loop) const {
    if (root_offsets_.empty() || frame_count_ == 0) return {0.0f, 0.0f, 0.0f};
    uint32_t i0 = 0, i1 = 0;
    float frac = 0.0f;
    compute_frame_indices(time, loop, i0, i1, frac);
    const Vec3& a = root_offsets_[i0];
    const Vec3& b = root_offsets_[i1];
    return a + (b - a) * frac;
}

bool PoseClipData::has_track(const std::string& name) const {
    return track_map_.find(name) != track_map_.end();
}

int32_t PoseClipData::find_track_index(const std::string& name) const {
    auto it = track_map_.find(name);
    return (it == track_map_.end()) ? -1 : static_cast<int32_t>(it->second);
}

Vec3 PoseClipData::sample_track(const std::string& name, float time, bool loop) const {
    return sample_track_by_index(find_track_index(name), time, loop);
}

Vec3 PoseClipData::sample_track_by_index(int32_t track_idx, float time, bool loop) const {
    if (track_idx < 0 || frame_count_ == 0) return {0.0f, 0.0f, 0.0f};
    const size_t offset = static_cast<size_t>(track_idx) * frame_count_;
    if (offset + frame_count_ > extra_tracks_.size()) return {0.0f, 0.0f, 0.0f};
    uint32_t i0 = 0, i1 = 0;
    float frac = 0.0f;
    compute_frame_indices(time, loop, i0, i1, frac);
    const Vec3& a = extra_tracks_[offset + i0];
    const Vec3& b = extra_tracks_[offset + i1];
    return a + (b - a) * frac;
}

} // namespace xpbd
