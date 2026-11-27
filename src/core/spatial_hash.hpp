#pragma once

#include "xpbd_types.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace xpbd {

// Zero-allocation-per-frame flat spatial hash grid with bucket-sorted SoA reordering!
// Reordering particles into bucket order turns 27 random L3 cache misses per particle
// into sequential L1/L2 streaming scans (2x-3x speedup on CPU PBF fluids!).
class SpatialHashGrid {
public:
    explicit SpatialHashGrid(float cell_size = 0.1f, uint32_t table_size = 65536);

    void configure(float cell_size, uint32_t table_size);

    void build(const float* pos_x, const float* pos_y, const float* pos_z, uint32_t count);

    template <typename Callback>
    inline void query_neighbors_3x3x3(float px, float py, float pz, Callback&& cb) const {
        int32_t cx = cell_coord(px);
        int32_t cy = cell_coord(py);
        int32_t cz = cell_coord(pz);

        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    uint32_t h = hash_coords(cx + dx, cy + dy, cz + dz);
                    uint32_t start = cell_start_[h];
                    uint32_t end = cell_start_[h + 1];
                    for (uint32_t k = start; k < end; ++k) {
                        cb(dense_entries_[k]);
                    }
                }
            }
        }
    }

    // Iterate dense bucket-sorted slot indices [start, end) directly (for cache-coherent sorted SoA arrays!)
    template <typename Callback>
    inline void query_sorted_ranges_3x3x3(float px, float py, float pz, Callback&& cb) const {
        int32_t cx = cell_coord(px);
        int32_t cy = cell_coord(py);
        int32_t cz = cell_coord(pz);

        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    uint32_t h = hash_coords(cx + dx, cy + dy, cz + dz);
                    uint32_t start = cell_start_[h];
                    uint32_t end = cell_start_[h + 1];
                    if (start < end) {
                        cb(start, end);
                    }
                }
            }
        }
    }

    const uint32_t* dense_entries() const { return dense_entries_.data(); }
    float cell_size() const { return cell_size_; }
    uint32_t table_size() const { return table_size_; }

private:
    inline int32_t cell_coord(float v) const {
        return static_cast<int32_t>(std::floor(v * inv_cell_size_));
    }

    inline uint32_t hash_coords(int32_t xi, int32_t yi, int32_t zi) const {
        uint32_t h = (static_cast<uint32_t>(xi) * 92837111u) ^
                     (static_cast<uint32_t>(yi) * 689287499u) ^
                     (static_cast<uint32_t>(zi) * 283923481u);
        return h & table_mask_;
    }

    float cell_size_ = 0.1f;
    float inv_cell_size_ = 10.0f;
    uint32_t table_size_ = 65536;
    uint32_t table_mask_ = 65535;

    std::vector<uint32_t> cell_start_;
    std::vector<uint32_t> cell_cursor_;
    std::vector<uint32_t> particle_hashes_;
    std::vector<uint32_t> dense_entries_;
};

} // namespace xpbd
