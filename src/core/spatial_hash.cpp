#include "spatial_hash.hpp"

#include <algorithm>
#include <cstring>

namespace xpbd {

static uint32_t next_power_of_two(uint32_t v) {
    if (v <= 16) return 16;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

SpatialHashGrid::SpatialHashGrid(float cell_size, uint32_t table_size) {
    configure(cell_size, table_size);
}

void SpatialHashGrid::configure(float cell_size, uint32_t table_size) {
    cell_size_ = std::max(cell_size, 1e-4f);
    inv_cell_size_ = 1.0f / cell_size_;
    table_size_ = next_power_of_two(table_size);
    table_mask_ = table_size_ - 1;
    cell_start_.assign(table_size_ + 1, 0u);
    cell_cursor_.assign(table_size_, 0u);
}

void SpatialHashGrid::build(const float* pos_x, const float* pos_y, const float* pos_z, uint32_t count) {
    if (particle_hashes_.size() < count) {
        particle_hashes_.resize(count);
        dense_entries_.resize(count);
    }

    std::memset(cell_start_.data(), 0, (table_size_ + 1) * sizeof(uint32_t));

    // Pass 1: Hash and count per bucket
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t h = hash_coords(cell_coord(pos_x[i]), cell_coord(pos_y[i]), cell_coord(pos_z[i]));
        particle_hashes_[i] = h;
        cell_start_[h]++;
    }

    // Pass 2: Exclusive prefix sum
    uint32_t sum = 0;
    for (uint32_t h = 0; h < table_size_; ++h) {
        uint32_t c = cell_start_[h];
        cell_start_[h] = sum;
        cell_cursor_[h] = sum;
        sum += c;
    }
    cell_start_[table_size_] = sum;

    // Pass 3: Scatter particle indices into dense buckets
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t h = particle_hashes_[i];
        uint32_t dst = cell_cursor_[h]++;
        dense_entries_[dst] = i;
    }
}

} // namespace xpbd
