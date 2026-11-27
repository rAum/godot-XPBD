#pragma once

#include "xpbd_types.hpp"

#include <vector>

namespace xpbd {

// Greedy graph coloring reorders constraints into independent color batches so
// no two constraints in the same batch share a particle. Enables 100%
// lock-free, deterministic multi-threaded Gauss-Seidel XPBD solving on CPU & GPU.
std::vector<ColorBatch> color_distance_constraints(
    std::vector<DistanceConstraint>& constraints,
    uint32_t particle_count
);

// When opposite_edge_only == true (fast Steam Deck mode), bending only writes (i2, i3),
// cutting batch count by ~3x (e.g. 16 batches -> 5 batches on cloth grids!).
std::vector<ColorBatch> color_bending_constraints(
    std::vector<BendingConstraint>& constraints,
    uint32_t particle_count,
    bool opposite_edge_only = true
);

std::vector<ColorBatch> color_volume_constraints(
    std::vector<VolumeConstraint>& constraints,
    uint32_t particle_count
);

std::vector<ColorBatch> color_neohookean_constraints(
    std::vector<NeoHookeanConstraint>& constraints,
    uint32_t particle_count
);

} // namespace xpbd
