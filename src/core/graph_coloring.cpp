#include "graph_coloring.hpp"

#include <algorithm>
#include <cstdint>

namespace xpbd {

namespace {

template <typename ConstraintT, typename VisitParticlesFn>
std::vector<ColorBatch> color_constraints_impl(
    std::vector<ConstraintT>& constraints,
    uint32_t particle_count,
    VisitParticlesFn&& visit_particles
) {
    std::vector<ColorBatch> batches;
    const uint32_t n = static_cast<uint32_t>(constraints.size());
    if (n == 0 || particle_count == 0) return batches;

    std::vector<uint64_t> used_mask(particle_count, 0ull);
    std::vector<std::vector<uint32_t>> overflow_colors;
    std::vector<uint32_t> assigned_color(n, 0u);
    uint32_t max_color = 0;

    auto is_color_used = [&](uint32_t p, uint32_t c) -> bool {
        if (c < 64) return (used_mask[p] & (1ull << c)) != 0;
        if (overflow_colors.empty()) return false;
        const auto& vec = overflow_colors[p];
        return std::find(vec.begin(), vec.end(), c) != vec.end();
    };

    auto mark_color = [&](uint32_t p, uint32_t c) {
        if (c < 64) {
            used_mask[p] |= (1ull << c);
        } else {
            if (overflow_colors.empty()) overflow_colors.resize(particle_count);
            overflow_colors[p].push_back(c);
        }
    };

    for (uint32_t idx = 0; idx < n; ++idx) {
        uint64_t combined = 0ull;
        visit_particles(constraints[idx], [&](uint32_t p) {
            if (p < particle_count) combined |= used_mask[p];
        });

        uint32_t chosen = 0;
        if (~combined != 0ull) {
#if defined(__GNUC__) || defined(__clang__)
            chosen = static_cast<uint32_t>(__builtin_ctzll(~combined));
#else
            while ((combined & (1ull << chosen)) != 0ull) ++chosen;
#endif
        } else {
            chosen = 64;
            while (true) {
                bool conflict = false;
                visit_particles(constraints[idx], [&](uint32_t p) {
                    if (p < particle_count && is_color_used(p, chosen)) conflict = true;
                });
                if (!conflict) break;
                ++chosen;
            }
        }

        assigned_color[idx] = chosen;
        if (chosen > max_color) max_color = chosen;
        visit_particles(constraints[idx], [&](uint32_t p) {
            if (p < particle_count) mark_color(p, chosen);
        });
    }

    const uint32_t num_colors = max_color + 1;
    std::vector<uint32_t> counts(num_colors, 0u);
    for (uint32_t c : assigned_color) counts[c]++;

    batches.resize(num_colors);
    std::vector<uint32_t> offsets(num_colors, 0u);
    uint32_t running = 0;
    for (uint32_t c = 0; c < num_colors; ++c) {
        batches[c] = {running, counts[c]};
        offsets[c] = running;
        running += counts[c];
    }

    std::vector<ConstraintT> reordered(n);
    for (uint32_t idx = 0; idx < n; ++idx) {
        uint32_t c = assigned_color[idx];
        reordered[offsets[c]++] = constraints[idx];
    }
    constraints.swap(reordered);
    return batches;
}

} // namespace

std::vector<ColorBatch> color_distance_constraints(
    std::vector<DistanceConstraint>& constraints,
    uint32_t particle_count
) {
    return color_constraints_impl(constraints, particle_count, [](const DistanceConstraint& c, auto&& emit) {
        emit(c.i0);
        emit(c.i1);
    });
}

std::vector<ColorBatch> color_bending_constraints(
    std::vector<BendingConstraint>& constraints,
    uint32_t particle_count,
    bool opposite_edge_only
) {
    if (opposite_edge_only) {
        return color_constraints_impl(constraints, particle_count, [](const BendingConstraint& c, auto&& emit) {
            emit(c.i2);
            emit(c.i3);
        });
    }
    return color_constraints_impl(constraints, particle_count, [](const BendingConstraint& c, auto&& emit) {
        emit(c.i0);
        emit(c.i1);
        emit(c.i2);
        emit(c.i3);
    });
}

std::vector<ColorBatch> color_volume_constraints(
    std::vector<VolumeConstraint>& constraints,
    uint32_t particle_count
) {
    return color_constraints_impl(constraints, particle_count, [](const VolumeConstraint& c, auto&& emit) {
        emit(c.i0);
        emit(c.i1);
        emit(c.i2);
        emit(c.i3);
    });
}

std::vector<ColorBatch> color_neohookean_constraints(
    std::vector<NeoHookeanConstraint>& constraints,
    uint32_t particle_count
) {
    return color_constraints_impl(constraints, particle_count, [](const NeoHookeanConstraint& c, auto&& emit) {
        emit(c.i0);
        emit(c.i1);
        emit(c.i2);
        emit(c.i3);
    });
}

} // namespace xpbd
