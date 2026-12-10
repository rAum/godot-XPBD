#pragma once

#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// Watertight Planar Triangle Mesh Slicer (Concave Meshes + Hole-Bridging Ear Clipping)
//
// Slices any closed (or multi-loop) triangle mesh along a plane into two closed,
// volumetric halves. Cut cross-sections are chained into closed 2D contours,
// holes are bridged into their parent contours, and each contour is triangulated
// via ear-clipping into a dedicated interior cap surface (ideal for triplanar
// procedural cross-section shaders: flesh/bone, wood rings, stone, sheared metal).
// -----------------------------------------------------------------------------
struct SliceVertex {
    Vec3 pos{0, 0, 0};
    Vec3 normal{0, 1, 0};
    float u = 0.0f;
    float v = 0.0f;
};

struct SliceMeshHalf {
    std::vector<SliceVertex> exterior_verts;
    std::vector<uint32_t> exterior_indices;
    std::vector<SliceVertex> cap_verts;
    std::vector<uint32_t> cap_indices;
    float signed_volume = 0.0f;
    Vec3 cap_centroid{0, 0, 0};
    float cap_area = 0.0f;

    bool empty() const { return exterior_indices.empty() && cap_indices.empty(); }
};

struct SliceMeshResult {
    bool did_slice = false;
    SliceMeshHalf pos_half; // dot(p - plane_pt, plane_n) >= 0 (cap normal = -plane_n)
    SliceMeshHalf neg_half; // dot(p - plane_pt, plane_n) <= 0 (cap normal = +plane_n)
};

// Slice a triangle mesh (verts + triangle indices, Godot CW front-face winding by default)
// along the plane (plane_pt, plane_n). Returns true when the plane actually splits the mesh.
bool slice_triangle_mesh(
    const std::vector<SliceVertex>& verts,
    const std::vector<uint32_t>& indices,
    const Vec3& plane_pt,
    const Vec3& plane_n,
    SliceMeshResult& out,
    bool godot_cw_winding = true
);

// Exact signed volume of a closed triangle mesh (positive for outward-facing triangles).
float compute_mesh_signed_volume(
    const std::vector<SliceVertex>& verts,
    const std::vector<uint32_t>& indices,
    bool godot_cw_winding = true
);

} // namespace xpbd
