#pragma once

#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// -----------------------------------------------------------------------------
// SOTA 3D Convex Voronoi Fracture & Geometry Engine (Pure C++20)
//
// Exact half-space Sutherland-Hodgman 3D convex polyhedron clipping:
//   - Generates true jagged, irregular 3D Voronoi polyhedra from any convex
//     base shape (boxes, walls, pillars, floor slabs, smooth cylindrical barrels)
//   - Supports anisotropic seed distributions:
//       * ISOTROPIC      -> craggy angular concrete / masonry rubble
//       * WOOD_SPLINTER  -> elongated axial wood staves & fibrous splinters
//       * RADIAL_IMPACT  -> dense spiderweb / glass & blast-core radial shards
//   - Tags every polygon face as EXTERIOR (clean architectural surface + smooth
//     original normals so intact meshes have ZERO visible fracture seams!) vs
//     INTERIOR (newly cleaved rough fractured core with planar UVs)
//   - Extracts EXACT shared fracture polygon contact_area, contact_centroid,
//     and contact_normal between adjacent Voronoi cells for 6-DOF bond graphs
//   - Computes exact polyhedron volume, center of mass, and convex hull vertices
//     for accurate rigid-body inertia and convex collision!
// -----------------------------------------------------------------------------

enum class FracturePattern : uint8_t {
    ISOTROPIC     = 0, // Concrete / stone / masonry angular rubble
    WOOD_SPLINTER = 1, // Elongated along Y axis (wood planks, barrel staves)
    RADIAL_SHARDS = 2  // Radial concentric web (glass panes, localized blast craters)
};

struct PolyFace {
    std::vector<Vec3> verts;        // CCW winding looking from outside
    std::vector<Vec3> vert_normals; // Optional per-vertex smooth normal (e.g. cylinder barrel)
    Vec3 normal{0, 1, 0};
    bool is_interior = false;       // true = newly fractured internal plane
    int32_t neighbor_cell = -1;     // Voronoi cell index across this shared face (-1 = exterior)
};

struct ConvexPolyhedron {
    std::vector<PolyFace> faces;
    std::vector<Vec3> unique_verts; // Deduplicated hull vertices (in cell-local COM space after recentering)
    Vec3 centroid{0, 0, 0};         // Center of mass in source space
    Vec3 half_extents{0.1f, 0.1f, 0.1f};
    float volume = 0.0f;
    // Unique (undirected) edge directions for edge-edge contact tests; left empty for very faceted
    // hulls. Filled by the destruction solver when the hull becomes a chunk.
    std::vector<Vec3> edge_dirs;
    bool edge_dirs_cached = false;
    float bound_radius = 0.0f;      // Farthest hull vertex from the centre; 0 = not computed

    bool empty() const { return faces.empty(); }
};

struct VoronoiAdjacency {
    uint32_t cell_a = 0;
    uint32_t cell_b = 0;
    Vec3 contact_point{0, 0, 0};
    Vec3 contact_normal{0, 1, 0}; // Unit vector A -> B
    float contact_area = 0.0f;
};

struct VoronoiFractureResult {
    std::vector<ConvexPolyhedron> cells; // Each cell recentered around its own exact COM (centroid stores world offset)
    std::vector<VoronoiAdjacency> bonds; // Exact shared Voronoi interface faces between neighboring cells
};

// Packed renderable vertex for single-draw-call GPU transform-palette rendering!
struct PackedChunkVertex {
    Vec3 pos;
    Vec3 normal;
    float u = 0.0f;
    float v = 0.0f;
    uint32_t chunk_id = 0;
    float is_interior = 0.0f; // 0.0 = exterior clean surface, 1.0 = rough interior fracture core
    float color[4] = {1, 1, 1, 1};
};

// Base convex primitive builders (centered at origin)
ConvexPolyhedron make_convex_box(const Vec3& half_extents);
ConvexPolyhedron make_convex_cylinder(float radius, float height, uint32_t sides = 16);

// Convex hull of an arbitrary point cloud (source space, NOT recentered: call finalize_convex_polyhedron).
// Coplanar hull triangles are merged into proper polygon faces. Large clouds are reduced to their
// extreme points first. Returns an empty polyhedron for flat / degenerate input.
ConvexPolyhedron make_convex_hull(const std::vector<Vec3>& points);

// Clip a convex polyhedron against half-space: dot(p - plane_pt, plane_n) <= 0
// (keeps the negative side of plane_n; caps the cut with a new interior face tagged neighbor_id)
bool clip_polyhedron_halfspace(
    ConvexPolyhedron& poly,
    const Vec3& plane_pt,
    const Vec3& plane_n,
    int32_t neighbor_id,
    Vec3* out_cap_centroid = nullptr,
    float* out_cap_area = nullptr
);

// Compute exact volume, center of mass, unique hull vertices, and recenter polyhedron around its COM
void finalize_convex_polyhedron(ConvexPolyhedron& poly);

// Fracture any convex base shape into `cell_count` exact 3D Voronoi convex polyhedra + shared bonds
VoronoiFractureResult fracture_convex_voronoi(
    const ConvexPolyhedron& base_shape,
    uint32_t cell_count,
    FracturePattern pattern = FracturePattern::ISOTROPIC,
    uint32_t rng_seed = 1337u,
    const Vec3& focus_point = {0, 0, 0}
);

// Triangulate a convex polyhedron into PackedChunkVertex + triangle indices with planar UVs.
// When `displace_interior` is true, interior Voronoi fracture faces are subdivided and displaced
// with symmetric canonical-normal 3D noise so broken edges look craggy & rocky while still
// interlocking seamlessly with ZERO gaps when intact!
void append_polyhedron_mesh(
    const ConvexPolyhedron& poly,
    uint32_t chunk_id,
    const float base_color[4],
    float uv_scale,
    std::vector<PackedChunkVertex>& out_verts,
    std::vector<uint32_t>& out_indices,
    bool displace_interior = false,
    float interior_roughness_amp = 0.024f,
    const Vec3& world_rest_offset = {0, 0, 0}
);

// Build a single jagged irregular rock/splinter convex mesh (for Layer-2 visual debris MultiMesh!)
ConvexPolyhedron make_jagged_debris_polyhedron(uint32_t rng_seed = 777u);

} // namespace xpbd
