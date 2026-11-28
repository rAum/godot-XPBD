#pragma once

#include "xpbd_solver.hpp"
#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

struct GeneratedMesh {
    std::vector<uint32_t> indices;
    std::vector<float> uvs; // 2 floats per vertex (u, v)
};

// Result of importing an arbitrary 3D triangle mesh (e.g. GLTF / ArrayMesh cape, banner, curtain).
// Coincident render vertices (UV seams / split normals) are welded into unique physics particles
// while `render_to_particle` preserves 1-to-1 mapping back to the original render vertex buffer!
struct ImportedMeshResult {
    std::vector<uint32_t> render_to_particle; // Size = original render vertex count
    std::vector<uint32_t> physics_triangles;  // Triangle indices in welded particle space
    uint32_t welded_particle_count = 0;
    uint32_t pinned_particle_count = 0;
    uint32_t structural_edge_count = 0;
    uint32_t bending_edge_count = 0;
};

GeneratedMesh build_cloth_grid(
    XPBDSolver& solver,
    uint32_t cols,
    uint32_t rows,
    float width,
    float height,
    const Vec3& origin,
    bool vertical,
    bool pin_top_corners,
    bool pin_top_edge,
    float stretch_compliance,
    float bend_compliance,
    float break_strain = 0.0f
);

// Result of resolving artist-painted RGBA vertex colors on an imported cloth mesh.
// Supports Red+Green, Green-only (R=0, G=0..1 tether slack), and Red-only (R>0.5 pin, G=0) workflows.
struct ResolvedClothVertexColors {
    std::vector<float> pin_weights;      // > 0.5 pins particle (inv_mass = 0)
    std::vector<float> tether_weights;   // [0..1] multiplier for max_distance_scale
    bool has_explicit_painting = false;  // When true, disables auto_pin_top_band fallback
};

ResolvedClothVertexColors resolve_cloth_vertex_colors(
    const float* red_channel,
    const float* green_channel,
    uint32_t vertex_count
);

// Import ANY triangle mesh into XPBDSolver with automatic UV-seam welding, edge/bending extraction,
// and vertex-color pinning (pin_weights[v] > 0.5) or automatic top-Y band pinning fallback.
ImportedMeshResult import_arbitrary_cloth_mesh(
    XPBDSolver& solver,
    const Vec3* render_vertices,
    uint32_t render_vertex_count,
    const uint32_t* triangle_indices,
    uint32_t index_count,
    const float* pin_weights, // Optional (nullptr if none); values > 0.5 pin the particle
    float auto_pin_top_band,  // If no pin_weights pinned anything, pin verts within top band [0..1] of height
    float stretch_compliance,
    float bend_compliance,
    float break_strain = 0.0f,
    float weld_epsilon = 1e-4f
);

void build_rope_chain(
    XPBDSolver& solver,
    uint32_t segments,
    const Vec3& start,
    const Vec3& end,
    bool pin_start,
    bool pin_end,
    float stretch_compliance,
    float bend_compliance
);

GeneratedMesh build_destructible_tet_box(
    XPBDSolver& solver,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    const Vec3& origin,
    const Vec3& size,
    float edge_compliance,
    float volume_compliance,
    float break_strain
);

// Watertight CW geodesic icosphere for closed-mesh overpressure soft bodies (balloons, tires, slimes)
GeneratedMesh build_pressure_icosphere(
    XPBDSolver& solver,
    uint32_t subdivisions,
    float radius,
    const Vec3& center,
    float stretch_compliance,
    float bend_compliance,
    float break_strain = 0.0f
);

// Stable Neo-Hookean FEM tetrahedral grid box with optional plastic deformation
GeneratedMesh build_neohookean_tet_box(
    XPBDSolver& solver,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    const Vec3& origin,
    const Vec3& size,
    float youngs_modulus,
    float poisson_ratio,
    float plastic_yield = 0.0f,
    float plastic_rate = 0.0f
);

// Coarse tetrahedral cage barycentric embedding: simulates a lightweight Neo-Hookean tet cage
// (e.g. 4x4x4) and deforms an arbitrary high-resolution artist ArrayMesh smoothly at runtime!
struct CageBinding {
    uint32_t tet_v[4] = {0, 0, 0, 0};
    float w[4] = {1.0f, 0.0f, 0.0f, 0.0f};
};

struct CageEmbedding {
    std::vector<CageBinding> bindings; // Size = high-res render vertex count
};

CageEmbedding build_embedded_neohookean_cage(
    XPBDSolver& solver,
    const Vec3* render_vertices,
    uint32_t render_vertex_count,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    float padding,
    float youngs_modulus,
    float poisson_ratio,
    float plastic_yield = 0.0f,
    float plastic_rate = 0.0f
);

void evaluate_cage_embedding(
    const CageEmbedding& embedding,
    const ParticleSystemSoA& cage_particles,
    ParticleSystemSoA& out_render_particles,
    JobSystem* jobs = nullptr
);

} // namespace xpbd
