#pragma once

#include "job_system.hpp"
#include "xpbd_types.hpp"

#include <cstdint>
#include <vector>

namespace xpbd {

// Exact layout metadata queried from Godot 4.7 RenderingServer for zero-allocation buffer packing
struct MeshVertexLayout {
    uint32_t vertex_count = 0;
    uint32_t vertex_stride = 12;        // Usually 12 bytes (3 x float32)
    uint32_t normal_tangent_stride = 4; // 4 bytes (oct normal) or 8 bytes (oct normal + oct tangent)
    uint32_t pos_offset = 0;
    uint32_t normal_offset = 0;
    uint32_t total_vertex_bytes = 0;
    bool normal_is_octahedral_u16 = true;
    bool has_tangents = false;          // True when surface includes ARRAY_TANGENT (normal maps!)
    bool is_interleaved = false;
};

// Matches Godot's Vector3::octahedron_encode() -> uint16[2] packing bit-for-bit.
inline void encode_octahedral_normal_u16(float nx, float ny, float nz, uint16_t& out_x, uint16_t& out_y) {
    float l1 = std::abs(nx) + std::abs(ny) + std::abs(nz);
    if (l1 < 1e-8f) {
        nx = 0.0f; ny = 1.0f; nz = 0.0f;
        l1 = 1.0f;
    }
    float inv_l1 = 1.0f / l1;
    nx *= inv_l1;
    ny *= inv_l1;
    nz *= inv_l1;

    float ox, oy;
    if (nz >= 0.0f) {
        ox = nx;
        oy = ny;
    } else {
        ox = (1.0f - std::abs(ny)) * (nx >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - std::abs(nx)) * (ny >= 0.0f ? 1.0f : -1.0f);
    }
    ox = std::clamp(ox * 0.5f + 0.5f, 0.0f, 1.0f);
    oy = std::clamp(oy * 0.5f + 0.5f, 0.0f, 1.0f);

    out_x = static_cast<uint16_t>(ox * 65535.0f + 0.5f);
    out_y = static_cast<uint16_t>(oy * 65535.0f + 0.5f);
}

// Matches Godot's Vector3::octahedron_tangent_encode(sign) -> uint16[2] packing bit-for-bit.
// Encodes tangent direction + bitangent sign so normal-mapped PBR cloth shades accurately while folding!
inline void encode_octahedral_tangent_u16(float tx, float ty, float tz, float sign, uint16_t& out_x, uint16_t& out_y) {
    float l1 = std::abs(tx) + std::abs(ty) + std::abs(tz);
    if (l1 < 1e-8f) {
        tx = 1.0f; ty = 0.0f; tz = 0.0f;
        l1 = 1.0f;
    }
    float inv_l1 = 1.0f / l1;
    tx *= inv_l1;
    ty *= inv_l1;
    tz *= inv_l1;

    float ox, oy;
    if (tz >= 0.0f) {
        ox = tx;
        oy = ty;
    } else {
        ox = (1.0f - std::abs(ty)) * (tx >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - std::abs(tx)) * (ty >= 0.0f ? 1.0f : -1.0f);
    }
    ox = std::clamp(ox * 0.5f + 0.5f, 0.0f, 1.0f);
    oy = std::clamp(oy * 0.5f + 0.5f, 0.0f, 1.0f);

    constexpr float bias = 1.0f / 32767.0f;
    oy = std::max(oy, bias);
    oy = oy * 0.5f + 0.5f;
    oy = (sign >= 0.0f) ? oy : (1.0f - oy);

    out_x = static_cast<uint16_t>(std::clamp(ox, 0.0f, 1.0f) * 65535.0f + 0.5f);
    out_y = static_cast<uint16_t>(std::clamp(oy, 0.0f, 1.0f) * 65535.0f + 0.5f);
}

// Compute smooth area-weighted vertex normals from active triangles.
void compute_smooth_normals(
    const ParticleSystemSoA& particles,
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    AlignedVector<float>& out_nx,
    AlignedVector<float>& out_ny,
    AlignedVector<float>& out_nz,
    JobSystem* jobs = nullptr
);

// Compute smooth vertex normals AND UV-aligned Gram-Schmidt tangents + handedness sign
// for normal-mapped PBR cloth & leather materials.
void compute_smooth_normals_and_tangents(
    const ParticleSystemSoA& particles,
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    const std::vector<float>& particle_uvs, // 2 floats per physics particle
    AlignedVector<float>& out_nx,
    AlignedVector<float>& out_ny,
    AlignedVector<float>& out_nz,
    AlignedVector<float>& out_tx,
    AlignedVector<float>& out_ty,
    AlignedVector<float>& out_tz,
    AlignedVector<float>& out_tsign,
    JobSystem* jobs = nullptr
);

void pack_rendering_server_vertex_buffer(
    const ParticleSystemSoA& particles,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes,
    JobSystem* jobs = nullptr
);

// Pack welded physics particles (positions, normals, and optional tangents) back into an arbitrary
// render mesh with split UV/normal seams via `render_to_particle`.
void pack_rendering_server_vertex_buffer_mapped(
    const ParticleSystemSoA& particles,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const std::vector<uint32_t>& render_to_particle,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes,
    JobSystem* jobs = nullptr,
    const AlignedVector<float>* tx = nullptr,
    const AlignedVector<float>* ty = nullptr,
    const AlignedVector<float>* tz = nullptr,
    const AlignedVector<float>* tsign = nullptr
);

void pack_active_index_buffer(
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    bool use_16bit_indices,
    uint8_t* dst_index_bytes
);

void build_rope_tube_geometry(
    const ParticleSystemSoA& rope_particles,
    float radius,
    uint32_t radial_segments,
    AlignedVector<float>& out_px,
    AlignedVector<float>& out_py,
    AlignedVector<float>& out_pz,
    AlignedVector<float>& out_nx,
    AlignedVector<float>& out_ny,
    AlignedVector<float>& out_nz
);

void pack_rope_tube_vertex_buffer(
    const AlignedVector<float>& px,
    const AlignedVector<float>& py,
    const AlignedVector<float>& pz,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes
);

// Pack rigid interlocking chain-link transforms (12 floats per segment = Godot MultiMesh 3D transform)
// using a parallel-transport Bishop frame with alternating 90-degree axial link rotation!
void pack_chain_links_multimesh_buffer(
    const ParticleSystemSoA& rope_particles,
    float link_scale_xy,
    float link_length_scale,
    float* out_floats // Must hold (rope_particles.count - 1) * 12 floats
);

} // namespace xpbd
