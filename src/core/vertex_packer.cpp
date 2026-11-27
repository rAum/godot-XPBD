#include "vertex_packer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xpbd {

void compute_smooth_normals(
    const ParticleSystemSoA& particles,
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    AlignedVector<float>& out_nx,
    AlignedVector<float>& out_ny,
    AlignedVector<float>& out_nz,
    JobSystem* jobs
) {
    const uint32_t vcount = particles.count;
    out_nx.assign(vcount, 0.0f);
    out_ny.assign(vcount, 0.0f);
    out_nz.assign(vcount, 0.0f);

    const float* __restrict px = particles.pos_x.data();
    const float* __restrict py = particles.pos_y.data();
    const float* __restrict pz = particles.pos_z.data();
    float* __restrict nx = out_nx.data();
    float* __restrict ny = out_ny.data();
    float* __restrict nz = out_nz.data();

    const uint32_t tri_count = static_cast<uint32_t>(triangles.size() / 3);
    const bool has_active = (triangle_active.size() == tri_count);

    for (uint32_t t = 0; t < tri_count; ++t) {
        if (has_active && !triangle_active[t]) continue;
        uint32_t i0 = triangles[t * 3 + 0];
        uint32_t i1 = triangles[t * 3 + 1];
        uint32_t i2 = triangles[t * 3 + 2];

        float e1x = px[i1] - px[i0], e1y = py[i1] - py[i0], e1z = pz[i1] - pz[i0];
        float e2x = px[i2] - px[i0], e2y = py[i2] - py[i0], e2z = pz[i2] - pz[i0];

        // Godot 4 front faces use clockwise (CW) winding -> outward normal is e2 x e1.
        float fx = e2y * e1z - e2z * e1y;
        float fy = e2z * e1x - e2x * e1z;
        float fz = e2x * e1y - e2y * e1x;

        nx[i0] += fx; ny[i0] += fy; nz[i0] += fz;
        nx[i1] += fx; ny[i1] += fy; nz[i1] += fz;
        nx[i2] += fx; ny[i2] += fy; nz[i2] += fz;
    }

    auto normalize_range = [=](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            float x = nx[i], y = ny[i], z = nz[i];
            float len_sq = x * x + y * y + z * z;
            if (len_sq > 1e-12f) {
                float inv = 1.0f / std::sqrt(len_sq);
                nx[i] = x * inv;
                ny[i] = y * inv;
                nz[i] = z * inv;
            } else {
                nx[i] = 0.0f;
                ny[i] = 1.0f;
                nz[i] = 0.0f;
            }
        }
    };

    if (jobs && vcount >= 2048) {
        jobs->parallel_for(vcount, 1024, normalize_range);
    } else {
        normalize_range(0, vcount);
    }
}

void compute_smooth_normals_and_tangents(
    const ParticleSystemSoA& particles,
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    const std::vector<float>& particle_uvs,
    AlignedVector<float>& out_nx,
    AlignedVector<float>& out_ny,
    AlignedVector<float>& out_nz,
    AlignedVector<float>& out_tx,
    AlignedVector<float>& out_ty,
    AlignedVector<float>& out_tz,
    AlignedVector<float>& out_tsign,
    JobSystem* jobs
) {
    const uint32_t vcount = particles.count;
    out_nx.assign(vcount, 0.0f); out_ny.assign(vcount, 0.0f); out_nz.assign(vcount, 0.0f);
    out_tx.assign(vcount, 0.0f); out_ty.assign(vcount, 0.0f); out_tz.assign(vcount, 0.0f);
    out_tsign.assign(vcount, 1.0f);

    std::vector<float> bx(vcount, 0.0f), by(vcount, 0.0f), bz(vcount, 0.0f);

    const float* __restrict px = particles.pos_x.data();
    const float* __restrict py = particles.pos_y.data();
    const float* __restrict pz = particles.pos_z.data();
    const bool has_uvs = (particle_uvs.size() >= vcount * 2u);

    const uint32_t tri_count = static_cast<uint32_t>(triangles.size() / 3);
    const bool has_active = (triangle_active.size() == tri_count);

    for (uint32_t t = 0; t < tri_count; ++t) {
        if (has_active && !triangle_active[t]) continue;
        uint32_t i0 = triangles[t * 3 + 0];
        uint32_t i1 = triangles[t * 3 + 1];
        uint32_t i2 = triangles[t * 3 + 2];

        float e1x = px[i1] - px[i0], e1y = py[i1] - py[i0], e1z = pz[i1] - pz[i0];
        float e2x = px[i2] - px[i0], e2y = py[i2] - py[i0], e2z = pz[i2] - pz[i0];

        // Godot 4 front faces use clockwise (CW) winding -> outward normal is e2 x e1.
        float fx = e2y * e1z - e2z * e1y;
        float fy = e2z * e1x - e2x * e1z;
        float fz = e2x * e1y - e2y * e1x;

        out_nx[i0] += fx; out_ny[i0] += fy; out_nz[i0] += fz;
        out_nx[i1] += fx; out_ny[i1] += fy; out_nz[i1] += fz;
        out_nx[i2] += fx; out_ny[i2] += fy; out_nz[i2] += fz;

        if (has_uvs) {
            float du1 = particle_uvs[i1 * 2 + 0] - particle_uvs[i0 * 2 + 0];
            float dv1 = particle_uvs[i1 * 2 + 1] - particle_uvs[i0 * 2 + 1];
            float du2 = particle_uvs[i2 * 2 + 0] - particle_uvs[i0 * 2 + 0];
            float dv2 = particle_uvs[i2 * 2 + 1] - particle_uvs[i0 * 2 + 1];
            float det = du1 * dv2 - du2 * dv1;
            if (std::abs(det) > 1e-8f) {
                float r = 1.0f / det;
                float tx = (dv2 * e1x - dv1 * e2x) * r;
                float ty = (dv2 * e1y - dv1 * e2y) * r;
                float tz = (dv2 * e1z - dv1 * e2z) * r;
                float btx = (du1 * e2x - du2 * e1x) * r;
                float bty = (du1 * e2y - du2 * e1y) * r;
                float btz = (du1 * e2z - du2 * e1z) * r;

                out_tx[i0] += tx; out_ty[i0] += ty; out_tz[i0] += tz;
                out_tx[i1] += tx; out_ty[i1] += ty; out_tz[i1] += tz;
                out_tx[i2] += tx; out_ty[i2] += ty; out_tz[i2] += tz;

                bx[i0] += btx; by[i0] += bty; bz[i0] += btz;
                bx[i1] += btx; by[i1] += bty; bz[i1] += btz;
                bx[i2] += btx; by[i2] += bty; bz[i2] += btz;
            }
        }
    }

    auto ortho_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            Vec3 n = Vec3{out_nx[i], out_ny[i], out_nz[i]}.normalized();
            out_nx[i] = n.x; out_ny[i] = n.y; out_nz[i] = n.z;

            Vec3 t{out_tx[i], out_ty[i], out_tz[i]};
            // Gram-Schmidt orthogonalize tangent against smooth vertex normal
            Vec3 ortho_t = t - n * n.dot(t);
            if (ortho_t.length_sq() < 1e-10f) {
                Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                ortho_t = ref.cross(n).normalized();
                out_tsign[i] = 1.0f;
            } else {
                ortho_t = ortho_t.normalized();
                Vec3 b{bx[i], by[i], bz[i]};
                out_tsign[i] = (n.cross(ortho_t).dot(b) < 0.0f) ? -1.0f : 1.0f;
            }
            out_tx[i] = ortho_t.x;
            out_ty[i] = ortho_t.y;
            out_tz[i] = ortho_t.z;
        }
    };

    if (jobs && vcount >= 2048) {
        jobs->parallel_for(vcount, 1024, ortho_range);
    } else {
        ortho_range(0, vcount);
    }
}

void pack_rendering_server_vertex_buffer(
    const ParticleSystemSoA& particles,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes,
    JobSystem* jobs
) {
    static const std::vector<uint32_t> empty_map;
    pack_rendering_server_vertex_buffer_mapped(
        particles, nx, ny, nz, empty_map, layout, dst_vertex_bytes, jobs
    );
}

void pack_rendering_server_vertex_buffer_mapped(
    const ParticleSystemSoA& particles,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const std::vector<uint32_t>& render_to_particle,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes,
    JobSystem* jobs,
    const AlignedVector<float>* tx,
    const AlignedVector<float>* ty,
    const AlignedVector<float>* tz,
    const AlignedVector<float>* tsign
) {
    const bool use_map = !render_to_particle.empty();
    const uint32_t n = std::min(
        use_map ? static_cast<uint32_t>(render_to_particle.size()) : particles.count,
        layout.vertex_count
    );
    if (n == 0 || !dst_vertex_bytes || particles.count == 0) return;

    const float* __restrict px = particles.pos_x.data();
    const float* __restrict py = particles.pos_y.data();
    const float* __restrict pz = particles.pos_z.data();
    const float* __restrict pnx = nx.data();
    const float* __restrict pny = ny.data();
    const float* __restrict pnz = nz.data();
    const uint32_t* __restrict map = use_map ? render_to_particle.data() : nullptr;

    const bool write_tangents = (
        layout.has_tangents && layout.normal_is_octahedral_u16 &&
        layout.normal_tangent_stride >= 8 &&
        tx && ty && tz && tsign && tx->size() >= particles.count
    );
    const float* __restrict ptx = write_tangents ? tx->data() : nullptr;
    const float* __restrict pty = write_tangents ? ty->data() : nullptr;
    const float* __restrict ptz = write_tangents ? tz->data() : nullptr;
    const float* __restrict pts = write_tangents ? tsign->data() : nullptr;

    const uint32_t v_stride = layout.vertex_stride;
    const uint32_t nt_stride = layout.normal_tangent_stride;
    const uint32_t pos_off = layout.pos_offset;
    const uint32_t norm_off = layout.normal_offset;
    const bool oct = layout.normal_is_octahedral_u16;
    const bool has_normals = (nt_stride > 0 && nx.size() >= particles.count);

    auto pack_range = [=](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            uint32_t pid = use_map ? map[i] : i;
            uint8_t* pos_ptr = dst_vertex_bytes + pos_off + static_cast<size_t>(i) * v_stride;
            float p[3] = {px[pid], py[pid], pz[pid]};
            std::memcpy(pos_ptr, p, sizeof(p));

            if (has_normals) {
                uint8_t* norm_ptr = dst_vertex_bytes + norm_off + static_cast<size_t>(i) * nt_stride;
                if (oct) {
                    uint16_t oct_xy[2];
                    encode_octahedral_normal_u16(pnx[pid], pny[pid], pnz[pid], oct_xy[0], oct_xy[1]);
                    std::memcpy(norm_ptr, oct_xy, sizeof(oct_xy));
                    if (write_tangents) {
                        uint16_t oct_t[2];
                        encode_octahedral_tangent_u16(ptx[pid], pty[pid], ptz[pid], pts[pid], oct_t[0], oct_t[1]);
                        std::memcpy(norm_ptr + 4, oct_t, sizeof(oct_t));
                    }
                } else {
                    float nf[3] = {pnx[pid], pny[pid], pnz[pid]};
                    std::memcpy(norm_ptr, nf, sizeof(nf));
                }
            }
        }
    };

    if (jobs && n >= 2048) {
        jobs->parallel_for(n, 1024, pack_range);
    } else {
        pack_range(0, n);
    }
}

void pack_active_index_buffer(
    const std::vector<uint32_t>& triangles,
    const std::vector<uint8_t>& triangle_active,
    bool use_16bit_indices,
    uint8_t* dst_index_bytes
) {
    if (!dst_index_bytes || triangles.empty()) return;
    const uint32_t tri_count = static_cast<uint32_t>(triangles.size() / 3);
    const bool has_active = (triangle_active.size() == tri_count);

    if (use_16bit_indices) {
        auto* dst = reinterpret_cast<uint16_t*>(dst_index_bytes);
        for (uint32_t t = 0; t < tri_count; ++t) {
            if (!has_active || triangle_active[t]) {
                dst[t * 3 + 0] = static_cast<uint16_t>(triangles[t * 3 + 0]);
                dst[t * 3 + 1] = static_cast<uint16_t>(triangles[t * 3 + 1]);
                dst[t * 3 + 2] = static_cast<uint16_t>(triangles[t * 3 + 2]);
            } else {
                dst[t * 3 + 0] = 0;
                dst[t * 3 + 1] = 0;
                dst[t * 3 + 2] = 0;
            }
        }
    } else {
        auto* dst = reinterpret_cast<uint32_t*>(dst_index_bytes);
        for (uint32_t t = 0; t < tri_count; ++t) {
            if (!has_active || triangle_active[t]) {
                dst[t * 3 + 0] = triangles[t * 3 + 0];
                dst[t * 3 + 1] = triangles[t * 3 + 1];
                dst[t * 3 + 2] = triangles[t * 3 + 2];
            } else {
                dst[t * 3 + 0] = 0;
                dst[t * 3 + 1] = 0;
                dst[t * 3 + 2] = 0;
            }
        }
    }
}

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
) {
    const uint32_t rings = rope_particles.count;
    if (rings < 2 || radial_segments < 3) return;
    const uint32_t vcount = rings * radial_segments;

    out_px.resize(vcount); out_py.resize(vcount); out_pz.resize(vcount);
    out_nx.resize(vcount); out_ny.resize(vcount); out_nz.resize(vcount);

    Vec3 prev_tangent = (rope_particles.get_pos(1) - rope_particles.get_pos(0)).normalized();
    Vec3 up = (std::abs(prev_tangent.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 normal = prev_tangent.cross(up).normalized();
    Vec3 binormal = prev_tangent.cross(normal).normalized();

    constexpr float kTwoPi = 6.28318530717958647692f;

    for (uint32_t r = 0; r < rings; ++r) {
        Vec3 center = rope_particles.get_pos(r);
        Vec3 tangent;
        if (r == 0) {
            tangent = (rope_particles.get_pos(1) - center).normalized();
        } else if (r == rings - 1) {
            tangent = (center - rope_particles.get_pos(r - 1)).normalized();
        } else {
            tangent = (rope_particles.get_pos(r + 1) - rope_particles.get_pos(r - 1)).normalized();
        }

        normal = (normal - tangent * normal.dot(tangent)).normalized();
        binormal = tangent.cross(normal).normalized();
        prev_tangent = tangent;

        for (uint32_t s = 0; s < radial_segments; ++s) {
            float angle = kTwoPi * static_cast<float>(s) / static_cast<float>(radial_segments);
            float ca = std::cos(angle);
            float sa = std::sin(angle);
            Vec3 n = normal * ca + binormal * sa;
            Vec3 p = center + n * radius;

            uint32_t idx = r * radial_segments + s;
            out_px[idx] = p.x; out_py[idx] = p.y; out_pz[idx] = p.z;
            out_nx[idx] = n.x; out_ny[idx] = n.y; out_nz[idx] = n.z;
        }
    }
}

void pack_rope_tube_vertex_buffer(
    const AlignedVector<float>& px,
    const AlignedVector<float>& py,
    const AlignedVector<float>& pz,
    const AlignedVector<float>& nx,
    const AlignedVector<float>& ny,
    const AlignedVector<float>& nz,
    const MeshVertexLayout& layout,
    uint8_t* dst_vertex_bytes
) {
    const uint32_t n = std::min(static_cast<uint32_t>(px.size()), layout.vertex_count);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t* pos_ptr = dst_vertex_bytes + layout.pos_offset + static_cast<size_t>(i) * layout.vertex_stride;
        float p[3] = {px[i], py[i], pz[i]};
        std::memcpy(pos_ptr, p, sizeof(p));

        if (layout.normal_tangent_stride > 0) {
            uint8_t* norm_ptr = dst_vertex_bytes + layout.normal_offset + static_cast<size_t>(i) * layout.normal_tangent_stride;
            if (layout.normal_is_octahedral_u16) {
                uint16_t oct_xy[2];
                encode_octahedral_normal_u16(nx[i], ny[i], nz[i], oct_xy[0], oct_xy[1]);
                std::memcpy(norm_ptr, oct_xy, sizeof(oct_xy));
            } else {
                float nf[3] = {nx[i], ny[i], nz[i]};
                std::memcpy(norm_ptr, nf, sizeof(nf));
            }
        }
    }
}

void pack_chain_links_multimesh_buffer(
    const ParticleSystemSoA& rope_particles,
    float link_scale_xy,
    float link_length_scale,
    float* out_floats
) {
    if (rope_particles.count < 2 || !out_floats) return;
    const uint32_t segs = rope_particles.count - 1;

    Vec3 prev_t = (rope_particles.get_pos(1) - rope_particles.get_pos(0)).normalized();
    Vec3 ref_up = (std::abs(prev_t.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 normal = prev_t.cross(ref_up).normalized();

    for (uint32_t s = 0; s < segs; ++s) {
        Vec3 p0 = rope_particles.get_pos(s);
        Vec3 p1 = rope_particles.get_pos(s + 1);
        Vec3 mid = (p0 + p1) * 0.5f;
        Vec3 diff = p1 - p0;
        float seg_len = std::max(diff.length(), 1e-4f);
        Vec3 tang = diff / seg_len;

        // Parallel transport Bishop frame to prevent chain twisting
        normal = (normal - tang * normal.dot(tang)).normalized();
        Vec3 binormal = tang.cross(normal).normalized();

        // Alternate 90-degree axial link rotation so consecutive links interlock realistically!
        Vec3 axis_x = (s & 1u) ? binormal : normal;
        Vec3 axis_y = (s & 1u) ? (-normal) : binormal;
        Vec3 axis_z = tang;

        // TorusMesh lies in XZ plane: elongate along Z (segment axis), thickness in X/Y
        Vec3 col_x = axis_x * link_scale_xy;
        Vec3 col_y = axis_y * link_scale_xy;
        Vec3 col_z = axis_z * (seg_len * link_length_scale);

        float* dst = out_floats + s * 12;
        dst[0] = col_x.x; dst[1] = col_y.x; dst[2]  = col_z.x; dst[3]  = mid.x;
        dst[4] = col_x.y; dst[5] = col_y.y; dst[6]  = col_z.y; dst[7]  = mid.y;
        dst[8] = col_x.z; dst[9] = col_y.z; dst[10] = col_z.z; dst[11] = mid.z;
    }
}

} // namespace xpbd
