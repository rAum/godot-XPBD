#[compute]
#version 450

// GPU Cloth Self-Collision: 4-mode atomic linked-list spatial hash & race-free Jacobi repulsion.
// Mode 0: Clear hash grid heads
// Mode 1: Hash insert vertex positions into cell_head / particle_next
// Mode 2: Resolve non-adjacent self-collision displacements into self_corr[]
// Mode 3: Apply self_corr[] to pos[]
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[]; // xyz = pos, w = inv_mass
};
layout(set = 0, binding = 1, std430) readonly buffer RestPosBuffer {
    vec4 rest_pos[]; // xyz = rest_pos, w = max_distance
};
layout(set = 0, binding = 2, std430) buffer CellHeadBuffer {
    int cell_head[];
};
layout(set = 0, binding = 3, std430) buffer ParticleNextBuffer {
    int particle_next[];
};
layout(set = 0, binding = 4, std430) buffer SelfCorrBuffer {
    vec4 self_corr[];
};

layout(push_constant, std430) uniform Params {
    uvec4 counts; // x = vertex_count, y = table_mask, z = hash_size, w = mode
    vec4 params;  // x = min_dist, y = inv_cell_size, z = rest_min_dist2, w = max_corr
} pc;

uint hash_coords(ivec3 c, uint mask) {
    uint h = (uint(c.x) * 92837111u) ^ (uint(c.y) * 689287499u) ^ (uint(c.z) * 283923481u);
    return h & mask;
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    uint mode = pc.counts.w;

    if (mode == 0u) {
        if (id < pc.counts.z) cell_head[id] = -1;
        return;
    }

    if (id >= pc.counts.x) return;

    if (mode == 1u) {
        vec3 p = pos[id].xyz;
        ivec3 cell = ivec3(floor(p * pc.params.y));
        uint bucket = hash_coords(cell, pc.counts.y);
        int prev = atomicExchange(cell_head[bucket], int(id));
        particle_next[id] = prev;
        return;
    }

    if (mode == 2u) {
        vec4 pw = pos[id];
        float wi = pw.w;
        if (wi <= 0.0) {
            self_corr[id] = vec4(0.0);
            return;
        }
        vec3 p = pw.xyz;
        vec3 rp = rest_pos[id].xyz;
        float min_d = pc.params.x;
        float min_d2 = min_d * min_d;
        float rest_min_d2 = pc.params.z;

        ivec3 base_cell = ivec3(floor(p * pc.params.y));
        vec3 accum = vec3(0.0);
        float weight_sum = 0.0;

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint bucket = hash_coords(base_cell + ivec3(dx, dy, dz), pc.counts.y);
                    int j = cell_head[bucket];
                    int steps = 0;
                    while (j >= 0 && steps < 24) {
                        uint uj = uint(j);
                        if (uj != id) {
                            vec3 rd = rp - rest_pos[uj].xyz;
                            if (dot(rd, rd) >= rest_min_d2) {
                                vec4 qw = pos[uj];
                                vec3 d = p - qw.xyz;
                                float d2 = dot(d, d);
                                if (d2 < min_d2 && d2 > 1e-10) {
                                    float dist = sqrt(d2);
                                    float wj = qw.w;
                                    float w_frac = wi / max(wi + wj, 1e-5);
                                    accum += (d / dist) * ((min_d - dist) * w_frac * 0.5);
                                    weight_sum += 1.0;
                                }
                            }
                        }
                        j = particle_next[uj];
                        ++steps;
                    }
                }
            }
        }

        if (weight_sum > 1.0) {
            accum *= (1.0 / sqrt(weight_sum));
        }
        float clen = length(accum);
        if (clen > pc.params.w && clen > 1e-6) {
            accum *= (pc.params.w / clen);
        }
        self_corr[id] = vec4(accum, 0.0);
        return;
    }

    if (mode == 3u) {
        if (pos[id].w > 0.0) {
            pos[id].xyz += self_corr[id].xyz;
        }
    }
}
