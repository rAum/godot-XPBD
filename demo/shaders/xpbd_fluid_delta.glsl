#[compute]
#version 450

// Pass 3: Compute PBF position correction delta_p (with tensile instability s_corr) and enforce bounds + colliders.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer PosInBuffer {
    vec4 pos_in[];
};
layout(set = 0, binding = 1, std430) writeonly buffer PosOutBuffer {
    vec4 pos_out[];
};
layout(set = 0, binding = 2, std430) readonly buffer VelBuffer {
    vec4 vel[]; // w = lambda
};
layout(set = 0, binding = 3, std430) readonly buffer CellHeadBuffer {
    int cell_head[];
};
layout(set = 0, binding = 4, std430) readonly buffer ParticleNextBuffer {
    int particle_next[];
};
layout(set = 0, binding = 5, std430) readonly buffer ColliderBuffer {
    // Packed sphere/box/plane colliders: [type, frict, rest, radius], [pos_a, 0], [pos_b, 0]
    vec4 collider_data[];
};

layout(push_constant, std430) uniform Params {
    vec4 kernel_params;  // x = h, y = h^2, z = poly6_coeff, w = spiky_coeff
    vec4 scorr_params;   // x = mass * inv_rho0, y = k_scorr, z = inv_w_dq, w = inv_h_cell
    vec4 bounds_min;     // xyz = bounds_min, w = particle_radius
    vec4 bounds_max;     // xyz = bounds_max, w = 0
    uvec4 counts;        // x = particle_count, y = table_mask, z = collider_count, w = max_steps
} pc;

uint hash_coords(ivec3 c, uint mask) {
    uint h = (uint(c.x) * 92837111u) ^ (uint(c.y) * 689287499u) ^ (uint(c.z) * 283923481u);
    return h & mask;
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec4 pi_w = pos_in[id];
    vec3 pi = pi_w.xyz;
    float li = vel[id].w;

    float H = pc.kernel_params.x;
    float H2 = pc.kernel_params.y;
    float poly6_c = pc.kernel_params.z;
    float spiky_c = pc.kernel_params.w;
    float m_inv_rho0 = pc.scorr_params.x;
    float k_scorr = pc.scorr_params.y;
    float inv_w_dq = pc.scorr_params.z;

    ivec3 base_cell = ivec3(floor(pi * pc.scorr_params.w));
    uint mask = pc.counts.y;
    uint max_steps = max(pc.counts.w, 32u);

    vec3 dp = vec3(0.0);

    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint bucket = hash_coords(base_cell + ivec3(dx, dy, dz), mask);
                int j = cell_head[bucket];
                uint steps = 0u;
                while (j >= 0 && uint(j) < pc.counts.x && steps < max_steps) {
                    if (uint(j) != id) {
                        vec3 diff = pi - pos_in[j].xyz;
                        float r2 = dot(diff, diff);
                        if (r2 < H2 && r2 > 1e-10) {
                            float r = sqrt(r2);
                            float d = H2 - r2;
                            float ratio = (poly6_c * d * d * d) * inv_w_dq;
                            float r4 = ratio * ratio;
                            r4 = r4 * r4;
                            float scorr = -k_scorr * r4;

                            float hr = H - r;
                            float coeff = (li + vel[j].w + scorr) * (spiky_c * hr * hr / r) * m_inv_rho0;
                            dp += diff * coeff;
                        }
                    }
                    j = particle_next[j];
                    steps++;
                }
            }
        }
    }

    vec3 p = pi + dp;

    // Domain bounds clamping
    p = clamp(p, pc.bounds_min.xyz, pc.bounds_max.xyz);

    // Analytical world sphere/capsule/box colliders
    float prad = pc.bounds_min.w;
    for (uint c = 0u; c < pc.counts.z; ++c) {
        vec4 meta = collider_data[c * 3u + 0u];
        vec3 pos_a = collider_data[c * 3u + 1u].xyz;
        vec3 pos_b = collider_data[c * 3u + 2u].xyz;
        uint ctype = floatBitsToUint(meta.x);
        float rad = meta.w;

        if (ctype == 1u) { // SPHERE
            vec3 d = p - pos_a;
            float dist = length(d);
            float min_d = rad + prad;
            if (dist < min_d && dist > 1e-6) {
                p = pos_a + (d / dist) * min_d;
            }
        } else if (ctype == 2u) { // CAPSULE
            vec3 ab = pos_b - pos_a;
            float ab2 = dot(ab, ab);
            float t = ab2 > 1e-8 ? clamp(dot(p - pos_a, ab) / ab2, 0.0, 1.0) : 0.0;
            vec3 closest = pos_a + ab * t;
            vec3 d = p - closest;
            float dist = length(d);
            float min_d = rad + prad;
            if (dist < min_d && dist > 1e-6) {
                p = closest + (d / dist) * min_d;
            }
        }
    }

    pos_out[id] = vec4(p, pi_w.w);
}
