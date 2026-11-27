#[compute]
#version 450

// Pass 2: PBF Density & Lagrange multiplier (lambda) computation over 3x3x3 neighbor cells.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer PosBuffer {
    vec4 pos[];
};
layout(set = 0, binding = 1, std430) buffer PrevPosBuffer {
    vec4 prev_pos[]; // w = density output
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[]; // w = lambda output
};
layout(set = 0, binding = 3, std430) readonly buffer CellHeadBuffer {
    int cell_head[];
};
layout(set = 0, binding = 4, std430) readonly buffer ParticleNextBuffer {
    int particle_next[];
};

layout(push_constant, std430) uniform Params {
    vec4 kernel_params;  // x = h, y = h^2, z = poly6_coeff, w = spiky_coeff
    vec4 fluid_params;   // x = mass, y = inv_rest_density, z = epsilon_cfm, w = inv_h_cell
    uvec4 counts;        // x = particle_count, y = table_mask, z = max_neighbors_per_cell, w = 0
} pc;

uint hash_coords(ivec3 c, uint mask) {
    uint h = (uint(c.x) * 92837111u) ^ (uint(c.y) * 689287499u) ^ (uint(c.z) * 283923481u);
    return h & mask;
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec3 pi = pos[id].xyz;
    float H = pc.kernel_params.x;
    float H2 = pc.kernel_params.y;
    float poly6_c = pc.kernel_params.z;
    float spiky_c = pc.kernel_params.w;
    float mass = pc.fluid_params.x;
    float inv_rho0 = pc.fluid_params.y;
    float eps = pc.fluid_params.z;

    ivec3 base_cell = ivec3(floor(pi * pc.fluid_params.w));
    uint mask = pc.counts.y;
    uint max_steps = max(pc.counts.z, 32u);

    float rho = 0.0;
    vec3 grad_i = vec3(0.0);
    float sum_grad_sq = 0.0;

    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint bucket = hash_coords(base_cell + ivec3(dx, dy, dz), mask);
                int j = cell_head[bucket];
                uint steps = 0u;
                while (j >= 0 && uint(j) < pc.counts.x && steps < max_steps) {
                    vec3 diff = pi - pos[j].xyz;
                    float r2 = dot(diff, diff);
                    if (r2 < H2) {
                        float d = H2 - r2;
                        rho += mass * poly6_c * d * d * d;
                        if (uint(j) != id && r2 > 1e-10) {
                            float r = sqrt(r2);
                            float hr = H - r;
                            float g = spiky_c * hr * hr / r * mass * inv_rho0;
                            vec3 gv = diff * g;
                            grad_i += gv;
                            sum_grad_sq += dot(gv, gv);
                        }
                    }
                    j = particle_next[j];
                    steps++;
                }
            }
        }
    }

    prev_pos[id].w = rho;
    float C = rho * inv_rho0 - 1.0;
    if (C <= 0.0) {
        vel[id].w = 0.0;
    } else {
        sum_grad_sq += dot(grad_i, grad_i);
        vel[id].w = -C / (sum_grad_sq + eps);
    }
}
