#[compute]
#version 450

// Pass 1: Predict particle positions under gravity and build atomic linked-list spatial hash.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[]; // xyz = predicted pos, w = inv_mass
};
layout(set = 0, binding = 1, std430) buffer PrevPosBuffer {
    vec4 prev_pos[]; // xyz = prev pos, w = density
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[]; // xyz = vel, w = lambda
};
layout(set = 0, binding = 3, std430) buffer CellHeadBuffer {
    int cell_head[];
};
layout(set = 0, binding = 4, std430) buffer ParticleNextBuffer {
    int particle_next[];
};

layout(push_constant, std430) uniform Params {
    vec4 gravity_dt;      // xyz = gravity, w = substep dt
    vec4 bounds_min_h;    // xyz = bounds_min, w = smoothing_radius
    vec4 bounds_max_inv;  // xyz = bounds_max, w = 1.0 / smoothing_radius
    uvec4 counts;         // x = particle_count, y = table_mask, z = collider_count, w = flags
} pc;

uint hash_coords(ivec3 c, uint mask) {
    uint h = (uint(c.x) * 92837111u) ^ (uint(c.y) * 689287499u) ^ (uint(c.z) * 283923481u);
    return h & mask;
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    float h = pc.gravity_dt.w;
    vec3 p = pos[id].xyz;
    vec3 v = vel[id].xyz;
    if (any(isnan(p)) || any(isinf(p))) p = 0.5 * (pc.bounds_min_h.xyz + pc.bounds_max_inv.xyz);
    if (any(isnan(v)) || any(isinf(v))) v = vec3(0.0);

    prev_pos[id].xyz = p;
    v += pc.gravity_dt.xyz * h;
    p += v * h;

    // Soft clamp inside domain before hashing so hash range stays tight
    p = clamp(p, pc.bounds_min_h.xyz, pc.bounds_max_inv.xyz);

    pos[id].xyz = p;
    vel[id].xyz = v;

    ivec3 cell = ivec3(floor(p * pc.bounds_max_inv.w));
    uint bucket = hash_coords(cell, pc.counts.y);
    int prev_head = atomicExchange(cell_head[bucket], int(id));
    particle_next[id] = prev_head;
}
