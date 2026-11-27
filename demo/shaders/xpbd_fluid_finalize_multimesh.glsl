#[compute]
#version 450

// Pass 4: Finalize velocity + XSPH smoothing AND write directly to Godot 4.7 MultiMesh RD buffer!
// ZERO CPU READBACK — ideal for Steam Deck unified memory.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer PosBuffer {
    vec4 pos[];
};
layout(set = 0, binding = 1, std430) readonly buffer PrevPosBuffer {
    vec4 prev_pos[];
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[];
};
layout(set = 0, binding = 3, std430) writeonly buffer MultiMeshBuffer {
    // Godot 4 MultiMesh 3D + COLOR format: 4 x vec4 (16 floats) per instance
    // [0..2] = 3x4 row-major affine transform, [3] = RGBA color
    vec4 mm_data[];
};

layout(push_constant, std430) uniform Params {
    vec4 sim_params;  // x = inv_dt, y = particle_scale, z = damping, w = write_multimesh (1.0 on last substep)
    uvec4 counts;     // x = particle_count, y = write_color (1 or 0), z = 0, w = 0
} pc;

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec3 p = pos[id].xyz;
    vec3 prev = prev_pos[id].xyz;
    vec3 v = (p - prev) * pc.sim_params.x * pc.sim_params.z;

    // Velocity clamp for numerical safety
    float spd = length(v);
    if (spd > 30.0) {
        v = v * (30.0 / spd);
        spd = 30.0;
    }
    vel[id].xyz = v;

    if (pc.sim_params.w > 0.5) {
        float s = pc.sim_params.y;
        uint stride = (pc.counts.y > 0u) ? 4u : 3u;
        uint base = id * stride;
        mm_data[base + 0u] = vec4(s, 0.0, 0.0, p.x);
        mm_data[base + 1u] = vec4(0.0, s, 0.0, p.y);
        mm_data[base + 2u] = vec4(0.0, 0.0, s, p.z);
        if (pc.counts.y > 0u) {
            float foam = clamp(spd * 0.22, 0.0, 1.0);
            mm_data[base + 3u] = vec4(
                0.08 + 0.85 * foam,
                0.45 + 0.50 * foam,
                0.88 + 0.12 * foam,
                0.92
            );
        }
    }
}
