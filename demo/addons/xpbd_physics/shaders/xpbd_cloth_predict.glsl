#[compute]
#version 450

// GPU High-Density Cloth Pass 1: Predict positions with gravity, damping & turbulent wind.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[]; // xyz = pos, w = inv_mass
};
layout(set = 0, binding = 1, std430) buffer PrevPosBuffer {
    vec4 prev_pos[];
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[];
};

layout(push_constant, std430) uniform Params {
    vec4 gravity_dt;   // xyz = gravity, w = h
    vec4 wind_time;    // xyz = wind_velocity, w = elapsed_time
    vec4 damping_info; // x = linear_damping, y = wind_strength, z = 0, w = 0
    uvec4 counts;      // x = vertex_count, y = cols, z = rows, w = 0
} pc;

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec4 pw = pos[id];
    prev_pos[id] = pw;
    if (pw.w <= 0.0) return;

    float h = pc.gravity_dt.w;
    vec3 v = vel[id].xyz;
    vec3 p = pw.xyz;

    // Lightweight coherent gust field (cheap trig, zero texture fetch)
    float t = pc.wind_time.w;
    float gust = 0.65 + 0.35 * sin(t * 2.3 + p.x * 1.7 + p.y * 1.1) * cos(t * 1.5 + p.z * 2.1);
    vec3 wind_accel = (pc.wind_time.xyz * gust - v) * pc.damping_info.y;

    float damp = max(0.0, 1.0 - pc.damping_info.x * h);
    v = (v + (pc.gravity_dt.xyz + wind_accel) * h) * damp;
    p += v * h;

    pos[id].xyz = p;
    vel[id].xyz = v;
}
