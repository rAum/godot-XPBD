#[compute]
#version 450

// GPU High-Density Cloth Pass 1: Dynamic pin-strength inv_mass update, optional frame motion carry
// (translation + rotation on substep 0), and position prediction with gravity, damping & turbulent wind.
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
layout(set = 0, binding = 3, std430) readonly buffer PinStateBuffer {
    // x = is_originally_pinned (0 or 1), y = per_particle_pin_strength (<0 = inherit global), z = base_inv_mass, w = 0
    vec4 pin_state[];
};

layout(push_constant, std430) uniform Params {
    vec4 gravity_dt;     // xyz = gravity, w = h
    vec4 wind_time;      // xyz = wind_velocity, w = elapsed_time
    vec4 damping_info;   // x = linear_damping, y = wind_strength, z = global_pin_strength, w = has_carry (>0.5 on substep 0)
    uvec4 counts;        // x = vertex_count, y = cols, z = rows, w = 0
    vec4 carry_pivot;    // xyz = carry pivot in sim space, w = radial_impulse_radius (>0 on substep 0)
    vec4 carry_delta;    // xyz = carry translation delta, w = max_velocity
    vec4 carry_rot;      // xyzw = carry rotation quaternion
    vec4 radial_impulse; // xyz = radial impulse center in sim space, w = radial impulse strength
} pc;

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec4 pw = pos[id];
    vec4 pinfo = pin_state[id];
    float inv_m = pw.w;
    if (pinfo.x > 0.5) {
        float s = (pinfo.y >= 0.0) ? pinfo.y : pc.damping_info.z;
        inv_m = (s >= 0.999) ? 0.0 : max(0.05, 1.0 - s);
        pw.w = inv_m;
        pos[id].w = inv_m;
    }

    vec3 p = pw.xyz;
    vec3 v = vel[id].xyz;

    // Substep-0 rigid motion carry (translation + rotation) for free particles during fast lunges/turns
    if (pc.damping_info.w > 0.5 && inv_m > 0.0) {
        vec3 piv = pc.carry_pivot.xyz;
        p = piv + pc.carry_delta.xyz + quat_rotate(pc.carry_rot, p - piv);
        v = quat_rotate(pc.carry_rot, v);
        pw.xyz = p;
    }

    // Substep-0 radial impulse (matches CPU XPBDSolver::apply_radial_impulse, zero CPU readback)
    if (inv_m > 0.0 && pc.carry_pivot.w > 1e-5 && abs(pc.radial_impulse.w) > 1e-6) {
        vec3 d = p - pc.radial_impulse.xyz;
        float r = pc.carry_pivot.w;
        float d2 = dot(d, d);
        if (d2 < r * r && d2 > 1e-10) {
            float dist = sqrt(d2);
            float falloff = 1.0 - dist / r;
            v += (d / dist) * (pc.radial_impulse.w * falloff * inv_m);
            float max_v = pc.carry_delta.w;
            float v2 = dot(v, v);
            if (max_v > 0.0 && v2 > max_v * max_v) {
                v *= max_v / sqrt(v2);
            }
        }
    }

    prev_pos[id] = pw;
    if (inv_m <= 0.0) return;

    float h = pc.gravity_dt.w;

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
