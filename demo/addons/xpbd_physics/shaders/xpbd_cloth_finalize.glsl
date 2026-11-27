#[compute]
#version 450

// GPU High-Density Cloth Pass 3: Collider projection, velocity integration, smooth grid normals,
// and direct imageStore into RGBA32F Texture2DRD buffers (ZERO CPU READBACK!).
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[];
};
layout(set = 0, binding = 1, std430) readonly buffer PrevPosBuffer {
    vec4 prev_pos[];
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[];
};
layout(set = 0, binding = 3, std430) readonly buffer ColliderBuffer {
    vec4 collider_data[];
};
layout(set = 0, binding = 4, rgba32f) uniform writeonly image2D out_pos_tex;
layout(set = 0, binding = 5, rgba32f) uniform writeonly image2D out_norm_tex;

layout(push_constant, std430) uniform Params {
    uvec4 dims;       // x = cols, y = rows, z = collider_count, w = write_textures (1 on final substep)
    vec4 sim_params;  // x = inv_h, y = particle_radius, z = max_vel, w = 0
} pc;

void main() {
    uint c = gl_GlobalInvocationID.x;
    uint r = gl_GlobalInvocationID.y;
    uint cols = pc.dims.x;
    uint rows = pc.dims.y;
    if (c >= cols || r >= rows) return;

    uint id = r * cols + c;

    if (pc.dims.w == 0u) {
        // Pass 3a: Colliders & velocity integration
        vec4 pw = pos[id];
        vec3 p = pw.xyz;

        if (pw.w > 0.0) {
            float prad = pc.sim_params.y;
            for (uint k = 0u; k < pc.dims.z; ++k) {
                vec4 meta = collider_data[k * 3u + 0u];
                vec3 pos_a = collider_data[k * 3u + 1u].xyz;
                vec3 pos_b = collider_data[k * 3u + 2u].xyz;
                uint ctype = floatBitsToUint(meta.x);
                float rad = meta.w;

                if (ctype == 0u) { // PLANE
                    float d = dot(p, pos_a) - rad;
                    if (d < prad) p += pos_a * (prad - d);
                } else if (ctype == 1u) { // SPHERE
                    vec3 diff = p - pos_a;
                    float dist = length(diff);
                    float min_d = rad + prad;
                    if (dist < min_d && dist > 1e-6) p = pos_a + (diff / dist) * min_d;
                } else if (ctype == 2u) { // CAPSULE
                    vec3 ab = pos_b - pos_a;
                    float ab2 = dot(ab, ab);
                    float t = ab2 > 1e-8 ? clamp(dot(p - pos_a, ab) / ab2, 0.0, 1.0) : 0.0;
                    vec3 closest = pos_a + ab * t;
                    vec3 diff = p - closest;
                    float dist = length(diff);
                    float min_d = rad + prad;
                    if (dist < min_d && dist > 1e-6) p = closest + (diff / dist) * min_d;
                }
            }
            pos[id].xyz = p;
            vec3 v = (p - prev_pos[id].xyz) * pc.sim_params.x;
            float spd = length(v);
            if (spd > pc.sim_params.z) v *= (pc.sim_params.z / spd);
            vel[id].xyz = v;
        }
    } else {
        // Pass 3b (after compute barrier): Race-free outward smooth grid normals & Texture2DRD store
        vec3 p = pos[id].xyz;
        uint cl = (c > 0u) ? (c - 1u) : c;
        uint cr = (c + 1u < cols) ? (c + 1u) : c;
        uint ru = (r > 0u) ? (r - 1u) : r;
        uint rd = (r + 1u < rows) ? (r + 1u) : r;

        vec3 pL = pos[r * cols + cl].xyz;
        vec3 pR = pos[r * cols + cr].xyz;
        vec3 pU = pos[ru * cols + c].xyz;
        vec3 pD = pos[rd * cols + c].xyz;

        vec3 tang_u = pR - pL;
        vec3 tang_v = pD - pU;
        // Godot 4 CW front-face outward normal (+Z when hanging in XY with +u right, +v down)
        vec3 n = cross(tang_v, tang_u);
        float nl = length(n);
        n = (nl > 1e-6) ? (n / nl) : vec3(0.0, 0.0, 1.0);

        imageStore(out_pos_tex, ivec2(c, r), vec4(p, 1.0));
        imageStore(out_norm_tex, ivec2(c, r), vec4(n, 0.0));
    }
}
