#[compute]
#version 450

// Layer 2 Lightweight "Pseudo-Physical" Visual Debris Compute Shader
// Integrates gravity, quaternion spin, analytic world collider bounce, sloped/mountain
// terrain heightfield rolling with Coulomb friction, fade-out shrink, and writes
// transforms + RGBA color directly to Godot 4.7 MultiMesh RD buffer (ZERO CPU READBACK!).
// Tuned for Steam Deck RDNA 2 (Wave64 workgroups).
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct DebrisItem {
    vec4 pos_age;     // xyz = position, w = age
    vec4 vel_life;    // xyz = velocity, w = lifetime (<= 0 inactive)
    vec4 rot;         // xyzw = orientation quaternion
    vec4 ang_rest;    // xyz = angular velocity, w = restitution
    vec4 scale_fric;  // xyz = non-uniform scale, w = friction
    vec4 color;       // rgba
};

struct GPUCollider {
    uint type;
    float friction;
    float restitution;
    float radius;
    vec4 pos_a;       // xyz = center / normal / point_a
    vec4 pos_b;       // xyz = half_extents / point_b
};

layout(set = 0, binding = 0, std430) buffer DebrisBuffer {
    DebrisItem items[];
};

layout(set = 0, binding = 1, std430) readonly buffer ColliderBuffer {
    GPUCollider colliders[];
};

layout(set = 0, binding = 2, std430) writeonly buffer MultiMeshBuffer {
    vec4 mm_data[];
};

layout(set = 0, binding = 3, std430) readonly buffer TerrainBuffer {
    vec4 terrain_origin_cell; // xy = origin_xz, zw = cell_size_xz
    vec4 terrain_props;       // x = friction, y = restitution, z = width (float), w = depth (float)
    float terrain_heights[];  // row-major [iz * width + ix]
};

layout(push_constant, std430) uniform Params {
    vec4 grav_dt;     // xyz = gravity, w = dt
    vec4 sim_params;  // x = lin_damp, y = ang_damp, z = ground_y, w = fade_start
    uvec4 counts;     // x = capacity, y = collider_count, z = write_color, w = has_terrain
} pc;

vec4 quat_mul(vec4 a, vec4 b) {
    return vec4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

mat3 quat_to_mat3(vec4 q) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    // Column-major in GLSL; construct so row 0/1/2 match Godot 3x4 row-major MultiMesh layout
    return mat3(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy),
        2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),
        2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy)
    );
}

void write_hidden(uint id) {
    uint stride = (pc.counts.z > 0u) ? 4u : 3u;
    uint base = id * stride;
    mm_data[base + 0u] = vec4(0.0, 0.0, 0.0, 0.0);
    mm_data[base + 1u] = vec4(0.0, 0.0, 0.0, -1000.0);
    mm_data[base + 2u] = vec4(0.0, 0.0, 0.0, 0.0);
    if (pc.counts.z > 0u) {
        mm_data[base + 3u] = vec4(0.0);
    }
}

void apply_coulomb_bounce(
    inout vec3 pos,
    inout vec3 vel,
    inout vec3 ang,
    vec3 n,
    float pen,
    float r,
    float rest,
    float fric,
    float col_fric
) {
    pos += n * pen;
    float vn = dot(vel, n);
    if (vn < 0.0) {
        vec3 vt = vel - n * vn;
        float e = (vn < -0.6) ? rest : 0.0;
        float mu = sqrt(fric * max(0.05, col_fric));
        float vt_len = length(vt);
        vec3 vt_after = vt;
        if (vt_len > 1e-4) {
            float dv_fric = min(vt_len, mu * (1.0 + e) * (-vn));
            vt_after = vt * ((vt_len - dv_fric) / vt_len);
        }
        vel = vt_after - n * (vn * e);
        ang = ang * 0.72 + cross(n, vt_after) * (0.28 / max(0.04, r));
    }
}

void sample_terrain(float x, float z, out float out_h, out vec3 out_n) {
    uint w = uint(max(2.0, terrain_props.z));
    uint d = uint(max(2.0, terrain_props.w));
    float cx = max(1e-4, terrain_origin_cell.z);
    float cz = max(1e-4, terrain_origin_cell.w);
    float max_fx = float(w - 1u);
    float max_fz = float(d - 1u);

    float fx = (x - terrain_origin_cell.x) / cx;
    float fz = (z - terrain_origin_cell.y) / cz;
    bool outside = (fx < 0.0 || fz < 0.0 || fx > max_fx || fz > max_fz);

    fx = clamp(fx, 0.0, max_fx);
    fz = clamp(fz, 0.0, max_fz);

    uint ix = min(uint(floor(fx)), w - 2u);
    uint iz = min(uint(floor(fz)), d - 2u);
    float u = clamp(fx - float(ix), 0.0, 1.0);
    float v = clamp(fz - float(iz), 0.0, 1.0);

    uint row0 = iz * w;
    uint row1 = row0 + w;
    float h00 = terrain_heights[row0 + ix];
    float h10 = terrain_heights[row0 + ix + 1u];
    float h01 = terrain_heights[row1 + ix];
    float h11 = terrain_heights[row1 + ix + 1u];

    float dh_x;
    float dh_z;
    if (u + v <= 1.0) {
        out_h = h00 + u * (h10 - h00) + v * (h01 - h00);
        dh_x = h10 - h00;
        dh_z = h01 - h00;
    } else {
        float u1 = 1.0 - u;
        float v1 = 1.0 - v;
        out_h = h11 + u1 * (h01 - h11) + v1 * (h10 - h11);
        dh_x = h11 - h01;
        dh_z = h11 - h10;
    }

    if (outside) {
        out_n = vec3(0.0, 1.0, 0.0);
    } else {
        out_n = normalize(vec3(-cz * dh_x, cx * cz, -cx * dh_z));
    }
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    DebrisItem it = items[id];
    float life = it.vel_life.w;
    if (life <= 0.0) {
        write_hidden(id);
        return;
    }

    float dt = pc.grav_dt.w;
    float age = it.pos_age.w + dt;
    if (age >= life) {
        it.vel_life.w = 0.0;
        it.pos_age = vec4(0.0, -1000.0, 0.0, 0.0);
        items[id] = it;
        write_hidden(id);
        return;
    }

    vec3 pos = it.pos_age.xyz;
    vec3 vel = (it.vel_life.xyz + pc.grav_dt.xyz * dt) * pc.sim_params.x;
    vec3 ang = it.ang_rest.xyz * pc.sim_params.y;
    vec4 q = it.rot;
    float rest = it.ang_rest.w;
    float fric = it.scale_fric.w;
    vec3 sc = it.scale_fric.xyz;

    pos += vel * dt;

    vec4 dq = vec4(0.5 * ang * dt, 0.0);
    q = normalize(q + quat_mul(dq, q));

    float r = max(0.015, min(sc.x, min(sc.y, sc.z)) * 0.45);
    bool has_plane = false;

    for (uint ci = 0u; ci < pc.counts.y; ++ci) {
        GPUCollider col = colliders[ci];
        if (col.type == 0u) {
            has_plane = true;
            float d = dot(pos, col.pos_a.xyz) - col.radius - r;
            if (d < 0.0) {
                apply_coulomb_bounce(pos, vel, ang, col.pos_a.xyz, -d, r, rest, fric, col.friction);
            }
        } else if (col.type == 1u) {
            vec3 diff = pos - col.pos_a.xyz;
            float dist = length(diff);
            float rad = col.radius + r;
            if (dist < rad && dist > 1e-5) {
                apply_coulomb_bounce(pos, vel, ang, diff / dist, rad - dist, r, rest, fric, col.friction);
            }
        } else if (col.type == 3u) {
            vec3 lp = pos - col.pos_a.xyz;
            vec3 bhe = col.pos_b.xyz + vec3(r);
            if (abs(lp.x) < bhe.x && abs(lp.y) < bhe.y && abs(lp.z) < bhe.z) {
                float dx = bhe.x - abs(lp.x);
                float dy = bhe.y - abs(lp.y);
                float dz = bhe.z - abs(lp.z);
                vec3 n = vec3(0.0, lp.y >= 0.0 ? 1.0 : -1.0, 0.0);
                float pen = dy;
                if (dx <= dy && dx <= dz) { n = vec3(lp.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0); pen = dx; }
                else if (dz <= dx && dz <= dy) { n = vec3(0.0, 0.0, lp.z >= 0.0 ? 1.0 : -1.0); pen = dz; }
                apply_coulomb_bounce(pos, vel, ang, n, pen, r, rest, fric, col.friction);
            }
        }
    }

    if (pc.counts.w > 0u) {
        float hy;
        vec3 hn;
        sample_terrain(pos.x, pos.z, hy, hn);
        float signed_dist = (pos.y - hy) * max(0.12, hn.y) - r;
        if (signed_dist < 0.0) {
            apply_coulomb_bounce(pos, vel, ang, hn, min(-signed_dist, 0.45), r, max(rest, terrain_props.y), fric, terrain_props.x);
        }
    } else if (!has_plane && (pos.y - r) < pc.sim_params.z) {
        apply_coulomb_bounce(pos, vel, ang, vec3(0.0, 1.0, 0.0), pc.sim_params.z - (pos.y - r), r, rest, fric, 0.72);
    }

    it.pos_age = vec4(pos, age);
    it.vel_life = vec4(vel, life);
    it.rot = q;
    it.ang_rest.xyz = ang;
    items[id] = it;

    float life_t = age / life;
    float fade_start = pc.sim_params.w;
    float fade = (life_t > fade_start) ? max(0.0, (1.0 - life_t) / max(0.01, 1.0 - fade_start)) : 1.0;

    mat3 R = quat_to_mat3(q);
    vec3 s = sc * fade;

    uint stride = (pc.counts.z > 0u) ? 4u : 3u;
    uint base = id * stride;
    // Row-major 3x4 MultiMesh transform (R[col][row])
    mm_data[base + 0u] = vec4(R[0][0] * s.x, R[1][0] * s.y, R[2][0] * s.z, pos.x);
    mm_data[base + 1u] = vec4(R[0][1] * s.x, R[1][1] * s.y, R[2][1] * s.z, pos.y);
    mm_data[base + 2u] = vec4(R[0][2] * s.x, R[1][2] * s.y, R[2][2] * s.z, pos.z);
    if (pc.counts.z > 0u) {
        mm_data[base + 3u] = vec4(it.color.rgb, it.color.a * fade);
    }
}
