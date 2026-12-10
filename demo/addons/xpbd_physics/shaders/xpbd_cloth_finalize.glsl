#[compute]
#version 450

// GPU Cloth Pass 3: Skinned tethers (hard/soft pin, backstop sphere, hem max-rise cap, max-distance),
// continuous substep colliders (Plane, Sphere, Capsule, OBB, Ellipsoid) with per-collider strength
// & standing rest-pose relief, post-collision soft pin pull, velocity integration + NaN firewall,
// and lock-free outward smooth normals (Grid or arbitrary CSR mesh) stored directly into RGBA32F Texture2DRD.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[]; // xyz = pos, w = inv_mass
};
layout(set = 0, binding = 1, std430) readonly buffer PrevPosBuffer {
    vec4 prev_pos[];
};
layout(set = 0, binding = 2, std430) buffer VelBuffer {
    vec4 vel[];
};
layout(set = 0, binding = 3, std430) readonly buffer ColliderBuffer {
    // 6 vec4s per collider:
    // +0: x=uintBitsToFloat(type), y=friction, z=restitution, w=radius
    // +1: xyz=pos_a, w=has_prev_pose
    // +2: xyz=pos_b (half_extents/radii/point_b), w=strength [0..1]
    // +3: xyzw=rot quaternion (OBB / Ellipsoid)
    // +4: xyz=prev_pos_a, w=0
    // +5: xyz=prev_pos_b, w=0
    vec4 collider_data[];
};
layout(set = 0, binding = 4, rgba32f) uniform writeonly image2D out_pos_tex;
layout(set = 0, binding = 5, rgba32f) uniform writeonly image2D out_norm_tex;

layout(set = 0, binding = 6, std430) readonly buffer TargetPosBuffer {
    vec4 target_pos[];
};
layout(set = 0, binding = 7, std430) readonly buffer PrevTargetPosBuffer {
    vec4 prev_target_pos[];
};
layout(set = 0, binding = 8, std430) readonly buffer TargetNormBuffer {
    vec4 target_norm[];
};
layout(set = 0, binding = 9, std430) readonly buffer RestPosBuffer {
    vec4 rest_pos[]; // w = max_distance (0 = pin, >0 = tether radius, <0 = free)
};
layout(set = 0, binding = 10, std430) readonly buffer RestNormBuffer {
    vec4 rest_norm[]; // w = backstop_radius
};
layout(set = 0, binding = 11, std430) readonly buffer TetherParamsBuffer {
    // x = backstop_offset, y = max_rise_height (<0 disabled), z = rest_collider_clearance, w = tether_active
    vec4 tether_params[];
};
layout(set = 0, binding = 12, std430) readonly buffer TriIndicesBuffer {
    uint tri_indices[];
};
layout(set = 0, binding = 13, std430) readonly buffer VertTriOffsetsBuffer {
    uint vert_tri_offsets[];
};
layout(set = 0, binding = 14, std430) readonly buffer VertTriListBuffer {
    uint vert_tri_list[];
};
layout(set = 0, binding = 15, std430) readonly buffer PinStateBuffer {
    // x = is_originally_pinned, y = per_particle_pin_strength (<0 = inherit global), z = base_inv_mass, w = 0
    vec4 pin_state[];
};

layout(push_constant, std430) uniform Params {
    uvec4 dims;       // x = vertex_count, y = tex_w, z = tex_h, w = flags (bit0=write_tex, bit1=is_grid, bit2=use_tethers)
    uvec4 counts;     // x = collider_count, y = cols, z = rows, w = 0
    vec4 sim_params;  // x = inv_h, y = particle_radius, z = max_vel, w = substep_alpha
    vec4 up_sleep;    // xyz = up_dir, w = sleep_vel
    vec4 pin_params;  // x = global_pin_strength, y = inv_substeps, z = 0, w = 0
} pc;

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 quat_inv_rotate(vec4 q, vec3 v) {
    return quat_rotate(vec4(-q.xyz, q.w), v);
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    uint vcount = pc.dims.x;
    if (id >= vcount) return;

    uint flags = pc.dims.w;
    bool write_tex = (flags & 1u) != 0u;
    bool is_grid = (flags & 2u) != 0u;
    bool use_tethers = (flags & 4u) != 0u;

    if (!write_tex) {
        // Pass 3a: Skinned tethers + colliders + post-collision soft pin pull + velocity integration
        vec4 pw = pos[id];
        vec3 p = pw.xyz;
        float inv_m = pw.w;
        float alpha = pc.sim_params.w;

        vec4 tparams = tether_params[id];
        bool has_tether = use_tethers && (tparams.w > 0.5);
        vec4 pinfo = pin_state[id];
        bool is_orig_pinned = (pinfo.x > 0.5);
        float eff_pin_s = is_orig_pinned
            ? ((pinfo.y >= 0.0) ? pinfo.y : pc.pin_params.x)
            : 0.0;

        if (has_tether) {
            vec3 target = mix(prev_target_pos[id].xyz, target_pos[id].xyz, alpha);
            float max_dist = rest_pos[id].w;

            // 1. Hard pin (only snap rigidly if effective pin strength >= 0.999)
            if (max_dist == 0.0 || is_orig_pinned) {
                if (eff_pin_s >= 0.999) {
                    pos[id].xyz = target;
                    vel[id].xyz = vec3(0.0);
                    return;
                }
            } else {
                // 2. Backstop sphere behind skinned surface
                float back_rad = rest_norm[id].w;
                if (back_rad > 1e-4) {
                    vec3 tn = target_norm[id].xyz;
                    vec3 back_center = target - tn * (tparams.x + back_rad);
                    vec3 d = p - back_center;
                    float d2 = dot(d, d);
                    float r2 = back_rad * back_rad;
                    if (d2 < r2) {
                        if (d2 > 1e-10) {
                            p = back_center + d * (back_rad / sqrt(d2));
                        } else {
                            p = target - tn * tparams.x;
                        }
                    }
                }

                // 3. Hem max-rise cap relative to skinned target along up_dir
                float max_rise = tparams.y;
                if (max_rise >= 0.0) {
                    vec3 up_dir = pc.up_sleep.xyz;
                    float rise = dot(p - target, up_dir);
                    if (rise > max_rise) {
                        p -= up_dir * (rise - max_rise);
                    }
                }

                // 4. Max-distance tether sphere
                if (max_dist > 0.0) {
                    vec3 d = p - target;
                    float d2 = dot(d, d);
                    if (d2 > max_dist * max_dist) {
                        p = target + d * (max_dist / sqrt(d2));
                    }
                }
            }
        }

        if (inv_m > 0.0) {
            float prad = pc.sim_params.y;
            float rest_clr = tparams.z;
            uint col_cnt = pc.counts.x;

            for (uint k = 0u; k < col_cnt; ++k) {
                uint base = k * 6u;
                vec4 meta = collider_data[base + 0u];
                vec4 pa_w = collider_data[base + 1u];
                vec4 pb_w = collider_data[base + 2u];
                vec3 pos_b = pb_w.xyz;
                float col_strength = clamp(pb_w.w, 0.0, 1.0);
                if (col_strength <= 1e-5) continue;

                vec4 rot = collider_data[base + 3u];
                vec3 prev_a = collider_data[base + 4u].xyz;
                vec3 prev_b = collider_data[base + 5u].xyz;

                uint ctype = floatBitsToUint(meta.x);
                float frict = meta.y;
                float rad = meta.w;
                bool has_prev = (pa_w.w > 0.5);
                vec3 pos_a = has_prev ? mix(prev_a, pa_w.xyz, alpha) : pa_w.xyz;
                if ((ctype == 2u || ctype == 4u) && has_prev) {
                    pos_b = mix(prev_b, pos_b, alpha);
                }

                float eff_r = (ctype == 0u) ? prad : (prad - rest_clr);
                vec3 corr = vec3(0.0);
                vec3 normal = vec3(0.0, 1.0, 0.0);
                bool hit = false;

                if (ctype == 0u) { // PLANE
                    pos_a = normalize(pos_a);
                    float d = dot(p, pos_a) - rad;
                    if (d < eff_r) {
                        normal = pos_a;
                        corr = normal * (eff_r - d);
                        hit = true;
                    }
                } else if (ctype == 1u) { // SPHERE
                    vec3 diff = p - pos_a;
                    float dist_sq = dot(diff, diff);
                    float min_d = max(0.0, rad + eff_r);
                    if (min_d > 1e-6 && dist_sq < min_d * min_d) {
                        float dist = sqrt(max(dist_sq, 1e-12));
                        normal = (dist > 1e-5) ? (diff / dist) : vec3(0.0, 1.0, 0.0);
                        corr = normal * (min_d - dist);
                        hit = true;
                    }
                } else if (ctype == 2u) { // CAPSULE
                    vec3 ab = pos_b - pos_a;
                    float ab2 = dot(ab, ab);
                    float t = ab2 > 1e-8 ? clamp(dot(p - pos_a, ab) / ab2, 0.0, 1.0) : 0.0;
                    vec3 closest = pos_a + ab * t;
                    vec3 diff = p - closest;
                    float dist_sq = dot(diff, diff);
                    float min_d = max(0.0, rad + eff_r);
                    if (min_d > 1e-6 && dist_sq < min_d * min_d) {
                        float dist = sqrt(max(dist_sq, 1e-12));
                        normal = (dist > 1e-5) ? (diff / dist) : vec3(0.0, 1.0, 0.0);
                        corr = normal * (min_d - dist);
                        hit = true;
                    }
                } else if (ctype == 3u) { // OBB BOX
                    vec3 local = quat_inv_rotate(rot, p - pos_a);
                    vec3 he = max(vec3(0.0), pos_b + vec3(eff_r));
                    if (he.x > 1e-6 && he.y > 1e-6 && he.z > 1e-6 &&
                        abs(local.x) < he.x && abs(local.y) < he.y && abs(local.z) < he.z) {
                        float dx = he.x - abs(local.x);
                        float dy = he.y - abs(local.y);
                        float dz = he.z - abs(local.z);
                        vec3 local_n = vec3(0.0, 1.0, 0.0);
                        float pen = 0.0;
                        if (dx <= dy && dx <= dz) {
                            local_n = vec3(local.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
                            pen = dx;
                        } else if (dy <= dx && dy <= dz) {
                            local_n = vec3(0.0, local.y >= 0.0 ? 1.0 : -1.0, 0.0);
                            pen = dy;
                        } else {
                            local_n = vec3(0.0, 0.0, local.z >= 0.0 ? 1.0 : -1.0);
                            pen = dz;
                        }
                        normal = quat_rotate(rot, local_n);
                        corr = normal * pen;
                        hit = true;
                    }
                } else if (ctype == 4u) { // ORIENTED ELLIPSOID
                    vec3 local = quat_inv_rotate(rot, p - pos_a);
                    vec3 R = max(vec3(1e-4), pos_b + vec3(eff_r));
                    vec3 q = local / R;
                    float q2 = dot(q, q);
                    if (q2 < 1.0) {
                        float qlen = sqrt(max(q2, 1e-12));
                        vec3 local_n = vec3(0.0, 1.0, 0.0);
                        float pen = 0.0;
                        if (qlen > 1e-4) {
                            local_n = normalize(q / R);
                            vec3 p_surf = local / qlen;
                            pen = max(0.0, dot(p_surf - local, local_n));
                        } else {
                            if (R.x <= R.y && R.x <= R.z) { local_n = vec3(1.0, 0.0, 0.0); pen = R.x; }
                            else if (R.y <= R.x && R.y <= R.z) { local_n = vec3(0.0, 1.0, 0.0); pen = R.y; }
                            else { local_n = vec3(0.0, 0.0, 1.0); pen = R.z; }
                        }
                        normal = quat_rotate(rot, local_n);
                        corr = normal * pen;
                        hit = true;
                    }
                }

                if (hit) {
                    corr *= col_strength;
                    p += corr;
                    if (frict > 0.0) {
                        vec3 disp = p - prev_pos[id].xyz;
                        vec3 tang = disp - normal * dot(disp, normal);
                        float tlen = length(tang);
                        float pen = length(corr);
                        if (tlen > 1e-7) {
                            float mf = frict * pen;
                            p -= (tlen <= mf) ? tang : (tang * (mf / tlen));
                        }
                    }
                }
            }

            // Post-collision soft pin pull: smoothly lays loosened pinned points onto pin target
            // after collisions so ramping pin_strength -> 1.0 produces zero jump!
            if (is_orig_pinned && eff_pin_s > 1e-5 && eff_pin_s < 0.999) {
                vec3 pin_target = has_tether
                    ? mix(prev_target_pos[id].xyz, target_pos[id].xyz, alpha)
                    : rest_pos[id].xyz;
                float pull = 1.0 - pow(1.0 - eff_pin_s, pc.pin_params.y);
                p = mix(p, pin_target, pull);
            }

            // NaN / Inf firewall
            if (any(isnan(p)) || any(isinf(p))) {
                p = prev_pos[id].xyz;
                pos[id].xyz = p;
                vel[id].xyz = vec3(0.0);
                return;
            }

            pos[id].xyz = p;
            vec3 v = (p - prev_pos[id].xyz) * pc.sim_params.x;
            float spd = length(v);
            if (spd > pc.sim_params.z) {
                v *= (pc.sim_params.z / spd);
            } else if (spd < pc.up_sleep.w) {
                v = vec3(0.0);
            }
            vel[id].xyz = v;
        }
    } else {
        // Pass 3b (after compute barrier): Race-free smooth outward normals & Texture2DRD store
        vec3 p = pos[id].xyz;
        vec3 n = vec3(0.0, 0.0, 1.0);

        if (is_grid) {
            uint cols = pc.counts.y;
            uint rows = pc.counts.z;
            uint c = id % cols;
            uint r = id / cols;
            uint cl = (c > 0u) ? (c - 1u) : c;
            uint cr = (c + 1u < cols) ? (c + 1u) : c;
            uint ru = (r > 0u) ? (r - 1u) : r;
            uint rd = (r + 1u < rows) ? (r + 1u) : r;

            vec3 rp = rest_pos[id].xyz;
            uint idL = r * cols + cl;
            uint idR = r * cols + cr;
            uint idU = ru * cols + c;
            uint idD = rd * cols + c;

            // Skip neighbors across torn seams (stretched > 2.2x rest spacing) so tear edges have zero normal streaks!
            vec3 pL = pos[idL].xyz;
            float rL = length(rest_pos[idL].xyz - rp);
            if (rL > 1e-5 && length(pL - p) > rL * 2.2) pL = p;

            vec3 pR = pos[idR].xyz;
            float rR = length(rest_pos[idR].xyz - rp);
            if (rR > 1e-5 && length(pR - p) > rR * 2.2) pR = p;

            vec3 pU = pos[idU].xyz;
            float rU = length(rest_pos[idU].xyz - rp);
            if (rU > 1e-5 && length(pU - p) > rU * 2.2) pU = p;

            vec3 pD = pos[idD].xyz;
            float rD = length(rest_pos[idD].xyz - rp);
            if (rD > 1e-5 && length(pD - p) > rD * 2.2) pD = p;

            vec3 acc = cross(pD - pU, pR - pL);
            float nl = length(acc);
            n = (nl > 1e-6) ? (acc / nl) : vec3(0.0, 0.0, 1.0);
        } else {
            // Arbitrary-mesh lock-free CSR incident triangle smooth normal accumulation
            vec3 acc = vec3(0.0);
            uint start_k = vert_tri_offsets[id];
            uint end_k = vert_tri_offsets[id + 1u];
            for (uint k = start_k; k < end_k; ++k) {
                uint t = vert_tri_list[k];
                uint i0 = tri_indices[t * 3u + 0u];
                uint i1 = tri_indices[t * 3u + 1u];
                uint i2 = tri_indices[t * 3u + 2u];
                vec3 a = pos[i0].xyz;
                vec3 b = pos[i1].xyz;
                vec3 c = pos[i2].xyz;
                // Godot 4 CW front-face outward normal: (c - a) x (b - a)
                acc += cross(c - a, b - a);
            }
            float nl = length(acc);
            if (nl > 1e-6) {
                n = acc / nl;
            } else if (use_tethers) {
                vec3 tn = target_norm[id].xyz;
                float tnl = length(tn);
                n = (tnl > 1e-5) ? (tn / tnl) : vec3(0.0, 0.0, 1.0);
            }
        }

        uint tex_w = pc.dims.y;
        ivec2 uv_coord = ivec2(int(id % tex_w), int(id / tex_w));
        imageStore(out_pos_tex, uv_coord, vec4(p, 1.0));
        imageStore(out_norm_tex, uv_coord, vec4(n, 0.0));
    }
}
