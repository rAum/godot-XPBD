#[compute]
#version 450

// GPU Skinned Cloth Pass 0: Linear-Blend Skinning (LBS) of per-particle tether targets
// and outward surface normals directly on the GPU from uploaded 3x4 bone matrices.
// Also handles first-frame / teleport snapping and world-space teleport offset shifts.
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
layout(set = 0, binding = 3, std430) readonly buffer RestPosBuffer {
    vec4 rest_pos[]; // xyz = rest_pos, w = max_distance
};
layout(set = 0, binding = 4, std430) readonly buffer RestNormBuffer {
    vec4 rest_norm[]; // xyz = rest_norm, w = backstop_radius
};
layout(set = 0, binding = 5, std430) readonly buffer SkinBonesBuffer {
    uvec4 skin_bones[]; // 4 bone indices per particle
};
layout(set = 0, binding = 6, std430) readonly buffer SkinWeightsBuffer {
    vec4 skin_weights[]; // 4 normalized weights per particle (sum == 0 -> node fallback matrix)
};
layout(set = 0, binding = 7, std430) readonly buffer BoneMatrixBuffer {
    // 3 vec4 rows per bone (affine 3x4); slot `bone_count` holds fallback node transform!
    vec4 bone_rows[];
};
layout(set = 0, binding = 8, std430) buffer TargetPosBuffer {
    vec4 target_pos[];
};
layout(set = 0, binding = 9, std430) buffer PrevTargetPosBuffer {
    vec4 prev_target_pos[];
};
layout(set = 0, binding = 10, std430) buffer TargetNormBuffer {
    vec4 target_norm[];
};

layout(push_constant, std430) uniform Params {
    vec4 teleport_delta; // xyz = delta, w = has_teleport (> 0.5)
    uvec4 counts;        // x = vertex_count, y = bone_count, z = snap_to_target, w = has_prev_target
} pc;

vec3 xform_point(uint bi, vec3 p) {
    uint o = bi * 3u;
    vec4 r0 = bone_rows[o + 0u];
    vec4 r1 = bone_rows[o + 1u];
    vec4 r2 = bone_rows[o + 2u];
    return vec3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w
    );
}

vec3 xform_dir(uint bi, vec3 n) {
    uint o = bi * 3u;
    return vec3(
        dot(bone_rows[o + 0u].xyz, n),
        dot(bone_rows[o + 1u].xyz, n),
        dot(bone_rows[o + 2u].xyz, n)
    );
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.counts.x) return;

    vec3 rp = rest_pos[id].xyz;
    vec3 rn = rest_norm[id].xyz;
    uvec4 b = skin_bones[id];
    vec4 w = skin_weights[id];
    uint bcount = pc.counts.y;

    float wsum = w.x + w.y + w.z + w.w;
    vec3 sp = vec3(0.0);
    vec3 sn = vec3(0.0);

    if (wsum > 1e-5 && bcount > 0u) {
        if (w.x > 0.0 && b.x < bcount) { sp += xform_point(b.x, rp) * w.x; sn += xform_dir(b.x, rn) * w.x; }
        if (w.y > 0.0 && b.y < bcount) { sp += xform_point(b.y, rp) * w.y; sn += xform_dir(b.y, rn) * w.y; }
        if (w.z > 0.0 && b.z < bcount) { sp += xform_point(b.z, rp) * w.z; sn += xform_dir(b.z, rn) * w.z; }
        if (w.w > 0.0 && b.w < bcount) { sp += xform_point(b.w, rp) * w.w; sn += xform_dir(b.w, rn) * w.w; }
    } else {
        // Fallback transform stored at slot `bcount` (cloth global transform in world-space, identity in local-space)
        sp = xform_point(bcount, rp);
        sn = xform_dir(bcount, rn);
    }

    float nlen = length(sn);
    sn = (nlen > 1e-6) ? (sn / nlen) : vec3(0.0, 0.0, 1.0);

    bool snap = (pc.counts.z != 0u);
    bool has_prev = (pc.counts.w != 0u);
    bool has_tp = (pc.teleport_delta.w > 0.5);

    if (snap || !has_prev) {
        prev_target_pos[id] = vec4(sp, 0.0);
    } else {
        vec3 old_t = target_pos[id].xyz;
        if (has_tp) old_t += pc.teleport_delta.xyz;
        prev_target_pos[id] = vec4(old_t, 0.0);
    }

    target_pos[id] = vec4(sp, 0.0);
    target_norm[id] = vec4(sn, 0.0);

    if (snap) {
        pos[id].xyz = sp;
        prev_pos[id].xyz = sp;
        vel[id].xyz = vec3(0.0);
    } else if (has_tp) {
        pos[id].xyz += pc.teleport_delta.xyz;
        prev_pos[id].xyz += pc.teleport_delta.xyz;
        vel[id].xyz = vec3(0.0);
    }
}
