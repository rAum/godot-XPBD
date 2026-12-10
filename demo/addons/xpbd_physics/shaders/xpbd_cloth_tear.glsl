#[compute]
#version 450

// GPU Cloth Tearing Pass: marks constraints and triangles intersecting a sphere or line segment as torn.
// Mode 0: Test GPUConstraints -> set rest_length = -1.0 when torn
// Mode 1: Test triangles -> set tri_active[t] = 0 and zero tri_indices so CSR normals ignore torn faces
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct GPUConstraint {
    uint i0;
    uint i1;
    float rest_length;
    float compliance;
};

layout(set = 0, binding = 0, std430) readonly buffer PosBuffer {
    vec4 pos[];
};
layout(set = 0, binding = 1, std430) buffer ConstraintBuffer {
    GPUConstraint constraints[];
};
layout(set = 0, binding = 2, std430) buffer TriIndexBuffer {
    uint tri_indices[];
};
layout(set = 0, binding = 3, std430) buffer TriActiveBuffer {
    uint tri_active[];
};

layout(push_constant, std430) uniform Params {
    vec4 seg_a;   // xyz = sphere center or segment start, w = radius
    vec4 seg_b;   // xyz = segment end, w = is_segment (> 0.5)
    uvec4 counts; // x = constraint_count, y = tri_count, z = mode (0=constraints, 1=triangles), w = 0
} pc;

float dist_sq_to_query(vec3 p) {
    if (pc.seg_b.w > 0.5) {
        vec3 ab = pc.seg_b.xyz - pc.seg_a.xyz;
        float ab2 = dot(ab, ab);
        float t = (ab2 > 1e-8) ? clamp(dot(p - pc.seg_a.xyz, ab) / ab2, 0.0, 1.0) : 0.0;
        vec3 closest = pc.seg_a.xyz + ab * t;
        vec3 d = p - closest;
        return dot(d, d);
    }
    vec3 d = p - pc.seg_a.xyz;
    return dot(d, d);
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    float r2 = pc.seg_a.w * pc.seg_a.w;

    if (pc.counts.z == 0u) {
        if (id >= pc.counts.x) return;
        GPUConstraint c = constraints[id];
        if (c.rest_length < 0.0) return;
        vec3 mid = 0.5 * (pos[c.i0].xyz + pos[c.i1].xyz);
        if (dist_sq_to_query(mid) <= r2) {
            constraints[id].rest_length = -1.0;
        }
        return;
    }

    if (pc.counts.z == 1u) {
        if (id >= pc.counts.y) return;
        if (tri_active[id] == 0u) return;
        uint i0 = tri_indices[id * 3u + 0u];
        uint i1 = tri_indices[id * 3u + 1u];
        uint i2 = tri_indices[id * 3u + 2u];
        vec3 p0 = pos[i0].xyz;
        vec3 p1 = pos[i1].xyz;
        vec3 p2 = pos[i2].xyz;
        // Slightly wider prune radius (1.35x) + vertex checks guarantees EVERY triangle touching
        // any torn constraint is pruned — zero stray stretched sliver triangles across the tear!
        float r_tri = pc.seg_a.w * 1.35;
        float r_tri2 = r_tri * r_tri;
        vec3 cent = (p0 + p1 + p2) * (1.0 / 3.0);
        vec3 m01 = 0.5 * (p0 + p1);
        vec3 m12 = 0.5 * (p1 + p2);
        vec3 m20 = 0.5 * (p2 + p0);
        if (dist_sq_to_query(p0) <= r_tri2 || dist_sq_to_query(p1) <= r_tri2 || dist_sq_to_query(p2) <= r_tri2 ||
            dist_sq_to_query(cent) <= r_tri2 || dist_sq_to_query(m01) <= r_tri2 ||
            dist_sq_to_query(m12) <= r_tri2 || dist_sq_to_query(m20) <= r_tri2) {
            tri_active[id] = 0u;
            tri_indices[id * 3u + 0u] = 0u;
            tri_indices[id * 3u + 1u] = 0u;
            tri_indices[id * 3u + 2u] = 0u;
        }
    }
}
