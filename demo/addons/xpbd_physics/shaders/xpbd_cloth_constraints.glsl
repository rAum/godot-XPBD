#[compute]
#version 450

// GPU High-Density & Skinned Cloth Pass 2: Graph-colored lock-free XPBD distance,
// bending, and panel-join constraint batch with stability correction clamp.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct GPUConstraint {
    uint i0;
    uint i1;
    float rest_length;
    float compliance;
};

layout(set = 0, binding = 0, std430) buffer PosBuffer {
    vec4 pos[]; // xyz = pos, w = inv_mass
};
layout(set = 0, binding = 1, std430) readonly buffer ConstraintBuffer {
    GPUConstraint constraints[];
};

layout(push_constant, std430) uniform Params {
    uint batch_offset;
    uint batch_count;
    float inv_h2;
    float max_corr;
} pc;

void main() {
    uint local_idx = gl_GlobalInvocationID.x;
    if (local_idx >= pc.batch_count) return;

    GPUConstraint c = constraints[pc.batch_offset + local_idx];
    if (c.rest_length < 0.0) return; // Torn constraint
    vec4 p0 = pos[c.i0];
    vec4 p1 = pos[c.i1];

    float w0 = p0.w;
    float w1 = p1.w;
    float w_sum = w0 + w1;
    if (w_sum <= 0.0) return;

    vec3 diff = p0.xyz - p1.xyz;
    float len = length(diff);
    if (len < 1e-6) return;

    float C = len - c.rest_length;
    float alpha_tilde = c.compliance * pc.inv_h2;
    float dlambda = -C / (w_sum + alpha_tilde);
    float max_dl = pc.max_corr / max(w_sum, 1e-4);
    dlambda = clamp(dlambda, -max_dl, max_dl);
    vec3 corr = (diff / len) * dlambda;

    if (w0 > 0.0) pos[c.i0].xyz = p0.xyz + corr * w0;
    if (w1 > 0.0) pos[c.i1].xyz = p1.xyz - corr * w1;
}
