shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled;

// Translucent Architectural Glass & Radial Voronoi Glass Shards (shared GPU chunk_palette!)
uniform sampler2D chunk_palette : filter_nearest, repeat_disable;

varying float v_is_interior;

void vertex() {
    int cid = int(UV2.x);
    v_is_interior = UV2.y;

    vec4 r0 = texelFetch(chunk_palette, ivec2(0, cid), 0);
    vec4 r1 = texelFetch(chunk_palette, ivec2(1, cid), 0);
    vec4 r2 = texelFetch(chunk_palette, ivec2(2, cid), 0);
    vec4 meta = texelFetch(chunk_palette, ivec2(3, cid), 0);
    float vis_scale = meta.w;

    vec3 p = VERTEX * vis_scale;
    VERTEX = vec3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w
    );
    vec3 n = vec3(dot(r0.xyz, NORMAL), dot(r1.xyz, NORMAL), dot(r2.xyz, NORMAL));
    float nl = length(n);
    NORMAL = (nl > 1e-5) ? (n / nl) : vec3(0.0, 1.0, 0.0);
}

void fragment() {
    float fres = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 2.6);
    vec3 tint = mix(vec3(0.42, 0.68, 0.82), vec3(0.84, 0.94, 1.0), 0.30 + 0.65 * fres);
    if (v_is_interior > 0.5) {
        tint = vec3(0.86, 0.96, 1.0);
    }
    ALBEDO = tint;
    ROUGHNESS = 0.05;
    METALLIC = 0.18;
    SPECULAR = 0.95;
    ALPHA = (v_is_interior > 0.5) ? 0.78 : mix(0.28, 0.70, fres);
}
