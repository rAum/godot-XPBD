shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// Triplanar Procedural Cross-Section Cap Shader for Sliced Meshes (Zero UV Stretching!)
// Modes:
//   0 = Organic / Flesh & Bone (radial bone core + marrow + fibrous tissue + wet specular)
//   1 = Wood / Timber (concentric growth rings + radial grain + dark outer bark rim)
//   2 = Stone / Concrete (triplanar aggregate grain + mineral speckle + rocky roughness)
//   3 = Metal / Armor (crystalline shear + directional brushed bevel glint)
uniform int cap_mode : hint_enum("Organic_Flesh_Bone,Wood_Rings,Stone_Concrete,Sheared_Metal") = 0;
uniform float triplanar_scale : hint_range(0.5, 32.0) = 6.0;
uniform float radial_scale : hint_range(0.5, 24.0) = 5.0;
uniform vec3 cap_center_local = vec3(0.0);
uniform vec4 primary_color : source_color = vec4(0.46, 0.06, 0.07, 1.0);
uniform vec4 secondary_color : source_color = vec4(0.86, 0.80, 0.70, 1.0);
uniform vec4 rim_color : source_color = vec4(0.24, 0.03, 0.04, 1.0);
uniform float roughness_base : hint_range(0.05, 1.0) = 0.35;
uniform float metallic_base : hint_range(0.0, 1.0) = 0.0;
uniform float normal_bump_strength : hint_range(0.0, 1.0) = 0.35;

varying vec3 v_local_pos;
varying vec3 v_local_norm;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2d(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += amp * noise2d(p);
        p = p * 2.07 + vec2(13.7, 7.3);
        amp *= 0.5;
    }
    return v;
}

float triplanar_fbm(vec3 p, vec3 n, float scale) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-5);
    float nx = fbm2d(p.yz * scale);
    float ny = fbm2d(p.xz * scale);
    float nz = fbm2d(p.xy * scale);
    return nx * w.x + ny * w.y + nz * w.z;
}

void vertex() {
    v_local_pos = VERTEX;
    v_local_norm = normalize(NORMAL);
}

void fragment() {
    vec3 n_obj = normalize(v_local_norm);
    float f = triplanar_fbm(v_local_pos, n_obj, triplanar_scale);
    float fine = triplanar_fbm(v_local_pos + vec3(5.2, -3.1, 1.7), n_obj, triplanar_scale * 3.2);
    float r = length(v_local_pos - cap_center_local) * radial_scale;

    vec3 col = primary_color.rgb;
    float rough = roughness_base;
    float metal = metallic_base;

    if (cap_mode == 0) {
        // Organic Flesh & Bone: pale central bone core with dark marrow + fibrous muscle + wet rim
        float core_r = r + (f - 0.5) * 0.35;
        float marrow = 1.0 - smoothstep(0.08, 0.18, core_r);
        float bone_ring = (1.0 - smoothstep(0.24, 0.38, core_r)) * (1.0 - marrow);
        float muscle_fibers = smoothstep(0.32, 0.72, f * 0.7 + fine * 0.3);
        vec3 flesh = mix(rim_color.rgb, primary_color.rgb, muscle_fibers);
        col = mix(flesh, secondary_color.rgb, bone_ring);
        col = mix(col, rim_color.rgb * 0.65, marrow);
        rough = mix(roughness_base, 0.72, bone_ring);
        SPECULAR = mix(0.65, 0.35, bone_ring);
    } else if (cap_mode == 1) {
        // Wood / Timber: concentric growth rings perturbed by triplanar FBM
        float rings = 0.5 + 0.5 * sin((r * 6.5 + f * 3.8) * 3.14159);
        rings = smoothstep(0.18, 0.85, rings);
        col = mix(primary_color.rgb, secondary_color.rgb, rings);
        col = mix(col, rim_color.rgb, smoothstep(0.75, 1.15, r) * 0.45);
        rough = mix(0.72, 0.88, fine);
    } else if (cap_mode == 2) {
        // Stone / Concrete: cellular mineral aggregate + fracture speckle
        float agg = smoothstep(0.45, 0.78, fine);
        col = mix(primary_color.rgb, secondary_color.rgb, f * 0.65);
        col = mix(col, rim_color.rgb, agg * 0.45);
        rough = mix(0.80, 0.96, f);
    } else {
        // Sheared Metal: directional brushed sheen + crystalline fracture sparkle
        float sheen = smoothstep(0.35, 0.75, fine);
        col = mix(primary_color.rgb, secondary_color.rgb, sheen * 0.7 + f * 0.3);
        rough = mix(0.18, 0.42, f);
        metal = max(metallic_base, 0.88);
    }

    ALBEDO = col;
    ROUGHNESS = clamp(rough, 0.05, 1.0);
    METALLIC = clamp(metal, 0.0, 1.0);

    // Subtle procedural bump relief across the cut cross-section
    if (normal_bump_strength > 0.001) {
        float eps = 0.008;
        float fx = triplanar_fbm(v_local_pos + vec3(eps, 0.0, 0.0), n_obj, triplanar_scale * 2.0) - f;
        float fy = triplanar_fbm(v_local_pos + vec3(0.0, eps, 0.0), n_obj, triplanar_scale * 2.0) - f;
        NORMAL = normalize(NORMAL + vec3(fx, fy, 0.0) * normal_bump_strength * 2.5);
    }
}
