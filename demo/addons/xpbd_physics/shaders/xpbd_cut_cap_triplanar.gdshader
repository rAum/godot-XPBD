shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// Configurable Triplanar Cross-Section Cap Shader for Sliced Meshes (Zero UV Stretching!)
//
// Customers have 3 levels of customization:
//   1. Pass ANY custom Godot Material / ShaderMaterial directly into `slice_mesh_at_cut(..., cap_material)`
//      to replace this shader completely.
//   2. Supply real scanned/painted PBR textures via `cap_albedo_tex`, `cap_normal_tex`, `cap_roughness_tex`
//      (triplanar-projected at any cut angle with zero stretching).
//   3. Use the built-in procedural fallback presets (`cap_mode`: 0=Organic, 1=Wood, 2=Stone, 3=Metal)
//      for rapid prototyping without textures.

uniform int cap_mode : hint_enum("Organic_Flesh_Bone,Wood_Rings,Stone_Concrete,Sheared_Metal") = 0;

// --- Optional Customer PBR Triplanar Textures (override procedural fallback when assigned!) ---
uniform bool use_albedo_tex = false;
uniform sampler2D cap_albedo_tex : source_color, filter_linear_mipmap, repeat_enable;
uniform bool use_normal_tex = false;
uniform sampler2D cap_normal_tex : hint_normal, filter_linear_mipmap, repeat_enable;
uniform bool use_roughness_tex = false;
uniform sampler2D cap_roughness_tex : hint_roughness_g, filter_linear_mipmap, repeat_enable;
uniform float triplanar_scale : hint_range(0.25, 32.0) = 4.0;
uniform float triplanar_sharpness : hint_range(1.0, 16.0) = 6.0;

// --- Procedural Fallback & Tint Parameters ---
uniform float radial_scale : hint_range(0.5, 24.0) = 4.5;
uniform vec3 cap_center_local = vec3(0.0);
uniform vec4 primary_color : source_color = vec4(0.42, 0.05, 0.06, 1.0);
uniform vec4 secondary_color : source_color = vec4(0.84, 0.78, 0.68, 1.0);
uniform vec4 rim_color : source_color = vec4(0.18, 0.02, 0.03, 1.0);
uniform float roughness_base : hint_range(0.05, 1.0) = 0.32;
uniform float metallic_base : hint_range(0.0, 1.0) = 0.0;
uniform float normal_strength : hint_range(0.0, 2.0) = 0.65;

varying vec3 v_local_pos;
varying vec3 v_local_norm;

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
        f.y
    );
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

// Cellular Voronoi distance (gives crisp mineral grains, porous bone marrow & fractured stone)
float voronoi2d(vec2 x) {
    vec2 n = floor(x);
    vec2 f = fract(x);
    float md = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

vec3 triplanar_weights(vec3 n) {
    vec3 w = pow(abs(n), vec3(triplanar_sharpness));
    return w / max(w.x + w.y + w.z, 1e-5);
}

vec3 sample_triplanar_rgb(sampler2D tex, vec3 p, vec3 w, float sc) {
    return texture(tex, p.yz * sc).rgb * w.x
         + texture(tex, p.xz * sc).rgb * w.y
         + texture(tex, p.xy * sc).rgb * w.z;
}

float sample_triplanar_r(sampler2D tex, vec3 p, vec3 w, float sc) {
    return texture(tex, p.yz * sc).r * w.x
         + texture(tex, p.xz * sc).r * w.y
         + texture(tex, p.xy * sc).r * w.z;
}

float proc_height(vec3 p, vec3 w) {
    float fx = fbm2d(p.yz * triplanar_scale * 2.0);
    float fy = fbm2d(p.xz * triplanar_scale * 2.0);
    float fz = fbm2d(p.xy * triplanar_scale * 2.0);
    float f = fx * w.x + fy * w.y + fz * w.z;
    float vx = voronoi2d(p.yz * triplanar_scale * 4.5);
    float vy = voronoi2d(p.xz * triplanar_scale * 4.5);
    float vz = voronoi2d(p.xy * triplanar_scale * 4.5);
    float v = vx * w.x + vy * w.y + vz * w.z;
    return mix(f, v, 0.45);
}

void vertex() {
    v_local_pos = VERTEX;
    v_local_norm = normalize(NORMAL);
}

void fragment() {
    vec3 n_obj = normalize(v_local_norm);
    vec3 w = triplanar_weights(n_obj);
    vec3 col = primary_color.rgb;
    float rough = roughness_base;
    float metal = metallic_base;

    if (use_albedo_tex) {
        col = sample_triplanar_rgb(cap_albedo_tex, v_local_pos, w, triplanar_scale) * primary_color.rgb;
    } else {
        float f = fbm2d(v_local_pos.yz * triplanar_scale) * w.x
                + fbm2d(v_local_pos.xz * triplanar_scale) * w.y
                + fbm2d(v_local_pos.xy * triplanar_scale) * w.z;
        float cell = voronoi2d(v_local_pos.yz * triplanar_scale * 4.0) * w.x
                   + voronoi2d(v_local_pos.xz * triplanar_scale * 4.0) * w.y
                   + voronoi2d(v_local_pos.xy * triplanar_scale * 4.0) * w.z;
        float r = length(v_local_pos - cap_center_local) * radial_scale;

        if (cap_mode == 0) {
            // Organic Flesh & Bone: porous marrow + ivory cortical bone + striated muscle bundles
            float core = r + (f - 0.5) * 0.28;
            float marrow = 1.0 - smoothstep(0.06, 0.16, core);
            float bone = (1.0 - smoothstep(0.20, 0.34, core)) * (1.0 - marrow);
            float fascia = smoothstep(0.55, 0.85, cell) * 0.35;
            vec3 flesh = mix(rim_color.rgb, primary_color.rgb, smoothstep(0.25, 0.78, f));
            flesh = mix(flesh, secondary_color.rgb * 0.75, fascia);
            col = mix(flesh, secondary_color.rgb * mix(0.85, 1.05, cell), bone);
            col = mix(col, rim_color.rgb * (0.45 + 0.45 * cell), marrow);
            rough = mix(roughness_base, 0.72, bone);
            SPECULAR = mix(0.7, 0.3, bone);
        } else if (cap_mode == 1) {
            // Wood: tight perturbed growth rings + fine pore streaks + dark outer bark
            float ring_v = fract(r * 2.4 + f * 1.6);
            float ring = smoothstep(0.08, 0.22, ring_v) * (1.0 - smoothstep(0.78, 0.96, ring_v));
            col = mix(primary_color.rgb, secondary_color.rgb, ring * 0.75 + 0.2 * f);
            col *= mix(0.84, 1.04, cell);
            col = mix(col, rim_color.rgb, smoothstep(0.82, 1.12, r) * 0.6);
            rough = mix(0.68, 0.90, cell);
        } else if (cap_mode == 2) {
            // Stone / Concrete: Voronoi crushed aggregate + dark fracture crevices
            float pebbles = smoothstep(0.15, 0.55, cell);
            col = mix(rim_color.rgb, primary_color.rgb, pebbles);
            col = mix(col, secondary_color.rgb, smoothstep(0.60, 0.88, f) * 0.55);
            rough = mix(0.78, 0.96, 1.0 - pebbles * 0.5);
        } else {
            // Sheared Metal: fine crystalline fracture + directional brushed sheen
            float grain = smoothstep(0.2, 0.8, cell * 0.6 + f * 0.4);
            col = mix(primary_color.rgb, secondary_color.rgb, grain);
            rough = mix(0.16, 0.40, grain);
            metal = max(metallic_base, 0.90);
        }
    }

    if (use_roughness_tex) {
        rough = sample_triplanar_r(cap_roughness_tex, v_local_pos, w, triplanar_scale);
    }

    ALBEDO = col;
    ROUGHNESS = clamp(rough, 0.05, 1.0);
    METALLIC = clamp(metal, 0.0, 1.0);

    if (use_normal_tex) {
        NORMAL_MAP = sample_triplanar_rgb(cap_normal_tex, v_local_pos, w, triplanar_scale);
        NORMAL_MAP_DEPTH = normal_strength;
    } else if (normal_strength > 0.001) {
        float eps = 0.006;
        float h0 = proc_height(v_local_pos, w);
        float hx = proc_height(v_local_pos + vec3(eps, 0.0, 0.0), w) - h0;
        float hy = proc_height(v_local_pos + vec3(0.0, eps, 0.0), w) - h0;
        float hz = proc_height(v_local_pos + vec3(0.0, 0.0, eps), w) - h0;
        vec3 grad_obj = vec3(hx, hy, hz) / eps;
        vec3 grad_view = (VIEW_MATRIX * MODEL_MATRIX * vec4(grad_obj, 0.0)).xyz;
        NORMAL = normalize(NORMAL - grad_view * (normal_strength * 0.08));
    }
}
