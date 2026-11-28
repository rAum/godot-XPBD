shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// SOTA Single-Draw-Call GPU Transform-Palette Voronoi Destruction Shader
// - Zero CPU vertex skinning (4xN RGBAF palette texture fetch per vertex)
// - Dual Exterior (procedural wood/brick+mortar bump/concrete/steel) vs Craggy Interior PBR
// - Radial blast scorch/soot charring around up to 4 recent blast sites
// - Live 6-DOF structural stress fissures + optional Green->Amber->Red load-path overlay
uniform sampler2D chunk_palette : filter_nearest, repeat_disable;
uniform float stress_overlay = 0.0;
uniform vec4 scorch_spots[4]; // xyz = structure-local blast center, w = scorch radius (<=0 unused)
uniform bool use_custom_albedo = false;
uniform sampler2D custom_albedo_texture : source_color, filter_linear_mipmap, repeat_enable;
uniform bool use_custom_normal = false;
uniform sampler2D custom_normal_texture : hint_normal, filter_linear_mipmap, repeat_enable;

varying vec2 v_uv;
varying vec3 v_color;
varying float v_is_interior;
varying float v_stress;
varying float v_damage;
varying float v_mat_id;
varying float v_burn;
varying vec3 v_struct_pos;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += a * noise2(p);
        p = p * 2.07 + vec2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

void vertex() {
    int cid = int(UV2.x);
    v_is_interior = UV2.y;
    v_uv = UV;
    v_color = COLOR.rgb;

    vec4 r0 = texelFetch(chunk_palette, ivec2(0, cid), 0);
    vec4 r1 = texelFetch(chunk_palette, ivec2(1, cid), 0);
    vec4 r2 = texelFetch(chunk_palette, ivec2(2, cid), 0);
    vec4 meta = texelFetch(chunk_palette, ivec2(3, cid), 0);

    v_stress = meta.x;
    v_damage = meta.y;
    v_mat_id = meta.z;
    float vis_scale = (meta.w > 0.5) ? 1.0 : 0.0;
    v_burn = clamp((meta.w - 1.0) * 0.5, 0.0, 1.0);

    vec3 p = VERTEX * vis_scale;
    vec3 sp = vec3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w
    );
    VERTEX = sp;
    v_struct_pos = sp;

    vec3 n = vec3(
        dot(r0.xyz, NORMAL),
        dot(r1.xyz, NORMAL),
        dot(r2.xyz, NORMAL)
    );
    float nl = length(n);
    NORMAL = (nl > 1e-5) ? (n / nl) : vec3(0.0, 1.0, 0.0);
}

void fragment() {
    int mat = int(v_mat_id + 0.5);
    bool interior = (v_is_interior > 0.5);

    vec3 albedo = v_color;
    float rough = 0.78;
    float metal = 0.04;
    float spec = 0.45;
    float ao = 1.0;

    float n_coarse = fbm(v_uv * 4.5);
    float n_fine = noise2(v_uv * 22.0);
    float n_micro = noise2(v_uv * 54.0);

    if (mat == 0) {
        // WOOD: weathered oak grain outside; fresh raw splintered timber on fractured interior
        float grain = sin(v_uv.x * 26.0 + fbm(v_uv * vec2(2.5, 11.0)) * 5.0) * 0.5 + 0.5;
        float plank_line = smoothstep(0.03, 0.06, abs(fract(v_uv.x * 2.8) - 0.5));
        if (!interior) {
            albedo = mix(v_color * 0.72, v_color * 1.15, grain) * mix(0.68, 1.0, plank_line);
            rough = mix(0.64, 0.84, grain);
            ao = mix(0.75, 1.0, plank_line);
        } else {
            vec3 raw_wood = vec3(0.84, 0.67, 0.42);
            albedo = mix(raw_wood * 0.74, raw_wood * 1.12, grain * 0.65 + n_fine * 0.35);
            rough = 0.92;
            ao = 0.84 + 0.16 * n_fine;
        }
    } else if (mat == 1) {
        // BRICK: running-bond weathered clay bricks + recessed grey mortar + mortar normal relief
        if (!interior) {
            vec2 buv = v_uv * vec2(3.6, 7.2);
            float row = floor(buv.y);
            buv.x += mod(row, 2.0) * 0.5;
            vec2 cell = floor(buv);
            vec2 f = fract(buv);
            float mortar_x = smoothstep(0.035, 0.08, f.x) * smoothstep(0.035, 0.08, 1.0 - f.x);
            float mortar_y = smoothstep(0.06, 0.13, f.y) * smoothstep(0.06, 0.13, 1.0 - f.y);
            float is_brick = mortar_x * mortar_y;

            float brick_var = hash21(cell);
            vec3 brick_col = v_color * (0.80 + 0.36 * brick_var) * (0.88 + 0.24 * n_coarse);
            vec3 mortar_col = vec3(0.70, 0.68, 0.64) * (0.85 + 0.25 * n_fine);
            albedo = mix(mortar_col, brick_col, is_brick);
            rough = mix(0.94, 0.78, is_brick);
            ao = mix(0.72, 1.0, is_brick);

            // Subtle brick bevel normal perturbation along mortar joints
            float bx = (f.x < 0.10 ? -1.0 : (f.x > 0.90 ? 1.0 : 0.0)) * (1.0 - is_brick);
            float by = (f.y < 0.14 ? -1.0 : (f.y > 0.86 ? 1.0 : 0.0)) * (1.0 - is_brick);
            NORMAL = normalize(NORMAL + vec3(bx, by, 0.0) * 0.22);
        } else {
            vec3 core = mix(vec3(0.54, 0.21, 0.15), vec3(0.38, 0.35, 0.32), smoothstep(0.42, 0.74, n_coarse));
            albedo = core * (0.68 + 0.52 * n_fine);
            rough = 0.96;
            ao = 0.74 + 0.26 * n_fine;
        }
    } else if (mat == 2) {
        // CONCRETE: cast architectural concrete outside vs gritty dark-speckled exposed aggregate inside
        if (!interior) {
            vec2 panel_f = fract(v_uv * 0.85);
            float seam = smoothstep(0.012, 0.028, panel_f.x) * smoothstep(0.012, 0.028, panel_f.y);
            albedo = v_color * (0.85 + 0.26 * n_coarse) * mix(0.76, 1.0, seam);
            rough = mix(0.76, 0.92, n_fine);
            ao = mix(0.80, 1.0, seam);
        } else {
            float agg = smoothstep(0.54, 0.80, n_micro);
            vec3 base_core = vec3(0.36, 0.37, 0.39) * (0.72 + 0.48 * n_coarse);
            albedo = mix(base_core, vec3(0.66, 0.65, 0.63), agg * 0.58);
            rough = 0.97;
            ao = 0.72 + 0.28 * n_coarse;
        }
    } else if (mat == 3) {
        // STEEL: dark forged gunmetal hoops & brackets
        albedo = v_color * (0.82 + 0.32 * n_fine);
        metal = 0.86;
        rough = mix(0.28, 0.46, n_coarse);
        spec = 0.78;
    } else if (mat == 5) {
        // STONE: chiselled ashlar castle granite blocks outside + speckled mineral granite interior
        if (!interior) {
            vec2 suv = v_uv * vec2(1.4, 2.2);
            float row = floor(suv.y);
            suv.x += mod(row, 2.0) * 0.5;
            vec2 cell = floor(suv);
            vec2 f = fract(suv);
            float seam_x = smoothstep(0.025, 0.06, f.x) * smoothstep(0.025, 0.06, 1.0 - f.x);
            float seam_y = smoothstep(0.03, 0.075, f.y) * smoothstep(0.03, 0.075, 1.0 - f.y);
            float is_block = seam_x * seam_y;
            float block_v = hash21(cell);
            vec3 ashlar = v_color * (0.78 + 0.34 * block_v) * (0.84 + 0.28 * n_coarse);
            // Subtle mossy/weathered tint near stone seams
            vec3 mortar = vec3(0.32, 0.33, 0.30) * (0.85 + 0.25 * n_fine);
            albedo = mix(mortar, ashlar, is_block);
            rough = mix(0.95, 0.82, is_block);
            ao = mix(0.68, 1.0, is_block);
            float bx = (f.x < 0.07 ? -1.0 : (f.x > 0.93 ? 1.0 : 0.0)) * (1.0 - is_block);
            float by = (f.y < 0.09 ? -1.0 : (f.y > 0.91 ? 1.0 : 0.0)) * (1.0 - is_block);
            NORMAL = normalize(NORMAL + vec3(bx, by, 0.0) * 0.26);
        } else {
            float quartz = smoothstep(0.66, 0.86, n_micro);
            vec3 granite = vec3(0.33, 0.33, 0.34) * (0.70 + 0.52 * n_coarse);
            albedo = mix(granite, vec3(0.74, 0.75, 0.77), quartz * 0.52);
            rough = 0.94;
            ao = 0.72 + 0.28 * n_fine;
        }
    } else if (mat == 6) {
        // TIMBER_LOG: heavy dark medieval oak beams outside + bright fibrous pale splinter core inside
        float grain = sin(v_uv.x * 22.0 + fbm(v_uv * vec2(2.2, 9.0)) * 5.8) * 0.5 + 0.5;
        if (!interior) {
            float ridge = smoothstep(0.18, 0.82, fbm(v_uv * vec2(3.5, 14.0)));
            albedo = mix(v_color * 0.65, v_color * 1.18, grain * 0.6 + ridge * 0.4);
            rough = mix(0.72, 0.92, ridge);
            ao = 0.78 + 0.22 * grain;
        } else {
            vec3 fresh_oak = vec3(0.80, 0.62, 0.38);
            albedo = mix(fresh_oak * 0.72, fresh_oak * 1.14, grain * 0.7 + n_fine * 0.3);
            rough = 0.93;
            ao = 0.82 + 0.18 * n_fine;
        }
    } else {
        // COBBLESTONE (mat == 9): rustic fieldstone boulders in sandy warm lime mortar!
        if (!interior) {
            vec2 cuv = v_uv * vec2(2.6, 3.2);
            vec2 cell = floor(cuv);
            vec2 f = fract(cuv) - 0.5;
            vec2 jitter = vec2(hash21(cell) - 0.5, hash21(cell + vec2(9.1, 3.7)) - 0.5) * 0.28;
            float dist_c = length((f - jitter) * vec2(1.0, 1.18));
            float is_cobble = 1.0 - smoothstep(0.34, 0.44, dist_c + (n_coarse - 0.5) * 0.14);
            float stone_var = hash21(cell + vec2(4.2, 1.7));
            vec3 fieldstone = mix(v_color * 0.74, v_color * 1.24, stone_var) * (0.85 + 0.26 * n_fine);
            vec3 lime_mortar = vec3(0.76, 0.71, 0.60) * (0.88 + 0.22 * n_coarse);
            albedo = mix(lime_mortar, fieldstone, is_cobble);
            rough = mix(0.96, 0.84, is_cobble);
            ao = mix(0.70, 1.0, is_cobble);
        } else {
            vec3 rubble_core = mix(vec3(0.46, 0.43, 0.38), vec3(0.72, 0.68, 0.58), smoothstep(0.40, 0.72, n_coarse));
            albedo = rubble_core * (0.72 + 0.48 * n_fine);
            rough = 0.96;
            ao = 0.72 + 0.28 * n_fine;
        }
    }

    // Optional artist PBR texture override on exterior faces (for Blender Cell Fracture / GLTF assets!)
    if (!interior && use_custom_albedo) {
        albedo = texture(custom_albedo_texture, v_uv).rgb;
    }
    if (!interior && use_custom_normal) {
        NORMAL_MAP = texture(custom_normal_texture, v_uv).rgb;
        NORMAL_MAP_DEPTH = 1.0;
    }

    // Active Fire Charring + Pulsing Glowing Ember Veins (burning WOOD / TIMBER_LOG!)
    if (v_burn > 0.04) {
        float ember_n = fbm(v_uv * 9.5 + vec2(0.0, -TIME * 1.1));
        float char_mask = clamp(v_burn * 1.20, 0.0, 0.94);
        albedo = mix(albedo, vec3(0.04, 0.032, 0.028), char_mask);
        rough = mix(rough, 0.97, char_mask);
        float glow = smoothstep(0.62, 0.86, ember_n + v_burn * 0.14) * v_burn;
        float flicker = 0.82 + 0.18 * sin(TIME * 14.0 + v_struct_pos.x * 7.0 + v_struct_pos.z * 5.0);
        EMISSION += mix(vec3(0.95, 0.10, 0.01), vec3(1.0, 0.52, 0.05), glow) * glow * 2.1 * flicker;
    }

    // Radial blast scorch / soot darkening around recent explosion sites!
    float scorch = 0.0;
    for (int s = 0; s < 4; ++s) {
        float sr = scorch_spots[s].w;
        if (sr > 0.05) {
            float d = length(v_struct_pos - scorch_spots[s].xyz);
            float t = clamp(1.0 - d / sr, 0.0, 1.0);
            scorch = max(scorch, t * t * (0.65 + 0.35 * n_coarse));
        }
    }
    if (scorch > 0.01) {
        albedo = mix(albedo, vec3(0.07, 0.06, 0.055), scorch * 0.78);
        rough = mix(rough, 0.98, scorch * 0.7);
    }

    // Procedural crack fissures on heavily stressed or damaged chunks
    if (v_stress > 0.72 || v_damage > 0.15) {
        float crack_val = abs(fbm(v_uv * 9.5) - 0.5);
        float crack = 1.0 - smoothstep(0.015, 0.048, crack_val);
        float strength = clamp(max(v_stress - 0.70, v_damage), 0.0, 1.0);
        albedo = mix(albedo, albedo * 0.18, crack * strength * 0.88);
    }

    // Optional live 6-DOF Structural Load Heat-Map Overlay
    if (stress_overlay > 0.5 && v_stress > 0.04) {
        float t = clamp((v_stress - 0.05) / 1.05, 0.0, 1.0);
        vec3 heat = (t < 0.5)
            ? mix(vec3(0.14, 0.82, 0.36), vec3(0.98, 0.76, 0.12), t * 2.0)
            : mix(vec3(0.98, 0.76, 0.12), vec3(0.96, 0.14, 0.12), (t - 0.5) * 2.0);
        albedo = mix(albedo, heat, 0.68);
        if (v_stress > 0.95) {
            EMISSION = vec3(0.95, 0.16, 0.08) * clamp((v_stress - 0.95) * 1.4, 0.0, 0.85);
        }
    }

    // Craggy rocky normal perturbation on interior fracture planes
    if (interior) {
        float gx = noise2(v_uv * 34.0 + vec2(0.07, 0.0)) - noise2(v_uv * 34.0 - vec2(0.07, 0.0));
        float gy = noise2(v_uv * 34.0 + vec2(0.0, 0.07)) - noise2(v_uv * 34.0 - vec2(0.0, 0.07));
        NORMAL = normalize(NORMAL + vec3(gx, gy, 0.0) * 0.52);
    }

    ALBEDO = albedo;
    ROUGHNESS = rough;
    METALLIC = metal;
    SPECULAR = spec;
    AO = ao;
}
