shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// SOTA Single-Draw-Call GPU Transform-Palette Voronoi Destruction Shader
// Renders 250+ unique irregular 3D Voronoi polyhedra in ONE draw call with:
//   - Zero CPU vertex skinning (4xN RGBAF palette texture fetch per vertex)
//   - Dual Exterior (clean brick/concrete/wood/steel/glass) vs Interior (rough fractured core) PBR
//   - Live 6-DOF structural stress fissures + optional Green->Amber->Red load-path overlay!
uniform sampler2D chunk_palette : filter_nearest, repeat_disable;
uniform float stress_overlay = 0.0;

varying vec2 v_uv;
varying vec3 v_color;
varying float v_is_interior;
varying float v_stress;
varying float v_damage;
varying float v_mat_id;
varying vec3 v_rest_pos;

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
    v_rest_pos = VERTEX;

    vec4 r0 = texelFetch(chunk_palette, ivec2(0, cid), 0);
    vec4 r1 = texelFetch(chunk_palette, ivec2(1, cid), 0);
    vec4 r2 = texelFetch(chunk_palette, ivec2(2, cid), 0);
    vec4 meta = texelFetch(chunk_palette, ivec2(3, cid), 0);

    v_stress = meta.x;
    v_damage = meta.y;
    v_mat_id = meta.z;
    float vis_scale = meta.w;

    vec3 p = VERTEX * vis_scale;
    VERTEX = vec3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w
    );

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

    float n_coarse = fbm(v_uv * 4.5);
    float n_fine = noise2(v_uv * 22.0);
    float n_micro = noise2(v_uv * 54.0);

    if (mat == 0) {
        // WOOD: fibrous grain rings on exterior; bright raw splintered timber on fractured interior!
        float grain = sin(v_uv.x * 26.0 + fbm(v_uv * vec2(2.5, 11.0)) * 5.0) * 0.5 + 0.5;
        float plank_line = smoothstep(0.03, 0.06, abs(fract(v_uv.x * 2.8) - 0.5));
        if (!interior) {
            albedo = mix(v_color * 0.72, v_color * 1.15, grain) * mix(0.68, 1.0, plank_line);
            rough = mix(0.64, 0.84, grain);
        } else {
            // Fresh pale splintered wood core!
            vec3 raw_wood = vec3(0.84, 0.67, 0.42);
            albedo = mix(raw_wood * 0.78, raw_wood * 1.12, grain * 0.7 + n_fine * 0.3);
            rough = 0.90;
        }
    } else if (mat == 1) {
        // BRICK: crisp running-bond clay bricks + recessed grey mortar on exterior; rough crushed clay inside!
        if (!interior) {
            vec2 buv = v_uv * vec2(3.6, 7.2);
            float row = floor(buv.y);
            buv.x += mod(row, 2.0) * 0.5;
            vec2 cell = floor(buv);
            vec2 f = fract(buv);
            float mortar_x = smoothstep(0.035, 0.075, f.x) * smoothstep(0.035, 0.075, 1.0 - f.x);
            float mortar_y = smoothstep(0.06, 0.12, f.y) * smoothstep(0.06, 0.12, 1.0 - f.y);
            float is_brick = mortar_x * mortar_y;

            float brick_var = hash21(cell);
            vec3 brick_col = v_color * (0.82 + 0.34 * brick_var) * (0.88 + 0.24 * n_coarse);
            vec3 mortar_col = vec3(0.72, 0.70, 0.66) * (0.85 + 0.25 * n_fine);
            albedo = mix(mortar_col, brick_col, is_brick);
            rough = mix(0.92, 0.78, is_brick);
        } else {
            // Jagged fractured terracotta brick + mortar aggregate core
            vec3 core = mix(vec3(0.56, 0.23, 0.16), vec3(0.42, 0.38, 0.35), smoothstep(0.45, 0.75, n_coarse));
            albedo = core * (0.72 + 0.50 * n_fine);
            rough = 0.95;
        }
    } else if (mat == 2) {
        // CONCRETE: architectural cast-in-place exterior vs dark gritty exposed aggregate interior!
        if (!interior) {
            vec2 panel_f = fract(v_uv * 0.85);
            float seam = smoothstep(0.012, 0.028, panel_f.x) * smoothstep(0.012, 0.028, panel_f.y);
            albedo = v_color * (0.86 + 0.26 * n_coarse) * mix(0.78, 1.0, seam);
            rough = mix(0.76, 0.90, n_fine);
        } else {
            // Exposed craggy fractured concrete aggregate (clearly distinguishes fresh breaks!)
            float agg = smoothstep(0.55, 0.82, n_micro);
            vec3 base_core = vec3(0.40, 0.41, 0.43) * (0.75 + 0.45 * n_coarse);
            albedo = mix(base_core, vec3(0.68, 0.67, 0.65), agg * 0.55);
            rough = 0.96;
        }
    } else if (mat == 3) {
        // STEEL: dark forged metal / barrel hoops / brackets
        albedo = v_color * (0.82 + 0.32 * n_fine);
        metal = 0.85;
        rough = mix(0.28, 0.48, n_coarse);
        spec = 0.75;
    } else {
        // GLASS: sleek architectural tinted glass with crisp Fresnel sky reflection!
        float fres = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 3.0);
        vec3 sky_refl = vec3(0.72, 0.88, 0.98);
        albedo = mix(vec3(0.32, 0.56, 0.70), sky_refl, 0.35 + 0.55 * fres);
        if (interior) albedo = vec3(0.78, 0.93, 1.0);
        metal = 0.25;
        rough = 0.08;
        spec = 0.95;
    }

    // Subtle procedural crack fissures on heavily stressed or damaged concrete/brick
    if (v_stress > 0.75 || v_damage > 0.15) {
        float crack_val = abs(fbm(v_uv * 9.5) - 0.5);
        float crack = 1.0 - smoothstep(0.015, 0.045, crack_val);
        float strength = clamp(max(v_stress - 0.72, v_damage), 0.0, 1.0);
        albedo = mix(albedo, albedo * 0.22, crack * strength * 0.85);
    }

    // Optional live 6-DOF Structural Load Heat-Map Overlay (Emerald -> Amber -> Crimson)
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

    // Micro-relief normal perturbation on rough interior fracture planes so broken facets pop!
    if (interior && mat != 4) {
        float gx = noise2(v_uv * 32.0 + vec2(0.08, 0.0)) - noise2(v_uv * 32.0 - vec2(0.08, 0.0));
        float gy = noise2(v_uv * 32.0 + vec2(0.0, 0.08)) - noise2(v_uv * 32.0 - vec2(0.0, 0.08));
        NORMAL = normalize(NORMAL + vec3(gx, gy, 0.0) * 0.45);
    }

    ALBEDO = albedo;
    ROUGHNESS = rough;
    METALLIC = metal;
    SPECULAR = spec;
}
