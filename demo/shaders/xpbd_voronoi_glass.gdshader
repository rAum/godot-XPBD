shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled;

// Translucent Architectural Glass (4), Glacial Ice (7), and Arcane Mana Crystal (8)
// Driven by the exact same 4xN RGBAF GPU chunk_palette texture via xpbd_palette_transform.gdshaderinc!
uniform sampler2D chunk_palette : filter_nearest, repeat_disable;
uniform vec4 glass_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform vec4 glass_emission_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform float glass_fresnel_power = 2.5;
uniform float glass_alpha_scale = 1.0;
uniform float glass_roughness_override = -1.0;

#include "xpbd_palette_transform.gdshaderinc"

varying float v_is_interior;
varying float v_mat_id;
varying vec3 v_color;
varying vec2 v_uv;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

void vertex() {
    v_is_interior = UV2.y;
    v_color = COLOR.rgb;
    v_uv = UV;

    vec3 sp;
    vec3 sn;
    vec4 meta;
    float burn;
    xpbd_apply_chunk_palette(chunk_palette, UV2, VERTEX, NORMAL, sp, sn, meta, burn);

    v_mat_id = meta.z;
    VERTEX = sp;
    NORMAL = sn;
}

void fragment() {
    int mat = int(v_mat_id + 0.5);
    float fres = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), max(0.5, glass_fresnel_power));
    bool interior = (v_is_interior > 0.5);

    if (mat == 7) {
        // GLACIAL / ENCHANTED ICE: frosted translucent cyan with sparkling interior facets!
        float frost = hash21(floor(v_uv * 24.0)) * 0.22;
        vec3 base_ice = mix(vec3(0.56, 0.86, 0.98), vec3(0.90, 0.98, 1.0), 0.32 + 0.62 * fres + frost);
        ALBEDO = (interior ? vec3(0.84, 0.96, 1.0) : base_ice) * glass_tint.rgb;
        ROUGHNESS = (glass_roughness_override >= 0.0) ? glass_roughness_override : (interior ? 0.14 : 0.08);
        METALLIC = 0.08;
        SPECULAR = 0.96;
        EMISSION = vec3(0.10, 0.28, 0.38) * (0.25 + 0.55 * fres) * glass_emission_tint.rgb;
        ALPHA = clamp((interior ? 0.86 : mix(0.52, 0.84, fres)) * glass_alpha_scale, 0.05, 1.0);
    } else if (mat == 8) {
        // ARCANE MANA CRYSTAL: vivid glowing translucent amethyst/cyan with mana pulse!
        float pulse = 0.82 + 0.18 * sin(TIME * 3.2 + v_uv.y * 4.0);
        vec3 core_col = mix(v_color, vec3(0.45, 0.88, 1.0), fres * 0.55);
        ALBEDO = (interior ? mix(core_col, vec3(0.95, 0.78, 1.0), 0.45) : core_col) * glass_tint.rgb;
        ROUGHNESS = (glass_roughness_override >= 0.0) ? glass_roughness_override : 0.06;
        METALLIC = 0.24;
        SPECULAR = 1.0;
        EMISSION = mix(vec3(0.52, 0.16, 0.92), vec3(0.32, 0.82, 1.0), fres) * (interior ? 1.15 : 0.72) * pulse * glass_emission_tint.rgb;
        ALPHA = clamp((interior ? 0.92 : mix(0.66, 0.92, fres)) * glass_alpha_scale, 0.05, 1.0);
    } else {
        // ARCHITECTURAL GLASS (mat == 4)
        vec3 tint = mix(vec3(0.42, 0.68, 0.82), vec3(0.84, 0.94, 1.0), 0.30 + 0.65 * fres);
        if (interior) tint = vec3(0.86, 0.96, 1.0);
        ALBEDO = tint * glass_tint.rgb;
        ROUGHNESS = (glass_roughness_override >= 0.0) ? glass_roughness_override : 0.05;
        METALLIC = 0.18;
        SPECULAR = 0.95;
        ALPHA = clamp((interior ? 0.78 : mix(0.28, 0.70, fres)) * glass_alpha_scale, 0.05, 1.0);
    }
}
