// Reusable Single-Draw-Call GPU Transform-Palette Voronoi Destruction Include
//
// Drop this into any custom Godot 4 spatial shader (cel-shaded, triplanar,
// stylized PBR, foliage, etc.) to inherit zero-CPU-skinning Voronoi destruction:
//
//   uniform sampler2D chunk_palette : filter_nearest, repeat_disable;
//   #include "res://addons/xpbd_physics/shaders/xpbd_palette_transform.gdshaderinc"
//
//   void vertex() {
//       vec3 sp, sn;
//       vec4 meta;
//       float burn;
//       xpbd_apply_chunk_palette(chunk_palette, UV2, VERTEX, NORMAL, sp, sn, meta, burn);
//       VERTEX = sp;
//       NORMAL = sn;
//   }

void xpbd_apply_chunk_palette(
    sampler2D palette_tex,
    vec2 chunk_uv2,
    vec3 in_pos,
    vec3 in_normal,
    out vec3 out_pos,
    out vec3 out_normal,
    out vec4 out_meta,
    out float out_burn
) {
    int cid = int(chunk_uv2.x);
    vec4 r0 = texelFetch(palette_tex, ivec2(0, cid), 0);
    vec4 r1 = texelFetch(palette_tex, ivec2(1, cid), 0);
    vec4 r2 = texelFetch(palette_tex, ivec2(2, cid), 0);
    out_meta = texelFetch(palette_tex, ivec2(3, cid), 0);

    float vis_scale = (out_meta.w > 0.5) ? 1.0 : 0.0;
    out_burn = clamp((out_meta.w - 1.0) * 0.5, 0.0, 1.0);

    vec3 p = in_pos * vis_scale;
    out_pos = vec3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w
    );

    vec3 n = vec3(
        dot(r0.xyz, in_normal),
        dot(r1.xyz, in_normal),
        dot(r2.xyz, in_normal)
    );
    float nl = length(n);
    out_normal = (nl > 1e-5) ? (n / nl) : vec3(0.0, 1.0, 0.0);
}
