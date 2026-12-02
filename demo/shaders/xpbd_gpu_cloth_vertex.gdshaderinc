// Reusable Godot 4 Spatial Shader Include for XPBDCloth3D Zero-Readback GPU Cloth!
//
// Escape-hatch usage in ANY custom game shader (full control over fragment(), light(), PBR, cel-shading, etc.):
//
//   shader_type spatial;
//   render_mode cull_disabled;
//   uniform sampler2D pos_tex : filter_nearest, repeat_disable;
//   uniform sampler2D norm_tex : filter_nearest, repeat_disable;
//   uniform ivec2 grid_dims = ivec2(64, 64);
//   uniform bool use_uv2_lookup = false;
//   #include "res://addons/xpbd_physics/shaders/xpbd_gpu_cloth_vertex.gdshaderinc"
//
//   void vertex() {
//       xpbd_apply_cloth_vertex(pos_tex, norm_tex, grid_dims, use_uv2_lookup,
//                               UV, UV2, vec2(1.0), vec2(0.0),
//                               VERTEX, NORMAL, TANGENT, BINORMAL, UV);
//   }
//
// Then assign either:
//   - a custom ShaderMaterial to XPBDCloth3D.material, OR
//   - this Shader to XPBDCloth3D.custom_gpu_shader (keeps auto-forwarding StandardMaterial3D PBR uniforms!).

void xpbd_apply_cloth_vertex(
	sampler2D p_pos_tex,
	sampler2D p_norm_tex,
	ivec2 p_grid_dims,
	bool p_use_uv2_lookup,
	vec2 p_uv,
	vec2 p_uv2,
	vec2 p_uv1_scale,
	vec2 p_uv1_offset,
	inout vec3 io_vertex,
	inout vec3 io_normal,
	inout vec3 io_tangent,
	inout vec3 io_binormal,
	inout vec2 io_uv
) {
	ivec2 coord = p_use_uv2_lookup
		? clamp(ivec2(round(p_uv2)), ivec2(0), p_grid_dims - ivec2(1))
		: clamp(ivec2(round(p_uv * vec2(p_grid_dims - ivec2(1)))), ivec2(0), p_grid_dims - ivec2(1));
	vec3 sim_pos = texelFetch(p_pos_tex, coord, 0).xyz;
	vec3 sim_norm = texelFetch(p_norm_tex, coord, 0).xyz;
	float nlen = length(sim_norm);
	vec3 n_out = (nlen > 1e-5) ? (sim_norm / nlen) : io_normal;

	// Re-orthogonalize tangent frame to simulated normal so artist normal maps deform cleanly
	vec3 t_proj = io_tangent - n_out * dot(io_tangent, n_out);
	if (dot(t_proj, t_proj) > 1e-6) {
		io_tangent = normalize(t_proj);
		io_binormal = cross(n_out, io_tangent);
	}

	io_vertex = sim_pos;
	io_normal = n_out;
	io_uv = p_uv * p_uv1_scale + p_uv1_offset;
}

float xpbd_eval_distance_fade(float dist, float min_d, float max_d) {
	float span = max_d - min_d;
	if (abs(span) < 1e-5) {
		return (dist >= max_d) ? 1.0 : 0.0;
	}
	float t = clamp((dist - min_d) / span, 0.0, 1.0);
	return t * t * (3.0 - 2.0 * t);
}

// Returns true if the fragment should be discarded under Godot 4 IGN distance-fade dither.
bool xpbd_should_discard_distance_fade(
	int fade_mode,
	float min_d,
	float max_d,
	vec3 view_vertex,
	vec3 camera_world_pos,
	vec3 node_world_pos,
	vec3 obj_world_pos,
	bool use_obj_world_pos,
	vec2 fragcoord_xy
) {
	if (fade_mode <= 0) {
		return false;
	}
	float fade_dist = (fade_mode == 3)
		? length(camera_world_pos - (use_obj_world_pos ? obj_world_pos : node_world_pos))
		: length(view_vertex);
	float fade = xpbd_eval_distance_fade(fade_dist, min_d, max_d);
	const vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
	float ign = fract(magic.z * fract(dot(fragcoord_xy, magic.xy)));
	return (fade < 0.001 || fade < ign);
}
