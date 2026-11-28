shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

// Zero-CPU-readback GPU Cloth shader (opaque + dither / alpha-scissor fast path):
// Supports both procedural grids and arbitrary skinned ArrayMeshes via Texture2DRD.
uniform sampler2D pos_tex : filter_nearest, repeat_disable;
uniform sampler2D norm_tex : filter_nearest, repeat_disable;
uniform ivec2 grid_dims = ivec2(64, 64);
uniform bool use_uv2_lookup = false;

// Artist PBR material forwarding (auto-populated from source StandardMaterial3D)
uniform vec4 albedo_color : source_color = vec4(0.78, 0.18, 0.16, 1.0);
uniform sampler2D albedo_tex : source_color, hint_default_white;
uniform bool use_albedo_tex = false;
uniform vec2 uv1_scale = vec2(1.0, 1.0);
uniform vec2 uv1_offset = vec2(0.0, 0.0);

uniform sampler2D normal_map_tex : hint_normal;
uniform bool use_normal_map = false;
uniform float normal_scale : hint_range(-4.0, 4.0) = 1.0;

uniform float roughness_val : hint_range(0.0, 1.0) = 0.72;
uniform sampler2D roughness_tex : hint_roughness_r;
uniform bool use_roughness_tex = false;
uniform vec4 roughness_channel = vec4(1.0, 0.0, 0.0, 0.0);

uniform float metallic_val : hint_range(0.0, 1.0) = 0.0;
uniform sampler2D metallic_tex : hint_default_white;
uniform bool use_metallic_tex = false;
uniform vec4 metallic_channel = vec4(1.0, 0.0, 0.0, 0.0);

uniform float sheen_strength : hint_range(0.0, 1.0) = 0.25;
uniform bool procedural_weave = true;

// Alpha scissor (for hem lace / tattered garment cutouts)
uniform bool use_alpha_scissor = false;
uniform float alpha_scissor_threshold : hint_range(0.0, 1.0) = 0.5;

// Distance fade matching Godot 4 StandardMaterial3D:
// 0 = Disabled, 1 = PixelAlpha (uses dither fallback here; alpha shader handles true alpha),
// 2 = PixelDither, 3 = ObjectDither
uniform int distance_fade_mode = 0;
uniform float distance_fade_min = 0.0;
uniform float distance_fade_max = 10.0;
uniform vec3 object_world_pos = vec3(0.0, 0.0, 0.0);
uniform bool use_object_world_pos = false;

float eval_distance_fade(float dist, float min_d, float max_d) {
	float span = max_d - min_d;
	if (abs(span) < 1e-5) {
		return (dist >= max_d) ? 1.0 : 0.0;
	}
	float t = clamp((dist - min_d) / span, 0.0, 1.0);
	return t * t * (3.0 - 2.0 * t);
}

void vertex() {
	ivec2 coord = use_uv2_lookup
		? clamp(ivec2(round(UV2)), ivec2(0), grid_dims - ivec2(1))
		: clamp(ivec2(round(UV * vec2(grid_dims - ivec2(1)))), ivec2(0), grid_dims - ivec2(1));
	vec3 sim_pos = texelFetch(pos_tex, coord, 0).xyz;
	vec3 sim_norm = texelFetch(norm_tex, coord, 0).xyz;
	float nlen = length(sim_norm);
	vec3 n_out = (nlen > 1e-5) ? (sim_norm / nlen) : NORMAL;

	// Re-orthogonalize tangent frame to simulated normal so artist normal maps deform cleanly
	vec3 t_proj = TANGENT - n_out * dot(TANGENT, n_out);
	if (dot(t_proj, t_proj) > 1e-6) {
		TANGENT = normalize(t_proj);
		BINORMAL = cross(n_out, TANGENT);
	}

	VERTEX = sim_pos;
	NORMAL = n_out;
	UV = UV * uv1_scale + uv1_offset;
}

void fragment() {
	vec4 tex_albedo = use_albedo_tex ? texture(albedo_tex, UV) : vec4(1.0);
	float alpha = albedo_color.a * tex_albedo.a;

	if (use_alpha_scissor && alpha < alpha_scissor_threshold) {
		discard;
	}

	if (distance_fade_mode > 0) {
		float fade_dist = (distance_fade_mode == 3)
			? length(CAMERA_POSITION_WORLD - (use_object_world_pos ? object_world_pos : NODE_POSITION_WORLD))
			: length(VERTEX);
		float fade = eval_distance_fade(fade_dist, distance_fade_min, distance_fade_max);
		// Exact Godot 4 StandardMaterial3D Interleaved Gradient Noise (IGN) dither
		const vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
		float ign = fract(magic.z * fract(dot(FRAGCOORD.xy, magic.xy)));
		if (fade < 0.001 || fade < ign) {
			discard;
		}
	}

	vec3 base_col = albedo_color.rgb * tex_albedo.rgb;
	if (procedural_weave) {
		vec2 weave = sin(UV * 120.0);
		float pattern = 0.94 + 0.06 * weave.x * weave.y;
		base_col *= pattern;
	}
	float fresnel = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 3.0);
	ALBEDO = base_col + vec3(sheen_strength * fresnel);

	float rough = roughness_val;
	if (use_roughness_tex) {
		rough *= dot(texture(roughness_tex, UV), roughness_channel);
	}
	ROUGHNESS = rough;

	float metal = metallic_val;
	if (use_metallic_tex) {
		metal *= dot(texture(metallic_tex, UV), metallic_channel);
	}
	METALLIC = metal;

	if (use_normal_map) {
		NORMAL_MAP = texture(normal_map_tex, UV).rgb;
		NORMAL_MAP_DEPTH = normal_scale;
	}
}
