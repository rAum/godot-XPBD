shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

// Zero-CPU-readback GPU Cloth shader (supports both procedural grids and arbitrary skinned ArrayMeshes):
// Reads simulated vertex positions & smooth normals directly from Texture2DRD textures written by Vulkan compute.
uniform sampler2D pos_tex : filter_nearest, repeat_disable;
uniform sampler2D norm_tex : filter_nearest, repeat_disable;
uniform ivec2 grid_dims = ivec2(64, 64);
uniform bool use_uv2_lookup = false;

// Artist PBR material forwarding (auto-populated from source StandardMaterial3D)
uniform vec4 albedo_color : source_color = vec4(0.78, 0.18, 0.16, 1.0);
uniform sampler2D albedo_tex : source_color, hint_default_white;
uniform bool use_albedo_tex = false;
uniform sampler2D normal_map_tex : hint_normal;
uniform bool use_normal_map = false;
uniform float normal_scale : hint_range(-4.0, 4.0) = 1.0;
uniform float roughness_val : hint_range(0.0, 1.0) = 0.72;
uniform float metallic_val : hint_range(0.0, 1.0) = 0.0;
uniform float sheen_strength : hint_range(0.0, 1.0) = 0.25;
uniform bool procedural_weave = true;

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
}

void fragment() {
	vec3 base_col = albedo_color.rgb;
	if (use_albedo_tex) {
		base_col *= texture(albedo_tex, UV).rgb;
	}
	if (procedural_weave) {
		vec2 weave = sin(UV * 120.0);
		float pattern = 0.94 + 0.06 * weave.x * weave.y;
		base_col *= pattern;
	}
	float fresnel = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 3.0);
	ALBEDO = base_col + vec3(sheen_strength * fresnel);
	ROUGHNESS = roughness_val;
	METALLIC = metallic_val;
	if (use_normal_map) {
		NORMAL_MAP = texture(normal_map_tex, UV).rgb;
		NORMAL_MAP_DEPTH = normal_scale;
	}
}
