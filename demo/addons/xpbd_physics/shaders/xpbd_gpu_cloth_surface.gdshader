shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

// Zero-CPU-readback GPU Cloth shader (opaque + dither / alpha-scissor fast path):
// Supports both procedural grids and arbitrary skinned ArrayMeshes via Texture2DRD.
uniform sampler2D pos_tex : filter_nearest, repeat_disable;
uniform sampler2D norm_tex : filter_nearest, repeat_disable;
uniform ivec2 grid_dims = ivec2(64, 64);
uniform bool use_uv2_lookup = false;

#include "xpbd_gpu_cloth_vertex.gdshaderinc"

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

uniform float specular_val : hint_range(0.0, 1.0) = 0.5;

uniform sampler2D ao_tex : hint_default_white;
uniform bool use_ao_tex = false;
uniform vec4 ao_channel = vec4(1.0, 0.0, 0.0, 0.0);
uniform float ao_light_affect : hint_range(0.0, 1.0) = 0.0;

uniform bool use_rim = false;
uniform float rim_val : hint_range(0.0, 1.0) = 0.0;
uniform float rim_tint : hint_range(0.0, 1.0) = 0.5;
uniform sampler2D rim_tex : hint_default_white;
uniform bool use_rim_tex = false;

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

void vertex() {
	xpbd_apply_cloth_vertex(
		pos_tex, norm_tex, grid_dims, use_uv2_lookup,
		UV, UV2, uv1_scale, uv1_offset,
		VERTEX, NORMAL, TANGENT, BINORMAL, UV
	);
}

void fragment() {
	vec4 tex_albedo = use_albedo_tex ? texture(albedo_tex, UV) : vec4(1.0);
	float alpha = albedo_color.a * tex_albedo.a;

	if (use_alpha_scissor && alpha < alpha_scissor_threshold) {
		discard;
	}

	if (xpbd_should_discard_distance_fade(
		distance_fade_mode, distance_fade_min, distance_fade_max,
		VERTEX, CAMERA_POSITION_WORLD, NODE_POSITION_WORLD,
		object_world_pos, use_object_world_pos, FRAGCOORD.xy
	)) {
		discard;
	}

	vec3 base_col = albedo_color.rgb * tex_albedo.rgb;
	if (procedural_weave) {
		vec2 weave = sin(UV * 120.0);
		float pattern = 0.94 + 0.06 * weave.x * weave.y;
		base_col *= pattern;
	}
	float fresnel = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 3.0);
	ALBEDO = base_col * (1.0 + sheen_strength * 0.6 * fresnel);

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
	SPECULAR = specular_val;

	if (use_ao_tex) {
		AO = dot(texture(ao_tex, UV), ao_channel);
		AO_LIGHT_AFFECT = ao_light_affect;
	}

	if (use_rim) {
		vec2 rt = use_rim_tex ? texture(rim_tex, UV).rg : vec2(1.0);
		RIM = rim_val * rt.x;
		RIM_TINT = rim_tint * rt.y;
	}

	if (use_normal_map) {
		NORMAL_MAP = texture(normal_map_tex, UV).rgb;
		NORMAL_MAP_DEPTH = normal_scale;
	}
}
