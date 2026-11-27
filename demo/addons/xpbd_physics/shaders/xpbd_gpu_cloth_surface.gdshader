shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

// Zero-CPU-readback GPU Cloth shader: reads simulated vertex positions & normals directly
// from Texture2DRD textures written by Vulkan compute shaders on the main RenderingDevice.
uniform sampler2D pos_tex : filter_nearest, repeat_disable;
uniform sampler2D norm_tex : filter_nearest, repeat_disable;
uniform ivec2 grid_dims = ivec2(64, 64);
uniform vec4 albedo_color : source_color = vec4(0.78, 0.18, 0.16, 1.0);
uniform float roughness_val : hint_range(0.0, 1.0) = 0.72;
uniform float sheen_strength : hint_range(0.0, 1.0) = 0.25;

void vertex() {
	ivec2 coord = clamp(ivec2(round(UV * vec2(grid_dims - ivec2(1)))), ivec2(0), grid_dims - ivec2(1));
	VERTEX = texelFetch(pos_tex, coord, 0).xyz;
	NORMAL = normalize(texelFetch(norm_tex, coord, 0).xyz);
}

void fragment() {
	// Subtle woven checkerboard micro-pattern + Fresnel cloth sheen
	vec2 weave = sin(UV * 120.0);
	float pattern = 0.94 + 0.06 * weave.x * weave.y;
	float fresnel = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 3.0);
	ALBEDO = albedo_color.rgb * pattern + vec3(sheen_strength * fresnel);
	ROUGHNESS = roughness_val;
	METALLIC = 0.0;
}
