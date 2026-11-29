@tool
class_name XPBDDestructionMaterialPreset
extends Resource

## Reusable artist/designer material preset (.tres) for XPBDDestructibleStructure3D.
## Lets teams author fantasy/custom materials ("Dwarven Granite", "Cursed Wildfire Oak",
## "Elven Crystal") once and apply them to any structure in the Inspector or GDScript.

@export_enum("Wood", "Brick", "Concrete", "Steel", "Glass", "Stone", "Timber_Log", "Ice", "Crystal", "Cobblestone")
var target_material: int = 5

@export_group("Physical Strengths")
@export var density: float = 2400.0
@export var compressive_strength: float = 2200000.0
@export var tensile_strength: float = 300000.0
@export var shear_strength: float = 600000.0
@export var bending_strength: float = 650000.0
@export_range(0.0, 1.0, 0.02) var ductility: float = 0.05
@export_range(0.0, 0.95, 0.02) var restitution: float = 0.12
@export_range(0.01, 1.5, 0.02) var friction: float = 0.72
@export_range(1, 24, 1) var debris_burst_count: int = 8

@export_group("Visual Look Overrides")
@export var base_color: Color = Color(0.62, 0.60, 0.56, 1.0)
@export var apply_shader_look: bool = false
@export var albedo_tint: Color = Color(1.0, 1.0, 1.0, 1.0)
@export var interior_tint: Color = Color(1.0, 1.0, 1.0, 1.0)
@export_range(0.1, 2.5, 0.05) var roughness_scale: float = 1.0
@export_range(-1.0, 1.0, 0.05) var metallic_override: float = -1.0
@export var fire_color_core: Color = Color(1.0, 0.52, 0.05, 1.0)
@export var fire_color_edge: Color = Color(0.95, 0.10, 0.01, 1.0)
@export_range(0.0, 8.0, 0.1) var fire_emission_strength: float = 2.1


func apply_to(structure: Node, rebuild: bool = false) -> void:
	if structure == null or not structure.has_method("set_material_properties"):
		return
	structure.set_material_properties(target_material, {
		"density": density,
		"compressive_strength": compressive_strength,
		"tensile_strength": tensile_strength,
		"shear_strength": shear_strength,
		"bending_strength": bending_strength,
		"ductility": ductility,
		"restitution": restitution,
		"friction": friction,
		"debris_burst_count": debris_burst_count,
		"color": base_color,
	})
	if apply_shader_look:
		structure.albedo_tint = albedo_tint
		structure.interior_tint = interior_tint
		structure.roughness_scale = roughness_scale
		structure.metallic_override = metallic_override
		structure.fire_color_core = fire_color_core
		structure.fire_color_edge = fire_color_edge
		structure.fire_emission_strength = fire_emission_strength
	if rebuild and structure.has_method("rebuild_structure"):
		structure.rebuild_structure()
