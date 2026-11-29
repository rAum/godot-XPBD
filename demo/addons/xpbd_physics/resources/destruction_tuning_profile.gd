@tool
class_name XPBDDestructionTuningProfile
extends Resource

## Reusable performance & simulation tradeoff profile (.tres) for XPBDDestructibleStructure3D.
## Save platform or gameplay presets (e.g. "Steam Deck 60 FPS", "Ultra Siege") and share across prefabs.

@export_enum("Auto_From_World", "Low_End", "Balanced_SteamDeck", "High_Ultra")
var quality_override: int = 0

@export_group("Solver Tradeoffs (0 = Auto From Tier)")
@export_range(0, 12, 1) var solver_substeps: int = 0
@export_range(0, 48, 2) var solver_equilibrium_iterations: int = 0
@export_range(0, 256, 4) var solver_max_active_islands: int = 0
@export_range(0.0, 1.6, 0.05) var voronoi_detail_scale: float = 0.0
@export_range(0.5, 20.0, 0.25) var stress_cascade_rate: float = 5.5
@export_range(0.3, 15.0, 0.1) var impact_fracture_speed: float = 1.65
@export_range(0.2, 4.0, 0.05) var load_scale: float = 1.0
@export_range(0.08, 4.0, 0.05) var sleep_delay: float = 0.45

@export_group("Feature Toggles")
@export_enum("Auto", "Disabled", "Enabled") var interior_displacement_mode: int = 0
@export_enum("Auto", "Disabled", "Enabled") var hinge_joints_mode: int = 0
@export_enum("Auto", "Disabled", "Enabled") var static_crushing_mode: int = 0
@export_enum("Auto", "Disabled", "Enabled") var rebar_spawning_mode: int = 0

@export_group("Distance LOD & Rubble")
@export_range(0.0, 250.0, 1.0) var lod_distance_low: float = 45.0
@export_range(0.0, 400.0, 2.0) var lod_distance_sleep: float = 95.0
@export_range(8, 256, 8) var max_baked_rubble_shapes: int = 96
@export var enable_walkable_rubble: bool = true
@export var auto_detect_ground_y: bool = false
@export var enable_terrain_collision: bool = false
@export_range(2.0, 128.0, 1.0) var terrain_sample_radius: float = 18.0
@export_range(5, 97, 2) var terrain_grid_resolution: int = 33
@export var sdf_concave_collision: bool = true
@export var sdf_auto_split_disconnected: bool = true


func to_dictionary() -> Dictionary:
	return {
		"quality_override": quality_override,
		"solver_substeps": solver_substeps,
		"solver_equilibrium_iterations": solver_equilibrium_iterations,
		"solver_max_active_islands": solver_max_active_islands,
		"voronoi_detail_scale": voronoi_detail_scale,
		"stress_cascade_rate": stress_cascade_rate,
		"impact_fracture_speed": impact_fracture_speed,
		"load_scale": load_scale,
		"sleep_delay": sleep_delay,
		"interior_displacement_mode": interior_displacement_mode,
		"hinge_joints_mode": hinge_joints_mode,
		"static_crushing_mode": static_crushing_mode,
		"rebar_spawning_mode": rebar_spawning_mode,
		"lod_distance_low": lod_distance_low,
		"lod_distance_sleep": lod_distance_sleep,
		"max_baked_rubble_shapes": max_baked_rubble_shapes,
		"enable_walkable_rubble": enable_walkable_rubble,
		"auto_detect_ground_y": auto_detect_ground_y,
		"enable_terrain_collision": enable_terrain_collision,
		"terrain_sample_radius": terrain_sample_radius,
		"terrain_grid_resolution": terrain_grid_resolution,
		"sdf_concave_collision": sdf_concave_collision,
		"sdf_auto_split_disconnected": sdf_auto_split_disconnected,
	}


func apply_to(structure: Node) -> void:
	if structure != null and structure.has_method("apply_tuning_profile"):
		structure.apply_tuning_profile(to_dictionary())
