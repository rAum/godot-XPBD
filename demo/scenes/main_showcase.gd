extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var cpu_cloth: XPBDCloth3D = $XPBDWorld3D/CPUCloth
@onready var gpu_cloth: XPBDCloth3D = $XPBDWorld3D/GPUCloth
@onready var rope: XPBDRope3D = $XPBDWorld3D/Rope
@onready var destructible: XPBDDestructibleMesh3D = $XPBDWorld3D/DestructibleBox
@onready var fluid: XPBDFluid3D = $XPBDWorld3D/FluidTank
@onready var sphere_vis: MeshInstance3D = $ColliderSphereVisual
@onready var cam_pivot: Node3D = $CameraPivot
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _sphere_collider_idx: int = -1
var _time: float = 0.0
var _wind_on: bool = true
var _orbit_yaw: float = 0.0
var _orbit_dragging: bool = false

func _ready() -> void:
	# Floor visual material
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.22, 0.24, 0.28)
	floor_mat.roughness = 0.9
	$Floor.material_override = floor_mat

	# Moving sphere collider visual
	var sm := SphereMesh.new()
	sm.radius = 0.48
	sm.height = 0.96
	var smat := StandardMaterial3D.new()
	smat.albedo_color = Color(0.92, 0.72, 0.22)
	smat.roughness = 0.35
	smat.metallic = 0.4
	sm.material = smat
	sphere_vis.mesh = sm

	# Register shared analytical colliders on XPBDWorld3D
	world.clear_colliders()
	world.add_plane_collider(Vector3.UP, 0.0, 0.4)
	_sphere_collider_idx = world.add_sphere_collider(sphere_vis.global_position, 0.48, 0.25)

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_RIGHT:
		_orbit_dragging = event.pressed
	elif event is InputEventMouseMotion and _orbit_dragging:
		_orbit_yaw -= event.relative.x * 0.006
		cam_pivot.rotation.y = _orbit_yaw
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				world.performance_profile = XPBDWorld3D.PROFILE_STEAM_DECK_60FPS
				_reset_all()
			KEY_2:
				world.performance_profile = XPBDWorld3D.PROFILE_STEAM_DECK_90FPS
				_reset_all()
			KEY_3:
				world.performance_profile = XPBDWorld3D.PROFILE_DESKTOP_HIGH
				_reset_all()
			KEY_W:
				_wind_on = not _wind_on
				world.wind = Vector3(2.2, 0.15, 2.8) if _wind_on else Vector3.ZERO
			KEY_T:
				cpu_cloth.tear_in_sphere(cpu_cloth.global_position + Vector3(0, -0.9, 0), 0.45)
				cpu_cloth.apply_impulse(cpu_cloth.global_position + Vector3(0, -0.9, 0), 0.9, 6.0)
			KEY_B:
				destructible.fracture_blast(destructible.global_position + Vector3(0, 0.5, 0), 0.55, 8.5)
			KEY_F:
				var next_backend := (
					XPBDFluid3D.BACKEND_CPU_MULTITHREADED
					if fluid.backend == XPBDFluid3D.BACKEND_GPU_COMPUTE
					else XPBDFluid3D.BACKEND_GPU_COMPUTE
				)
				fluid.backend = next_backend
			KEY_R:
				_reset_all()

func _reset_all() -> void:
	cpu_cloth.rebuild_cloth()
	gpu_cloth.rebuild_cloth()
	rope.rebuild_rope()
	destructible.rebuild_mesh()
	fluid.reset_fluid()

func _physics_process(delta: float) -> void:
	_time += delta

	# Swing collider sphere through the CPU cloth for live collision demonstration
	var sp := Vector3(-3.2 + sin(_time * 1.6) * 0.7, 1.7 + cos(_time * 1.1) * 0.25, sin(_time * 2.1) * 0.75)
	sphere_vis.global_position = sp
	if _sphere_collider_idx >= 0:
		world.update_sphere_collider(_sphere_collider_idx, sp, 0.48)

	# Gently sway one end of the rope
	rope.set_end_pin_world_position(rope.global_position + Vector3(1.5, sin(_time * 2.0) * 0.35, cos(_time * 1.7) * 0.45))

	# Keyboard / Gamepad (Steam Deck D-Pad / Stick friendly) orbit
	if Input.is_action_pressed("ui_left"):
		_orbit_yaw += delta * 1.4
		cam_pivot.rotation.y = _orbit_yaw
	elif Input.is_action_pressed("ui_right"):
		_orbit_yaw -= delta * 1.4
		cam_pivot.rotation.y = _orbit_yaw

func _process(_delta: float) -> void:
	var tel: Dictionary = world.get_telemetry()
	var fstats: Dictionary = fluid.get_stats()
	var cstats: Dictionary = gpu_cloth.get_stats()
	var tier_names := ["Steam Deck 60 FPS", "Steam Deck 90 FPS", "Desktop High"]
	var tier_idx: int = int(tel.get("profile_tier", 0))
	var budget_ok := "OK" if tel.get("within_steamdeck_budget", true) else "OVER BUDGET"

	stats_label.text = (
		"FPS: %d  |  Profile: %s\n" % [Engine.get_frames_per_second(), tier_names[tier_idx]]
		+ "CPU XPBD EMA: %.2f ms / %.1f ms [%s] (%d threads)\n" % [
			float(tel.get("ema_ms", 0.0)),
			float(tel.get("budget_ms", 3.5)),
			budget_ok,
			int(tel.get("worker_threads", 1))
		]
		+ "GPU Cloth: %s (%dx%d)\n" % [str(cstats.get("backend", "?")), int(cstats.get("cols", 0)), int(cstats.get("rows", 0))]
		+ "Fluid: %s (%d particles)" % [str(fstats.get("backend", "?")), int(fstats.get("particles", 0))]
	)
