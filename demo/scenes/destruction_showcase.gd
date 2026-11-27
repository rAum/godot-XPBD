extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var debris_pool: XPBDDebrisPool3D = $XPBDWorld3D/SharedDebrisPool
@onready var barrel_a: XPBDDestructibleStructure3D = $XPBDWorld3D/BarrelA
@onready var barrel_b: XPBDDestructibleStructure3D = $XPBDWorld3D/BarrelB
@onready var crate_a: XPBDDestructibleStructure3D = $XPBDWorld3D/CrateA
@onready var brick_wall: XPBDDestructibleStructure3D = $XPBDWorld3D/BrickWall
@onready var building: XPBDDestructibleStructure3D = $XPBDWorld3D/TwoStoryBuilding
@onready var kitbash_arch: XPBDDestructibleStructure3D = $XPBDWorld3D/KitbashArch
@onready var kitbash_source: Node3D = $XPBDWorld3D/KitbashArch/KitbashSource
@onready var banner: XPBDCloth3D = $XPBDWorld3D/BuildingBanner
@onready var guard_skel: Skeleton3D = $XPBDWorld3D/GuardSkeleton
@onready var guard_ragdoll: XPBDRagdoll3D = $XPBDWorld3D/GuardSkeleton/XPBDRagdoll3D
@onready var camera: Camera3D = $Camera3D
@onready var blast_flash: OmniLight3D = $BlastFlash
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _structures: Array[XPBDDestructibleStructure3D] = []
var _cannonballs: Array[RigidBody3D] = []
var _stress_overlay: bool = false
var _pillar_stage: int = 0
var _flash_energy: float = 0.0
var _shake_amp: float = 0.0
var _cam_base_pos: Vector3 = Vector3(2.2, 4.3, 11.4)
var _cam_yaw: float = 0.0
var _time: float = 0.0

# Optional automated capture mode (`-- --capture-frames=/abs/dir`) for GIF/screenshot verification
var _capture_dir: String = ""
var _capture_frame: int = 0
var _demo_step: int = 0

func _ready() -> void:
	_setup_materials()
	_build_kitbash_arch()
	_build_guard_ragdoll()

	world.wind = Vector3(1.8, 0.15, 0.9)
	world.scan_group_colliders(&"xpbd_collider")

	_structures = [barrel_a, barrel_b, crate_a, brick_wall, building, kitbash_arch]
	for s in _structures:
		s.stress_warning.connect(_on_stress_warning)
		s.island_detached.connect(_on_island_detached)

	# Parse optional automated demo capture argument
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--capture-frames="):
			_capture_dir = arg.trim_prefix("--capture-frames=")
			DirAccess.make_dir_recursive_absolute(_capture_dir)

func _setup_materials() -> void:
	# Subtle procedural checkerboard floor so debris depth & motion read crisply
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.24, 0.26, 0.29)
	floor_mat.roughness = 0.88
	$Floor/FloorMesh.material_override = floor_mat

	# Clean Tier-0 intact barrel proxy mesh (seamless cylinder before first impact!)
	var barrel_mat := StandardMaterial3D.new()
	barrel_mat.albedo_color = Color(0.55, 0.34, 0.19)
	barrel_mat.roughness = 0.72
	$XPBDWorld3D/BarrelA/IntactBarrelProxy.material_override = barrel_mat

	var banner_mat := StandardMaterial3D.new()
	banner_mat.albedo_color = Color(0.82, 0.19, 0.18)
	banner_mat.roughness = 0.65
	banner_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	banner.material = banner_mat

func _build_kitbash_arch() -> void:
	# Add top stone lintel + visual glass signboard as MeshInstance3D children to test import_chunks_from_node!
	var lintel := MeshInstance3D.new()
	lintel.name = "ConcreteLintel"
	var lm := BoxMesh.new()
	lm.size = Vector3(2.05, 0.38, 0.48)
	lintel.mesh = lm
	lintel.position = Vector3(0.0, 1.69, 0.0)
	kitbash_source.add_child(lintel)

	var glass_sign := MeshInstance3D.new()
	glass_sign.name = "GlassTrimSign"
	var gm := BoxMesh.new()
	gm.size = Vector3(1.1, 0.48, 0.06)
	glass_sign.mesh = gm
	glass_sign.position = Vector3(0.0, 1.24, 0.0)
	kitbash_source.add_child(glass_sign)

	kitbash_arch.import_chunks_from_node(kitbash_source, 2, 0.10, 0.08, 0.95)

func _build_guard_ragdoll() -> void:
	var b_pelvis: int = guard_skel.add_bone("Pelvis")
	guard_skel.set_bone_rest(b_pelvis, Transform3D(Basis.IDENTITY, Vector3(0.0, 1.0, 0.0)))
	var b_spine: int = guard_skel.add_bone("Spine")
	guard_skel.set_bone_parent(b_spine, b_pelvis)
	guard_skel.set_bone_rest(b_spine, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.25, 0.0)))
	var b_head: int = guard_skel.add_bone("Head")
	guard_skel.set_bone_parent(b_head, b_spine)
	guard_skel.set_bone_rest(b_head, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.36, 0.0)))
	var b_arm_l: int = guard_skel.add_bone("UpperArmL")
	guard_skel.set_bone_parent(b_arm_l, b_spine)
	guard_skel.set_bone_rest(b_arm_l, Transform3D(Basis.IDENTITY, Vector3(-0.24, 0.28, 0.0)))
	var b_arm_r: int = guard_skel.add_bone("UpperArmR")
	guard_skel.set_bone_parent(b_arm_r, b_spine)
	guard_skel.set_bone_rest(b_arm_r, Transform3D(Basis.IDENTITY, Vector3(0.24, 0.28, 0.0)))
	var b_leg_l: int = guard_skel.add_bone("ThighL")
	guard_skel.set_bone_parent(b_leg_l, b_pelvis)
	guard_skel.set_bone_rest(b_leg_l, Transform3D(Basis.IDENTITY, Vector3(-0.14, -0.06, 0.0)))
	var b_shin_l: int = guard_skel.add_bone("ShinL")
	guard_skel.set_bone_parent(b_shin_l, b_leg_l)
	guard_skel.set_bone_rest(b_shin_l, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))
	var b_leg_r: int = guard_skel.add_bone("ThighR")
	guard_skel.set_bone_parent(b_leg_r, b_pelvis)
	guard_skel.set_bone_rest(b_leg_r, Transform3D(Basis.IDENTITY, Vector3(0.14, -0.06, 0.0)))
	var b_shin_r: int = guard_skel.add_bone("ShinR")
	guard_skel.set_bone_parent(b_shin_r, b_leg_r)
	guard_skel.set_bone_rest(b_shin_r, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))
	guard_skel.reset_bone_poses()
	guard_ragdoll.rebuild_ragdoll()

func _on_stress_warning(world_pos: Vector3, intensity: float) -> void:
	debris_pool.spawn_burst(
		world_pos, Vector3.DOWN, 4,
		0.4, 1.6 + intensity * 0.6,
		Vector3(0.045, 0.045, 0.045),
		Color(0.78, 0.75, 0.70, 0.92),
		2.0
	)

func _on_island_detached(_world_pos: Vector3, intensity: float) -> void:
	_shake_amp = maxf(_shake_amp, clampf(intensity * 0.05, 0.02, 0.14))

func _trigger_blast(world_pos: Vector3, radius: float, impulse: float, damage: float) -> void:
	for s in _structures:
		s.apply_blast(world_pos, radius, impulse, damage)
	if world_pos.distance_to(guard_skel.global_position + Vector3(0, 1.0, 0)) < radius + 2.8:
		guard_ragdoll.apply_blast(world_pos, radius + 2.8, impulse * 0.85)
	debris_pool.spawn_burst(
		world_pos, Vector3.UP, 24,
		2.8, 8.2,
		Vector3(0.07, 0.045, 0.09),
		Color(0.76, 0.66, 0.54, 0.95),
		3.6
	)
	blast_flash.global_position = world_pos + Vector3(0, 0.6, 0)
	_flash_energy = 7.5
	_shake_amp = maxf(_shake_amp, 0.12)

func _raycast_structures(screen_pos: Vector2) -> Dictionary:
	var ro: Vector3 = camera.project_ray_origin(screen_pos)
	var rd: Vector3 = camera.project_ray_normal(screen_pos)
	var best: Dictionary = {"hit": false, "distance": 1e20}
	for s in _structures:
		var res: Dictionary = s.raycast_world(ro, rd, 80.0)
		if bool(res.get("hit", false)) and float(res.get("distance", 1e20)) < float(best["distance"]):
			best = res
	return best

func _launch_cannonball(target_dir: Vector3) -> void:
	var rb := RigidBody3D.new()
	rb.mass = 18.0
	rb.global_position = camera.global_position + target_dir * 1.4
	rb.add_to_group("xpbd_collider")

	var col := CollisionShape3D.new()
	var sph := SphereShape3D.new()
	sph.radius = 0.24
	col.shape = sph
	rb.add_child(col)

	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.24
	sm.height = 0.48
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.18, 0.20, 0.24)
	mat.metallic = 0.85
	mat.roughness = 0.28
	sm.material = mat
	mi.mesh = sm
	rb.add_child(mi)

	add_child(rb)
	world.register_collision_shape(col, 0.35, true)
	rb.linear_velocity = target_dir.normalized() * 19.0 + Vector3(0, 1.5, 0)
	_cannonballs.append(rb)

	# Keep projectile pool tidy
	if _cannonballs.size() > 8:
		var old: RigidBody3D = _cannonballs.pop_front()
		if is_instance_valid(old):
			old.queue_free()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_LEFT:
			var hit: Dictionary = _raycast_structures(event.position)
			if bool(hit.get("hit", false)):
				_trigger_blast(hit["position"], 1.35, 8.0, 2.1)
			else:
				var ro: Vector3 = camera.project_ray_origin(event.position)
				var rd: Vector3 = camera.project_ray_normal(event.position)
				if absf(rd.y) > 0.001:
					var t: float = (1.1 - ro.y) / rd.y
					if t > 0.5 and t < 60.0:
						_trigger_blast(ro + rd * t, 1.35, 8.0, 2.1)
		elif event.button_index == MOUSE_BUTTON_RIGHT:
			_launch_cannonball(camera.project_ray_normal(event.position))

	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				_trigger_blast(barrel_a.global_position + Vector3(0.55, 0.45, 0.2), 1.75, 9.5, 2.4)
			KEY_2:
				_trigger_blast(brick_wall.global_position + Vector3(0.0, 0.85, 0.0), 0.95, 7.5, 2.0)
			KEY_3:
				var p_offsets: Array[Vector3] = [
					Vector3(-2.36, 1.1, -1.96),
					Vector3( 2.36, 1.1, -1.96),
					Vector3(-2.36, 1.1,  1.96),
					Vector3( 2.36, 1.1,  1.96),
				]
				var off: Vector3 = p_offsets[_pillar_stage % p_offsets.size()]
				_pillar_stage += 1
				_trigger_blast(building.global_position + off, 1.65, 7.5, 2.6)
			KEY_S:
				_stress_overlay = not _stress_overlay
				for s in _structures:
					s.show_stress_overlay = _stress_overlay
			KEY_D:
				debris_pool.backend = 1 if debris_pool.backend == 0 else 0
			KEY_R:
				_reset_all()

func _reset_all() -> void:
	_pillar_stage = 0
	debris_pool.clear_debris()
	for rb in _cannonballs:
		if is_instance_valid(rb):
			rb.queue_free()
	_cannonballs.clear()
	for s in _structures:
		if s == kitbash_arch:
			kitbash_arch.import_chunks_from_node(kitbash_source, 2, 0.10, 0.08, 0.95)
		else:
			s.rebuild_structure()
	guard_ragdoll.reset_pose()
	banner.rebuild_cloth()

func _run_auto_demo_timeline() -> void:
	# Smooth scenic camera sweep across barrels -> brick wall -> 2-story building collapse!
	var pan: float = sin(_time * 0.48) * 1.4
	camera.position = Vector3(1.0 + pan, 4.1 + sin(_time * 0.35) * 0.35, 11.4 - _time * 0.18)
	camera.look_at(Vector3(0.3, 1.8, -0.4), Vector3.UP)

	if _demo_step == 0 and _time >= 0.45:
		_demo_step = 1
		# Explode barrels + wooden crate cluster (Tier-0 intact swap + physical staves + visual hoops/splinters!)
		_trigger_blast(barrel_a.global_position + Vector3(0.6, 0.45, 0.2), 1.85, 9.5, 2.5)
	elif _demo_step == 1 and _time >= 1.55:
		_demo_step = 2
		# Punch clean doorway in center of brick wall (edges remain grounded!)
		_trigger_blast(brick_wall.global_position + Vector3(0.0, 0.85, 0.0), 0.95, 7.8, 2.0)
	elif _demo_step == 2 and _time >= 2.35:
		_demo_step = 3
		# Turn on live structural stress heat-map + blast 1st front-left corner pillar
		_stress_overlay = true
		for s in _structures:
			s.show_stress_overlay = true
		_trigger_blast(building.global_position + Vector3(-2.36, 1.1, 1.96), 1.65, 7.2, 2.6)
	elif _demo_step == 3 and _time >= 3.00:
		_demo_step = 4
		# Blast back-left & front-right corner columns -> cantilever overload -> full cascading collapse!
		_trigger_blast(building.global_position + Vector3(-2.36, 1.1, -1.96), 1.65, 7.2, 2.6)
		_trigger_blast(building.global_position + Vector3( 2.36, 1.1,  1.96), 1.65, 7.2, 2.6)
	elif _demo_step == 4 and _time >= 3.65:
		_demo_step = 5
		# Disable overlay so final rubble collapse & kitbash arch shatter read in natural colors
		_stress_overlay = false
		for s in _structures:
			s.show_stress_overlay = false
		_trigger_blast(kitbash_arch.global_position + Vector3(-0.7, 0.8, 0.0), 1.1, 7.5, 2.2)

func _process(delta: float) -> void:
	_time += delta

	if _capture_dir.is_empty():
		# Interactive WASD camera movement
		var move := Vector3.ZERO
		if Input.is_key_pressed(KEY_W): move.z -= 1.0
		if Input.is_key_pressed(KEY_S): move.z += 1.0
		if Input.is_key_pressed(KEY_A): move.x -= 1.0
		if Input.is_key_pressed(KEY_D): move.x += 1.0
		if Input.is_key_pressed(KEY_Q): move.y -= 1.0
		if Input.is_key_pressed(KEY_E): move.y += 1.0
		if move.length_squared() > 0.001:
			_cam_base_pos += camera.global_basis * (move.normalized() * delta * 6.5)

		var shake := Vector3(
			sin(_time * 57.0) * _shake_amp,
			cos(_time * 63.0) * _shake_amp,
			sin(_time * 49.0) * _shake_amp * 0.5
		)
		camera.position = _cam_base_pos + shake
		camera.look_at(Vector3(0.4, 1.8, -0.5), Vector3.UP)
	else:
		_run_auto_demo_timeline()

	# Decay explosion flash & shake
	_flash_energy = maxf(0.0, _flash_energy - delta * 26.0)
	blast_flash.light_energy = _flash_energy
	_shake_amp = maxf(0.0, _shake_amp - delta * 0.42)

	# Update telemetry HUD
	var tel: Dictionary = world.get_telemetry()
	var bs: Dictionary = building.get_stats()
	var ws: Dictionary = brick_wall.get_stats()
	var ds: Dictionary = debris_pool.get_stats()

	var total_islands: int = 0
	var total_demoted: int = 0
	for s in _structures:
		var st: Dictionary = s.get_stats()
		total_islands += int(st.get("active_islands", 0))
		total_demoted += int(st.get("demoted_visual", 0))

	stats_label.text = (
		"FPS: %d  |  XPBD EMA: %.2f ms / %.1f ms  |  Stress Overlay: %s\n" % [
			Engine.get_frames_per_second(), float(tel.get("ema_ms", 0.0)), float(tel.get("budget_ms", 3.5)),
			"ON (Green->Red)" if _stress_overlay else "OFF"
		]
		+ "Building: %d/%d bonds intact (%d overloaded)  |  Wall: %d bonds  |  Active Physical Islands: %d\n" % [
			int(bs.get("intact_bonds", 0)),
			int(bs.get("intact_bonds", 0)) + int(bs.get("broken_bonds", 0)),
			int(bs.get("overloaded_bonds", 0)),
			int(ws.get("intact_bonds", 0)),
			total_islands
		]
		+ "Layer-2 Visual Debris [%s]: %d spawned (overflow demoted: %d / cap: %d)" % [
			str(ds.get("backend", "GPU")),
			int(ds.get("total_spawned", 0)),
			total_demoted,
			int(ds.get("capacity", 2048))
		]
	)

	if not _capture_dir.is_empty():
		# Capture every 2nd rendered frame for a crisp ~20-30fps GIF
		if _capture_frame % 2 == 0:
			var img: Image = get_viewport().get_texture().get_image()
			if img != null:
				img.save_png(_capture_dir.path_join("frame_%04d.png" % (_capture_frame / 2)))
		_capture_frame += 1
		if _time >= 5.8:
			get_tree().quit()
