extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var hero: CharacterBody3D = $XPBDWorld3D/Hero
@onready var hero_skel: Skeleton3D = $XPBDWorld3D/Hero/HeroSkeleton
@onready var cam_rig: Node3D = $CameraRig
@onready var cape: XPBDCloth3D = $XPBDWorld3D/Hero/CapeAnchor
@onready var banner: XPBDCloth3D = $XPBDWorld3D/TearableBannerLeft
@onready var gpu_banner: XPBDCloth3D = $XPBDWorld3D/HighResBannerBack
@onready var rope: XPBDRope3D = $XPBDWorld3D/HangingRope
@onready var chain: XPBDRope3D = $XPBDWorld3D/HangingChain
@onready var hanging_weight: RigidBody3D = $HangingWeight
@onready var destructible: XPBDDestructibleMesh3D = $XPBDWorld3D/DestructibleCrate
@onready var fluid: XPBDFluid3D = $XPBDWorld3D/FountainBasin
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _move_speed: float = 5.5
var _dash_speed: float = 12.0
var _jump_velocity: float = 5.8
var _gravity: float = 14.0
var _time: float = 0.0
var _cam_yaw: float = 0.0
var _cam_dragging: bool = false
var _bone_shoulders: int = -1

func _ready() -> void:
	# Clean courtyard materials
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.24, 0.26, 0.29)
	floor_mat.roughness = 0.9
	$CourtyardFloor/FloorMesh.material_override = floor_mat

	var hero_mat := StandardMaterial3D.new()
	hero_mat.albedo_color = Color(0.28, 0.34, 0.44)
	hero_mat.roughness = 0.48
	$XPBDWorld3D/Hero/BodyMesh.material_override = hero_mat

	var visor_mat := StandardMaterial3D.new()
	visor_mat.albedo_color = Color(0.20, 0.78, 0.98)
	visor_mat.emission_enabled = true
	visor_mat.emission = Color(0.15, 0.65, 0.95)
	$XPBDWorld3D/Hero/VisorMesh.material_override = visor_mat

	var crate_mat := StandardMaterial3D.new()
	crate_mat.albedo_color = Color(0.68, 0.48, 0.26)
	crate_mat.roughness = 0.75
	$DynamicCrate/CrateMesh.material_override = crate_mat

	var weight_mat := StandardMaterial3D.new()
	weight_mat.albedo_color = Color(0.45, 0.48, 0.54)
	weight_mat.metallic = 0.85
	weight_mat.roughness = 0.3
	$HangingWeight/WeightMesh.material_override = weight_mat

	var glass_mat := StandardMaterial3D.new()
	glass_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	glass_mat.albedo_color = Color(0.75, 0.90, 1.0, 0.12)
	glass_mat.roughness = 0.1
	glass_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	$XPBDWorld3D/FountainBasin/TankGlassVisual.material_override = glass_mat

	# Build a 2-bone Hero Skeleton3D (Root -> Shoulders) so XPBDCloth3D demonstrates
	# live Skeleton3D bone skinning + Havok/Chaos-style max-distance tether & backstop!
	var b_root: int = hero_skel.add_bone("Root")
	hero_skel.set_bone_rest(b_root, Transform3D.IDENTITY)
	_bone_shoulders = hero_skel.add_bone("Shoulders")
	hero_skel.set_bone_parent(_bone_shoulders, b_root)
	hero_skel.set_bone_rest(_bone_shoulders, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.48, 0.42)))
	hero_skel.reset_bone_poses()

	# Custom rigged + normal-mapped woven fabric ArrayMesh Hero Cape!
	cape.source_mesh = _build_rigged_pbr_cape_mesh(12, 16, 0.64, 1.04, 1.24, _bone_shoulders)
	cape.rebuild_cloth()

	# Give the hanging chain weight a gentle pendulum swing to show interlocking steel links + two-way tension
	hanging_weight.apply_central_impulse(Vector3(4.5, 0.0, 1.5))

	world.scan_group_colliders(&"xpbd_collider")

func _make_woven_normal_map() -> NoiseTexture2D:
	var noise := FastNoiseLite.new()
	noise.noise_type = FastNoiseLite.TYPE_CELLULAR
	noise.frequency = 0.25
	var tex := NoiseTexture2D.new()
	tex.width = 128
	tex.height = 128
	tex.seamless = true
	tex.as_normal_map = true
	tex.bump_strength = 4.5
	tex.noise = noise
	return tex

func _build_rigged_pbr_cape_mesh(cols: int, rows: int, top_w: float, bot_w: float, length: float, bone_idx: int) -> ArrayMesh:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var colors := PackedColorArray()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	var indices := PackedInt32Array()

	for r in range(rows):
		var v: float = float(r) / float(rows - 1)
		var width: float = lerpf(top_w, bot_w, v)
		var arch_z: float = v * 0.14
		for c in range(cols):
			var u: float = float(c) / float(cols - 1)
			var x: float = (u - 0.5) * width
			var y: float = 0.48 - v * length
			var z: float = 0.42 + arch_z + absf(u - 0.5) * 0.05
			verts.append(Vector3(x, y, z))
			norms.append(Vector3(0.0, 0.0, 1.0))
			uvs.append(Vector2(u * 2.0, v * 3.0))
			# Red = 1.0 hard-pins shoulder row; Green smoothly ramps max_distance tether from 0 -> 1 down the hem!
			var pin_r: float = 1.0 if r == 0 else 0.0
			var max_dist_g: float = pow(v, 0.85)
			colors.append(Color(pin_r, max_dist_g, 0.0, 1.0))
			bones.append_array([bone_idx, 0, 0, 0])
			weights.append_array([1.0, 0.0, 0.0, 0.0])

	for r in range(rows - 1):
		for c in range(cols - 1):
			var i00: int = r * cols + c
			var i10: int = i00 + 1
			var i01: int = (r + 1) * cols + c
			var i11: int = i01 + 1
			indices.append_array([i00, i10, i01, i10, i11, i01])

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = indices

	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)

	var mat := StandardMaterial3D.new()
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	mat.albedo_color = Color(0.78, 0.13, 0.15)
	mat.roughness = 0.62
	mat.normal_enabled = true
	mat.normal_texture = _make_woven_normal_map()
	mat.normal_scale = 0.8
	mesh.surface_set_material(0, mat)
	return mesh

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_RIGHT:
			_cam_dragging = event.pressed
		elif event.button_index == MOUSE_BUTTON_LEFT and event.pressed:
			_perform_slash_and_blast()
	elif event is InputEventMouseMotion and _cam_dragging:
		_cam_yaw -= event.relative.x * 0.006
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_E:
				_perform_slash_and_blast()
			KEY_T:
				_clean_slash_banner()
			KEY_X:
				_teleport_hero_test()
			KEY_Q:
				_toss_rigid_crate()
			KEY_1:
				world.performance_profile = XPBDWorld3D.PROFILE_STEAM_DECK_60FPS
				_reset_sim()
			KEY_2:
				world.performance_profile = XPBDWorld3D.PROFILE_STEAM_DECK_90FPS
				_reset_sim()
			KEY_3:
				world.performance_profile = XPBDWorld3D.PROFILE_DESKTOP_HIGH
				_reset_sim()
			KEY_F:
				fluid.backend = (
					XPBDFluid3D.BACKEND_CPU_MULTITHREADED
					if fluid.backend == XPBDFluid3D.BACKEND_GPU_COMPUTE
					else XPBDFluid3D.BACKEND_GPU_COMPUTE
				)
			KEY_R:
				_reset_sim()

func _teleport_hero_test() -> void:
	# Jump Hero 6 meters cleanly — XPBDCloth3D's automatic teleport detector shifts all cape particles cleanly!
	var target_x: float = -3.0 if hero.global_position.x > 0.0 else 3.0
	hero.global_position = Vector3(target_x, 0.9, 3.2)

func _clean_slash_banner() -> void:
	var bp: Vector3 = banner.global_position
	var a: Vector3 = bp + Vector3(-0.08, -0.55, 0.0)
	var b: Vector3 = bp + Vector3(0.18, -2.15, 0.0)
	banner.tear_along_segment(a, b, 0.13)
	banner.apply_impulse(bp + Vector3(0.0, -1.3, 0.3), 1.1, 3.2)

func _perform_slash_and_blast() -> void:
	var fwd: Vector3 = -hero.global_transform.basis.z.normalized()
	var right: Vector3 = hero.global_transform.basis.x.normalized()
	var strike_pos: Vector3 = hero.global_position + fwd * 1.35 + Vector3(0, 0.35, 0)
	banner.tear_along_segment(strike_pos - right * 0.65 - Vector3(0, 0.3, 0), strike_pos + right * 0.65 + Vector3(0, 0.3, 0), 0.14)
	banner.apply_impulse(strike_pos, 1.3, 4.0)
	destructible.fracture_blast(strike_pos, 0.55, 5.5)
	rope.apply_impulse(strike_pos, 1.4, 5.5)
	chain.apply_impulse(strike_pos, 1.4, 5.5)

func _toss_rigid_crate() -> void:
	var rb := RigidBody3D.new()
	rb.mass = 2.5
	rb.add_to_group(&"xpbd_collider")

	var mi := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(0.55, 0.55, 0.55)
	mi.mesh = bm
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.82, 0.58, 0.24)
	mi.material_override = mat
	rb.add_child(mi)

	var cs := CollisionShape3D.new()
	var bs := BoxShape3D.new()
	bs.size = Vector3(0.55, 0.55, 0.55)
	cs.shape = bs
	rb.add_child(cs)

	add_child(rb)
	var fwd: Vector3 = -hero.global_transform.basis.z.normalized()
	rb.global_position = hero.global_position + fwd * 1.15 + Vector3(0, 0.6, 0)
	rb.linear_velocity = fwd * 7.5 + Vector3(0, 2.5, 0)
	rb.angular_velocity = Vector3(2.0, 3.0, 1.5)
	world.register_collision_shape(cs, 0.35, true)

func _reset_sim() -> void:
	cape.rebuild_cloth()
	banner.rebuild_cloth()
	gpu_banner.rebuild_cloth()
	rope.rebuild_rope()
	chain.rebuild_rope()
	destructible.rebuild_mesh()
	fluid.reset_fluid()

func _physics_process(delta: float) -> void:
	_time += delta

	if Input.is_key_pressed(KEY_LEFT):
		_cam_yaw += delta * 1.8
	if Input.is_key_pressed(KEY_RIGHT):
		_cam_yaw -= delta * 1.8
	cam_rig.rotation.y = _cam_yaw

	var move_2d := Vector2.ZERO
	if Input.is_key_pressed(KEY_A):
		move_2d.x -= 1.0
	if Input.is_key_pressed(KEY_D):
		move_2d.x += 1.0
	if Input.is_key_pressed(KEY_W):
		move_2d.y -= 1.0
	if Input.is_key_pressed(KEY_S):
		move_2d.y += 1.0

	var speed: float = _dash_speed if Input.is_key_pressed(KEY_SHIFT) else _move_speed
	var moving: bool = move_2d.length_squared() > 0.001
	if moving:
		move_2d = move_2d.normalized()
		var cam_basis: Basis = Basis(Vector3.UP, _cam_yaw)
		var world_dir: Vector3 = (cam_basis * Vector3(move_2d.x, 0.0, move_2d.y)).normalized()
		hero.velocity.x = world_dir.x * speed
		hero.velocity.z = world_dir.z * speed
		var target_yaw: float = atan2(-world_dir.x, -world_dir.z)
		hero.rotation.y = lerp_angle(hero.rotation.y, target_yaw, minf(1.0, delta * 12.0))
	else:
		hero.velocity.x = move_toward(hero.velocity.x, 0.0, speed * delta * 10.0)
		hero.velocity.z = move_toward(hero.velocity.z, 0.0, speed * delta * 10.0)

	if not hero.is_on_floor():
		hero.velocity.y -= _gravity * delta
	elif Input.is_key_pressed(KEY_SPACE):
		hero.velocity.y = _jump_velocity

	hero.move_and_slide()

	# Animate Hero's Skeleton3D Shoulders bone (run bob + shoulder roll -> drives rigged cape!)
	if _bone_shoulders >= 0:
		var bob_amp: float = 0.06 if moving else 0.015
		var bob_freq: float = 11.0 if moving else 2.2
		var roll: float = sin(_time * bob_freq) * (0.12 if moving else 0.03)
		var bob_y: float = absf(sin(_time * bob_freq)) * bob_amp
		hero_skel.set_bone_pose_position(_bone_shoulders, Vector3(0.0, 0.48 + bob_y, 0.42))
		hero_skel.set_bone_pose_rotation(_bone_shoulders, Quaternion(Vector3.FORWARD, roll))

	var target_cam_pos: Vector3 = hero.global_position + Vector3(0.0, 0.65, 0.0)
	cam_rig.global_position = cam_rig.global_position.lerp(target_cam_pos, minf(1.0, delta * 8.0))

	rope.set_end_pin_world_position(rope.global_position + Vector3(1.5, sin(_time * 1.9) * 0.3, cos(_time * 1.4) * 0.35))

func _process(_delta: float) -> void:
	var tel: Dictionary = world.get_telemetry()
	var cape_stats: Dictionary = cape.get_stats()
	var chain_stats: Dictionary = chain.get_stats()
	var fluid_stats: Dictionary = fluid.get_stats()
	var tier_names := ["Steam Deck 60 FPS", "Steam Deck 90 FPS", "Desktop High"]
	var tier_idx: int = int(tel.get("profile_tier", 0))
	var ok_str := "OK" if tel.get("within_steamdeck_budget", true) else "OVER"

	stats_label.text = (
		"FPS: %d  |  Tier: %s  |  Workers: %d\n" % [Engine.get_frames_per_second(), tier_names[tier_idx], int(tel.get("worker_threads", 1))]
		+ "CPU XPBD EMA: %.2f ms / %.1f ms [%s]\n" % [float(tel.get("ema_ms", 0.0)), float(tel.get("budget_ms", 3.5)), ok_str]
		+ "Auto-Synced Colliders: %d  |  Two-Way Impulses: %d\n" % [int(tel.get("synced_shapes", 0)), int(tel.get("two_way_impulses", 0))]
		+ "Hero Cape: %s (%d tethers, tangents=%s, %.2f ms)\n" % [
			str(cape_stats.get("backend", "?")),
			int(cape_stats.get("skinned_tethers", 0)),
			str(cape_stats.get("has_tangents", false)),
			float(cape_stats.get("total_ms", 0.0))
		]
		+ "Steel Chain: %s  |  Fluid: %d GPU pts" % [str(chain_stats.get("render_mode", "?")), int(fluid_stats.get("particles", 0))]
	)
