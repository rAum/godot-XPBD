extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var skel: Skeleton3D = $XPBDWorld3D/HumanSkeleton
@onready var ragdoll: XPBDRagdoll3D = $XPBDWorld3D/HumanSkeleton/XPBDRagdoll3D
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _time: float = 0.0
var _limb_visuals: Array[Dictionary] = []
var _projectiles: Array[Dictionary] = []

func _ready() -> void:
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.22, 0.25, 0.29)
	floor_mat.roughness = 0.88
	$Floor/FloorMesh.material_override = floor_mat

	_build_human_skeleton()
	skel.skeleton_updated.connect(_sync_human_visuals)
	ragdoll.rebuild_ragdoll()
	_sync_human_visuals()

	world.scan_group_colliders(&"xpbd_collider")

func _make_mat(col: Color, rough: float = 0.42, met: float = 0.15) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = col
	m.roughness = rough
	m.metallic = met
	return m

func _build_human_skeleton() -> void:
	# Realistic 11-bone articulated humanoid in a natural athletic ready stance (facing +Z toward camera!)
	var b_pelvis: int = skel.add_bone("Pelvis")
	skel.set_bone_rest(b_pelvis, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.96, 0.0)))

	var b_spine: int = skel.add_bone("Spine")
	skel.set_bone_parent(b_spine, b_pelvis)
	skel.set_bone_rest(b_spine, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.20, 0.0)))

	var b_head: int = skel.add_bone("Head")
	skel.set_bone_parent(b_head, b_spine)
	skel.set_bone_rest(b_head, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.42, 0.0)))

	var b_arm_l: int = skel.add_bone("UpperArmL")
	skel.set_bone_parent(b_arm_l, b_spine)
	skel.set_bone_rest(b_arm_l, Transform3D(Basis.IDENTITY, Vector3(-0.22, 0.34, 0.0)))

	var b_fore_l: int = skel.add_bone("ForearmL")
	skel.set_bone_parent(b_fore_l, b_arm_l)
	skel.set_bone_rest(b_fore_l, Transform3D(Basis.IDENTITY, Vector3(-0.16, -0.24, 0.08)))

	var b_arm_r: int = skel.add_bone("UpperArmR")
	skel.set_bone_parent(b_arm_r, b_spine)
	skel.set_bone_rest(b_arm_r, Transform3D(Basis.IDENTITY, Vector3(0.22, 0.34, 0.0)))

	var b_fore_r: int = skel.add_bone("ForearmR")
	skel.set_bone_parent(b_fore_r, b_arm_r)
	skel.set_bone_rest(b_fore_r, Transform3D(Basis.IDENTITY, Vector3(0.16, -0.24, 0.08)))

	var b_thigh_l: int = skel.add_bone("ThighL")
	skel.set_bone_parent(b_thigh_l, b_pelvis)
	skel.set_bone_rest(b_thigh_l, Transform3D(Basis.IDENTITY, Vector3(-0.12, -0.04, 0.0)))

	var b_shin_l: int = skel.add_bone("ShinL")
	skel.set_bone_parent(b_shin_l, b_thigh_l)
	skel.set_bone_rest(b_shin_l, Transform3D(Basis.IDENTITY, Vector3(-0.02, -0.44, 0.02)))

	var b_thigh_r: int = skel.add_bone("ThighR")
	skel.set_bone_parent(b_thigh_r, b_pelvis)
	skel.set_bone_rest(b_thigh_r, Transform3D(Basis.IDENTITY, Vector3(0.12, -0.04, 0.0)))

	var b_shin_r: int = skel.add_bone("ShinR")
	skel.set_bone_parent(b_shin_r, b_thigh_r)
	skel.set_bone_rest(b_shin_r, Transform3D(Basis.IDENTITY, Vector3(0.02, -0.44, 0.02)))

	skel.reset_bone_poses()

	# Clean color-coded anatomical crash-test mannequin meshes (torso, head + visor, arms, legs)
	var torso_mat := _make_mat(Color(0.22, 0.48, 0.78), 0.38, 0.20)
	var pelvis_mat := _make_mat(Color(0.18, 0.32, 0.52), 0.45, 0.15)
	var limb_mat := _make_mat(Color(0.86, 0.68, 0.24), 0.35, 0.25)
	var joint_mat := _make_mat(Color(0.20, 0.22, 0.26), 0.40, 0.60)
	var head_mat := _make_mat(Color(0.90, 0.78, 0.36), 0.30, 0.20)
	var visor_mat := _make_mat(Color(0.16, 0.82, 0.98), 0.15, 0.40)
	visor_mat.emission_enabled = true
	visor_mat.emission = Color(0.10, 0.60, 0.85)

	var specs := [
		{"bone": b_pelvis, "child": b_spine,   "r": 0.145, "h": 0.28, "mat": pelvis_mat},
		{"bone": b_spine,  "child": b_head,    "r": 0.165, "h": 0.46, "mat": torso_mat},
		{"bone": b_head,   "child": -1,        "r": 0.125, "h": 0.27, "mat": head_mat, "is_head": true},
		{"bone": b_arm_l,  "child": b_fore_l,  "r": 0.068, "h": 0.32, "mat": limb_mat},
		{"bone": b_fore_l, "child": -1,        "r": 0.056, "h": 0.30, "mat": limb_mat, "tip": Vector3(-0.24, -0.10, 0.04)},
		{"bone": b_arm_r,  "child": b_fore_r,  "r": 0.068, "h": 0.32, "mat": limb_mat},
		{"bone": b_fore_r, "child": -1,        "r": 0.056, "h": 0.30, "mat": limb_mat, "tip": Vector3(0.24, -0.10, 0.04)},
		{"bone": b_thigh_l,"child": b_shin_l,  "r": 0.092, "h": 0.46, "mat": limb_mat},
		{"bone": b_shin_l, "child": -1,        "r": 0.072, "h": 0.45, "mat": limb_mat, "tip": Vector3(0.0, -0.44, 0.0)},
		{"bone": b_thigh_r,"child": b_shin_r,  "r": 0.092, "h": 0.46, "mat": limb_mat},
		{"bone": b_shin_r, "child": -1,        "r": 0.072, "h": 0.45, "mat": limb_mat, "tip": Vector3(0.0, -0.44, 0.0)},
	]

	for s in specs:
		var mi := MeshInstance3D.new()
		var cm := CapsuleMesh.new()
		cm.radius = s["r"]
		cm.height = s["h"]
		mi.mesh = cm
		mi.material_override = s["mat"]
		skel.add_child(mi)

		# Small dark joint sphere at pivot for crisp silhouette readability
		var jm := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = s["r"] * 0.78
		sm.height = s["r"] * 1.56
		jm.mesh = sm
		jm.material_override = joint_mat
		skel.add_child(jm)

		if s.get("is_head", false):
			var vm := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(0.17, 0.06, 0.08)
			vm.mesh = bm
			vm.material_override = visor_mat
			vm.position = Vector3(0.0, 0.03, 0.11)
			mi.add_child(vm)

		_limb_visuals.append({
			"bone": s["bone"],
			"child": s["child"],
			"mesh": mi,
			"joint": jm,
			"tip": s.get("tip", Vector3(0.0, 0.22, 0.0))
		})

func _sync_human_visuals() -> void:
	for item in _limb_visuals:
		var b: int = item["bone"]
		var gp: Transform3D = skel.get_bone_global_pose(b)
		var jm: MeshInstance3D = item["joint"]
		jm.transform = Transform3D(Basis.IDENTITY, gp.origin)

		var mi: MeshInstance3D = item["mesh"]
		var c: int = item["child"]
		var seg: Vector3
		if c >= 0:
			seg = skel.get_bone_global_pose(c).origin - gp.origin
		else:
			seg = gp.basis * item["tip"]
		if seg.length_squared() > 0.0001:
			var y_ax: Vector3 = seg.normalized()
			var ref: Vector3 = Vector3.RIGHT if absf(y_ax.dot(Vector3.RIGHT)) < 0.9 else Vector3.FORWARD
			var z_ax: Vector3 = ref.cross(y_ax).normalized()
			var x_ax: Vector3 = y_ax.cross(z_ax).normalized()
			mi.transform = Transform3D(Basis(x_ax, y_ax, z_ax), gp.origin + seg * 0.5)
		else:
			mi.transform = gp

func launch_impact_hit(bone_name: String, from_pos: Vector3, speed: float, impulse_mag: float, stagger: float, knockout: bool, ball_radius: float, col: Color) -> void:
	var target_pos: Vector3 = ragdoll.get_bone_body_world_position(bone_name)
	var dir: Vector3 = (target_pos - from_pos).normalized()

	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = ball_radius
	sm.height = ball_radius * 2.0
	mi.mesh = sm
	mi.material_override = _make_mat(col, 0.25, 0.75)
	add_child(mi)
	mi.global_position = from_pos

	_projectiles.append({
		"node": mi,
		"vel": dir * speed,
		"target_bone": bone_name,
		"impulse": dir * impulse_mag,
		"stagger": stagger,
		"knockout": knockout,
		"radius": ball_radius,
		"hit": false,
		"age": 0.0
	})

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				launch_impact_hit("UpperArmR", Vector3(2.4, 1.45, 1.3), 13.5, 58.0, 0.70, false, 0.13, Color(0.95, 0.25, 0.20))
			KEY_2:
				launch_impact_hit("Spine", Vector3(-2.3, 1.45, 1.4), 14.0, 75.0, 0.78, false, 0.14, Color(0.98, 0.55, 0.16))
			KEY_3:
				launch_impact_hit("Spine", Vector3(0.3, 1.25, 2.7), 16.0, 210.0, 1.0, true, 0.21, Color(0.18, 0.20, 0.24))
			KEY_G:
				ragdoll.zero_gravity = not ragdoll.zero_gravity
				ragdoll.enable_standing_balance = not ragdoll.zero_gravity
			KEY_R:
				_reset_scene()

func _reset_scene() -> void:
	for p in _projectiles:
		if is_instance_valid(p["node"]):
			p["node"].queue_free()
	_projectiles.clear()
	ragdoll.zero_gravity = false
	ragdoll.enable_standing_balance = true
	ragdoll.reset_pose()

func _physics_process(delta: float) -> void:
	_time += delta
	# Subtle alive idle breathing on the animated Spine/Arms while standing active
	var b_spine: int = skel.find_bone("Spine")
	if b_spine >= 0:
		skel.set_bone_pose_rotation(b_spine, Quaternion(Vector3.RIGHT, sin(_time * 2.2) * 0.035))

	# Step flying impact projectiles & trigger crisp biomechanical hit reactions on contact!
	for i in range(_projectiles.size() - 1, -1, -1):
		var p: Dictionary = _projectiles[i]
		p["age"] += delta
		var node: MeshInstance3D = p["node"]
		if not is_instance_valid(node) or p["age"] > 4.5:
			if is_instance_valid(node):
				node.queue_free()
			_projectiles.remove_at(i)
			continue

		if p["hit"]:
			p["vel"].y -= 9.81 * delta
		node.global_position += p["vel"] * delta
		if node.global_position.y < p["radius"]:
			node.global_position.y = p["radius"]
			p["vel"].y = absf(p["vel"].y) * 0.45
			p["vel"].x *= 0.82
			p["vel"].z *= 0.82

		if not p["hit"]:
			var limb_pos: Vector3 = ragdoll.get_bone_body_world_position(p["target_bone"])
			if node.global_position.distance_to(limb_pos) < (p["radius"] + 0.18):
				p["hit"] = true
				ragdoll.apply_hit_reaction(p["target_bone"], p["impulse"], p["stagger"], p["knockout"])
				# Realistic ricochet bounce off the mannequin!
				var away: Vector3 = (node.global_position - limb_pos).normalized()
				p["vel"] = away * 3.8 + Vector3(0.0, 2.2, 0.0)

func _process(_delta: float) -> void:
	var rs: Dictionary = ragdoll.get_stats()
	var state_str := "KNOCKED OUT (Passive Neutral Tendons)" if bool(rs.get("knocked_out", false)) else (
		"0G NEUTRAL POSTURE" if bool(rs.get("zero_gravity", false)) else "ACTIVE STANDING BALANCE"
	)
	stats_label.text = (
		"State: %s  |  Effective Muscle: %.0f%%\n" % [state_str, float(rs.get("effective_active", 0.0)) * 100.0]
		+ "Bodies: %d  |  Joints: %d  |  XPBD-RB Step: %.3f ms" % [
			int(rs.get("bodies", 0)), int(rs.get("joints", 0)), float(rs.get("total_ms", 0.0))
		]
	)
