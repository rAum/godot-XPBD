extends Node3D
# Interactive + Self-Playing Showcase of PR #4 Upgrades:
#   LEFT:   Watertight Concave/Convex Mesh Slicing + 4 Triplanar Procedural Cap Modes (Flesh/Bone, Wood, Stone, Metal)
#   CENTER: Active Ragdoll Blade Dismemberment (Arm sever -> Fatal Neck Cut -> Wobble-Settle Sleep)
#   RIGHT:  GPU Compute Cloth (Self-Collision, Ellipsoid Collider Fade, Pin Strength, Motion Carry, GPU Tearing & Radial Impulse)

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var info: Label = $HUD/InfoLabel

var _stage_root: Node3D
var _ragdoll: XPBDRagdoll3D
var _skel: Skeleton3D
var _cloth: XPBDCloth3D
var _ellipsoid_cs: CollisionShape3D
var _ellipsoid_vis: MeshInstance3D

var _sliced_pairs: Array = [] # [{pos_node, neg_node, vel, sep}]
var _t: float = 0.0
var _auto_step: int = 0
var _status_line: String = "Auto-demo running... Press 1-6 to trigger manually, R to reset."
var _pin_loose: bool = false

func _ready() -> void:
	_build_floor()
	_reset_all()

func _build_floor() -> void:
	var floor_mi := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(28.0, 28.0)
	floor_mi.mesh = pm
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(0.22, 0.24, 0.27)
	fmat.roughness = 0.85
	floor_mi.material_override = fmat
	add_child(floor_mi)

func _reset_all() -> void:
	if _stage_root != null:
		_stage_root.queue_free()
	_sliced_pairs.clear()
	world.clear_colliders()
	world.add_plane_collider(Vector3.UP, 0.0, 0.7)

	_stage_root = Node3D.new()
	world.add_child(_stage_root)
	_t = 0.0
	_auto_step = 0
	_pin_loose = false

	_build_ragdoll_stage()
	_build_slicing_stage()
	_build_cloth_stage()
	_status_line = "Reset! Auto-sequence: [1] Slice 4 Triplanar Caps -> [2] Sever Arm -> [3] Neck Cut -> [4] GPU Cloth Tear -> [5] Impulse"

func _build_ragdoll_stage() -> void:
	_skel = Skeleton3D.new()
	_skel.position = Vector3(0.0, 0.0, 0.0)
	var bones := [
		["Hips", -1, Vector3(0.0, 0.90, 0.0)],
		["Spine", 0, Vector3(0.0, 0.22, 0.0)],
		["Chest", 1, Vector3(0.0, 0.26, 0.0)],
		["Neck", 2, Vector3(0.0, 0.18, 0.0)],
		["Head", 3, Vector3(0.0, 0.16, 0.0)],
		["LeftUpperArm", 2, Vector3(-0.24, 0.14, 0.0)],
		["LeftLowerArm", 5, Vector3(-0.28, -0.04, 0.0)],
		["RightUpperArm", 2, Vector3(0.24, 0.14, 0.0)],
		["RightLowerArm", 7, Vector3(0.28, -0.04, 0.0)],
		["LeftUpperLeg", 0, Vector3(-0.12, -0.08, 0.0)],
		["LeftLowerLeg", 9, Vector3(0.0, -0.40, 0.0)],
		["RightUpperLeg", 0, Vector3(0.12, -0.08, 0.0)],
		["RightLowerLeg", 11, Vector3(0.0, -0.40, 0.0)],
	]
	for b in bones:
		var idx: int = _skel.add_bone(b[0])
		if b[1] >= 0:
			_skel.set_bone_parent(idx, b[1])
		_skel.set_bone_rest(idx, Transform3D(Basis.IDENTITY, b[2]))
	_skel.reset_bone_poses()
	_stage_root.add_child(_skel)

	_ragdoll = XPBDRagdoll3D.new()
	_ragdoll.total_body_mass = 80.0
	_ragdoll.active_strength = 0.78
	_ragdoll.enable_standing_balance = true
	_ragdoll.balance_height = 0.90
	_ragdoll.tip_length = 0.36
	_ragdoll.render_capsules = true
	_ragdoll.connect("limb_severed", Callable(self, "_on_limb_severed"))
	_skel.add_child(_ragdoll)
	_ragdoll.rebuild_ragdoll()

func _on_limb_severed(bone_name: String, pos: Vector3, _nrm: Vector3) -> void:
	_status_line = "LIMB SEVERED: %s at (%.2f, %.2f, %.2f) | knocked_out=%s" % [
		bone_name, pos.x, pos.y, pos.z, str(_ragdoll.is_knocked_out())
	]

func _build_slicing_stage() -> void:
	# 4 specimens showcasing the 4 triplanar procedural cut-cap modes:
	# 0=Organic Flesh/Bone, 1=Wood Rings, 2=Stone Concrete, 3=Sheared Metal
	var specs := [
		["Flesh/Bone", 0, Color(0.75, 0.58, 0.48), Vector3(-3.2, 2.2, 0.0)],
		["Wood Rings", 1, Color(0.45, 0.28, 0.14), Vector3(-3.2, 1.0, 0.0)],
		["Stone",      2, Color(0.55, 0.56, 0.58), Vector3(-1.9, 2.2, 0.0)],
		["Metal",      3, Color(0.42, 0.48, 0.54), Vector3(-1.9, 1.0, 0.0)],
	]
	for s in specs:
		var holder := Node3D.new()
		holder.position = s[3]
		_stage_root.add_child(holder)

		var mi := MeshInstance3D.new()
		var cyl := CylinderMesh.new()
		cyl.top_radius = 0.26
		cyl.bottom_radius = 0.28
		cyl.height = 0.72
		cyl.radial_segments = 20
		mi.mesh = cyl
		var ext_mat := StandardMaterial3D.new()
		ext_mat.albedo_color = s[2]
		ext_mat.roughness = 0.55 if s[1] != 3 else 0.25
		ext_mat.metallic = 0.85 if s[1] == 3 else 0.0
		mi.material_override = ext_mat
		holder.add_child(mi)
		_sliced_pairs.append({
			"holder": holder, "orig": mi, "mode": s[1], "sliced": false,
			"pos_n": null, "neg_n": null, "cut_n": Vector3.UP, "sep": 0.0
		})

func _trigger_slice_specimens() -> void:
	for entry in _sliced_pairs:
		if entry["sliced"]:
			continue
		var mi: MeshInstance3D = entry["orig"]
		var c: Vector3 = mi.global_position
		# Angled cut whose normal faces upward & slightly toward the camera so both solid caps are clearly visible!
		var res: Dictionary = _ragdoll.slice_mesh_at_cut(
			mi,
			c + Vector3(-0.6, 0.08, -0.6),
			c + Vector3(0.6, -0.08, -0.6),
			Vector3(0.0, 0.0, 1.2),
			null,
			entry["mode"]
		)
		if res.get("did_slice", false):
			mi.visible = false
			var pos_mi := MeshInstance3D.new()
			pos_mi.mesh = res["positive_mesh"]
			var neg_mi := MeshInstance3D.new()
			neg_mi.mesh = res["negative_mesh"]
			entry["holder"].add_child(pos_mi)
			entry["holder"].add_child(neg_mi)
			entry["pos_n"] = pos_mi
			entry["neg_n"] = neg_mi
			# Convert world cut normal into holder-local space so pos_n always moves along +cut_n and neg_n along -cut_n!
			var wn: Vector3 = res["cut_normal"]
			entry["cut_n"] = entry["holder"].global_transform.basis.inverse() * wn
			entry["sliced"] = true
	_status_line = "Watertight concave/convex slice complete! All 4 triplanar procedural caps exposed (zero holes)."

func _build_cloth_stage() -> void:
	_cloth = XPBDCloth3D.new()
	_cloth.position = Vector3(2.5, 2.5, 0.0)
	_cloth.backend = XPBDCloth3D.BACKEND_GPU_COMPUTE
	_cloth.cols = 40
	_cloth.rows = 40
	_cloth.cloth_size = Vector2(1.6, 1.8)
	_cloth.world_space_simulation = true
	_cloth.motion_carry = 0.85
	_cloth.pin_strength = 1.0
	world.wind = Vector3(0.8, 0.0, 1.4)
	var cmat := StandardMaterial3D.new()
	cmat.albedo_color = Color(0.68, 0.16, 0.14)
	cmat.roughness = 0.88
	cmat.metallic_specular = 0.12
	cmat.rim_enabled = true
	cmat.rim = 0.25
	cmat.rim_tint = 0.35
	_cloth.material = cmat
	_stage_root.add_child(_cloth)

	# Animated non-uniformly scaled SphereShape3D -> auto-synced as oriented ELLIPSOID with fading strength!
	var sb := StaticBody3D.new()
	_stage_root.add_child(sb)
	_ellipsoid_cs = CollisionShape3D.new()
	var sph := SphereShape3D.new()
	sph.radius = 1.0
	_ellipsoid_cs.shape = sph
	_ellipsoid_cs.scale = Vector3(0.42, 0.26, 0.30)
	_ellipsoid_cs.position = Vector3(2.5, 1.5, 0.55)
	_ellipsoid_cs.add_to_group("xpbd_collider")
	sb.add_child(_ellipsoid_cs)

	_ellipsoid_vis = MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 1.0
	sm.height = 2.0
	_ellipsoid_vis.mesh = sm
	var emat := StandardMaterial3D.new()
	emat.albedo_color = Color(0.24, 0.68, 0.88)
	emat.roughness = 0.3
	_ellipsoid_vis.material_override = emat
	_ellipsoid_cs.add_child(_ellipsoid_vis)

func _physics_process(delta: float) -> void:
	_t += delta

	# Rotate sliced specimens & separate halves cleanly along +/- cut_normal + tilt bottom half toward camera so the cut cap faces the viewer & sun!
	for entry in _sliced_pairs:
		entry["holder"].rotate_y(delta * 0.45)
		if entry["sliced"]:
			entry["sep"] = minf(0.18, entry["sep"] + delta * 0.28)
			var cn: Vector3 = entry["cut_n"].normalized()
			entry["pos_n"].position = cn * entry["sep"]
			entry["neg_n"].position = -cn * entry["sep"]
			# pos_n is the bottom half (cap faces UP / -cn); tilt +48 deg around X so its cut cross-section faces the camera!
			entry["pos_n"].rotation_degrees.x =  48.0 * (entry["sep"] / 0.18)
			entry["neg_n"].rotation_degrees.x = -25.0 * (entry["sep"] / 0.18)

	# Animate oriented ellipsoid collider + strength fade on the GPU cloth
	if _ellipsoid_cs != null and is_instance_valid(_ellipsoid_cs):
		var ep := Vector3(2.5 + sin(_t * 1.4) * 0.35, 1.45, sin(_t * 1.1) * 0.45)
		var eq := Quaternion(Vector3.UP, _t * 0.8) * Quaternion(Vector3.RIGHT, 0.35)
		var strength := 0.5 + 0.5 * sin(_t * 1.8)
		_ellipsoid_cs.position = ep
		_ellipsoid_cs.quaternion = eq
		world.set_shape_collider_strength(_ellipsoid_cs, strength)

	# Auto-play timeline
	if _auto_step == 0 and _t > 1.2:
		_auto_step = 1
		_trigger_slice_specimens()
	elif _auto_step == 1 and _t > 3.5:
		_auto_step = 2
		_ragdoll.sever_limb("RightUpperArm", Vector3(3.5, 1.5, 0.5))
	elif _auto_step == 2 and _t > 5.8:
		_auto_step = 3
		_ragdoll.sever_limb("Neck", Vector3(0.4, 2.5, 1.8))
	elif _auto_step == 3 and _t > 7.8:
		_auto_step = 4
		_cloth.tear_along_segment(Vector3(2.2, 1.85, 0.0), Vector3(2.85, 1.25, 0.0), 0.09)
		_status_line = "GPU Cloth diagonal slash torn (zero-stall async index pruning)!"
	elif _auto_step == 4 and _t > 9.5:
		_auto_step = 5
		_cloth.apply_impulse(Vector3(2.5, 1.5, 0.35), 1.2, 6.5)
		_status_line = "GPU Cloth radial impulse burst! Press 1-6 to test interactively or R to reset."

	info.text = (
		"PR #4 LIVE SHOWCASE — Watertight Cuts + Triplanar Caps | Ragdoll Dismemberment | GPU Cloth\n"
		+ "[1] Slice 4 Triplanar Caps  [2] Sever Arm  [3] Fatal Neck Cut  [4] GPU Cloth Tear  [5] GPU Impulse  [6] Toggle Pin Strength  [R] Reset\n"
		+ "Status: %s" % _status_line
	)

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				_trigger_slice_specimens()
			KEY_2:
				_ragdoll.sever_limb("RightUpperArm", Vector3(3.5, 1.5, 0.5))
			KEY_3:
				_ragdoll.sever_limb("Neck", Vector3(0.4, 2.5, 1.8))
			KEY_4:
				_cloth.tear_along_segment(Vector3(2.2, 1.85, 0.0), Vector3(2.85, 1.25, 0.0), 0.09)
				_status_line = "GPU Cloth torn along diagonal slash!"
			KEY_5:
				_cloth.apply_impulse(Vector3(2.5, 1.5, 0.35), 1.2, 7.0)
				_status_line = "GPU Cloth radial impulse fired!"
			KEY_6:
				_pin_loose = not _pin_loose
				_cloth.pin_strength = 0.25 if _pin_loose else 1.0
				_status_line = "GPU Cloth pin_strength = %.2f" % _cloth.pin_strength
			KEY_R:
				_reset_all()
