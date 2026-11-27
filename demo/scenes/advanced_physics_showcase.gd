extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var jiggle_root: Node3D = $XPBDWorld3D/JiggleRigRoot
@onready var plume_skel: Skeleton3D = $XPBDWorld3D/JiggleRigRoot/PlumeSkeleton
@onready var jiggle_mod: XPBDSkeletonJiggle3D = $XPBDWorld3D/JiggleRigRoot/PlumeSkeleton/XPBDSkeletonJiggle3D
@onready var pressure_ball: XPBDSoftBody3D = $XPBDWorld3D/PressureBall
@onready var nh_torus: XPBDSoftBody3D = $XPBDWorld3D/NeoHookeanCageTorus
@onready var rag_skel: Skeleton3D = $XPBDWorld3D/RagdollSkeleton
@onready var ragdoll: XPBDRagdoll3D = $XPBDWorld3D/RagdollSkeleton/XPBDRagdoll3D
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _time: float = 0.0
var _hanging: bool = false
var _plume_visuals: Array[MeshInstance3D] = []
var _plume_bone_indices: Array[int] = []

func _ready() -> void:
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.24, 0.26, 0.30)
	floor_mat.roughness = 0.88
	$Floor/FloorMesh.material_override = floor_mat

	var head_mat := StandardMaterial3D.new()
	head_mat.albedo_color = Color(0.30, 0.42, 0.62)
	head_mat.roughness = 0.35
	head_mat.metallic = 0.25
	$XPBDWorld3D/JiggleRigRoot/HeadColliderBody/HeadMesh.material_override = head_mat

	_build_jiggle_skeleton()
	_build_ragdoll_skeleton()

	world.scan_group_colliders(&"xpbd_collider")

func _build_jiggle_skeleton() -> void:
	var b_root: int = plume_skel.add_bone("HeadRoot")
	plume_skel.set_bone_rest(b_root, Transform3D.IDENTITY)

	# 5-bone flowing crest/ponytail chain arching up & back from helmet
	var prev: int = b_root
	for i in range(5):
		var b: int = plume_skel.add_bone("Plume_%d" % i)
		plume_skel.set_bone_parent(b, prev)
		var off := Vector3(0.0, 0.35, -0.05) if i == 0 else Vector3(0.0, 0.24, -0.14)
		plume_skel.set_bone_rest(b, Transform3D(Basis.IDENTITY, off))
		_plume_bone_indices.append(b)
		prev = b

	# Left & Right bouncy jiggle ears / antennae
	for side_idx in range(2):
		var s: float = -1.0 if side_idx == 0 else 1.0
		var prefix := "EarL" if side_idx == 0 else "EarR"
		var p_ear: int = b_root
		for j in range(3):
			var eb: int = plume_skel.add_bone("%s_%d" % [prefix, j])
			plume_skel.set_bone_parent(eb, p_ear)
			var off := Vector3(s * 0.28, 0.26, 0.0) if j == 0 else Vector3(s * 0.14, 0.22, 0.0)
			plume_skel.set_bone_rest(eb, Transform3D(Basis.IDENTITY, off))
			_plume_bone_indices.append(eb)
			p_ear = eb

	plume_skel.reset_bone_poses()

	# Visual capsules attached to each jiggle bone, updated via skeleton_updated (right AFTER SkeletonModifier3D runs!)
	var plume_mat := StandardMaterial3D.new()
	plume_mat.albedo_color = Color(0.95, 0.26, 0.34)
	plume_mat.roughness = 0.38
	for b_idx in _plume_bone_indices:
		var mi := MeshInstance3D.new()
		var cm := CapsuleMesh.new()
		cm.radius = 0.068
		cm.height = 0.32
		mi.mesh = cm
		mi.material_override = plume_mat
		plume_skel.add_child(mi)
		_plume_visuals.append(mi)

	plume_skel.skeleton_updated.connect(_sync_plume_visuals)
	jiggle_mod.rebuild_chains()
	_sync_plume_visuals()

func _sync_plume_visuals() -> void:
	for i in range(_plume_bone_indices.size()):
		var b_idx: int = _plume_bone_indices[i]
		var gp: Transform3D = plume_skel.get_bone_global_pose(b_idx)
		var children: PackedInt32Array = plume_skel.get_bone_children(b_idx)
		if not children.is_empty():
			var c_origin: Vector3 = plume_skel.get_bone_global_pose(children[0]).origin
			var seg: Vector3 = c_origin - gp.origin
			if seg.length_squared() > 0.0001:
				var y_axis: Vector3 = seg.normalized()
				var ref_x: Vector3 = Vector3.RIGHT if absf(y_axis.dot(Vector3.RIGHT)) < 0.9 else Vector3.FORWARD
				var z_axis: Vector3 = ref_x.cross(y_axis).normalized()
				var x_axis: Vector3 = y_axis.cross(z_axis).normalized()
				_plume_visuals[i].transform = Transform3D(Basis(x_axis, y_axis, z_axis), gp.origin + seg * 0.5)
				continue
		_plume_visuals[i].transform = gp * Transform3D(Basis.IDENTITY, Vector3(0.0, 0.14, 0.0))

func _build_ragdoll_skeleton() -> void:
	# 10-bone articulated humanoid rig (Pelvis -> Spine -> Head + Arms + Legs)
	var b_pelvis: int = rag_skel.add_bone("Pelvis")
	rag_skel.set_bone_rest(b_pelvis, Transform3D(Basis.IDENTITY, Vector3(0.0, 1.05, 0.0)))

	var b_spine: int = rag_skel.add_bone("Spine")
	rag_skel.set_bone_parent(b_spine, b_pelvis)
	rag_skel.set_bone_rest(b_spine, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.26, 0.0)))

	var b_head: int = rag_skel.add_bone("Head")
	rag_skel.set_bone_parent(b_head, b_spine)
	rag_skel.set_bone_rest(b_head, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.38, 0.0)))

	var b_arm_l: int = rag_skel.add_bone("UpperArmL")
	rag_skel.set_bone_parent(b_arm_l, b_spine)
	rag_skel.set_bone_rest(b_arm_l, Transform3D(Basis.IDENTITY, Vector3(-0.24, 0.30, 0.0)))

	var b_hand_l: int = rag_skel.add_bone("ForearmL")
	rag_skel.set_bone_parent(b_hand_l, b_arm_l)
	rag_skel.set_bone_rest(b_hand_l, Transform3D(Basis.IDENTITY, Vector3(-0.30, -0.08, 0.0)))

	var b_arm_r: int = rag_skel.add_bone("UpperArmR")
	rag_skel.set_bone_parent(b_arm_r, b_spine)
	rag_skel.set_bone_rest(b_arm_r, Transform3D(Basis.IDENTITY, Vector3(0.24, 0.30, 0.0)))

	var b_hand_r: int = rag_skel.add_bone("ForearmR")
	rag_skel.set_bone_parent(b_hand_r, b_arm_r)
	rag_skel.set_bone_rest(b_hand_r, Transform3D(Basis.IDENTITY, Vector3(0.30, -0.08, 0.0)))

	var b_thigh_l: int = rag_skel.add_bone("ThighL")
	rag_skel.set_bone_parent(b_thigh_l, b_pelvis)
	rag_skel.set_bone_rest(b_thigh_l, Transform3D(Basis.IDENTITY, Vector3(-0.14, -0.06, 0.0)))

	var b_shin_l: int = rag_skel.add_bone("ShinL")
	rag_skel.set_bone_parent(b_shin_l, b_thigh_l)
	rag_skel.set_bone_rest(b_shin_l, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))

	var b_thigh_r: int = rag_skel.add_bone("ThighR")
	rag_skel.set_bone_parent(b_thigh_r, b_pelvis)
	rag_skel.set_bone_rest(b_thigh_r, Transform3D(Basis.IDENTITY, Vector3(0.14, -0.06, 0.0)))

	var b_shin_r: int = rag_skel.add_bone("ShinR")
	rag_skel.set_bone_parent(b_shin_r, b_thigh_r)
	rag_skel.set_bone_rest(b_shin_r, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))

	rag_skel.reset_bone_poses()
	ragdoll.rebuild_ragdoll()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_P:
				_puncture_ball()
			KEY_B:
				_blast_all()
			KEY_G:
				ragdoll.zero_gravity = not ragdoll.zero_gravity
			KEY_L:
				ragdoll.active_strength = 0.0 if ragdoll.active_strength > 0.1 else 0.55
			KEY_H:
				_hanging = not _hanging
				if _hanging:
					ragdoll.pin_bone_to_world("ForearmL", Vector3(3.15, 2.55, 0.0), 0.0)
				else:
					ragdoll.unpin_bone("ForearmL")
			KEY_R:
				_reset_all()

func _puncture_ball() -> void:
	var p: Vector3 = Vector3(pressure_ball.global_position.x, 0.65, pressure_ball.global_position.z)
	pressure_ball.puncture_at(p, 0.35, 3.2)

func _blast_all() -> void:
	ragdoll.apply_blast(ragdoll.get_bone_body_world_position("Spine") + Vector3(-0.3, 0.0, 0.4), 2.5, 6.5)
	nh_torus.apply_impulse(nh_torus.global_position + Vector3(0.0, -0.4, 0.2), 1.5, 5.5)
	pressure_ball.apply_impulse(pressure_ball.global_position + Vector3(0.0, -0.4, 0.2), 1.5, 5.0)

func _reset_all() -> void:
	_hanging = false
	ragdoll.unpin_bone("ForearmL")
	pressure_ball.rebuild_softbody()
	nh_torus.rebuild_softbody()
	ragdoll.reset_pose()
	jiggle_mod.reset_chains()

func _process(delta: float) -> void:
	_time += delta

	# Animate the Jiggle Rig head bobbing & swaying briskly so secondary bones whip in juicy S-curves!
	jiggle_root.position = Vector3(-3.1 + sin(_time * 4.2) * 0.72, 1.55 + absf(sin(_time * 8.4)) * 0.22, cos(_time * 2.6) * 0.28)
	jiggle_root.rotation = Vector3(sin(_time * 3.0) * 0.18, sin(_time * 4.2) * 0.55, cos(_time * 4.2) * 0.26)

	var tel: Dictionary = world.get_telemetry()
	var js: Dictionary = jiggle_mod.get_stats()
	var ps: Dictionary = pressure_ball.get_stats()
	var ns: Dictionary = nh_torus.get_stats()
	var rs: Dictionary = ragdoll.get_stats()
	stats_label.text = (
		"FPS: %d  |  Total XPBD EMA: %.2f ms / %.1f ms\n" % [
			Engine.get_frames_per_second(), float(tel.get("ema_ms", 0.0)), float(tel.get("budget_ms", 3.5))
		]
		+ "Jiggle Bones: %d nodes (%.2f ms)  |  Pressure Ball: V=%.2f P=%.2fx (%.2f ms)\n" % [
			int(js.get("nodes", 0)), float(js.get("total_ms", 0.0)),
			float(ps.get("current_volume", 0.0)), float(ps.get("effective_pressure", 0.0)), float(ps.get("total_ms", 0.0))
		]
		+ "Neo-Hookean Cage Torus: %d tets (%.2f ms)  |  Ragdoll: %s, str=%.2f (%.2f ms)" % [
			int(ns.get("neohookean_tets", 0)), float(ns.get("total_ms", 0.0)),
			"0G Neutral" if bool(rs.get("zero_gravity", false)) else "1G Anatomical",
			float(rs.get("active_strength", 0.0)), float(rs.get("total_ms", 0.0))
		]
	)
