extends SceneTree
# Headless smoke test for XPBDRagdoll3D dismemberment (apply_cut, sever_limb, per-limb active
# strength, limb_severed signal) and watertight slice_mesh_at_cut with triplanar cap shader.
# Run from repo root:
#   godot --headless --path demo -s tests/ragdoll_cut_smoke.gd

var _passed := 0
var _failed := 0
var _severed_signals := 0

func _check(cond: bool, msg: String) -> void:
	if cond:
		_passed += 1
	else:
		_failed += 1
		printerr("[FAIL] ", msg)

func _on_limb_severed(_bone_name: String, _pos: Vector3, _nrm: Vector3) -> void:
	_severed_signals += 1

func _initialize() -> void:
	call_deferred("_run_all")

func _run_all() -> void:
	var runner := Node.new()
	root.add_child(runner)
	_run_checks(runner)
	print("ragdoll_cut_smoke: %d passed, %d failed" % [_passed, _failed])
	quit(0 if _failed == 0 else 1)

func _run_checks(parent: Node) -> void:
	var skel := Skeleton3D.new()
	skel.add_bone("Hips")
	skel.set_bone_rest(0, Transform3D(Basis.IDENTITY, Vector3(0.0, 1.0, 0.0)))
	skel.add_bone("Chest")
	skel.set_bone_parent(1, 0)
	skel.set_bone_rest(1, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.35, 0.0)))
	skel.add_bone("Head")
	skel.set_bone_parent(2, 1)
	skel.set_bone_rest(2, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.35, 0.0)))
	skel.add_bone("RightArm")
	skel.set_bone_parent(3, 1)
	skel.set_bone_rest(3, Transform3D(Basis.IDENTITY, Vector3(0.35, 0.05, 0.0)))
	skel.reset_bone_poses()
	parent.add_child(skel)

	var rag: Node = ClassDB.instantiate("XPBDRagdoll3D")
	_check(rag != null, "XPBDRagdoll3D instantiates")
	if rag == null:
		return
	rag.connect("limb_severed", Callable(self, "_on_limb_severed"))
	skel.add_child(rag)
	rag.call("rebuild_ragdoll")

	rag.call("set_limb_active_strength", "RightArm", 0.2)
	var ok_sever: bool = rag.call("sever_limb", "RightArm", Vector3(2.0, 1.0, 0.0))
	_check(ok_sever, "sever_limb('RightArm') succeeds")
	_check(bool(rag.call("is_limb_severed", "RightArm")), "RightArm reported as severed")
	_check(_severed_signals == 1, "limb_severed signal emitted")
	rag.call("reset_pose")
	_check(not bool(rag.call("is_limb_severed", "RightArm")), "reset_pose restores severed limb intact")

	# Watertight mesh slicing on a BoxMesh with triplanar cap shader
	var mi := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(1.0, 2.0, 1.0)
	mi.mesh = bm
	parent.add_child(mi)

	var res: Dictionary = rag.call(
		"slice_mesh_at_cut",
		mi,
		Vector3(-1.0, 0.2, -1.0),
		Vector3(1.0, 0.2, -1.0),
		Vector3(0.0, 0.0, 2.0),
		null,
		0
	)
	_check(bool(res.get("did_slice", false)), "slice_mesh_at_cut slices BoxMesh")
	var pos_mesh: ArrayMesh = res.get("positive_mesh")
	var neg_mesh: ArrayMesh = res.get("negative_mesh")
	_check(pos_mesh != null and pos_mesh.get_surface_count() == 2, "positive_mesh has exterior + cap surfaces")
	_check(neg_mesh != null and neg_mesh.get_surface_count() == 2, "negative_mesh has exterior + cap surfaces")
	var pos_v: float = float(res.get("pos_volume", 0.0))
	var neg_v: float = float(res.get("neg_volume", 0.0))
	_check(absf((pos_v + neg_v) - 2.0) < 0.05, "sliced volumes conserve BoxMesh volume (%.3f + %.3f)" % [pos_v, neg_v])
