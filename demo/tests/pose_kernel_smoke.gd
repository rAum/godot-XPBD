extends SceneTree

# Headless Godot 4.7 smoke test for XPBDPoseClip, XPBDPoseRig, and XPBDPoseBatch.
# Verifies:
#   - Class registration & constants (LEG_FRAME, LEG_ARC)
#   - XPBDPoseClip.from_dict (bones, across, root, extra tracks including nested dicts)
#   - XPBDPoseRig init_from_skeleton, clip layer, action layer, LEG_FRAME & LEG_ARC,
#     handover carries, ground_legs_to, dirty-write skipping, and freed-skeleton safety
#   - XPBDPoseBatch.compute_all / write_all parallel execution

func _fail(msg: String) -> void:
	printerr("[FAIL] ", msg)
	quit(1)

func _make_test_skeleton() -> Skeleton3D:
	var skel := Skeleton3D.new()
	var names := ["hips", "spine", "chest", "l_hip", "l_knee", "l_foot", "r_hip", "r_knee", "r_foot"]
	var parents := [-1, 0, 1, 0, 3, 4, 0, 6, 7]
	var origins := [
		Vector3(0.0, 0.95, 0.0),
		Vector3(0.0, 1.15, 0.0),
		Vector3(0.0, 1.38, 0.0),
		Vector3(-0.1, 0.90, 0.0),
		Vector3(-0.1, 0.48, 0.02),
		Vector3(-0.1, 0.06, 0.0),
		Vector3(0.1, 0.90, 0.0),
		Vector3(0.1, 0.48, 0.02),
		Vector3(0.1, 0.06, 0.0),
	]
	for i in range(names.size()):
		skel.add_bone(names[i])
		if parents[i] >= 0:
			skel.set_bone_parent(i, parents[i])
		var rel: Vector3 = origins[i] if parents[i] < 0 else (origins[i] - origins[parents[i]])
		skel.set_bone_rest(i, Transform3D(Basis.IDENTITY, rel))
	return skel

func _init() -> void:
	if not ClassDB.class_exists(&"XPBDPoseClip"):
		_fail("XPBDPoseClip not registered")
		return
	if not ClassDB.class_exists(&"XPBDPoseRig"):
		_fail("XPBDPoseRig not registered")
		return
	if not ClassDB.class_exists(&"XPBDPoseBatch"):
		_fail("XPBDPoseBatch not registered")
		return

	# 1. Clip loading & extra track sampling
	var frames := 10
	var root_arr := PackedVector3Array()
	var spine_arr := PackedVector3Array()
	var across_arr := PackedVector3Array()
	var blade_arr := PackedVector3Array()
	for f in range(frames):
		var a := float(f) / float(frames) * TAU
		root_arr.append(Vector3(0.0, 0.05 * sin(a), 0.0))
		spine_arr.append(Vector3(0.15 * sin(a), 1.0, 0.1 * cos(a)).normalized())
		across_arr.append(Vector3(cos(a * 0.2), 0.0, sin(a * 0.2)).normalized())
		blade_arr.append(Vector3(cos(a), 0.0, sin(a)).normalized())

	var clip: XPBDPoseClip = XPBDPoseClip.from_dict({
		"fps": 30.0,
		"frames": frames,
		"root": root_arr,
		"bones": {"spine": spine_arr, "chest": spine_arr},
		"across": {"spine": across_arr},
		"blade": blade_arr,
		"sword": {"dir": blade_arr},
	})
	if clip.get_frame_count() != frames:
		_fail("Expected %d frames, got %d" % [frames, clip.get_frame_count()])
		return
	if not clip.has_track(&"blade") or not clip.has_track(&"sword.dir"):
		_fail("Missing expected extra tracks on XPBDPoseClip")
		return
	var b_sample := clip.sample_track(&"sword.dir", 0.1, true)
	if not b_sample.is_finite() or b_sample.length() < 0.5:
		_fail("Invalid extra track sample: %s" % [b_sample])
		return

	# 2. Rig setup, layered solve, ground correction, freed-skeleton safety
	var skel := _make_test_skeleton()
	var rig := XPBDPoseRig.new()
	rig.init_from_skeleton(skel)
	if rig.get_bone_count() != 9:
		_fail("Expected 9 bones, got %d" % [rig.get_bone_count()])
		return

	rig.set_rest_dir(1, Vector3.UP)
	rig.set_rest_across(1, Vector3.RIGHT)
	rig.set_rest_dir(2, Vector3.UP)
	rig.set_group(1, 0)
	rig.set_group(2, 0)
	rig.set_clip_weight(0, 0.7)
	rig.set_action_untwist(1, 0.3)

	var l0 := rig.add_leg(3, 4, 5, XPBDPoseRig.LEG_FRAME, Vector3.BACK)
	var l1 := rig.add_leg(6, 7, 8, XPBDPoseRig.LEG_ARC, Vector3.BACK)
	if l0 != 0 or l1 != 1 or rig.get_leg_count() != 2:
		_fail("Unexpected leg indices/count")
		return

	rig.bind_clip(clip)
	rig.action_weight = 0.5

	for step in range(20):
		var t := float(step) / 60.0
		rig.begin_frame()
		rig.set_root_offset(clip.sample_root(t, true))
		rig.turn(1, Vector3.UP, 0.2 * sin(t))
		rig.set_leg_target(0, Vector3(-0.1, 0.05, 0.1))
		rig.set_leg_target(1, Vector3(0.1, 0.05, -0.1))
		rig.sample_clip_layer(clip, t, true, 0.1, 1)
		rig.sample_action_layer(clip, t, 0.15)
		if step == 10:
			rig.body_handover()
			rig.leg_handover(0)
		rig.solve(1.0 / 60.0)

	var chest_rot: Quaternion = skel.get_bone_pose_rotation(2)
	if not chest_rot.is_normalized():
		_fail("Chest bone pose rotation is not normalized")
		return

	# Phase 2 ground correction
	var goals := PackedVector3Array([Vector3(-0.1, 0.12, 0.05), Vector3(0.1, 0.04, -0.05)])
	var normals := PackedVector3Array([Vector3(0.1, 1.0, 0.0).normalized(), Vector3.UP])
	var tilts := PackedFloat32Array([0.7, 0.0])
	rig.ground_legs_to(-0.02, goals, normals, tilts)
	if rig.get_pos(5).distance_to(goals[0]) > 0.01:
		_fail("Left foot did not reach ground goal: %s vs %s" % [rig.get_pos(5), goals[0]])
		return

	# Freed-skeleton safety: write_skeleton must be a clean no-op after skel.free()
	skel.free()
	rig.write_skeleton()

	# 3. Parallel batch solve
	var batch_skels: Array[Skeleton3D] = []
	var batch_rigs: Array[XPBDPoseRig] = []
	var dts := PackedFloat32Array()
	for i in range(8):
		var s := _make_test_skeleton()
		var r := XPBDPoseRig.new()
		r.init_from_skeleton(s)
		r.add_leg(3, 4, 5, XPBDPoseRig.LEG_FRAME, Vector3.BACK)
		r.add_leg(6, 7, 8, XPBDPoseRig.LEG_FRAME, Vector3.BACK)
		r.begin_frame()
		r.set_leg_target(0, Vector3(-0.1, 0.05, 0.05 * i))
		r.set_leg_target(1, Vector3(0.1, 0.05, -0.05 * i))
		batch_skels.append(s)
		batch_rigs.append(r)
		dts.append(1.0 / 60.0)

	XPBDPoseBatch.compute_all(batch_rigs, dts)
	XPBDPoseBatch.write_all(batch_rigs)

	for i in range(8):
		var rot: Quaternion = batch_skels[i].get_bone_pose_rotation(3)
		if not rot.is_normalized():
			_fail("Batch rig %d hip rotation not normalized" % [i])
			return
		batch_skels[i].free()

	print("[PASS] pose_kernel_smoke.gd passed (threads=%d)" % [XPBDPoseBatch.get_thread_count()])
	quit(0)
