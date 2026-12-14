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
	var b_sample := clip.sample_track(&"sword.dir", 3.0, true)
	var b_sample_t := clip.sample_track_time(&"sword.dir", 3.0 / 30.0, true)
	if not b_sample.is_finite() or absf(b_sample.length() - 1.0) > 1e-4 or b_sample.distance_to(b_sample_t) > 1e-5:
		_fail("Invalid extra track sample (frame vs time): %s vs %s" % [b_sample, b_sample_t])
		return
	if clip.sample_root(3.0, true).distance_to(clip.sample_root_time(3.0 / 30.0, true)) > 1e-5:
		_fail("sample_root vs sample_root_time mismatch")
		return

	# 2. Rig setup (spec `capture`), aim-child rest_dir, layered solve, bulk read-back,
	#    frozen-bone regression, ground correction, freed-skeleton safety
	var skel := _make_test_skeleton()
	var rig := XPBDPoseRig.new()
	rig.capture(skel)
	if rig.get_bone_count() != 9:
		_fail("Expected 9 bones, got %d" % [rig.get_bone_count()])
		return
	if rig.write_epsilon != 0.0:
		_fail("Expected default write_epsilon == 0.0, got %f" % [rig.write_epsilon])
		return
	if rig.get_rest_dir(0).distance_to(Vector3.UP) > 1e-4:
		_fail("Aim-child rest_dir not captured on root: %s" % [rig.get_rest_dir(0)])
		return

	rig.set_rest_across(1, Vector3.RIGHT)
	rig.set_group(1, 0)
	rig.set_group(2, 0)
	rig.set_clip_weights_bulk(PackedFloat32Array([0.7]))
	rig.set_action_untwist(1, 0.3)

	var l0 := rig.add_leg(3, 4, 5, XPBDPoseRig.LEG_FRAME, Vector3.BACK)
	var l1 := rig.add_leg(6, 7, 8, XPBDPoseRig.LEG_ARC, Vector3.BACK)
	if l0 != 0 or l1 != 1 or rig.get_leg_count() != 2:
		_fail("Unexpected leg indices/count")
		return

	rig.bind_clip(clip)
	rig.action_weight = 0.5

	for step in range(20):
		var f := float(step) * 0.5
		rig.begin_frame()
		rig.root_offset = clip.sample_root(f, true)
		rig.turn(1, Quaternion(Vector3.UP, 0.2 * sin(f * 0.1)))
		rig.set_leg_target(0, Vector3(-0.1, 0.05, 0.1))
		rig.set_leg_target(1, Vector3(0.1, 0.05, -0.1))
		rig.sample_clip_layer(clip, f, true, 0.1, 1)
		rig.sample_action_layer(clip, f, 0.15)
		if step == 10:
			rig.body_handover()
			rig.leg_handover(0)
		rig.solve(1.0 / 60.0)

	# Regression test: external bone edit between solves must NOT freeze!
	var expected_rot: Quaternion = skel.get_bone_pose_rotation(2)
	skel.set_bone_pose_rotation(2, Quaternion(Vector3.UP, 1.0))
	rig.solve(1.0 / 60.0)
	if skel.get_bone_pose_rotation(2).angle_to(expected_rot) > 0.05:
		_fail("Bone 2 remained frozen after external edit!")
		return

	# Bulk read-back test (get_positions & get_rotations)
	var positions: PackedVector3Array = rig.get_positions()
	var rotations: PackedFloat32Array = rig.get_rotations()
	if positions.size() != 9 or rotations.size() != 36:
		_fail("Unexpected bulk read-back sizes: %d, %d" % [positions.size(), rotations.size()])
		return
	for i in range(9):
		if positions[i].distance_to(rig.get_pos(i)) > 1e-5:
			_fail("get_positions[%d] mismatch" % [i])
			return
		var q_bulk := Quaternion(rotations[i * 4], rotations[i * 4 + 1], rotations[i * 4 + 2], rotations[i * 4 + 3])
		var q_one := rig.get_rot(i)
		if (q_bulk - q_one).length() > 1e-6:
			_fail("get_rotations[%d] mismatch: %s vs %s" % [i, q_bulk, q_one])
			return

	# set_pos / set_rot / write_bone test
	var custom_rot := Quaternion(Vector3.RIGHT, 0.4)
	rig.set_rot(2, custom_rot)
	rig.write_bone(2)
	if rig.get_rot(2).angle_to(custom_rot) > 1e-5:
		_fail("set_rot / get_rot mismatch")
		return

	# set_action_prev / set_action_prev_bulk + clear_action / clear_action_layer
	rig.set_action_prev(1, Quaternion(Vector3.UP, 0.25))
	rig.set_action_prev_bulk(PackedInt32Array([1, 2]), [Quaternion(Vector3.UP, 0.3), Quaternion(Vector3.RIGHT, 0.2)])
	rig.push_action_prev()
	rig.clear_action_layer()
	rig.clear_action(1)
	rig.clear_action_layer(true)
	rig.clear_action_prev()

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
