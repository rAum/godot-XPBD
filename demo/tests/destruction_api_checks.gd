extends Node

var _fails := 0
var _checks := 0
var _released: Array = []   # [chunk_ids, island_id]
var _slept: Array = []      # [island_id, chunk_ids]
var _removed: Array = []    # chunk ids

func check(cond: bool, what: String) -> void:
	_checks += 1
	if not cond:
		_fails += 1
		printerr("[FAIL] ", what)

func frames(n: int) -> void:
	for i in n:
		await get_tree().physics_frame

func make_structure(world: Node, xf: Transform3D) -> XPBDDestructibleStructure3D:
	var s := XPBDDestructibleStructure3D.new()
	s.preset = XPBDDestructibleStructure3D.PRESET_CUSTOM
	s.auto_detect_ground_y = false
	s.ground_y = 0.0
	s.transform = xf
	world.add_child(s)
	return s

func build_post(s: XPBDDestructibleStructure3D, n: int) -> void:
	for i in n:
		s.add_chunk(Vector3(0, 0.25 + 0.5 * i, 0), Vector3(0.15, 0.25, 0.15), XPBDDestructibleStructure3D.MAT_WOOD, 0, i == 0)
	s.build_bonds_auto(0.06)

func hook(s: XPBDDestructibleStructure3D) -> void:
	_released.clear(); _slept.clear(); _removed.clear()
	s.chunks_released.connect(func(ids, island): _released.append([Array(ids), island]))
	s.island_slept.connect(func(island, ids): _slept.append([island, Array(ids)]))
	s.chunk_removed.connect(func(id): _removed.append(id))

func _ready() -> void:
	var world := XPBDWorld3D.new()
	add_child(world)
	await frames(2)
	await test_state_cut_signals(world)
	await test_release_destroy(world)
	await test_rotated_convex_manual_bonds(world)
	await test_near_coplanar_hull(world)
	await test_properties_and_save_state(world)
	await test_split_chunks(world)
	await test_building_perf(world)
	print("%d checks, %d failed" % [_checks, _fails])
	print("DESTRUCTION API SMOKE: ", "PASSED" if _fails == 0 else "FAILED")
	get_tree().quit(1 if _fails > 0 else 0)

func test_state_cut_signals(world: Node) -> void:
	# Structure moved and turned 90 degrees so local/world conversion mistakes show up
	var xf := Transform3D(Basis(Vector3.UP, PI / 2), Vector3(5, 0, 3))
	var s := make_structure(world, xf)
	build_post(s, 5)
	hook(s)
	await frames(2)
	check(s.get_chunk_count() == 5, "chunk count 5, got %d" % s.get_chunk_count())
	var states := s.get_chunk_states()
	check(states.size() == 5, "states size")
	for i in 5:
		check(s.get_chunk_state(i) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "chunk %d static before cut" % i)
		check(s.get_chunk_island(i) == -1, "chunk %d no island before cut" % i)
	var local := s.get_chunk_transforms(false)
	var worldt := s.get_chunk_transforms(true)
	check(local.size() == 5 and worldt.size() == 5, "transform array sizes")
	check(local[2].origin.distance_to(Vector3(0, 1.25, 0)) < 0.01, "local transform of chunk 2: %s" % local[2].origin)
	check(worldt[2].origin.distance_to(xf * Vector3(0, 1.25, 0)) < 0.01, "world transform of chunk 2: %s" % worldt[2].origin)
	check(s.get_chunk_transform(2, true).origin.distance_to(worldt[2].origin) < 0.001, "single transform matches array")

	# World-space blade through the joint between chunks 2 and 3 (y = 1.5), pushing along world +X
	var c := xf * Vector3(0, 1.5, 0)
	var miss: int = s.apply_cut(c + Vector3(-0.5, 2.0, -0.5), c + Vector3(-0.5, 2.0, 0.5), Vector3(1, 0, 0))
	check(miss == 0, "cut above the post hits nothing, got %d" % miss)
	var cut: int = s.apply_cut(c + Vector3(-0.5, 0, -0.5), c + Vector3(-0.5, 0, 0.5), Vector3(1, 0, 0), 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 1.0)
	check(cut == 1, "cut severs exactly one bond, got %d" % cut)
	await frames(3)
	check(_released.size() == 1, "one chunks_released, got %d" % _released.size())
	if _released.size() > 0:
		var ids: Array = _released[0][0]
		ids.sort()
		check(ids == [3, 4], "released ids [3,4], got %s" % str(ids))
		check(_released[0][1] == s.get_chunk_island(3), "signal island id matches get_chunk_island")
	check(s.get_chunk_state(3) == XPBDDestructibleStructure3D.CHUNK_STATE_FALLING, "chunk 3 falling")
	check(s.get_chunk_state(2) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "chunk 2 still static")
	var slept_frame := -1
	for f in 900:
		await get_tree().physics_frame
		if s.get_chunk_state(3) == XPBDDestructibleStructure3D.CHUNK_STATE_SLEEPING and s.get_chunk_state(4) == XPBDDestructibleStructure3D.CHUNK_STATE_SLEEPING:
			slept_frame = f
			break
	check(slept_frame >= 0, "cut-off top settles and sleeps")
	await frames(2)
	var slept_ids: Array = []
	for e in _slept:
		slept_ids.append_array(e[1])
	check(slept_ids.has(3) and slept_ids.has(4), "island_slept carried chunks 3 and 4, got %s" % str(slept_ids))
	var top := s.get_chunk_transform(4, true).origin
	check(top.y < 1.0, "top chunk came down, y=%.2f" % top.y)
	check(top.x > c.x - 0.2, "top chunk pushed toward world +X, x=%.2f (post at %.2f)" % [top.x, c.x])
	print("[PASS] state/cut/signals (sleep after %d frames)" % slept_frame)
	s.queue_free()
	await frames(2)

func test_release_destroy(world: Node) -> void:
	var xf := Transform3D(Basis(Vector3.UP, PI / 2), Vector3(-4, 0, 2))
	var s := make_structure(world, xf)
	build_post(s, 5)
	hook(s)
	await frames(2)
	# Top chunk thrown along world +X: must travel in world +X although the node is rotated
	var before := s.get_chunk_transform(4, true).origin
	check(s.release_chunk(4, Vector3(3, 1, 0)), "release_chunk returns true")
	check(not s.release_chunk(99, Vector3.ZERO), "release_chunk rejects a bad id")
	await frames(20)
	var after := s.get_chunk_transform(4, true).origin
	check(after.x - before.x > 0.5 and abs(after.z - before.z) < 0.2, "released chunk flies along world +X: %s -> %s" % [before, after])
	check(_released.size() == 1 and Array(_released[0][0]) == [4], "chunks_released for chunk 4")

	check(s.destroy_chunk(1, false), "destroy_chunk returns true")
	check(not s.destroy_chunk(1, false), "destroying twice returns false")
	await frames(3)
	check(_removed == [1], "chunk_removed(1), got %s" % str(_removed))
	check(s.get_chunk_state(1) == XPBDDestructibleStructure3D.CHUNK_STATE_DESTROYED, "chunk 1 destroyed")
	check(s.get_chunk_state(0) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "base still static")
	check(s.get_chunk_state(2) != XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "chunks above the gap fall")
	print("[PASS] release/destroy")
	s.queue_free()
	await frames(2)

func test_rotated_convex_manual_bonds(world: Node) -> void:
	var s := make_structure(world, Transform3D(Basis(), Vector3(0, 0, -6)))
	var tilt := Quaternion(Vector3.BACK, PI / 4)
	var base: int = s.add_chunk(Vector3(0, 0.25, 0), Vector3(0.25, 0.25, 0.25), XPBDDestructibleStructure3D.MAT_STONE, 0, true)
	var rafter: int = s.add_chunk(Vector3(3, 2, 0), Vector3(1.0, 0.05, 0.1), XPBDDestructibleStructure3D.MAT_TIMBER_LOG, 0, false, -1, tilt)
	# Hanging block 1 m to the side of the base: only a manual bond can hold it
	var hung: int = s.add_chunk(Vector3(1.5, 0.75, 0), Vector3(0.2, 0.2, 0.2), XPBDDestructibleStructure3D.MAT_STONE)
	var loose: int = s.add_chunk(Vector3(-1.5, 0.75, 0), Vector3(0.2, 0.2, 0.2), XPBDDestructibleStructure3D.MAT_STONE)
	var rim := PackedVector3Array()
	for k in 24:
		var a := TAU * k / 24.0
		rim.append(Vector3(6 + 0.4 * cos(a), 0.4 + 0.4 * sin(a), -0.08))
		rim.append(Vector3(6 + 0.4 * cos(a), 0.4 + 0.4 * sin(a), 0.08))
	var wheel: int = s.add_convex_chunk(rim, XPBDDestructibleStructure3D.MAT_WOOD)
	var flat: int = s.add_convex_chunk(PackedVector3Array([Vector3(0, 5, 0), Vector3(1, 5, 0), Vector3(0, 6, 0), Vector3(1, 6, 0)]), XPBDDestructibleStructure3D.MAT_WOOD)
	check(base == 0 and rafter == 1 and hung == 2 and loose == 3, "sequential chunk ids")
	check(wheel == 4, "convex chunk id, got %d" % wheel)
	check(flat == -1, "flat point set rejected, got %d" % flat)
	check(s.add_bond(base, hung, Vector3(0.75, 0.5, 0), 0.25, 1.0) >= 0, "manual bond returns its index")
	check(s.add_bond(base, 77, Vector3.ZERO) == -1, "manual bond to a bad id rejected")
	s.commit_chunks()
	hook(s)
	var rt := s.get_chunk_transform(rafter, false)
	check(rt.basis.get_rotation_quaternion().angle_to(tilt) < 0.01, "rafter keeps its rotation")
	check(rt.origin.distance_to(Vector3(3, 2, 0)) < 0.01, "rafter position")
	check(s.get_chunk_transform(wheel, false).origin.distance_to(Vector3(6, 0.4, 0)) < 0.02, "wheel centred on its hull: %s" % s.get_chunk_transform(wheel, false).origin)
	await frames(30)
	check(s.get_chunk_state(hung) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "manually bonded block hangs")
	check(s.get_chunk_state(loose) != XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "unbonded block falls")
	check(s.get_chunk_state(rafter) != XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "unsupported rafter falls")
	# The wheel rolls when pushed with no rolling resistance
	s.rolling_resistance = 0.0
	s.release_chunk(wheel, Vector3(3, 0, 0))
	await frames(120)
	var wx := s.get_chunk_transform(wheel, false).origin.x
	check(wx > 6.0 + 1.0, "wheel rolled away, x=%.2f" % wx)
	print("[PASS] rotated/convex/manual bonds (wheel x=%.2f)" % wx)
	s.queue_free()
	await frames(2)

# A baked mesh piece (69 points on a 0.5 mm grid, many near-coplanar) that sent the incremental hull
# builder into a non-manifold blow-up: the triangle count doubled per point and add_convex_chunk spun forever.
const HIVE_CENTRE := Vector3(0.0258, 0.9681, -0.0033)
const HIVE_POINTS := [
	-0.009, 0.2215, 0.013, -0.0105, 0.221, 0.017, -0.0115, 0.2215, 0.011, -0.206, 0.0195, -0.126,
	0.2045, 0.0255, -0.0425, -0.1105, 0.038, 0.191, -0.02, 0.027, -0.2305, 0.332, -0.1895, 0.251,
	-0.254, 0.019, 0.014, 0.282, -0.1965, -0.2845, -0.037, -0.199, 0.405, -0.2175, -0.167, -0.329,
	0.416, -0.1695, 0.0475, -0.35, -0.198, 0.247, 0.1355, -0.189, -0.3885, 0.242, -0.2065, 0.3285,
	-0.379, -0.1875, -0.1685, 0.383, -0.1895, -0.1365, -0.1695, -0.1995, 0.3835, -0.15, -0.1795, -0.3825,
	0.374, -0.1795, 0.1705, -0.3975, -0.2005, 0.1675, 0.0285, -0.2, 0.406, -0.341, -0.1815, -0.2345,
	0.418, -0.181, -0.0125, -0.003, -0.1855, -0.409, -0.4125, -0.1905, -0.0195, 0.3405, -0.1935, -0.2155,
	-0.0975, -0.204, 0.403, -0.2415, -0.195, -0.3305, 0.154, -0.206, 0.3745, 0.3975, -0.186, -0.0985,
	-0.204, -0.2085, 0.3675, -0.0755, -0.174, -0.4045, -0.418, -0.1965, 0.0685, -0.063, -0.2105, 0.409,
	-0.2995, -0.1915, -0.2785, 0.4175, -0.176, 0.0415, -0.352, -0.2015, 0.2435, 0.0875, -0.1915, -0.399,
	-0.4125, -0.2005, -0.038, 0.364, -0.1955, -0.1735, 0.3735, -0.193, 0.1795, 0.108, -0.2085, 0.3875,
	-0.3715, -0.1975, -0.183, -0.2645, -0.206, 0.3275, -0.025, -0.191, -0.4055, 0.3245, -0.194, 0.2585,
	-0.416, -0.2035, 0.061, 0.3175, -0.199, -0.2445, -0.266, -0.198, -0.3095, 0.415, -0.1915, 0.022,
	-0.376, -0.2035, 0.207, 0.2135, -0.212, 0.3435, 0.395, -0.202, -0.0865, -0.1295, -0.1985, -0.377,
	0.3365, -0.2035, 0.234, -0.3955, -0.2155, 0.116, 0.2085, -0.215, -0.3285, 0.041, -0.2175, 0.3975,
	-0.351, -0.204, -0.2035, 0.398, -0.202, -0.025, -0.302, -0.2155, 0.2825, -0.003, -0.2015, -0.3945,
	0.249, -0.2135, 0.3155, -0.3985, -0.211, -0.0655, 0.3215, -0.209, -0.2185, -0.058, -0.2185, 0.401,
	-0.252, -0.2215, 0.3145,
]

func test_near_coplanar_hull(world: Node) -> void:
	var s := make_structure(world, Transform3D(Basis(), Vector3(0, 0, -12)))
	var pts := PackedVector3Array()
	for i in range(0, HIVE_POINTS.size(), 3):
		pts.append(HIVE_CENTRE + Vector3(HIVE_POINTS[i], HIVE_POINTS[i + 1], HIVE_POINTS[i + 2]))
	var aabb := AABB(pts[0], Vector3.ZERO)
	for p in pts:
		aabb = aabb.expand(p)
	var t0 := Time.get_ticks_usec()
	var id: int = s.add_convex_chunk(pts, XPBDDestructibleStructure3D.MAT_STONE, 0, false, -1)
	var ms := (Time.get_ticks_usec() - t0) / 1000.0
	check(id == 0, "near-coplanar hull gives a chunk, got %d" % id)
	check(ms < 50.0, "near-coplanar hull builds fast, took %.1f ms" % ms)
	# Every 64-point window goes straight to the incremental builder (no extreme-point reduction)
	for off in 6:
		var sub := pts.slice(off, off + 64)
		check(s.add_convex_chunk(sub, XPBDDestructibleStructure3D.MAT_STONE, 0, false, -1) == off + 1, "64-point window %d gives a chunk" % off)
	s.commit_chunks()
	var c := s.get_chunk_transform(id, false).origin
	check(aabb.grow(0.001).has_point(c), "hull centre %s inside the point bounds" % c)
	print("[PASS] near-coplanar convex hull (%.2f ms)" % ms)
	s.queue_free()
	await frames(1)

func test_properties_and_save_state(world: Node) -> void:
	var xf := Transform3D(Basis(), Vector3(8, 0, -6))
	var a := make_structure(world, xf)
	a.wake_trigger_speed = 0.7
	a.rolling_resistance = 0.03
	check(is_equal_approx(a.wake_trigger_speed, 0.7) and is_equal_approx(a.rolling_resistance, 0.03), "property round trip")
	a.set_material_properties(XPBDDestructibleStructure3D.MAT_WOOD, {"fire_spread_rate": 0.1, "fire_bond_burn_rate": 0.2})
	var props: Dictionary = a.get_material_properties(XPBDDestructibleStructure3D.MAT_WOOD)
	check(is_equal_approx(props.get("fire_spread_rate", -1.0), 0.1) and is_equal_approx(props.get("fire_bond_burn_rate", -1.0), 0.2), "fire rate material props: %s" % str(props))
	a.reset_material_overrides()
	build_post(a, 5)
	await frames(2)
	var c := xf * Vector3(0, 1.5, 0)
	a.apply_cut(c + Vector3(-0.5, 0, -0.5), c + Vector3(-0.5, 0, 0.5), Vector3(1, 0, 0), 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 1.0)
	for f in 900:
		await get_tree().physics_frame
		if a.get_chunk_state(4) == XPBDDestructibleStructure3D.CHUNK_STATE_SLEEPING and a.get_chunk_state(3) == XPBDDestructibleStructure3D.CHUNK_STATE_SLEEPING:
			break
	a.destroy_chunk(1, false)
	await frames(240)
	var blob: PackedByteArray = a.serialize_destruction_state()
	check(blob.size() > 0 and blob.size() < 256, "state blob size %d" % blob.size())

	var b := make_structure(world, Transform3D(Basis(), Vector3(8, 0, -12)))
	build_post(b, 5)
	await frames(2)
	check(b.apply_destruction_state(blob), "apply_destruction_state")
	await frames(2)
	var max_err := 0.0
	for i in 5:
		check(a.get_chunk_state(i) == b.get_chunk_state(i), "state of chunk %d restored (%d vs %d)" % [i, a.get_chunk_state(i), b.get_chunk_state(i)])
		if a.get_chunk_state(i) != XPBDDestructibleStructure3D.CHUNK_STATE_DESTROYED:
			max_err = max(max_err, a.get_chunk_transform(i, false).origin.distance_to(b.get_chunk_transform(i, false).origin))
	check(max_err < 0.02, "restored poses match, max error %.4f" % max_err)
	print("[PASS] properties/save state (blob=%d bytes, pose err=%.4f)" % [blob.size(), max_err])
	a.queue_free(); b.queue_free()
	await frames(2)

func test_split_chunks(world: Node) -> void:
	# Structure moved and turned so the plane / blade are really converted from world space
	var xf := Transform3D(Basis(Vector3.UP, PI / 2), Vector3(-9, 0, 4))
	var s := make_structure(world, xf)
	var post: int = s.add_chunk(Vector3(0, 1.0, 0), Vector3(0.15, 1.0, 0.15), XPBDDestructibleStructure3D.MAT_WOOD, 0, true)
	# Beam along local +X: anchored block, middle block, free end
	for i in 3:
		s.add_chunk(Vector3(2.5 + i, 2.0, 0), Vector3(0.5, 0.1, 0.1), XPBDDestructibleStructure3D.MAT_WOOD, 0, i == 0)
	s.build_bonds_auto(0.06)
	var splits: Array = []
	s.chunk_split.connect(func(a, b): splits.append([a, b]))
	hook(s)
	await frames(2)

	check(s.split_chunk(post, xf * Vector3(0, 9, 0), Vector3.UP) == -1, "plane that misses splits nothing")
	var top: int = s.split_chunk(post, xf * Vector3(0, 1.2, 0), Vector3.UP)
	check(top == 4, "split_chunk returns the new chunk id, got %d" % top)
	check(s.get_chunk_count() == 5, "chunk count grew to 5, got %d" % s.get_chunk_count())
	check(s.get_chunk_transform(post, false).origin.distance_to(Vector3(0, 0.6, 0)) < 0.02, "stub recentred: %s" % s.get_chunk_transform(post, false).origin)
	check(s.get_chunk_state(post) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "stub stays static")
	check(s.get_chunk_state(top) != XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "cut-off top is released")
	check(s.get_chunk_transforms(true).size() == 5 and s.get_chunk_states().size() == 5, "readback arrays follow the new count")

	# World-space sabre chop straight down through the middle beam block (local x = 3.5)
	var from := xf * Vector3(3.5, 2.4, -0.4)
	var to := xf * Vector3(3.5, 2.4, 0.4)
	var cut: int = s.apply_cut(from, to, Vector3(0, -0.8, 0), 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 0.5, true)
	check(cut == 0, "no joint crossed by the chop, got %d" % cut)
	check(s.get_chunk_count() == 6, "the beam block was cut in two, count %d" % s.get_chunk_count())
	await frames(3)
	check(splits.size() == 2, "two chunk_split signals, got %d" % splits.size())
	if splits.size() == 2:
		check(splits[0] == [post, top], "first chunk_split carries (post, top): %s" % str(splits[0]))
		check(splits[1] == [2, 5], "second chunk_split carries (2, 5): %s" % str(splits[1]))
	var near: int = 2 if s.get_chunk_transform(2, false).origin.x < s.get_chunk_transform(5, false).origin.x else 5
	var far: int = 5 if near == 2 else 2
	check(s.get_chunk_state(near) == XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "half on the anchored side holds")
	check(s.get_chunk_state(far) != XPBDDestructibleStructure3D.CHUNK_STATE_STATIC, "other half falls")
	check(s.get_chunk_island(far) == s.get_chunk_island(3), "it falls together with the free end")
	await frames(240)
	var all_finite := true
	for t in s.get_chunk_transforms(true):
		if not t.origin.is_finite():
			all_finite = false
	check(all_finite, "all transforms finite after the splits")
	check(s.get_chunk_transform(far, false).origin.y < 1.0, "cut-off beam half is on the ground")
	print("[PASS] chunk splitting (chunks=%d)" % s.get_chunk_count())
	s.queue_free()
	await frames(2)


func test_building_perf(world: Node) -> void:
	var s := XPBDDestructibleStructure3D.new()
	s.preset = XPBDDestructibleStructure3D.PRESET_TWO_STORY_BUILDING
	s.quality_override = XPBDDestructibleStructure3D.QUALITY_HIGH_ULTRA
	s.position = Vector3(-12, 0, -12)
	world.add_child(s)
	hook(s)
	await frames(2)
	var p := s.global_position
	for o in [Vector3(-2.36, 1.1, -1.96), Vector3(2.36, 1.1, -1.96), Vector3(-2.36, 1.1, 1.96)]:
		s.apply_blast(p + o, 1.75, 7.2, 2.8, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)
	var worst := 0.0
	var total := 0.0
	var n := 300
	for f in n:
		await get_tree().physics_frame
		var ms: float = s.get_stats().get("total_ms", 0.0)
		worst = max(worst, ms)
		total += ms
		var st := s.get_chunk_states()
		var tr := s.get_chunk_transforms(true)
		check(st.size() == tr.size(), "readback sizes agree during collapse") if f == 100 else null
	var stats: Dictionary = s.get_stats()
	check(_released.size() > 0, "collapse emitted chunks_released")
	check(int(stats.get("broken_bonds", 0)) > 20, "collapse broke bonds")
	check(total / n < 3.0, "solver average %.3f ms/frame under 3 ms" % (total / n))
	var finite := true
	for t in s.get_chunk_transforms(true):
		if not t.origin.is_finite():
			finite = false
	check(finite, "all chunk transforms finite after collapse")
	print("[PASS] building collapse perf: chunks=%d avg=%.3f ms worst=%.3f ms released_events=%d slept_events=%d" % [s.get_chunk_count(), total / n, worst, _released.size(), _slept.size()])
	s.queue_free()
	await frames(2)
