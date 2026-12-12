extends SceneTree
# Headless smoke test for XPBDCloth3D + XPBDWorld3D bindings (dynamic pin_strength, per-particle
# overrides, motion_carry, ellipsoid colliders, collider strength fade, custom_gpu_shader,
# radial impulse, self-collision, and tearing). Run from the repo root:
#   godot --headless --path demo -s tests/cloth_api_smoke.gd

var _passed := 0
var _failed := 0

func _check(cond: bool, msg: String) -> void:
	if cond:
		_passed += 1
	else:
		_failed += 1
		printerr("[FAIL] ", msg)

func _initialize() -> void:
	call_deferred("_run_all")

func _run_all() -> void:
	var runner := Node.new()
	root.add_child(runner)
	_run_checks(runner)
	print("cloth_api_smoke: %d passed, %d failed" % [_passed, _failed])
	quit(0 if _failed == 0 else 1)

func _run_checks(parent: Node) -> void:
	var world: Node = ClassDB.instantiate("XPBDWorld3D")
	_check(world != null, "XPBDWorld3D instantiates")
	if world == null:
		return
	parent.add_child(world)

	# Ellipsoid collider + per-collider strength fade on XPBDWorld3D
	var eid: int = world.call("add_ellipsoid_collider", Vector3(0.0, 1.0, 0.0), Vector3(0.5, 0.3, 0.4), Quaternion.IDENTITY, 0.25, 0.1)
	_check(eid >= 0, "add_ellipsoid_collider returns valid id")
	world.call("set_collider_strength", eid, 0.4)
	world.call("set_collider_strength", eid, 1.0)
	world.call("clear_colliders")

	# XPBDCloth3D CPU path smoke test
	var cloth: Node3D = ClassDB.instantiate("XPBDCloth3D")
	_check(cloth != null, "XPBDCloth3D instantiates")
	if cloth == null:
		return
	cloth.set("backend", 0) # CPU_RenderingServer (safe in headless without Vulkan)
	cloth.set("cols", 8)
	cloth.set("rows", 8)
	cloth.set("enable_self_collision", true)
	parent.add_child(cloth)

	var pcount: int = cloth.call("get_welded_particle_count")
	_check(pcount == 64, "8x8 cloth has 64 particles (got %d)" % pcount)

	# Dynamic pin_strength + per-particle pin strength override (zero rebuild)
	cloth.set("pin_strength", 0.5)
	_check(absf(float(cloth.get("pin_strength")) - 0.5) < 0.001, "pin_strength getter/setter")
	cloth.call("set_particle_pin_strength", 0, 0.25)
	_check(absf(float(cloth.call("get_particle_pin_strength", 0)) - 0.25) < 0.001, "per-particle pin_strength override")
	cloth.call("set_particle_pin_strength", 0, -1.0)
	_check(absf(float(cloth.call("get_particle_pin_strength", 0)) - 0.5) < 0.001, "per-particle pin_strength inherits global")

	# Frame motion_carry property
	cloth.set("motion_carry", 0.85)
	_check(absf(float(cloth.get("motion_carry")) - 0.85) < 0.001, "motion_carry getter/setter")

	# Bone ellipsoid collider + strength API
	var bidx: int = cloth.call("add_bone_ellipsoid_collider", &"Spine", Vector3.ZERO, Vector3(0.3, 0.2, 0.25), Quaternion.IDENTITY, 0.25)
	_check(bidx >= 0, "add_bone_ellipsoid_collider returns valid index")
	cloth.call("set_bone_collider_strength", bidx, 0.5)
	cloth.call("clear_bone_colliders")

	# Custom GPU shader escape hatch property
	var custom_sh := Shader.new()
	custom_sh.code = "shader_type spatial;\nvoid fragment() { ALBEDO = vec3(1.0); }\n"
	cloth.set("custom_gpu_shader", custom_sh)
	_check(cloth.get("custom_gpu_shader") == custom_sh, "custom_gpu_shader getter/setter")

	# Radial impulse + tearing bindings
	cloth.call("apply_impulse", Vector3(0.0, 0.0, 0.0), 1.0, 2.0)
	var torn_s: int = cloth.call("tear_in_sphere", Vector3(0.0, 0.0, 0.0), 0.35)
	_check(torn_s >= 0, "tear_in_sphere succeeds")
	var torn_seg: int = cloth.call("tear_along_segment", Vector3(-0.5, 0.0, 0.0), Vector3(0.5, 0.0, 0.0), 0.25)
	_check(torn_seg >= 0, "tear_along_segment succeeds")

	var stats: Dictionary = cloth.call("get_stats")
	_check(int(stats.get("particles", 0)) == 64, "get_stats reports particle count")
