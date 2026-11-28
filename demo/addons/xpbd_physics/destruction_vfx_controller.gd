class_name XPBDDestructionVFXController
extends Node3D

## Drop-in single-draw-call VFX Companion for XPBDDestructibleStructure3D.
## Automatically spawns billowing masonry dust clouds, bright sparks on steel/crystal,
## and rising ember/smoke plumes on burning timber using ONE MultiMeshInstance3D!

@export_range(32, 1024, 32) var max_particles: int = 320
@export var auto_discover_siblings: bool = true
@export_range(0.2, 3.0, 0.1) var dust_scale: float = 1.0
@export_range(0.2, 3.0, 0.1) var spark_scale: float = 1.0

var _mm_inst: MultiMeshInstance3D
var _mm: MultiMesh
var _count: int = 0
var _cursor: int = 0
var _total_spawned: int = 0

var _pos: PackedVector3Array
var _vel: PackedVector3Array
var _age: PackedFloat32Array
var _life: PackedFloat32Array
var _base_size: PackedFloat32Array
var _grow_rate: PackedFloat32Array
var _gravity_scale: PackedFloat32Array
var _col: PackedColorArray


func _ready() -> void:
	_setup_multimesh()
	if auto_discover_siblings and get_parent() != null:
		for child in get_parent().get_children():
			if child.get_class() == "XPBDDestructibleStructure3D":
				register_structure(child)


func _setup_multimesh() -> void:
	_count = clampi(max_particles, 32, 1024)
	_pos.resize(_count)
	_vel.resize(_count)
	_age.resize(_count)
	_life.resize(_count)
	_base_size.resize(_count)
	_grow_rate.resize(_count)
	_gravity_scale.resize(_count)
	_col.resize(_count)
	for i in range(_count):
		_life[i] = 0.0
		_age[i] = 1.0

	var mesh := SphereMesh.new()
	mesh.radius = 0.5
	mesh.height = 1.0
	mesh.radial_segments = 8
	mesh.rings = 5

	var mat := StandardMaterial3D.new()
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_PER_VERTEX
	mat.vertex_color_use_as_albedo = true
	mat.roughness = 0.92
	mat.metallic = 0.0
	mat.depth_draw_mode = BaseMaterial3D.DEPTH_DRAW_DISABLED
	mesh.material = mat

	_mm = MultiMesh.new()
	_mm.transform_format = MultiMesh.TRANSFORM_3D
	_mm.use_colors = true
	_mm.instance_count = _count
	_mm.mesh = mesh

	var hidden := Transform3D(Basis().scaled(Vector3.ZERO), Vector3(0.0, -500.0, 0.0))
	for i in range(_count):
		_mm.set_instance_transform(i, hidden)
		_mm.set_instance_color(i, Color(1, 1, 1, 0))

	_mm_inst = MultiMeshInstance3D.new()
	_mm_inst.name = "VFXMultiMesh"
	_mm_inst.multimesh = _mm
	_mm_inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_mm_inst.custom_aabb = AABB(Vector3(-40, -10, -40), Vector3(80, 50, 80))
	add_child(_mm_inst)


func register_structure(structure: Node) -> void:
	if structure == null or not structure.has_signal("audio_cue"):
		return
	var cb := Callable(self, "_on_audio_cue")
	if not structure.is_connected("audio_cue", cb):
		structure.connect("audio_cue", cb)


func clear_particles() -> void:
	for i in range(_count):
		_life[i] = 0.0
		_age[i] = 1.0


func get_total_spawned() -> int:
	return _total_spawned


func spawn_dust_burst(world_pos: Vector3, count: int, color: Color, radius_scale: float = 1.0) -> void:
	for _k in range(count):
		var i := _cursor % _count
		_cursor = (_cursor + 1) % _count
		_total_spawned += 1
		var jitter := Vector3(randf_range(-0.35, 0.35), randf_range(-0.15, 0.35), randf_range(-0.35, 0.35))
		_pos[i] = world_pos + jitter
		_vel[i] = Vector3(randf_range(-1.4, 1.4), randf_range(0.6, 2.2), randf_range(-1.4, 1.4))
		_age[i] = 0.0
		_life[i] = randf_range(0.75, 1.45)
		_base_size[i] = randf_range(0.24, 0.48) * dust_scale * radius_scale
		_grow_rate[i] = randf_range(0.75, 1.35) * dust_scale
		_gravity_scale[i] = -0.06 # Gentle buoyant billow!
		_col[i] = color


func spawn_spark_burst(world_pos: Vector3, count: int, color: Color) -> void:
	for _k in range(count):
		var i := _cursor % _count
		_cursor = (_cursor + 1) % _count
		_total_spawned += 1
		_pos[i] = world_pos + Vector3(randf_range(-0.12, 0.12), randf_range(-0.12, 0.12), randf_range(-0.12, 0.12))
		_vel[i] = Vector3(randf_range(-4.8, 4.8), randf_range(2.2, 6.2), randf_range(-4.8, 4.8))
		_age[i] = 0.0
		_life[i] = randf_range(0.28, 0.58)
		_base_size[i] = randf_range(0.06, 0.11) * spark_scale
		_grow_rate[i] = -0.10
		_gravity_scale[i] = 1.15
		_col[i] = color


func _on_audio_cue(world_pos: Vector3, material_type: int, energy: float, event_kind: int) -> void:
	var e := clampf(energy, 0.4, 2.8)
	if event_kind == 3:
		# Fire ignition plume: bright ember sparks + dark smoke billow
		spawn_spark_burst(world_pos, 10, Color(1.0, 0.58, 0.12, 0.95))
		spawn_dust_burst(world_pos + Vector3(0, 0.25, 0), 5, Color(0.18, 0.15, 0.14, 0.50), 0.95)
		return

	match material_type:
		3: # STEEL -> metallic orange-gold sparks
			spawn_spark_burst(world_pos, int(6 * e), Color(1.0, 0.78, 0.30, 0.95))
		4, 7: # GLASS / ICE -> crisp frosty mist + icy glint
			spawn_dust_burst(world_pos, int(4 * e), Color(0.84, 0.95, 1.0, 0.42), 0.75)
			spawn_spark_burst(world_pos, int(4 * e), Color(0.86, 0.98, 1.0, 0.90))
		8: # ARCANE CRYSTAL -> vivid amethyst/cyan mana sparks
			spawn_spark_burst(world_pos, int(8 * e), Color(0.76, 0.42, 1.0, 0.95))
			spawn_dust_burst(world_pos, int(3 * e), Color(0.55, 0.35, 0.92, 0.36), 0.75)
		0, 6: # WOOD / TIMBER_LOG -> sawdust puff
			spawn_dust_burst(world_pos, int(4 * e), Color(0.66, 0.52, 0.36, 0.44), 0.85)
		1: # BRICK -> warm terracotta masonry dust
			spawn_dust_burst(world_pos, int(6 * e), Color(0.70, 0.48, 0.38, 0.50), 1.05)
		_: # CONCRETE / STONE / COBBLESTONE -> dense pale mineral dust cloud
			spawn_dust_burst(world_pos, int(7 * e), Color(0.72, 0.70, 0.66, 0.48), 1.15)


func _process(delta: float) -> void:
	if _mm == null:
		return
	var dt := minf(delta, 0.05)
	var hidden := Transform3D(Basis().scaled(Vector3.ZERO), Vector3(0.0, -500.0, 0.0))
	var gx_inv := global_transform.affine_inverse()

	for i in range(_count):
		var life := _life[i]
		if life <= 0.0 or _age[i] >= life:
			_mm.set_instance_transform(i, hidden)
			continue
		_age[i] += dt
		var t := clampf(_age[i] / life, 0.0, 1.0)
		if t >= 1.0:
			_mm.set_instance_transform(i, hidden)
			continue
		_vel[i].y -= 9.81 * _gravity_scale[i] * dt
		_vel[i] *= maxf(0.0, 1.0 - 1.6 * dt)
		_pos[i] += _vel[i] * dt

		var sz := maxf(0.02, _base_size[i] + _grow_rate[i] * _age[i])
		var local_p := gx_inv * _pos[i]
		var xf := Transform3D(Basis().scaled(Vector3(sz, sz, sz)), local_p)
		_mm.set_instance_transform(i, xf)

		var c := _col[i]
		var fade := (1.0 - t) * (1.0 - t)
		_mm.set_instance_color(i, Color(c.r, c.g, c.b, c.a * fade))
