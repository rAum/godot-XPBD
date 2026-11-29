extends Node3D

## Interactive verification scene for:
## 1. Sloped / mountain terrain collisions (Voronoi rubble + GPU/CPU debris tumbling down a 35-deg hill)
## 2. Multi-structure parallel stepping via XPBDWorld3D's JobSystem (press M to collapse 20 buildings at once!)
## 3. Editor 3D Gizmo: select OverhangEditorDemo or MountainWatchtower in the 3D Editor to see
##    green grounded foundations vs. red floating overhangs update live as you drag them!

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var watchtower: XPBDDestructibleStructure3D = $XPBDWorld3D/MountainWatchtower
@onready var info_label: Label = $HUD/InfoLabel

var _stress_buildings: Array[XPBDDestructibleStructure3D] = []
var _terrain_body: StaticBody3D


func _ready() -> void:
	_build_mountain_terrain_mesh()
	# Wait one physics frame for the static mountain collider to register in PhysicsServer3D,
	# then sample the world-wide heightfield once for ALL buildings and the GPU/CPU debris pool!
	await get_tree().physics_frame
	var ok: bool = world.sample_terrain_heightfield(Vector3(4.0, 0.0, 0.0), 42.0, 65, 35.0, 40.0, 1, 0.44, 0.14)
	print("[MountainDemo] World terrain heightfield sampled -> %s" % ("OK" if ok else "FAILED"))
	watchtower.recompute_grounded_chunks(0.25, true)


func _build_mountain_terrain_mesh() -> void:
	const GRID := 65
	const HALF_SPAN := 40.0
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)

	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.36, 0.42, 0.31)
	mat.roughness = 0.92

	var verts := PackedVector3Array()
	verts.resize(GRID * GRID)
	for iz in range(GRID):
		var z := -HALF_SPAN + (2.0 * HALF_SPAN) * float(iz) / float(GRID - 1)
		for ix in range(GRID):
			var x := -HALF_SPAN + (2.0 * HALF_SPAN) * float(ix) / float(GRID - 1)
			verts[iz * GRID + ix] = Vector3(x, _mountain_height(x, z), z)

	var faces := PackedVector3Array()
	for iz in range(GRID - 1):
		for ix in range(GRID - 1):
			var a := verts[iz * GRID + ix]
			var b := verts[iz * GRID + ix + 1]
			var c := verts[(iz + 1) * GRID + ix]
			var d := verts[(iz + 1) * GRID + ix + 1]
			st.add_vertex(a); st.add_vertex(b); st.add_vertex(c)
			st.add_vertex(b); st.add_vertex(d); st.add_vertex(c)
			faces.append_array([a, b, c, b, d, c])

	st.generate_normals()
	var mesh := st.commit()
	mesh.surface_set_material(0, mat)

	_terrain_body = StaticBody3D.new()
	_terrain_body.name = "MountainTerrain"
	add_child(_terrain_body)

	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	_terrain_body.add_child(mi)

	var cs := CollisionShape3D.new()
	var shape := ConcavePolygonShape3D.new()
	shape.set_faces(faces)
	cs.shape = shape
	_terrain_body.add_child(cs)


static func _mountain_height(x: float, z: float) -> float:
	# Upper ridge plateau (x <= -9) -> steep ~35 deg mountainside -> flat valley floor (x >= 8)
	var ridge := clampf((6.0 - x) * 0.68, 0.0, 10.2)
	var ripple := 0.35 * sin(z * 0.22) * clampf(ridge / 10.2, 0.0, 1.0)
	return maxf(0.0, ridge + ripple)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_B:
			_blast_mountain_watchtower()
		elif event.keycode == KEY_M:
			_trigger_20_building_parallel_collapse()
		elif event.keycode == KEY_R:
			_reset_demo()


func _blast_mountain_watchtower() -> void:
	var hit_pos := watchtower.global_position + Vector3(0.0, 1.4, 0.0)
	watchtower.apply_blast(hit_pos, 2.4, 9.5, 3.0, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)


func _trigger_20_building_parallel_collapse() -> void:
	_clear_stress_buildings()
	for i in range(20):
		var col := i % 5
		var row := i / 5
		var b := XPBDDestructibleStructure3D.new()
		b.preset = XPBDDestructibleStructure3D.PRESET_TWO_STORY_BUILDING
		b.quality_override = XPBDDestructibleStructure3D.QUALITY_BALANCED
		b.position = Vector3(11.0 + col * 6.5, 0.0, -12.0 + row * 6.5)
		world.add_child(b)
		_stress_buildings.append(b)
		# Knock out 3 ground-floor columns on every building simultaneously!
		var p := b.global_position
		b.apply_blast(p + Vector3(-2.36, 1.1, -1.96), 1.75, 7.2, 2.8, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)
		b.apply_blast(p + Vector3( 2.36, 1.1, -1.96), 1.75, 7.2, 2.8, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)
		b.apply_blast(p + Vector3(-2.36, 1.1,  1.96), 1.75, 7.2, 2.8, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)


func _clear_stress_buildings() -> void:
	for b in _stress_buildings:
		if is_instance_valid(b):
			b.queue_free()
	_stress_buildings.clear()


func _reset_demo() -> void:
	_clear_stress_buildings()
	watchtower.rebuild_structure()
	watchtower.recompute_grounded_chunks(0.25, true)


func _process(_delta: float) -> void:
	var t: Dictionary = world.get_telemetry()
	info_label.text = (
		"[B] Blast Mountain Watchtower (sloped terrain rubble roll)  |  [M] 20-Building Parallel Collapse  |  [R] Reset\n"
		+ "World Telemetry: registered=%d | parallel_stepped=%d | batch=%.3f ms | threads=%d | terrain=%s" % [
			int(t.get("registered_structures", 0)),
			int(t.get("parallel_stepped_structures", 0)),
			float(t.get("parallel_structure_batch_ms", 0.0)),
			int(t.get("worker_threads", 1)),
			"ACTIVE" if bool(t.get("has_terrain_heightfield", false)) else "FLAT"
		]
	)
