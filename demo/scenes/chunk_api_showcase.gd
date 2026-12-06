extends Node3D

## Chunk API showcase: a hand-authored structure (rotated braces, a convex wheel and diamond),
## blade cuts, release / destroy of single chunks, and the CPU readback (state dots + signal log).
## Plays by itself; keys: [C] cut left post  [L] cut lintel  [W] roll wheel  [D] drop diamond  [X] destroy post base  [S] slice plank  [R] reset

const STATE_COLORS := [Color(0.45, 0.62, 0.95), Color(1.0, 0.55, 0.1), Color(0.3, 0.9, 0.4), Color(0, 0, 0, 0)]
const STATE_NAMES := ["static", "falling", "sleeping", "destroyed"]

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var info_label: Label = $HUD/InfoLabel

var structure: XPBDDestructibleStructure3D
var dots: MultiMeshInstance3D
var blade: MeshInstance3D
var blade_timer := 0.0
var log_lines: Array[String] = []
var frame := 0
var autoplay := true
var left_post: Array[int] = []
var right_post: Array[int] = []
var wheel := -1
var diamond := -1


func _ready() -> void:
	if OS.has_feature("movie"):
		# macOS stops drawing occluded windows, which would freeze a recording
		get_window().always_on_top = true
		get_window().move_to_foreground()
	_build_floor()
	_build_overlays()
	_build_structure()


func _build_floor() -> void:
	var floor_mesh := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(60, 60)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.40, 0.43, 0.38)
	mat.roughness = 0.95
	plane.material = mat
	floor_mesh.mesh = plane
	add_child(floor_mesh)


func _build_overlays() -> void:
	# One dot per chunk, placed from get_chunk_transforms() and coloured from get_chunk_states()
	dots = MultiMeshInstance3D.new()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var sphere := SphereMesh.new()
	sphere.radius = 0.07
	sphere.height = 0.14
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	mat.no_depth_test = true
	mat.render_priority = 10
	sphere.material = mat
	mm.mesh = sphere
	dots.multimesh = mm
	add_child(dots)

	blade = MeshInstance3D.new()
	var quad := BoxMesh.new()
	quad.size = Vector3(1, 1, 1)
	var bmat := StandardMaterial3D.new()
	bmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	bmat.albedo_color = Color(1.0, 0.95, 0.6, 0.85)
	bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	bmat.cull_mode = BaseMaterial3D.CULL_DISABLED
	quad.material = bmat
	blade.mesh = quad
	blade.visible = false
	add_child(blade)


func _build_structure() -> void:
	if structure:
		structure.queue_free()
	left_post.clear(); right_post.clear(); log_lines.clear()
	frame = 0
	structure = XPBDDestructibleStructure3D.new()
	structure.preset = XPBDDestructibleStructure3D.PRESET_CUSTOM
	structure.auto_detect_ground_y = false
	structure.ground_y = 0.0
	structure.rolling_resistance = 0.0   # let the wheel roll
	world.add_child(structure)

	# Timber gate: two posts of stacked blocks, a lintel, two slanted braces (rotated chunks)
	for i in 4:
		left_post.append(structure.add_chunk(Vector3(-4.0, 0.3 + 0.6 * i, 0), Vector3(0.18, 0.3, 0.18), XPBDDestructibleStructure3D.MAT_TIMBER_LOG, 0, i == 0))
	for i in 4:
		right_post.append(structure.add_chunk(Vector3(-1.6, 0.3 + 0.6 * i, 0), Vector3(0.18, 0.3, 0.18), XPBDDestructibleStructure3D.MAT_TIMBER_LOG, 0, i == 0))
	var lintel: Array[int] = []
	for i in 3:
		lintel.append(structure.add_chunk(Vector3(-4.0 + 1.2 * i, 2.55, 0), Vector3(0.6, 0.15, 0.2), XPBDDestructibleStructure3D.MAT_TIMBER_LOG))
	var brace_l: int = structure.add_chunk(Vector3(-3.55, 1.95, 0), Vector3(0.5, 0.06, 0.1), XPBDDestructibleStructure3D.MAT_WOOD, 0, false, -1, Quaternion(Vector3.BACK, PI / 4))
	var brace_r: int = structure.add_chunk(Vector3(-2.05, 1.95, 0), Vector3(0.5, 0.06, 0.1), XPBDDestructibleStructure3D.MAT_WOOD, 0, false, -1, Quaternion(Vector3.BACK, -PI / 4))
	structure.add_bond(brace_l, left_post[2], Vector3(-3.85, 1.6, 0), 0.03)
	structure.add_bond(brace_l, lintel[0], Vector3(-3.25, 2.4, 0), 0.03)
	structure.add_bond(brace_r, right_post[2], Vector3(-1.75, 1.6, 0), 0.03)
	structure.add_bond(brace_r, lintel[2], Vector3(-2.35, 2.4, 0), 0.03)

	# Cart wheel from its rim points: a convex chunk that really rolls
	var rim := PackedVector3Array()
	for k in 24:
		var a := TAU * k / 24.0
		rim.append(Vector3(0.2 + 0.55 * cos(a), 0.55 + 0.55 * sin(a), 1.4 - 0.09))
		rim.append(Vector3(0.2 + 0.55 * cos(a), 0.55 + 0.55 * sin(a), 1.4 + 0.09))
	wheel = structure.add_convex_chunk(rim, XPBDDestructibleStructure3D.MAT_WOOD, 0, true)

	# Stone diamond held above a pillar whose corner sits inside the diamond's bounding box but
	# outside its hull: it must fall past without being knocked aside
	var c := Vector3(3.6, 3.4, 0)
	diamond = structure.add_convex_chunk(PackedVector3Array([
		c + Vector3(0.6, 0, 0), c - Vector3(0.6, 0, 0), c + Vector3(0, 0.6, 0),
		c - Vector3(0, 0.6, 0), c + Vector3(0, 0, 0.6), c - Vector3(0, 0, 0.6)]), XPBDDestructibleStructure3D.MAT_CRYSTAL, 0, true)
	for i in 3:
		structure.add_chunk(Vector3(3.6 + 0.67, 0.3 + 0.6 * i, 0.67), Vector3(0.3, 0.3, 0.3), XPBDDestructibleStructure3D.MAT_STONE, 0, i == 0)

	# A single tall plank: one chunk, so only a splitting cut can take its top off
	structure.add_chunk(Vector3(2.0, 1.2, 3.0), Vector3(0.22, 1.2, 0.06), XPBDDestructibleStructure3D.MAT_WOOD, 0, true)

	var bonds: int = structure.build_bonds_auto(0.02)
	_log("built %d chunks, %d contact bonds + 4 manual brace bonds" % [structure.get_chunk_count(), bonds])

	structure.chunks_released.connect(func(ids, island): _log("chunks_released  island %d  chunks %s" % [island, str(Array(ids))]))
	structure.island_slept.connect(func(island, ids): _log("island_slept  island %d  chunks %s" % [island, str(Array(ids))]))
	structure.chunk_removed.connect(func(id): _log("chunk_removed  chunk %d" % id))
	structure.chunk_split.connect(func(id, new_id): _log("chunk_split  chunk %d -> %d + %d" % [id, id, new_id]))
	dots.multimesh.instance_count = structure.get_chunk_count()


func _log(text: String) -> void:
	log_lines.append(text)
	while log_lines.size() > 7:
		log_lines.pop_front()
	print("[ChunkApiShowcase] f=%d %s" % [frame, text])


func _show_blade(from: Vector3, to: Vector3, depth: Vector3) -> void:
	var x := to - from
	var z := depth
	var y := x.cross(z).normalized() * 0.01
	blade.transform = Transform3D(Basis(x, y, z), from + (x + z) * 0.5)
	blade.visible = true
	blade_timer = 0.35


func cut_left_post() -> void:
	# Horizontal sabre swing through the joint between blocks 1 and 2 of the left post
	var from := Vector3(-4.6, 1.2, -0.5)
	var to := Vector3(-4.6, 1.2, 0.5)
	var depth := Vector3(1.2, 0, 0)
	var cut: int = structure.apply_cut(from, to, depth, 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 1.2)
	_show_blade(from, to, depth)
	_log("apply_cut -> severed %d bond(s)" % cut)


func cut_lintel() -> void:
	# Downward chop through the lintel joint next to the right post: the left half of the gate lets go
	var from := Vector3(-2.2, 3.0, -0.5)
	var to := Vector3(-2.2, 3.0, 0.5)
	var depth := Vector3(0, -0.9, 0)
	var cut: int = structure.apply_cut(from, to, depth, 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 0.5)
	_show_blade(from, to, depth)
	_log("apply_cut -> severed %d bond(s)" % cut)


func slice_plank() -> void:
	# Diagonal sabre stroke through the standing plank: with split_chunks the plank itself is cut in two
	var from := Vector3(1.2, 2.3, 3.0 - 0.5)
	var to := Vector3(1.2, 2.3, 3.0 + 0.5)
	var depth := Vector3(1.6, -1.1, 0)
	var before := structure.get_chunk_count()
	structure.apply_cut(from, to, depth, 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 0.6, true)
	_show_blade(from, to, depth)
	dots.multimesh.instance_count = structure.get_chunk_count()
	_log("apply_cut(split_chunks=true) -> %d chunk(s) cut in two" % (structure.get_chunk_count() - before))


func roll_wheel() -> void:
	structure.release_chunk(wheel, Vector3(-3.2, 0, 0))
	_log("release_chunk(wheel) with a push")


func drop_diamond() -> void:
	structure.release_chunk(diamond)
	_log("release_chunk(diamond)")


func destroy_post_base() -> void:
	structure.destroy_chunk(right_post[0])
	_log("destroy_chunk(right post base)")


func _unhandled_key_input(event: InputEvent) -> void:
	if not event.pressed:
		return
	autoplay = false
	match event.keycode:
		KEY_C: cut_left_post()
		KEY_L: cut_lintel()
		KEY_W: roll_wheel()
		KEY_D: drop_diamond()
		KEY_X: destroy_post_base()
		KEY_S: slice_plank()
		KEY_R:
			_build_structure()
			autoplay = true


func _physics_process(delta: float) -> void:
	frame += 1
	if autoplay:
		match frame:
			90: cut_left_post()
			170: cut_lintel()
			270: drop_diamond()
			400: roll_wheel()
			560: destroy_post_base()
			700: slice_plank()
	if blade_timer > 0.0:
		blade_timer -= delta
		blade.visible = blade_timer > 0.0


func _process(_delta: float) -> void:
	if not structure:
		return
	var states := structure.get_chunk_states()
	var xforms := structure.get_chunk_transforms(true)
	var counts := [0, 0, 0, 0]
	var mm := dots.multimesh
	if mm.instance_count != states.size():
		mm.instance_count = states.size()
	for i in states.size():
		counts[states[i]] += 1
		var t := Transform3D(Basis(), xforms[i].origin)
		if states[i] == XPBDDestructibleStructure3D.CHUNK_STATE_DESTROYED:
			t = Transform3D(Basis().scaled(Vector3.ZERO), Vector3.ZERO)
		mm.set_instance_transform(i, t)
		mm.set_instance_color(i, STATE_COLORS[states[i]])
	var stats: Dictionary = structure.get_stats()
	var text := "Chunk API showcase   [C] cut post  [L] cut lintel  [D] drop diamond  [W] roll wheel  [X] destroy base  [S] slice plank  [R] reset\n"
	text += "dots = get_chunk_transforms() + get_chunk_states():  blue static %d   orange falling %d   green sleeping %d   destroyed %d\n" % counts
	text += "solver %.3f ms/frame\n\n" % float(stats.get("total_ms", 0.0))
	for line in log_lines:
		text += line + "\n"
	info_label.text = text
