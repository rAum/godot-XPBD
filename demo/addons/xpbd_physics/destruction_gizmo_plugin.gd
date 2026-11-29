@tool
extends EditorNode3DGizmoPlugin

## 3D Editor Gizmo for XPBDDestructibleStructure3D.
## Highlights grounded foundation chunks (GREEN) vs. floating/unsupported overhangs (RED)
## in real time while placing or baking custom .glb assets on flat or sloped terrain.

const STATE_GROUNDED_FOUNDATION := 0
const STATE_SUPPORTED := 1
const STATE_FLOATING_OVERHANG := 2

const _BOX_EDGES: Array[Vector2i] = [
	Vector2i(0, 1), Vector2i(1, 3), Vector2i(3, 2), Vector2i(2, 0), # Bottom loop (y = -1)
	Vector2i(4, 5), Vector2i(5, 7), Vector2i(7, 6), Vector2i(6, 4), # Top loop    (y = +1)
	Vector2i(0, 4), Vector2i(1, 5), Vector2i(2, 6), Vector2i(3, 7), # Vertical pillars
]

var _mat_grounded_fill: StandardMaterial3D
var _mat_overhang_fill: StandardMaterial3D


func _init() -> void:
	create_material("grounded_lines", Color(0.16, 0.96, 0.38, 0.95), false, false, false)
	create_material("overhang_lines", Color(1.00, 0.20, 0.16, 0.98), false, false, false)
	create_material("supported_lines", Color(0.48, 0.76, 0.98, 0.22), false, false, false)
	create_material("terrain_lines", Color(1.00, 0.78, 0.22, 0.55), false, false, false)

	_mat_grounded_fill = _make_fill_material(Color(0.12, 0.90, 0.34, 0.26))
	_mat_overhang_fill = _make_fill_material(Color(1.00, 0.16, 0.14, 0.30))


func _make_fill_material(col: Color) -> StandardMaterial3D:
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	mat.albedo_color = col
	mat.no_depth_test = false
	mat.render_priority = 2
	return mat


func _get_gizmo_name() -> String:
	return "XPBDDestructibleStructure3D"


func _has_gizmo(for_node_3d: Node3D) -> bool:
	return for_node_3d != null and for_node_3d.get_class() == "XPBDDestructibleStructure3D"


func _redraw(gizmo: EditorNode3DGizmo) -> void:
	gizmo.clear()

	var node := gizmo.get_node_3d()
	if node == null or not bool(node.get("show_foundation_gizmo")):
		return

	if node.has_method("get_chunk_grounding_diagnostics"):
		var diag: Dictionary = node.call("get_chunk_grounding_diagnostics", -1.0, true)
		_draw_grounding_diagnostics(gizmo, diag)

	if node.has_method("has_terrain_heightfield") and bool(node.call("has_terrain_heightfield")):
		var tgrid: Dictionary = node.call("get_terrain_preview_grid", 21)
		_draw_terrain_preview(gizmo, tgrid)


func _draw_grounding_diagnostics(gizmo: EditorNode3DGizmo, diag: Dictionary) -> void:
	var positions: PackedVector3Array = diag.get("positions", PackedVector3Array())
	var half_extents: PackedVector3Array = diag.get("half_extents", PackedVector3Array())
	var rotations: PackedFloat32Array = diag.get("rotations", PackedFloat32Array())
	var states: PackedInt32Array = diag.get("states", PackedInt32Array())
	var clearances: PackedFloat32Array = diag.get("ground_clearances", PackedFloat32Array())

	var count := positions.size()
	if count == 0:
		return

	var grounded_lines := PackedVector3Array()
	var overhang_lines := PackedVector3Array()
	var supported_lines := PackedVector3Array()

	var grounded_tris := PackedVector3Array()
	var overhang_tris := PackedVector3Array()

	var pad := Vector3(0.008, 0.008, 0.008)

	for i in range(count):
		var pos: Vector3 = positions[i]
		var he: Vector3 = half_extents[i] + pad
		var q := Quaternion(
			rotations[i * 4 + 0],
			rotations[i * 4 + 1],
			rotations[i * 4 + 2],
			rotations[i * 4 + 3]
		)
		var basis := Basis(q.normalized() if q.length_squared() > 1e-6 else Quaternion.IDENTITY)
		var st: int = states[i]

		# 8 OBB corners: bit 0 = +X, bit 1 = +Z, bit 2 = +Y
		var c: Array[Vector3] = []
		c.resize(8)
		c[0] = pos + basis * Vector3(-he.x, -he.y, -he.z)
		c[1] = pos + basis * Vector3( he.x, -he.y, -he.z)
		c[2] = pos + basis * Vector3(-he.x, -he.y,  he.z)
		c[3] = pos + basis * Vector3( he.x, -he.y,  he.z)
		c[4] = pos + basis * Vector3(-he.x,  he.y, -he.z)
		c[5] = pos + basis * Vector3( he.x,  he.y, -he.z)
		c[6] = pos + basis * Vector3(-he.x,  he.y,  he.z)
		c[7] = pos + basis * Vector3( he.x,  he.y,  he.z)

		if st == STATE_GROUNDED_FOUNDATION:
			for e in _BOX_EDGES:
				grounded_lines.append(c[e.x])
				grounded_lines.append(c[e.y])
			# Diagonal anchor cross on bottom foundation face
			grounded_lines.append(c[0])
			grounded_lines.append(c[3])
			grounded_lines.append(c[1])
			grounded_lines.append(c[2])
			# Translucent green highlight on bottom + side base cap
			_append_quad(grounded_tris, c[0], c[1], c[3], c[2])
		elif st == STATE_FLOATING_OVERHANG:
			for e in _BOX_EDGES:
				overhang_lines.append(c[e.x])
				overhang_lines.append(c[e.y])
			# Translucent red warning highlight on bottom and top overhang faces
			_append_quad(overhang_tris, c[0], c[1], c[3], c[2])
			_append_quad(overhang_tris, c[4], c[5], c[7], c[6])

			# Vertical red plumb line illustrating air gap below floating overhang
			var clearance: float = clearances[i] if i < clearances.size() else 0.0
			if clearance > 0.02:
				var drop := minf(clearance, 12.0)
				var bottom_center := (c[0] + c[1] + c[2] + c[3]) * 0.25
				var ground_pt := bottom_center - Vector3(0.0, drop, 0.0)
				overhang_lines.append(bottom_center)
				overhang_lines.append(ground_pt)
				var tick := minf(0.18, maxf(0.06, minf(he.x, he.z) * 0.5))
				overhang_lines.append(ground_pt + Vector3(-tick, 0.0, 0.0))
				overhang_lines.append(ground_pt + Vector3( tick, 0.0, 0.0))
				overhang_lines.append(ground_pt + Vector3(0.0, 0.0, -tick))
				overhang_lines.append(ground_pt + Vector3(0.0, 0.0,  tick))
		else:
			for e in _BOX_EDGES:
				supported_lines.append(c[e.x])
				supported_lines.append(c[e.y])

	if not supported_lines.is_empty():
		gizmo.add_lines(supported_lines, get_material("supported_lines", gizmo), false)
	if not grounded_lines.is_empty():
		gizmo.add_lines(grounded_lines, get_material("grounded_lines", gizmo), false)
	if not overhang_lines.is_empty():
		gizmo.add_lines(overhang_lines, get_material("overhang_lines", gizmo), false)

	if not grounded_tris.is_empty():
		gizmo.add_mesh(_build_tri_mesh(grounded_tris), _mat_grounded_fill)
	if not overhang_tris.is_empty():
		gizmo.add_mesh(_build_tri_mesh(overhang_tris), _mat_overhang_fill)


func _draw_terrain_preview(gizmo: EditorNode3DGizmo, tgrid: Dictionary) -> void:
	if not bool(tgrid.get("valid", false)):
		return
	var w: int = int(tgrid.get("width", 0))
	var d: int = int(tgrid.get("depth", 0))
	var pts: PackedVector3Array = tgrid.get("points", PackedVector3Array())
	if w < 2 or d < 2 or pts.size() < w * d:
		return

	var lines := PackedVector3Array()
	var lift := Vector3(0.0, 0.02, 0.0)
	for iz in range(d):
		var row := iz * w
		for ix in range(w):
			var p := pts[row + ix] + lift
			if ix + 1 < w:
				lines.append(p)
				lines.append(pts[row + ix + 1] + lift)
			if iz + 1 < d:
				lines.append(p)
				lines.append(pts[row + w + ix] + lift)

	if not lines.is_empty():
		gizmo.add_lines(lines, get_material("terrain_lines", gizmo), false)


static func _append_quad(dst: PackedVector3Array, a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> void:
	dst.append(a)
	dst.append(b)
	dst.append(c)
	dst.append(a)
	dst.append(c)
	dst.append(d)


static func _build_tri_mesh(verts: PackedVector3Array) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh
