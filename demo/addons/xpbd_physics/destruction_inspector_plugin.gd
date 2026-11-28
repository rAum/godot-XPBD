@tool
extends EditorInspectorPlugin

var _bake_cells: int = 12
var _bake_material: int = 5
var _bake_pattern: int = 0

func _can_handle(object: Object) -> bool:
	return object != null and object.get_class() == "XPBDDestructibleStructure3D"

func _parse_begin(object: Object) -> void:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 6)

	var header := Label.new()
	header.text = "XPBD Destruction Baker & Tools (SDF Voronoi + .xpbd_dest)"
	box.add_child(header)

	# Row 0: Artist bake parameters (cell count, material, fracture pattern)
	var cfg_row := HBoxContainer.new()
	var cells_lbl := Label.new()
	cells_lbl.text = "Cells:"
	cfg_row.add_child(cells_lbl)

	var cells_spin := SpinBox.new()
	cells_spin.min_value = 4
	cells_spin.max_value = 64
	cells_spin.value = _bake_cells
	cells_spin.value_changed.connect(func(v: float): _bake_cells = int(v))
	cfg_row.add_child(cells_spin)

	var mat_opt := OptionButton.new()
	for m_name in ["Wood", "Brick", "Concrete", "Steel", "Glass", "Stone", "Timber", "Ice", "Crystal", "Cobble"]:
		mat_opt.add_item(m_name)
	mat_opt.selected = _bake_material
	mat_opt.item_selected.connect(func(idx: int): _bake_material = idx)
	mat_opt.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	cfg_row.add_child(mat_opt)

	var pat_opt := OptionButton.new()
	for p_name in ["Isotropic", "Wood Splinter", "Radial"]:
		pat_opt.add_item(p_name)
	pat_opt.selected = _bake_pattern
	pat_opt.item_selected.connect(func(idx: int): _bake_pattern = idx)
	cfg_row.add_child(pat_opt)
	box.add_child(cfg_row)

	# Row 1: Bake & Import actions
	var row1 := HBoxContainer.new()
	var btn_bake_sdf := Button.new()
	btn_bake_sdf.text = "Bake Child Meshes (SDF)"
	btn_bake_sdf.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_bake_sdf.pressed.connect(func():
		var count: int = object.bake_mesh_node(object, _bake_cells, _bake_material, _bake_pattern, 0.10, 0.08, 1.15)
		print("[XPBD Baker] SDF-sliced child meshes into %d Voronoi chunks." % count)
	)
	row1.add_child(btn_bake_sdf)

	var btn_import_glb := Button.new()
	btn_import_glb.text = "Import Pre-Fractured GLB"
	btn_import_glb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_import_glb.pressed.connect(func():
		var count: int = object.import_prefractured_scene(object, _bake_material, 0.10, 0.08, 1.15)
		print("[XPBD Baker] Imported %d multi-surface pre-fractured chunks (exact signed volume)." % count)
	)
	row1.add_child(btn_import_glb)
	box.add_child(row1)

	# Row 2: Disk Baking, Ground Auto-Detect & Stress Preview
	var row2 := HBoxContainer.new()
	var btn_save := Button.new()
	btn_save.text = "Save .xpbd_dest"
	btn_save.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_save.pressed.connect(func():
		var path: String = str(object.baked_asset_path)
		if path.is_empty():
			path = "res://%s.xpbd_dest" % str(object.name).to_snake_case()
			object.baked_asset_path = path
		var ok: bool = object.bake_to_file(path)
		print("[XPBD Baker] Save '%s' -> %s" % [path, "OK" if ok else "FAILED"])
	)
	row2.add_child(btn_save)

	var btn_ground := Button.new()
	btn_ground.text = "Auto Ground Y"
	btn_ground.pressed.connect(func():
		var gy: float = object.detect_ground_y(25.0)
		print("[XPBD Baker] Detected local ground_y = %.3f" % gy)
	)
	row2.add_child(btn_ground)

	var btn_stress := Button.new()
	btn_stress.text = "6-DOF Stress"
	btn_stress.pressed.connect(func():
		object.show_stress_overlay = not bool(object.show_stress_overlay)
	)
	row2.add_child(btn_stress)
	box.add_child(row2)

	add_custom_control(box)
