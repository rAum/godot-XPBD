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
	header.text = "XPBD Destruction Baker & Presets (SDF Voronoi + .xpbd_dest)"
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

	# Row 2b: Sloped Terrain Sampling & Foundation Gizmo Tools
	var status_lbl := RichTextLabel.new()
	status_lbl.bbcode_enabled = true
	status_lbl.fit_content = true
	status_lbl.scroll_active = false

	var refresh_status := func():
		if object == null or not object.has_method("get_chunk_grounding_diagnostics"):
			status_lbl.text = ""
			return
		var diag: Dictionary = object.get_chunk_grounding_diagnostics(-1.0, true)
		var g: int = int(diag.get("grounded_count", 0))
		var s: int = int(diag.get("supported_count", 0))
		var f: int = int(diag.get("floating_overhang_count", 0))
		var src: String = str(diag.get("source", "solver"))
		var terr: String = "Terrain: ON" if (object.has_method("has_terrain_heightfield") and bool(object.has_terrain_heightfield())) else "Terrain: Flat"
		status_lbl.text = "[color=#38f268]Grounded: %d[/color]  |  [color=#8ec4f8]Supported: %d[/color]  |  [color=#ff4842]Floating/Overhang: %d[/color]  [color=#aaaaaa](%s, %s)[/color]" % [g, s, f, src, terr]

	var row2b := HBoxContainer.new()
	var btn_terrain := Button.new()
	btn_terrain.text = "Sample Terrain"
	btn_terrain.tooltip_text = "Samples a sloped/mountain terrain heightfield around this structure so rubble tumbles down hills."
	btn_terrain.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_terrain.pressed.connect(func():
		var ok: bool = object.sample_terrain_heightfield()
		object.update_gizmos()
		refresh_status.call()
		print("[XPBD Terrain] Sampled sloped heightfield -> %s" % ("OK" if ok else "NO HIT"))
	)
	row2b.add_child(btn_terrain)

	var btn_reground := Button.new()
	btn_reground.text = "Re-Ground Chunks"
	btn_reground.tooltip_text = "Recomputes grounded foundation chunks (green) against the terrain/floor beneath this .glb."
	btn_reground.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_reground.pressed.connect(func():
		var n_grounded: int = object.recompute_grounded_chunks(-1.0, true)
		var diag: Dictionary = object.get_chunk_grounding_diagnostics(-1.0, true)
		object.update_gizmos()
		refresh_status.call()
		print("[XPBD Foundation] Grounded=%d (green), Supported=%d, Floating/Overhang=%d (red)" % [
			n_grounded,
			int(diag.get("supported_count", 0)),
			int(diag.get("floating_overhang_count", 0))
		])
	)
	row2b.add_child(btn_reground)

	var btn_gizmo := Button.new()
	btn_gizmo.text = "3D Gizmo"
	btn_gizmo.tooltip_text = "Toggle green grounded foundation vs. red floating overhang 3D viewport gizmo."
	btn_gizmo.pressed.connect(func():
		object.show_foundation_gizmo = not bool(object.show_foundation_gizmo)
		object.update_gizmos()
		refresh_status.call()
	)
	row2b.add_child(btn_gizmo)
	box.add_child(row2b)
	box.add_child(status_lbl)

	# Keep live status synced after Bake / Import / Auto Ground Y actions too
	btn_bake_sdf.pressed.connect(func(): refresh_status.call())
	btn_import_glb.pressed.connect(func(): refresh_status.call())
	btn_ground.pressed.connect(func(): refresh_status.call())
	refresh_status.call()

	# Row 3: Zero-Code .tres Preset Picker (Material or Tuning Profile!)
	var row3 := HBoxContainer.new()
	var preset_lbl := Label.new()
	preset_lbl.text = "Apply .tres:"
	row3.add_child(preset_lbl)

	var picker := EditorResourcePicker.new()
	picker.base_type = "Resource"
	picker.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	picker.resource_changed.connect(func(res: Resource):
		if res != null and res.has_method("apply_to"):
			res.apply_to(object)
			print("[XPBD Baker] Applied preset '%s' to %s." % [res.resource_path, object.name])
		elif res != null:
			push_warning("[XPBD Baker] Selected resource is not an XPBDDestructionMaterialPreset or XPBDDestructionTuningProfile.")
	)
	row3.add_child(picker)

	var btn_rig := Button.new()
	btn_rig.text = "Ensure Level Rig"
	btn_rig.tooltip_text = "Auto-creates XPBDWorld3D + XPBDDebrisPool3D + XPBDDestructionVFXController in the current scene if missing."
	btn_rig.pressed.connect(func():
		_ensure_level_rig(object)
	)
	row3.add_child(btn_rig)
	box.add_child(row3)

	add_custom_control(box)


static func _ensure_level_rig(context_node: Object) -> void:
	var root: Node = null
	if context_node is Node and context_node.get_tree() != null:
		root = context_node.get_tree().edited_scene_root
	if root == null:
		push_warning("[XPBD Setup] Open a 3D scene first to create the XPBD Destruction Level Rig.")
		return

	var world: Node = _find_by_class(root, "XPBDWorld3D")
	if world == null:
		world = ClassDB.instantiate("XPBDWorld3D")
		world.name = "XPBDWorld3D"
		root.add_child(world)
		world.owner = root
		print("[XPBD Setup] Added XPBDWorld3D to '%s'." % root.name)

	var pool: Node = _find_by_class(root, "XPBDDebrisPool3D")
	if pool == null:
		pool = ClassDB.instantiate("XPBDDebrisPool3D")
		pool.name = "SharedDebrisPool"
		world.add_child(pool)
		pool.owner = root
		print("[XPBD Setup] Added XPBDDebrisPool3D under XPBDWorld3D.")

	var vfx: Node = root.find_child("DestructionVFX", true, false)
	if vfx == null:
		var vfx_script = load("res://addons/xpbd_physics/destruction_vfx_controller.gd")
		if vfx_script != null:
			vfx = vfx_script.new()
			vfx.name = "DestructionVFX"
			world.add_child(vfx)
			vfx.owner = root
			print("[XPBD Setup] Added XPBDDestructionVFXController under XPBDWorld3D.")

	print("[XPBD Setup] Destruction Level Rig ready!")


static func _find_by_class(node: Node, target_class: String) -> Node:
	if node.get_class() == target_class:
		return node
	for child in node.get_children():
		var found := _find_by_class(child, target_class)
		if found != null:
			return found
	return null
