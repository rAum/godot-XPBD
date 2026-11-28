@tool
extends EditorInspectorPlugin

func _can_handle(object: Object) -> bool:
	return object != null and object.get_class() == "XPBDDestructibleStructure3D"

func _parse_begin(object: Object) -> void:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 6)

	var header := Label.new()
	header.text = "XPBD Destruction Baker (SDF Voronoi + .xpbd_dest)"
	box.add_child(header)

	var row1 := HBoxContainer.new()
	var btn_bake_sdf := Button.new()
	btn_bake_sdf.text = "Bake Child Meshes (SDF Voronoi)"
	btn_bake_sdf.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_bake_sdf.pressed.connect(func():
		var count: int = object.bake_mesh_node(object, 12, 5, 0, 0.10, 0.08, 1.15)
		print("[XPBD Baker] SDF-sliced child meshes into %d Voronoi chunks." % count)
	)
	row1.add_child(btn_bake_sdf)

	var btn_import_glb := Button.new()
	btn_import_glb.text = "Import Pre-Fractured GLB"
	btn_import_glb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_import_glb.pressed.connect(func():
		var count: int = object.import_prefractured_scene(object, 5, 0.10, 0.08, 1.15)
		print("[XPBD Baker] Imported %d multi-surface pre-fractured chunks (exact signed volume)." % count)
	)
	row1.add_child(btn_import_glb)
	box.add_child(row1)

	var row2 := HBoxContainer.new()
	var btn_save := Button.new()
	btn_save.text = "Save .xpbd_dest Asset"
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

	var btn_stress := Button.new()
	btn_stress.text = "Toggle 6-DOF Stress"
	btn_stress.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_stress.pressed.connect(func():
		object.show_stress_overlay = not bool(object.show_stress_overlay)
	)
	row2.add_child(btn_stress)
	box.add_child(row2)

	add_custom_control(box)
