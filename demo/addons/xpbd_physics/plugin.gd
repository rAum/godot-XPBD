@tool
extends EditorPlugin

const DestructionInspectorPlugin = preload("res://addons/xpbd_physics/destruction_inspector_plugin.gd")
const TOOL_MENU_RIG := "XPBD: Setup Destruction Rig in Current Scene"

var _destruction_inspector: EditorInspectorPlugin

func _enter_tree() -> void:
	_destruction_inspector = DestructionInspectorPlugin.new()
	add_inspector_plugin(_destruction_inspector)
	add_tool_menu_item(TOOL_MENU_RIG, _on_setup_destruction_rig)
	print("[XPBD Physics] GDExtension addon enabled (Godot 4.7+ Steam Deck Hybrid C++/Vulkan + SDF Baker).")

func _exit_tree() -> void:
	remove_tool_menu_item(TOOL_MENU_RIG)
	if _destruction_inspector != null:
		remove_inspector_plugin(_destruction_inspector)
		_destruction_inspector = null

func _on_setup_destruction_rig() -> void:
	var root := get_editor_interface().get_edited_scene_root()
	if root != null:
		DestructionInspectorPlugin._ensure_level_rig(root)
	else:
		push_warning("[XPBD Setup] No active edited scene.")
