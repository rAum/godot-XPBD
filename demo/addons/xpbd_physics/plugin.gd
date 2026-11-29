@tool
extends EditorPlugin

const DestructionInspectorPlugin = preload("res://addons/xpbd_physics/destruction_inspector_plugin.gd")
const DestructionGizmoPlugin = preload("res://addons/xpbd_physics/destruction_gizmo_plugin.gd")
const TOOL_MENU_RIG := "XPBD: Setup Destruction Rig in Current Scene"

var _destruction_inspector: EditorInspectorPlugin
var _destruction_gizmo: EditorNode3DGizmoPlugin

func _enter_tree() -> void:
	_destruction_inspector = DestructionInspectorPlugin.new()
	add_inspector_plugin(_destruction_inspector)
	_destruction_gizmo = DestructionGizmoPlugin.new()
	add_node_3d_gizmo_plugin(_destruction_gizmo)
	add_tool_menu_item(TOOL_MENU_RIG, _on_setup_destruction_rig)
	print("[XPBD Physics] GDExtension addon enabled (Godot 4.7+ Steam Deck Hybrid C++/Vulkan + SDF Baker + 3D Foundation Gizmo).")

func _exit_tree() -> void:
	remove_tool_menu_item(TOOL_MENU_RIG)
	if _destruction_gizmo != null:
		remove_node_3d_gizmo_plugin(_destruction_gizmo)
		_destruction_gizmo = null
	if _destruction_inspector != null:
		remove_inspector_plugin(_destruction_inspector)
		_destruction_inspector = null

func _on_setup_destruction_rig() -> void:
	var root := get_editor_interface().get_edited_scene_root()
	if root != null:
		DestructionInspectorPlugin._ensure_level_rig(root)
	else:
		push_warning("[XPBD Setup] No active edited scene.")
