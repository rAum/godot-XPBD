@tool
extends EditorPlugin

const DestructionInspectorPlugin = preload("res://addons/xpbd_physics/destruction_inspector_plugin.gd")
var _destruction_inspector: EditorInspectorPlugin

func _enter_tree() -> void:
	_destruction_inspector = DestructionInspectorPlugin.new()
	add_inspector_plugin(_destruction_inspector)
	print("[XPBD Physics] GDExtension addon enabled (Godot 4.7+ Steam Deck Hybrid C++/Vulkan + SDF Baker).")

func _exit_tree() -> void:
	if _destruction_inspector != null:
		remove_inspector_plugin(_destruction_inspector)
		_destruction_inspector = null
