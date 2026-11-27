@tool
extends EditorPlugin

func _enter_tree() -> void:
	print("[XPBD Physics] GDExtension addon enabled (Godot 4.7+ Steam Deck Hybrid C++/Vulkan).")

func _exit_tree() -> void:
	pass
