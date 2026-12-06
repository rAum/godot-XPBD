extends SceneTree
# Headless smoke test for the XPBDDestructibleStructure3D chunk API (state readback, signals, cuts,
# release/destroy, rotated/convex chunks, manual bonds, save state). Run from the repo root:
#   godot --headless --path demo -s tests/destruction_api_smoke.gd

const S := preload("res://tests/destruction_api_checks.gd")

func _initialize() -> void:
	var runner: Node = S.new()
	root.add_child(runner)
