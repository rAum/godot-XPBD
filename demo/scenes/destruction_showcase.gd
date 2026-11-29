extends Node3D

@onready var world: XPBDWorld3D = $XPBDWorld3D
@onready var debris_pool: XPBDDebrisPool3D = $XPBDWorld3D/SharedDebrisPool
@onready var barrel_a: XPBDDestructibleStructure3D = $XPBDWorld3D/BarrelA
@onready var barrel_b: XPBDDestructibleStructure3D = $XPBDWorld3D/BarrelB
@onready var crate_a: XPBDDestructibleStructure3D = $XPBDWorld3D/CrateA
@onready var brick_wall: XPBDDestructibleStructure3D = $XPBDWorld3D/BrickWall
@onready var building: XPBDDestructibleStructure3D = $XPBDWorld3D/TwoStoryBuilding
@onready var fantasy_tower: XPBDDestructibleStructure3D = $XPBDWorld3D/FantasyWatchtower
@onready var sdf_boulder: XPBDDestructibleStructure3D = $XPBDWorld3D/SDFBoulder
@onready var kitbash_arch: XPBDDestructibleStructure3D = $XPBDWorld3D/KitbashArch
@onready var kitbash_source: Node3D = $XPBDWorld3D/KitbashArch/KitbashSource
@onready var banner: XPBDCloth3D = $XPBDWorld3D/BuildingBanner
@onready var guard_skel: Skeleton3D = $XPBDWorld3D/GuardSkeleton
@onready var guard_ragdoll: XPBDRagdoll3D = $XPBDWorld3D/GuardSkeleton/XPBDRagdoll3D
@onready var camera: Camera3D = $Camera3D
@onready var blast_flash: OmniLight3D = $BlastFlash
@onready var stats_label: Label = $HUD/Panel/VBox/StatsLabel

var _structures: Array[XPBDDestructibleStructure3D] = []
var _cannonballs: Array[RigidBody3D] = []
var _stress_overlay: bool = false
var _pillar_stage: int = 0
var _flash_energy: float = 0.0
var _shake_amp: float = 0.0
var _cam_base_pos: Vector3 = Vector3(1.8, 3.9, 10.6)
var _time: float = 0.0

# Lightweight pooled volumetric dust clouds (soft billowing puffs on blast & collapse!)
const MAX_DUST := 96
var _dust_mm: MultiMeshInstance3D
var _dust_pos: PackedVector3Array = PackedVector3Array()
var _dust_vel: PackedVector3Array = PackedVector3Array()
var _dust_age: PackedFloat32Array = PackedFloat32Array()
var _dust_life: PackedFloat32Array = PackedFloat32Array()
var _dust_size: PackedFloat32Array = PackedFloat32Array()
var _dust_cursor: int = 0

var _capture_dir: String = ""
var _capture_frame: int = 0
var _demo_step: int = 0

# Native Godot CharacterBody3D Hero + RayCast3D proving 100% PhysicsServer3D compatibility!
var _hero: CharacterBody3D
var _hero_ray: RayCast3D
var _hero_blocked_count: int = 0
var _hero_passed_breach: bool = false
var _hero_ray_hit_name: String = "None"
var _hero_max_crush_dmg: float = 0.0
var _wall_torch: Node3D
var _torch_detached: bool = false
const VFXControllerScript := preload("res://addons/xpbd_physics/destruction_vfx_controller.gd")
var _nav_rebake_count: int = 0
var _audio_cue_count: int = 0
var _vfx_controller: Node3D

func _ready() -> void:
	_setup_materials()
	_setup_volumetric_dust_pool()
	_build_kitbash_arch()
	sdf_boulder.build_sdf_carvable_box(Vector3(0.56, 1.05, 0.56), XPBDDestructibleStructure3D.MAT_STONE)
	_build_guard_ragdoll()
	_build_godot_hero_walker()
	_build_attached_wall_torch()

	world.wind = Vector3(1.9, 0.15, 0.9)
	world.scan_group_colliders(&"xpbd_collider")

	_structures = [barrel_a, barrel_b, crate_a, brick_wall, building, fantasy_tower, sdf_boulder, kitbash_arch]
	_vfx_controller = VFXControllerScript.new()
	_vfx_controller.auto_discover_siblings = false
	add_child(_vfx_controller)
	for s in _structures:
		_vfx_controller.register_structure(s)
		s.stress_warning.connect(_on_stress_warning)
		s.bond_broken.connect(_on_bond_broken)
		s.island_detached.connect(_on_island_detached)
		s.audio_cue.connect(_on_audio_cue)
		s.navigation_dirty.connect(_on_navigation_dirty)
		s.attachment_detached.connect(_on_attachment_detached)

	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--capture-frames="):
			_capture_dir = arg.trim_prefix("--capture-frames=")
			DirAccess.make_dir_recursive_absolute(_capture_dir)

func _setup_materials() -> void:
	# Procedural concrete courtyard paving tiles shader (grounds shadows & rubble crisply!)
	var floor_shader := Shader.new()
	floor_shader.code = """
shader_type spatial;
varying vec3 wp;
float h21(vec2 p) { p = fract(p * vec2(127.1, 311.7)); p += dot(p, p + 34.5); return fract(p.x * p.y); }
void vertex() { wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
    vec2 tile = wp.xz * 0.5;
    vec2 id = floor(tile);
    vec2 f = fract(tile);
    float seam = smoothstep(0.015, 0.04, f.x) * smoothstep(0.015, 0.04, f.y)
               * smoothstep(0.015, 0.04, 1.0 - f.x) * smoothstep(0.015, 0.04, 1.0 - f.y);
    float tv = h21(id);
    vec3 col = mix(vec3(0.24, 0.25, 0.27), vec3(0.32, 0.33, 0.34), tv) * mix(0.68, 1.0, seam);
    float grime = h21(floor(wp.xz * 6.0));
    col *= (0.92 + 0.14 * grime);
    ALBEDO = col;
    ROUGHNESS = mix(0.92, 0.80, seam);
}
"""
	var floor_mat := ShaderMaterial.new()
	floor_mat.shader = floor_shader
	$Floor/FloorMesh.material_override = floor_mat

	var banner_mat := StandardMaterial3D.new()
	banner_mat.albedo_color = Color(0.80, 0.16, 0.15)
	banner_mat.roughness = 0.65
	banner_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	banner.material = banner_mat

func _setup_volumetric_dust_pool() -> void:
	_dust_pos.resize(MAX_DUST)
	_dust_vel.resize(MAX_DUST)
	_dust_age.resize(MAX_DUST)
	_dust_life.resize(MAX_DUST)
	_dust_size.resize(MAX_DUST)
	for i in range(MAX_DUST):
		_dust_life[i] = 0.0

	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.instance_count = MAX_DUST

	var quad := QuadMesh.new()
	quad.size = Vector2(1.0, 1.0)
	var dust_shader := Shader.new()
	dust_shader.code = """
shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_disabled, unshaded;
uniform sampler2D depth_texture : hint_depth_texture, filter_linear_mipmap;
varying vec4 v_col;
float h21(vec2 p) { p = fract(p * vec2(127.1, 311.7)); p += dot(p, p + 34.5); return fract(p.x * p.y); }
float n2(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1,0)), f.x), mix(h21(i + vec2(0,1)), h21(i + vec2(1,1)), f.x), f.y);
}
void vertex() {
    v_col = COLOR;
    // Camera-facing billboard preserving MultiMesh scale!
    float sx = length(MODEL_MATRIX[0].xyz);
    float sy = length(MODEL_MATRIX[1].xyz);
    MODELVIEW_MATRIX = VIEW_MATRIX * mat4(
        INV_VIEW_MATRIX[0] * sx,
        INV_VIEW_MATRIX[1] * sy,
        INV_VIEW_MATRIX[2] * sx,
        MODEL_MATRIX[3]
    );
}
void fragment() {
    vec2 d = UV * 2.0 - 1.0;
    float r = length(d);
    float cloud = n2(UV * 4.5 + v_col.rg * 7.0) * 0.65 + n2(UV * 9.0) * 0.35;
    float radial = smoothstep(1.0, 0.15, r + (cloud - 0.5) * 0.38);
    float raw_depth = texture(depth_texture, SCREEN_UV).x;
    vec4 upos = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, raw_depth, 1.0);
    float scene_z = upos.z / max(abs(upos.w), 1e-5) * sign(upos.w);
    float soft_fade = clamp((VERTEX.z - scene_z) * 1.35, 0.0, 1.0);
    ALBEDO = mix(v_col.rgb * 0.78, v_col.rgb * 1.12, cloud);
    ALPHA = radial * soft_fade * v_col.a;
}
"""
	var dmat := ShaderMaterial.new()
	dmat.shader = dust_shader
	quad.material = dmat
	mm.mesh = quad

	_dust_mm = MultiMeshInstance3D.new()
	_dust_mm.multimesh = mm
	add_child(_dust_mm)

func _spawn_dust_puff(world_pos: Vector3, count: int, base_size: float, spread: float) -> void:
	for k in range(count):
		var idx: int = _dust_cursor
		_dust_cursor = (_dust_cursor + 1) % MAX_DUST
		_dust_pos[idx] = world_pos + Vector3(randf_range(-0.35, 0.35), randf_range(0.0, 0.35), randf_range(-0.35, 0.35))
		_dust_vel[idx] = Vector3(randf_range(-spread, spread), randf_range(0.5, spread * 1.1), randf_range(-spread, spread))
		_dust_age[idx] = 0.0
		_dust_life[idx] = randf_range(1.1, 2.2)
		_dust_size[idx] = base_size * randf_range(0.75, 1.35)

func _update_dust_pool(delta: float) -> void:
	var mm: MultiMesh = _dust_mm.multimesh
	for i in range(MAX_DUST):
		var life: float = _dust_life[i]
		if life <= 0.0:
			mm.set_instance_transform(i, Transform3D(Basis.IDENTITY.scaled(Vector3.ZERO), Vector3(0, -500, 0)))
			continue
		var age: float = _dust_age[i] + delta
		_dust_age[i] = age
		if age >= life:
			_dust_life[i] = 0.0
			mm.set_instance_transform(i, Transform3D(Basis.IDENTITY.scaled(Vector3.ZERO), Vector3(0, -500, 0)))
			continue
		var t: float = age / life
		_dust_vel[i] *= exp(-2.4 * delta)
		_dust_vel[i].y += 0.35 * delta
		_dust_pos[i] += _dust_vel[i] * delta
		var sc: float = _dust_size[i] * (0.45 + 1.45 * sqrt(t))
		var alpha: float = clampf((1.0 - t) * (1.0 - t) * 0.42, 0.0, 0.45)
		mm.set_instance_transform(i, Transform3D(Basis.IDENTITY.scaled(Vector3(sc, sc * 0.78, sc)), _dust_pos[i]))
		mm.set_instance_color(i, Color(0.76, 0.72, 0.66, alpha))

func _build_kitbash_arch() -> void:
	var lintel := MeshInstance3D.new()
	lintel.name = "ConcreteLintel"
	var lm := BoxMesh.new()
	lm.size = Vector3(2.05, 0.38, 0.48)
	lintel.mesh = lm
	lintel.position = Vector3(0.0, 1.69, 0.0)
	kitbash_source.add_child(lintel)

	var glass_sign := MeshInstance3D.new()
	glass_sign.name = "GlassTrimSign"
	var gm := BoxMesh.new()
	gm.size = Vector3(1.1, 0.48, 0.06)
	glass_sign.mesh = gm
	glass_sign.position = Vector3(0.0, 1.24, 0.0)
	kitbash_source.add_child(glass_sign)

	# Curved Gothic Stone Arch ring baked via SDF-Guided Arbitrary Triangle-Mesh Voronoi Slicer!
	var arch_ring := MeshInstance3D.new()
	arch_ring.name = "StoneArchRing"
	var tm := TorusMesh.new()
	tm.inner_radius = 0.52
	tm.outer_radius = 0.88
	tm.rings = 16
	tm.ring_segments = 10
	arch_ring.mesh = tm
	arch_ring.position = Vector3(0.0, 1.55, 0.0)
	arch_ring.rotation = Vector3(PI * 0.5, 0.0, 0.0)
	kitbash_source.add_child(arch_ring)

	kitbash_arch.bake_mesh_node(kitbash_source, 8, XPBDDestructibleStructure3D.MAT_STONE, 0, 0.12, 0.10, 1.15)

func _build_attached_wall_torch() -> void:
	# Gameplay socket attachment demo: glowing medieval sconce torch mounted onto the Fantasy Watchtower!
	_wall_torch = Node3D.new()
	_wall_torch.name = "TowerTorch"
	var stick := MeshInstance3D.new()
	var sm := CylinderMesh.new()
	sm.top_radius = 0.045
	sm.bottom_radius = 0.03
	sm.height = 0.42
	var smat := StandardMaterial3D.new()
	smat.albedo_color = Color(0.28, 0.18, 0.10)
	sm.material = smat
	stick.mesh = sm
	_wall_torch.add_child(stick)

	var flame := MeshInstance3D.new()
	var fm := SphereMesh.new()
	fm.radius = 0.11
	fm.height = 0.24
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(1.0, 0.65, 0.15)
	fmat.emission_enabled = true
	fmat.emission = Color(1.0, 0.48, 0.08)
	fmat.emission_energy_multiplier = 2.8
	fm.material = fmat
	flame.mesh = fm
	flame.position = Vector3(0.0, 0.24, 0.0)
	_wall_torch.add_child(flame)

	add_child(_wall_torch)
	_mount_wall_torch()

func _mount_wall_torch() -> void:
	if not is_instance_valid(_wall_torch):
		return
	_torch_detached = false
	var anchor: Vector3 = fantasy_tower.global_position + Vector3(-0.98, 2.15, 1.25)
	_wall_torch.global_transform = Transform3D(Basis.IDENTITY.rotated(Vector3.RIGHT, 0.28), anchor)
	fantasy_tower.attach_node_to_chunk(_wall_torch, anchor)

func _on_audio_cue(_world_pos: Vector3, _material: int, _energy: float, _kind: int) -> void:
	_audio_cue_count += 1

func _on_navigation_dirty(_world_bounds: AABB) -> void:
	_nav_rebake_count += 1

func _on_attachment_detached(node: Object, _chunk_idx: int) -> void:
	if node == _wall_torch:
		_torch_detached = true

func _build_guard_ragdoll() -> void:
	var b_pelvis: int = guard_skel.add_bone("Pelvis")
	guard_skel.set_bone_rest(b_pelvis, Transform3D(Basis.IDENTITY, Vector3(0.0, 1.0, 0.0)))
	var b_spine: int = guard_skel.add_bone("Spine")
	guard_skel.set_bone_parent(b_spine, b_pelvis)
	guard_skel.set_bone_rest(b_spine, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.25, 0.0)))
	var b_head: int = guard_skel.add_bone("Head")
	guard_skel.set_bone_parent(b_head, b_spine)
	guard_skel.set_bone_rest(b_head, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.36, 0.0)))
	var b_arm_l: int = guard_skel.add_bone("UpperArmL")
	guard_skel.set_bone_parent(b_arm_l, b_spine)
	guard_skel.set_bone_rest(b_arm_l, Transform3D(Basis.IDENTITY, Vector3(-0.24, 0.28, 0.0)))
	var b_arm_r: int = guard_skel.add_bone("UpperArmR")
	guard_skel.set_bone_parent(b_arm_r, b_spine)
	guard_skel.set_bone_rest(b_arm_r, Transform3D(Basis.IDENTITY, Vector3(0.24, 0.28, 0.0)))
	var b_leg_l: int = guard_skel.add_bone("ThighL")
	guard_skel.set_bone_parent(b_leg_l, b_pelvis)
	guard_skel.set_bone_rest(b_leg_l, Transform3D(Basis.IDENTITY, Vector3(-0.14, -0.06, 0.0)))
	var b_shin_l: int = guard_skel.add_bone("ShinL")
	guard_skel.set_bone_parent(b_shin_l, b_leg_l)
	guard_skel.set_bone_rest(b_shin_l, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))
	var b_leg_r: int = guard_skel.add_bone("ThighR")
	guard_skel.set_bone_parent(b_leg_r, b_pelvis)
	guard_skel.set_bone_rest(b_leg_r, Transform3D(Basis.IDENTITY, Vector3(0.14, -0.06, 0.0)))
	var b_shin_r: int = guard_skel.add_bone("ShinR")
	guard_skel.set_bone_parent(b_shin_r, b_leg_r)
	guard_skel.set_bone_rest(b_shin_r, Transform3D(Basis.IDENTITY, Vector3(0.0, -0.38, 0.0)))
	guard_skel.reset_bone_poses()
	guard_ragdoll.rebuild_ragdoll()

func _build_godot_hero_walker() -> void:
	# Standard Godot CharacterBody3D + RayCast3D interacting directly with PhysicsServer3D!
	_hero = CharacterBody3D.new()
	_hero.name = "GodotHeroWalker"
	_hero.position = Vector3(-4.1, 0.95, 0.45) # Starts in front of BrickWall, walks -Z toward it!
	_hero.add_to_group("xpbd_collider")

	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.28
	cap.height = 1.45
	col.shape = cap
	_hero.add_child(col)

	var body_mi := MeshInstance3D.new()
	var cap_mesh := CapsuleMesh.new()
	cap_mesh.radius = 0.28
	cap_mesh.height = 1.45
	var hmat := StandardMaterial3D.new()
	hmat.albedo_color = Color(0.18, 0.56, 0.92)
	hmat.metallic = 0.35
	hmat.roughness = 0.35
	cap_mesh.material = hmat
	body_mi.mesh = cap_mesh
	_hero.add_child(body_mi)

	var visor_mi := MeshInstance3D.new()
	var vm := BoxMesh.new()
	vm.size = Vector3(0.32, 0.12, 0.12)
	var vmat := StandardMaterial3D.new()
	vmat.albedo_color = Color(0.3, 0.95, 1.0)
	vmat.emission_enabled = true
	vmat.emission = Color(0.25, 0.85, 1.0)
	vmat.emission_energy_multiplier = 1.4
	vm.material = vmat
	visor_mi.mesh = vm
	visor_mi.position = Vector3(0.0, 0.36, -0.25)
	_hero.add_child(visor_mi)

	_hero_ray = RayCast3D.new()
	_hero_ray.position = Vector3(0.0, 0.35, 0.0)
	_hero_ray.target_position = Vector3(0.0, 0.0, -3.5)
	_hero_ray.enabled = true
	_hero.add_child(_hero_ray)

	add_child(_hero)
	world.register_collision_shape(col, 0.35, false)

func _physics_process(delta: float) -> void:
	if not is_instance_valid(_hero):
		return
	# Native Godot RayCast3D query against PhysicsServer3D destructible colliders!
	_hero_ray.force_raycast_update()
	if _hero_ray.is_colliding():
		var col_obj: Object = _hero_ray.get_collider()
		_hero_ray_hit_name = col_obj.name if col_obj != null else "PhysicsBody"
	else:
		_hero_ray_hit_name = "Clear (Breach Open!)"

	# Standard CharacterBody3D walk toward -Z through BrickWall (z = -1.5):
	# Blocked while wall is intact; walks right through the moment the hole opens!
	var target_z: float = -3.4
	var vz: float = -1.65 if _hero.global_position.z > target_z else 0.0
	_hero.velocity.x = 0.0
	_hero.velocity.z = vz
	if not _hero.is_on_floor():
		_hero.velocity.y -= 9.81 * delta
	elif _hero.is_on_wall() and not _hero_ray.is_colliding() and _hero.global_position.z > target_z:
		# Breach is open at chest height -> hop cleanly over the ankle-high broken brick sill!
		_hero.velocity.y = 4.2
	else:
		_hero.velocity.y = 0.0
	_hero.move_and_slide()

	for i in range(_hero.get_slide_collision_count()):
		var kc: KinematicCollision3D = _hero.get_slide_collision(i)
		if kc.get_collider() is XPBDDestructibleStructure3D and absf(kc.get_normal().z) > 0.5:
			_hero_blocked_count += 1
	if _hero.global_position.z < -2.1:
		_hero_passed_breach = true

	# Sample native falling-debris crush momentum around the hero!
	for s in _structures:
		var imp: Dictionary = s.query_impact_at_point(_hero.global_position, 0.75)
		if bool(imp.get("hit", false)):
			_hero_max_crush_dmg = maxf(_hero_max_crush_dmg, float(imp.get("damage_hint", 0.0)))

func _on_stress_warning(world_pos: Vector3, intensity: float) -> void:
	debris_pool.spawn_burst(
		world_pos, Vector3.DOWN, 4,
		0.4, 1.6 + intensity * 0.6,
		Vector3(0.045, 0.045, 0.045),
		Color(0.78, 0.75, 0.70, 0.92),
		2.0
	)
	_spawn_dust_puff(world_pos, 1, 0.55, 0.6)

func _on_bond_broken(world_pos: Vector3, normal: Vector3, intensity: float, material: int) -> void:
	if randf() < 0.24:
		_spawn_dust_puff(world_pos, 1, 0.75 + intensity * 0.25, 1.4)
	# Metallic rebar/steel snap spark bursts!
	if (material == 2 or material == 3) and randf() < 0.35:
		debris_pool.spawn_burst(
			world_pos, normal, 4,
			3.2, 8.8,
			Vector3(0.022, 0.022, 0.09),
			Color(1.0, 0.74, 0.24, 1.0),
			0.55
		)
	# Arcane mana crystal / glacial frost fantasy sparkle bursts!
	elif material == 8 and randf() < 0.65:
		debris_pool.spawn_burst(
			world_pos, normal, 6,
			2.8, 7.6,
			Vector3(0.05, 0.05, 0.11),
			Color(0.76, 0.38, 1.0, 1.0),
			1.4
		)
	elif material == 7 and randf() < 0.55:
		debris_pool.spawn_burst(
			world_pos, normal, 5,
			2.2, 6.2,
			Vector3(0.06, 0.04, 0.08),
			Color(0.66, 0.94, 1.0, 1.0),
			1.6
		)

func _on_island_detached(world_pos: Vector3, intensity: float) -> void:
	_shake_amp = maxf(_shake_amp, clampf(intensity * 0.055, 0.02, 0.14))
	_spawn_dust_puff(world_pos, 3, 1.15 + intensity * 0.25, 1.8)

func _trigger_blast(world_pos: Vector3, radius: float, impulse: float, damage: float) -> void:
	for s in _structures:
		s.apply_blast(world_pos, radius, impulse, damage)
	if world_pos.distance_to(guard_skel.global_position + Vector3(0, 1.0, 0)) < radius + 2.8:
		guard_ragdoll.apply_blast(world_pos, radius + 2.8, impulse * 0.85)
	debris_pool.spawn_burst(
		world_pos, Vector3.UP, 24,
		2.8, 8.2,
		Vector3(0.08, 0.05, 0.10),
		Color(0.74, 0.65, 0.54, 0.95),
		3.8
	)
	_spawn_dust_puff(world_pos, 7, 1.45, 2.8)
	blast_flash.global_position = world_pos + Vector3(0, 0.6, 0)
	_flash_energy = 8.5
	_shake_amp = maxf(_shake_amp, 0.13)

func _raycast_structures(screen_pos: Vector2) -> Dictionary:
	var ro: Vector3 = camera.project_ray_origin(screen_pos)
	var rd: Vector3 = camera.project_ray_normal(screen_pos)
	var best: Dictionary = {"hit": false, "distance": 1e20}
	for s in _structures:
		var res: Dictionary = s.raycast_world(ro, rd, 80.0)
		if bool(res.get("hit", false)) and float(res.get("distance", 1e20)) < float(best["distance"]):
			best = res
	return best

func _launch_cannonball(target_dir: Vector3) -> void:
	var rb := RigidBody3D.new()
	rb.mass = 18.0
	rb.global_position = camera.global_position + target_dir * 1.4
	rb.add_to_group("xpbd_collider")

	var col := CollisionShape3D.new()
	var sph := SphereShape3D.new()
	sph.radius = 0.24
	col.shape = sph
	rb.add_child(col)

	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.24
	sm.height = 0.48
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.18, 0.20, 0.24)
	mat.metallic = 0.85
	mat.roughness = 0.28
	sm.material = mat
	mi.mesh = sm
	rb.add_child(mi)

	add_child(rb)
	world.register_collision_shape(col, 0.35, true)
	rb.linear_velocity = target_dir.normalized() * 19.0 + Vector3(0, 1.5, 0)
	_cannonballs.append(rb)
	if _cannonballs.size() > 8:
		var old: RigidBody3D = _cannonballs.pop_front()
		if is_instance_valid(old):
			old.queue_free()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_LEFT:
			var hit: Dictionary = _raycast_structures(event.position)
			if bool(hit.get("hit", false)):
				_trigger_blast(hit["position"], 1.35, 8.0, 2.1)
			else:
				var ro: Vector3 = camera.project_ray_origin(event.position)
				var rd: Vector3 = camera.project_ray_normal(event.position)
				if absf(rd.y) > 0.001:
					var t: float = (1.1 - ro.y) / rd.y
					if t > 0.5 and t < 60.0:
						_trigger_blast(ro + rd * t, 1.35, 8.0, 2.1)
		elif event.button_index == MOUSE_BUTTON_RIGHT:
			_launch_cannonball(camera.project_ray_normal(event.position))

	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				_trigger_blast(barrel_a.global_position + Vector3(0.55, 0.45, 0.2), 1.80, 9.5, 2.4)
			KEY_2:
				_trigger_blast(brick_wall.global_position + Vector3(0.0, 0.85, 0.0), 0.95, 7.8, 2.0)
			KEY_3:
				var p_offsets: Array[Vector3] = [
					Vector3(-2.36, 1.1,  1.96),
					Vector3(-2.36, 1.1, -1.96),
					Vector3( 2.36, 1.1,  1.96),
					Vector3( 2.36, 1.1, -1.96),
				]
				var off: Vector3 = p_offsets[_pillar_stage % p_offsets.size()]
				_pillar_stage += 1
				_trigger_blast(building.global_position + off, 1.75, 7.5, 2.8)
			KEY_4:
				_trigger_blast(fantasy_tower.global_position + Vector3(0.0, 1.35, 0.05), 2.15, 8.8, 3.2)
			KEY_5:
				# Real-time volumetric CSG SDF crater carving straight out of solid stone boulder!
				var hit_p: Vector3 = sdf_boulder.global_position + Vector3(randf_range(-0.35, 0.35), randf_range(0.45, 0.95), 0.55)
				sdf_boulder.carve_sdf_crater(hit_p, 0.42, 0.12)
				_spawn_dust_puff(hit_p, 3, 0.85, 1.8)
			KEY_F:
				# Fantasy Fire spell: ignites timber & crates with spreading embers that weaken & collapse wood!
				crate_a.ignite_at(crate_a.global_position + Vector3(0.0, 0.5, 0.0), 1.4, 0.95)
				fantasy_tower.ignite_at(fantasy_tower.global_position + Vector3(0.0, 2.25, 0.0), 2.2, 0.95)
			KEY_S:
				_stress_overlay = not _stress_overlay
				for s in _structures:
					s.show_stress_overlay = _stress_overlay
			KEY_D:
				debris_pool.backend = 1 if debris_pool.backend == 0 else 0
			KEY_7:
				_apply_quality_profile(1) # Low-End PC / Steam Deck 90Hz
			KEY_8:
				_apply_quality_profile(0) # Balanced / Steam Deck 60Hz
			KEY_9:
				_apply_quality_profile(2) # Desktop High / Ultra
			KEY_R:
				_reset_all()

func _apply_quality_profile(profile_idx: int) -> void:
	world.performance_profile = profile_idx
	debris_pool.reset_pool()
	_reset_all()

func _reset_all() -> void:
	_pillar_stage = 0
	debris_pool.clear_debris()
	for i in range(MAX_DUST):
		_dust_life[i] = 0.0
	for rb in _cannonballs:
		if is_instance_valid(rb):
			rb.queue_free()
	_cannonballs.clear()
	for s in _structures:
		if s == kitbash_arch:
			kitbash_arch.bake_mesh_node(kitbash_source, 8, XPBDDestructibleStructure3D.MAT_STONE, 0, 0.12, 0.10, 1.15)
		elif s == sdf_boulder:
			sdf_boulder.build_sdf_carvable_box(Vector3(0.56, 1.05, 0.56), XPBDDestructibleStructure3D.MAT_STONE)
		else:
			s.rebuild_structure()
	if is_instance_valid(_vfx_controller):
		_vfx_controller.clear_particles()
	_nav_rebake_count = 0
	_audio_cue_count = 0
	_mount_wall_torch()
	guard_ragdoll.reset_pose()
	banner.rebuild_cloth()
	if is_instance_valid(_hero):
		_hero.global_position = Vector3(-4.1, 0.95, 0.45)
		_hero.velocity = Vector3.ZERO
		_hero_blocked_count = 0
		_hero_passed_breach = false
		_hero_max_crush_dmg = 0.0

func _run_auto_demo_timeline() -> void:
	var pan: float = sin(_time * 0.45) * 1.45
	camera.position = Vector3(1.5 + pan, 4.1 + sin(_time * 0.35) * 0.3, 11.4 - _time * 0.16)
	camera.look_at(Vector3(1.4, 1.9, -0.3), Vector3.UP)

	if _demo_step == 0 and _time >= 0.45:
		_demo_step = 1
		# Ignite wooden timber deck of Fantasy Watchtower + blast barrels + carve first volumetric SDF crater in stone monolith!
		fantasy_tower.ignite_at(fantasy_tower.global_position + Vector3(0.0, 2.25, 0.0), 2.2, 0.95)
		_trigger_blast(barrel_a.global_position + Vector3(0.65, 0.45, 0.2), 1.9, 9.5, 2.5)
		sdf_boulder.carve_sdf_crater(sdf_boulder.global_position + Vector3(-0.30, 1.05, 0.22), 0.68, 0.07)
	elif _demo_step == 1 and _time >= 1.50:
		_demo_step = 2
		# Irregular jagged Voronoi masonry breach + slice completely through the SDF stone monolith waist -> top half splits off & falls!
		_trigger_blast(brick_wall.global_position + Vector3(0.0, 0.55, 0.0), 1.30, 8.6, 2.8)
		sdf_boulder.carve_sdf_crater(sdf_boulder.global_position + Vector3(0.32, 1.05, 0.0), 0.78, 0.07)
		sdf_boulder.carve_sdf_crater(sdf_boulder.global_position + Vector3(-0.30, 1.05, -0.34), 0.68, 0.07)
	elif _demo_step == 2 and _time >= 2.25:
		_demo_step = 3
		# Enable live 6-DOF equilibrium stress overlay + demolish front-left concrete pillar!
		_stress_overlay = true
		for s in _structures:
			s.show_stress_overlay = true
		_trigger_blast(building.global_position + Vector3(-2.36, 1.1, 1.96), 1.85, 7.2, 3.0)
	elif _demo_step == 3 and _time >= 2.95:
		_demo_step = 4
		# Demolish front-right & back-left columns -> 2nd floor cracks under its own 22-ton weight & pancakes DOWNWARD!
		_trigger_blast(building.global_position + Vector3( 2.36, 1.1,  1.96), 1.85, 7.2, 3.0)
		_trigger_blast(building.global_position + Vector3(-2.36, 1.1, -1.96), 1.85, 7.2, 3.0)
		var bp: Vector3 = banner.global_position
		banner.tear_along_segment(bp + Vector3(-0.75, -0.08, 0.0), bp + Vector3(0.75, -0.08, 0.0), 0.22)
	elif _demo_step == 4 and _time >= 3.40:
		_demo_step = 5
		_stress_overlay = false
		for s in _structures:
			s.show_stress_overlay = false
		# Fireball inside the Fantasy Stone + Cobblestone + Timber + Ice + Arcane Crystal Watchtower!
		_trigger_blast(fantasy_tower.global_position + Vector3(0.0, 1.35, 0.05), 2.15, 8.8, 3.2)

func _process(delta: float) -> void:
	_time += delta
	_update_dust_pool(delta)

	if _capture_dir.is_empty():
		var move := Vector3.ZERO
		if Input.is_key_pressed(KEY_W): move.z -= 1.0
		if Input.is_key_pressed(KEY_S): move.z += 1.0
		if Input.is_key_pressed(KEY_A): move.x -= 1.0
		if Input.is_key_pressed(KEY_D): move.x += 1.0
		if Input.is_key_pressed(KEY_Q): move.y -= 1.0
		if Input.is_key_pressed(KEY_E): move.y += 1.0
		if move.length_squared() > 0.001:
			_cam_base_pos += camera.global_basis * (move.normalized() * delta * 6.5)

		var shake := Vector3(
			sin(_time * 57.0) * _shake_amp,
			cos(_time * 63.0) * _shake_amp,
			sin(_time * 49.0) * _shake_amp * 0.5
		)
		camera.position = _cam_base_pos + shake
		camera.look_at(Vector3(0.3, 1.8, -0.5), Vector3.UP)
	else:
		_run_auto_demo_timeline()

	_flash_energy = maxf(0.0, _flash_energy - delta * 26.0)
	blast_flash.light_energy = _flash_energy
	_shake_amp = maxf(0.0, _shake_amp - delta * 0.42)

	var tel: Dictionary = world.get_telemetry()
	var bs: Dictionary = building.get_stats()
	var ws: Dictionary = brick_wall.get_stats()
	var ds: Dictionary = debris_pool.get_stats()

	var total_islands: int = 0
	var total_chunks: int = 0
	var total_rebar: int = 0
	var total_hinges: int = 0
	var total_crushes: int = 0
	var total_static_phys: int = 0
	var total_kin_phys: int = 0
	var total_baked_rubble: int = 0
	var total_burning: int = 0
	for s in _structures:
		var st: Dictionary = s.get_stats()
		total_islands += int(st.get("active_islands", 0))
		total_chunks += int(st.get("total_chunks", 0))
		total_rebar += int(st.get("rebar_stubs", 0))
		total_hinges += int(st.get("active_hinges", 0))
		total_crushes += int(st.get("static_crush_hits", 0))
		total_static_phys += int(st.get("static_physics_shapes_active", 0))
		total_kin_phys += int(st.get("kinematic_physics_bodies_active", 0))
		total_baked_rubble += int(st.get("baked_rubble_shapes", 0))
		total_burning += int(st.get("burning_chunks", 0))

	var hero_state: String = "WALKED THROUGH BREACH!" if _hero_passed_breach else ("BLOCKED BY WALL (%d)" % _hero_blocked_count if _hero_blocked_count > 0 else "APPROACHING WALL")
	var torch_state: String = "DETACHED!" if _torch_detached else "MOUNTED"

	stats_label.text = (
		"FPS: %d  |  Tier: %s  |  XPBD EMA: %.2f ms / %.1f ms  |  Voronoi Cells: %d  |  Burning: %d  |  Torch: %s\n" % [
			Engine.get_frames_per_second(), str(bs.get("quality_tier", "BALANCED")),
			float(tel.get("ema_ms", 0.0)), float(tel.get("budget_ms", 3.5)),
			total_chunks, total_burning, torch_state
		]
		+ "Godot Physics: %d static / %d kin / %d rubble  |  Hero: %s  |  RayCast3D: %s\n" % [
			total_static_phys, total_kin_phys, total_baked_rubble, hero_state, _hero_ray_hit_name
		]
		+ "Audio: %d  |  Nav: %d  |  SDF: %d vox / %d split  |  VFX: %d  |  Crushes: %d  |  GPU Debris: %d" % [
			_audio_cue_count, _nav_rebake_count,
			int(sdf_boulder.get_stats().get("sdf_carved_voxels", 0)),
			int(sdf_boulder.get_stats().get("sdf_split_chunks", 0)),
			_vfx_controller.get_total_spawned() if is_instance_valid(_vfx_controller) else 0,
			total_crushes, int(ds.get("total_spawned", 0))
		]
	)

	if not _capture_dir.is_empty():
		if _capture_frame % 2 == 0:
			var img: Image = get_viewport().get_texture().get_image()
			if img != null:
				img.save_png(_capture_dir.path_join("frame_%04d.png" % (_capture_frame / 2)))
		_capture_frame += 1
		if _time >= 5.8:
			get_tree().quit()
