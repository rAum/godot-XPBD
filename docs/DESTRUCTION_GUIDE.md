# XPBD Structural Destruction — Quick Setup & Production Guide (Godot 4.7+)

A drop-in, Steam Deck minspec (**0.015–0.087 ms/frame**) Hybrid **Voronoi + Narrow-Band SDF + 6-DOF Equilibrium + Native `PhysicsServer3D`** structural destruction subsystem.

---

## 1. 30-Second Scene Setup

1. Copy `addons/xpbd_physics/` into your Godot 4.7+ project's `res://addons/xpbd_physics/` and enable **XPBD Physics** in **Project → Project Settings → Plugins**.
2. Set up the shared level rig in **1 click** (choose either):
   - **Menu:** **Project → Tools → XPBD: Setup Destruction Rig in Current Scene**, OR
   - **Prefab:** Drag `res://addons/xpbd_physics/prefabs/destruction_level_rig.tscn` into your scene (adds `XPBDWorld3D` + `XPBDDebrisPool3D` + `XPBDDestructionVFXController`), OR
   - **Inspector:** Select any `XPBDDestructibleStructure3D` and click **Ensure Level Rig**.
3. Add an `XPBDDestructibleStructure3D` as a child of `XPBDWorld3D`:
   - Pick a built-in `preset` (`Wooden_Barrel`, `Wooden_Crate`, `Brick_Wall`, `Two_Story_Building`, `Fantasy_Watchtower`), **or** bake your own mesh (Section 2 below).
4. Add your `CharacterBody3D` player, enemies, and `RigidBody3D` projectiles to group `"xpbd_collider"` for automatic two-way collisions, rubble kicking, and high-speed smash-through impacts.

---

## 2. Baking Your Own Artist Meshes (`.glb`, `.obj`, Blender Cell Fracture)

### Workflow A — Bake Any Solid / Curved / Hollow Mesh via SDF Voronoi (Zero Blender Prep!)
Works on curved arches, columns, statues, walls, barrels, and imported `.glb` assets while preserving **100% of exterior UVs & normals** and placing **zero ghost shards** inside hollow archways.

1. Place your `MeshInstance3D` (or imported `.glb` scene) as a child of `XPBDDestructibleStructure3D`.
2. In the Inspector top panel, choose **Cells**, **Material**, and **Pattern** (`Isotropic`, `Wood Splinter`, `Radial`) and click **Bake Child Meshes (SDF)**.
3. Click **Save `.xpbd_dest`** — this writes a compact binary asset (`~300–400 KB`) and binds `baked_asset_path`. At runtime it restores in **`~0.1 ms`** with zero hitching!

```gdscript
# Equivalent GDScript API:
structure.bake_mesh_node($GothicArchMesh, 16, XPBDDestructibleStructure3D.MAT_STONE, 0, 0.10, 0.08, 1.15)
structure.bake_to_file("res://assets/baked/gothic_arch.xpbd_dest")
# In production: simply set structure.baked_asset_path = "res://assets/baked/gothic_arch.xpbd_dest"
```

### Workflow B — Import Pre-Fractured Blender Cell Fracture `.glb`
1. In Blender, apply **Cell Fracture** with a second material slot assigned to interior faces (Surface 1+ is automatically tagged `is_interior = 1.0`!).
2. Export as `.glb`, place as a child of `XPBDDestructibleStructure3D`, and click **Import Pre-Fractured GLB** → **Save `.xpbd_dest`**.

### Workflow C — Real-Time Volumetric SDF Crater Carving & Cut-in-Half Splitting
No pre-fracture seams at all — carve organic raw stone craters, tunnels, or slice stone pillars completely in half at runtime (updates live `PhysicsServer3D` concave collision and detaches severed floating halves into falling rigid islands automatically!):

```gdscript
# Monolith / pillar or organic boulder:
pillar.build_sdf_carvable_box(Vector3(0.6, 1.2, 0.6), XPBDDestructibleStructure3D.MAT_STONE)
# or: boulder.build_sdf_carvable_rock(Vector3(0.9, 0.75, 0.85), XPBDDestructibleStructure3D.MAT_STONE)

# Carve jagged craters at runtime (auto-updates concave collider + splits severed tops!):
pillar.carve_sdf_crater(hit_world_pos, 0.65, 0.08)
```

---

## 3. Gameplay Combat, Materials, Fire & Godot Physics

### Demolition & Fantasy Damage Types
```gdscript
# Explosive siege blast:
structure.apply_blast(hit_pos, 1.8, 9.0, 2.5, XPBDDestructibleStructure3D.DMG_EXPLOSIVE)

# Melee / arrow / warhammer / arcane hit:
structure.apply_impact(hit_pos, hit_vel * 8.0, 0.75, 1.4, XPBDDestructibleStructure3D.DMG_BLUNT)

# Spreading fire on WOOD / TIMBER_LOG (chars black with ember veins & collapses burning roofs):
structure.ignite_at(hit_pos, 1.5, 0.95)

# Check falling rubble crush damage against player/enemy CharacterBody3D:
var hit: Dictionary = structure.query_impact_at_point(player.global_position, 0.7)
if hit.hit and hit.damage_hint > 15.0:
    player.take_damage(hit.damage_hint)
```

- **10 Built-in Materials:** `MAT_WOOD`, `MAT_BRICK`, `MAT_CONCRETE`, `MAT_STEEL`, `MAT_GLASS`, `MAT_STONE`, `MAT_TIMBER_LOG`, `MAT_ICE` (sliding `friction=0.06`), `MAT_CRYSTAL` (bouncy emissive shatter), `MAT_COBBLESTONE` (crumbly mortar avalanches).
- **8 Damage Types:** `DMG_GENERIC`, `DMG_BLUNT`, `DMG_SLASH`, `DMG_PIERCE`, `DMG_FIRE`, `DMG_FROST`, `DMG_EXPLOSIVE`, `DMG_ARCANE`.

### Gameplay Sockets, Audio, AI Navmesh & Save/Load
- **Mount torches / banners / doors:** `structure.attach_node_to_chunk($WallTorch, $WallTorch.global_position)` — emits `attachment_detached(node, chunk_idx)` when broken loose.
- **Spatial Audio:** Connect `audio_cue(world_pos, material, energy, event_kind)` (automatically throttled/coalesced per material).
- **AI Navigation:** Connect `navigation_dirty(world_bounds: AABB)` to trigger `NavigationRegion3D.bake_navigation_mesh()`.
- **Save/Load & Multiplayer Delta:** `var bytes := structure.serialize_destruction_state()` / `structure.apply_destruction_state(bytes)`. Stores broken bonds, burn, removed chunks and one pose per rigid body, so settled rubble reloads where it lay (2 bytes per chunk + 1 bit per bond + 20 bytes per rigid body, plus 12 bytes of linear and angular velocity for each body that is still moving, so a save taken mid-collapse resumes mid-collapse). Apply it onto a freshly built structure with the same chunk count; blobs written by older versions still load. If you split chunks at runtime (see below), replay the same splits before applying a blob, because a split adds a chunk.

### Reading Chunk State on the CPU (No GPU Palette Readback)
Chunk transforms live in the solver; read them directly instead of pulling the palette texture off the GPU:

```gdscript
var xforms: Array[Transform3D] = structure.get_chunk_transforms()      # structure-local; pass true for world space
var states: PackedInt32Array = structure.get_chunk_states()            # CHUNK_STATE_STATIC / FALLING / SLEEPING / DESTROYED
var one := structure.get_chunk_transform(chunk_id, true)               # single chunk, world space
var body := structure.get_chunk_island(chunk_id)                       # rigid-body id, -1 while standing

structure.chunks_released.connect(func(chunk_ids: PackedInt32Array, island_id: int): ...)  # chunks let go as one rigid body
structure.island_slept.connect(func(island_id: int, chunk_ids: PackedInt32Array): ...)     # that body came to rest
structure.chunk_removed.connect(func(chunk_id: int): ...)                                  # demoted to visual debris / destroyed
```

`chunks_released` fires every time a new rigid body forms, so it also fires when a falling body breaks apart again (the chunks get a new `island_id`). `island_detached(world_pos, intensity)` is unchanged.

### Blade Cuts, Releasing & Destroying Single Chunks
```gdscript
# Sabre swing: the blade is the quad (from, to, to + depth, from + depth). Only bonds whose contact
# patch the blade actually crosses are hit, on standing structures and on pieces already in the air.
structure.apply_cut(hilt_pos, tip_pos, swing_dir * 0.4, 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 1.5)

structure.release_chunk(chunk_id, Vector3(0, 1, 0))  # break its bonds, let it fall as its own body
structure.destroy_chunk(chunk_id)                    # remove it (pass false to skip the debris burst)
```

Each crossed bond loses `damage x material multiplier` health, so one default `DMG_SLASH` swing cuts wood but stone needs about eight. Pass a zero `world_depth` to cut along the bare segment.

By default `apply_cut` only breaks joints between chunks. Pass `true` as the last argument to also slice chunks in two:
```gdscript
# The plank is one chunk; the blade goes all the way through it, so it becomes two chunks.
structure.apply_cut(from, to, depth, 1.25, XPBDDestructibleStructure3D.DMG_SLASH, 4.0, true)
# Or slice one chunk directly along a plane (returns the new chunk id, or -1 if nothing was cut):
var new_id := structure.split_chunk(chunk_id, plane_point, plane_normal)
structure.chunk_split.connect(func(chunk_id, new_chunk_id): print("split ", chunk_id, " -> ", new_chunk_id))
```
Rules for splitting:
- A chunk is split only when its whole cross-section lies inside the blade quad (a complete through-cut) and `damage x material multiplier` is at least 1. A blade that stops halfway leaves the chunk whole.
- The original id keeps one half and the other half is appended as a new chunk, so `get_chunk_count()` grows. Bonds follow the half they touch, and only a half that still reaches the original footing stays grounded.
- A half smaller than 8% of the chunk is rejected (no slivers), and one cut splits at most 32 chunks.
- Splitting works for chunks rendered from their hulls (boxes, rotated boxes, convex chunks, Voronoi cells). On imported artist meshes `split_chunks` is ignored.
- A split rebuilds the structure's mesh and static collider, so treat it as a per-swing event, not a per-frame one.

### Hand-Authored Structures: Rotated & Convex Chunks, Manual Bonds
```gdscript
var plate := structure.add_chunk(Vector3(0, 0.1, 0), Vector3(0.3, 0.1, 0.3), MAT_TIMBER_LOG, 0, true)
# Slanted rafter: an oriented box instead of a fat axis-aligned one
var rafter := structure.add_chunk(center, Vector3(1.0, 0.05, 0.1), MAT_TIMBER_LOG, 0, false, -1, Quaternion(Vector3.BACK, PI / 4))
# Any convex piece from its points (wheel, wedge, roof panel): hull drives rendering, ground contact and inertia
var wheel := structure.add_convex_chunk(rim_points, MAT_WOOD)

structure.add_bond(plate, rafter, contact_point)   # optional manual joints
structure.build_bonds_auto(0.06)                   # or commit_chunks() to keep only your manual bonds
```

- `build_bonds_auto` bonds rotated / convex / Voronoi chunks only where their hulls share a real contact patch (within `gap_tolerance`); overlapping bounding boxes are no longer enough. Pairs of plain axis-aligned boxes behave as before. **Re-bake `.xpbd_dest` assets** to pick this up: baked files store their bonds.
- `import_chunks_from_node` now keeps each `MeshInstance3D`'s rotation, so slanted kitbash parts (rafters, braces) become tight oriented pieces.
- Falling bodies use the exact hull inertia and a principal-axis frame, so slanted pieces tumble and land on their real shape.
- Set `rolling_resistance = 0.0` to let wheels and other round hulls roll (default `0.06` settles rubble quickly). Bodies that only wobble in place are put to sleep after about 1.5 s of no net movement, so `island_slept` still fires for them. Body-vs-body and body-vs-structure contacts use the chunks' convex hulls (face axes always; edge-edge axes for simple shapes such as boxes, wedges and diamonds), so a wedge or diamond no longer collides with the empty corners of its bounding box. Each contact is a patch of up to four points solved together with friction, so a piece landing on another piece or on the standing structure comes to rest flat and sleeps in about two seconds instead of rocking; pieces also grip the structure they rest on instead of sliding off it.
- `wake_trigger_speed` (default `0.2 m/s`) is the collider speed below which resting rubble is never woken or kicked; it is independent of `impact_trigger_speed`. Raise it so a character walking past does not disturb settled pieces.
- Fire pacing is per material: `set_material_properties(MAT_WOOD, {"fire_spread_rate": 0.42, "fire_bond_burn_rate": 0.58})`.

**Try it:** `demo/scenes/chunk_api_showcase.tscn` plays all of the above (cuts, release, destroy, rolling wheel, state dots from the CPU readback, signal log). `demo/tests/destruction_api_smoke.gd` is a headless check of the same API:
```bash
godot --headless --path demo -s tests/destruction_api_smoke.gd
```

---

## 4. Full Look Configurability, `.tres` Presets & Custom Shaders

### Zero-Code `.tres` Presets
Drag any `XPBDDestructionMaterialPreset` or `XPBDDestructionTuningProfile` resource into **Apply `.tres`** in the Inspector (two ready-to-use examples are included in `addons/xpbd_physics/resources/presets/`: `wildfire_timber.tres` and `steam_deck_60fps.tres`).

### Inspector Visual Appearance Group
Every `XPBDDestructibleStructure3D` exposes:
- Exterior & interior PBR maps: `custom_albedo_texture`, `custom_normal_texture`, `custom_orm_texture` (`R=AO, G=Roughness, B=Metallic`), `custom_interior_albedo_texture`, plus full `material` / `glass_material` overrides.
- Tints & surface controls: `albedo_tint`, `interior_tint`, `mesh_uv_scale`, `shader_uv_scale`, `roughness_scale`, `metallic_override`, `interior_bump_strength`.
- FX controls: `fire_color_core`, `fire_color_edge`, `fire_emission_strength` (orange fire, green wildfire, blue arcane flames), `scorch_strength`, `scorch_color`, `crack_threshold`, `crack_intensity`, and `glass_tint` / `glass_emission_tint` / `glass_fresnel_power` / `glass_alpha_scale`.

### Writing Your Own Custom / Cel-Shaded / Triplanar Destruction Shader
Drop a single `#include` into any Godot 4 spatial shader to inherit 1-draw-call GPU palette skinning:

```glsl
shader_type spatial;
uniform sampler2D chunk_palette : filter_nearest, repeat_disable;
#include "res://addons/xpbd_physics/shaders/xpbd_palette_transform.gdshaderinc"

void vertex() {
    vec3 sp, sn;
    vec4 meta;
    float burn;
    xpbd_apply_chunk_palette(chunk_palette, UV2, VERTEX, NORMAL, sp, sn, meta, burn);
    VERTEX = sp;
    NORMAL = sn;
}
```

---

## 5. Performance Scaling, Sloped Mountain Terrain & 3D Placement Gizmo

- **Hardware Quality Tiers:** `quality_override` (`Auto_From_World`, `Low_End`, `Balanced_SteamDeck`, `High_Ultra`), plus fine-grained `Solver Tradeoffs & LOD` overrides (`solver_substeps`, `solver_equilibrium_iterations`, `solver_max_active_islands`, `voronoi_detail_scale`, `interior_displacement_mode`, `hinge_joints_mode`, `static_crushing_mode`, `rebar_spawning_mode`).
- **Distance LOD:** Configure `lod_distance_low` (default `45 m`) and `lod_distance_sleep` (default `95 m`).
- **Multi-Structure Parallel Stepping (`XPBDWorld3D`):** Enabled by default (`parallel_structure_stepping = true`, `parallel_structure_threshold = 4`). When many buildings (e.g. 20+) collapse on the same frame, `XPBDWorld3D` runs a 3-phase pipeline (main-thread Godot transform/collider prep → parallel `JobSystem` solver + palette pack → main-thread GPU upload & `PhysicsServer3D` commit) with zero main-thread stalls.
- **Sloped / Mountain Terrain Collisions:**
  - **Flat Elevated Floors:** Enable `auto_detect_ground_y = true` or click **Auto Ground Y** in the Inspector.
  - **Steep Hills & Mountains:** Enable `enable_terrain_collision = true` (or click **Sample Terrain** in the Inspector / call `sample_terrain_heightfield()`). For large levels with many buildings and long downhill rollouts, call `XPBDWorld3D.sample_terrain_heightfield(center, radius, resolution)` once (or put a `HeightMapShape3D` into group `"xpbd_collider"`): all child `XPBDDestructibleStructure3D` nodes and `XPBDDebrisPool3D` (**both Vulkan GPU Compute and CPU fallback**) inherit the sloped heightfield with analytic normals and Coulomb rolling friction automatically.
- **Editor 3D Foundation vs. Overhang Gizmo:** While placing or baking custom `.glb` assets in the 3D Editor, `XPBDDestructibleStructure3D` renders an interactive 3D gizmo (`show_foundation_gizmo = true`) highlighting **grounded foundation chunks in green** and **floating / unsupported overhangs in red** (with red drop-lines to the ground/cliff below, a live count readout in the Inspector, and an amber wireframe preview of any sampled sloped terrain). Click **Re-Ground Chunks** in the Inspector to anchor foundation chunks to an uneven hillside. See `demo/scenes/mountain_destruction_showcase.tscn` for a live playable demo of all three features.
