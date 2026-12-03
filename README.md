# Godot 4.7+ Hybrid XPBD Physics GDExtension (Steam Deck Minspec)

A high-performance, hybrid **multi-threaded C++20 + Vulkan Compute (`RenderingDevice`)** Extended Position Based Dynamics (XPBD) solver built as a **Godot 4.7+ GDExtension**. Simulates realistic **cloth**, **ropes/cables**, **destructible/tearable tetrahedral meshes**, and **Position Based Fluids (PBF)** while updating GPU geometry directly via `RenderingServer` and zero-readback `RenderingDevice` compute buffers.

Engineered from day one for **Steam Deck minspec** (AMD Zen 2 4C/8T + RDNA 2 8 CU, 16 GB unified LPDDR5, SteamOS Linux `x86_64`, 1280×800 @ 60–90 Hz).

<p align="center">
  <img src="docs/media/cape_and_dash.gif" alt="Rigged Skeleton3D hero cape and auto-synced capsule collider" width="48%" />
  <img src="docs/media/banner_slash_and_chain.gif" alt="Surgical cloth tearing, 96x96 GPU cloth, interlocking steel chain, and destructible crate" width="48%" />
  <br>
  <img src="docs/media/gpu_pbf_fluid.gif" alt="4,096-particle zero-readback GPU Compute PBF fluid dam-break and OBB crate splash" width="48%" />
  <img src="docs/media/jiggle_softbody_ragdoll.gif" alt="Jiggle bones, pressure inflatable soft body, Neo-Hookean cage-embedded torus, and NASA 0G ragdoll" width="48%" />
  <br>
  <img src="docs/media/ragdoll_hit_reaction.gif" alt="Biomechanical human active ragdoll taking impact hits, staggering, and collapsing with soft/hard anatomical limits" width="48%" />
  <img src="docs/media/structural_destruction.gif" alt="Hybrid Voronoi + Live SDF Cut-in-Half Structural Destruction with native PhysicsServer3D traversal, burning timber, fantasy materials, and VFX" width="48%" />
  <br>
  <sub><b>Top:</b> Rigged <code>Skeleton3D</code> normal-mapped cape + auto-synced capsule &nbsp;·&nbsp; Surgical cloth tearing + 96×96 GPU cloth + interlocking steel chain + destructible crate<br><b>Middle:</b> 4,096-particle zero-readback GPU PBF fluid + OBB splash &nbsp;·&nbsp; <code>XPBDSkeletonJiggle3D</code> S-curve bones + puncturable pressure inflatable + Neo-Hookean cage torus + 0G NASA ragdoll<br><b>Bottom:</b> Biomechanical active human ragdoll (<code>XPBDRagdoll3D</code>) taking impacts &nbsp;·&nbsp; <b>Hybrid Voronoi + Live SDF Cut-in-Half Structural Destruction</b> (<code>XPBDDestructibleStructure3D</code>) with native <code>PhysicsServer3D</code> breach traversal, spreading fire, fantasy materials, VFX, and <code>.xpbd_dest</code> baking. Captured live in Godot 4.7.2.</sub>
</p>

---

## Architecture Overview

| Simulation | Primary Path (Steam Deck Vulkan) | Fallback / Interactive Path | GPU Upload Strategy |
|---|---|---|---|
| **Cloth (`XPBDCloth3D`)** | **GPU Compute** (`RDClothCompute`) for both high-density grids (128×128) & **GPU-skinned `Skeleton3D` `ArrayMesh` garments** (GPU LBS tethers, backstop, hem max-rise cap, panel joins, standing-safe bone colliders, CSR smooth normals) | **CPU MT XPBD** (`XPBDSolver`) up to 48×48 verts with optional interactive tearing | **Zero-readback `Texture2DRD`** (GPU) / `RenderingServer::mesh_surface_update_vertex_region` + octahedral `uint16` normals (CPU) |
| **Ropes (`XPBDRope3D`)** | **CPU MT XPBD** with Bishop parallel-transport tubular mesh | Same | `RenderingServer::mesh_surface_update_vertex_region` |
| **Destructible Meshes (`XPBDDestructibleMesh3D`)** | **CPU MT XPBD** (5-tet volume + breakable structural edges) | Same | `mesh_surface_update_vertex_region` + dynamic degenerate triangle pruning via `mesh_surface_update_index_region` (zero GPU realloc) |
| **Structural Destruction (`XPBDDestructibleStructure3D` + `XPBDDebrisPool3D`)** | **SOTA Hybrid 3-Layer + Narrow-Band SDF**: Exact 3D Voronoi Fracture + **SDF-Guided Arbitrary `.glb` Mesh Slicer & `.xpbd_dest` Disk Baker (`0.1 ms` load)** + **Real-Time Volumetric SDF Crater Carving, Concave Collision & Cut-in-Half Splitting** + Iterative 6-DOF Equilibrium + Compliant Hinges + 10 Fantasy Materials / 8 Damage Types + Spreading Fire + **Sloped/Mountain Terrain Heightfield Collisions (CPU + Vulkan GPU)** + **Multi-Structure Parallel Stepping (`JobSystem`)** + **Editor 3D Foundation/Overhang Gizmo** + **Native `PhysicsServer3D` Convex Colliders & Rubble Kicking** + **GPU Compute Debris** (`RDDebrisCompute`) | CPU MT Debris Pool Fallback + 3 Hardware Tiers (`LOW_END` / `BALANCED` / `HIGH_ULTRA`) + Distance LOD | **1-Draw-Call GPU Transform-Palette** (dirty-skip `4×N RGBAF` texture + dynamic tight AABB + reusable `xpbd_palette_transform.gdshaderinc` + full PBR/fire/glass uniforms + `.tres` presets) |
| **Soft Bodies & Pressure (`XPBDSoftBody3D`)** | **CPU MT XPBD** (Closed-mesh overpressure w/ puncture deflation + **Stable Neo-Hookean FEM** w/ J2 plasticity & coarse tet-cage barycentric skinning) | Same | `mesh_surface_update_vertex_region` + optional puncture index pruning |
| **Jiggle Bones (`XPBDSkeletonJiggle3D`)** | **CPU XPBD `SkeletonModifier3D`** (pose-matching stiffness, cone limits, shared colliders, wind, teleport protection) | Same | Writes directly to `Skeleton3D` global poses inside `_process_modification_with_delta` |
| **Active Ragdolls (`XPBDRagdoll3D`)** | **CPU XPBD-RB `SkeletonModifier3D`** (Müller 2020 articulated rigid capsules, **NASA STD-3000 Zero-G Neutral Body Posture** passive tendon relaxation, asymmetric 3-DOF **soft tissue + hard bone-stop** limits, synovial joint damping, compliant active motors, world/chain pinning) | Same | Writes directly to `Skeleton3D` + optional single-draw-call `MultiMesh` capsules |
| **Fluids (`XPBDFluid3D`)** | **GPU Compute PBF** (`RDFluidCompute`) up to 16,384 particles | **CPU MT PBF** (`PBFFluidSolver`) up to 4,096 particles | **Zero-readback direct write to `RenderingServer::multimesh_get_buffer_rd_rid`** (GPU) / `multimesh_set_buffer` (CPU) |

### Steam Deck Minspec Engineering
1. **Zen 2 Core-Budget Threading (`JobSystem`)**: Persistent zero-alloc thread pool defaulting to `clamp(hw_threads - 2, 1, 6)` threads — reserving 2 logical threads for Godot's main/render/audio threads so frame pacing stays rock-solid at 60/90 Hz.
2. **32-Byte Aligned SoA Layout**: Structure-of-Arrays particle buffers (`pos_x/y/z`, `prev_x/y/z`, `vel_x/y/z`, `inv_mass`) maximize AVX2+FMA auto-vectorization (`-march=x86-64-v3 -mtune=znver2`) and fit cleanly inside Zen 2's 4 MB L3 cache.
3. **Graph-Colored Lock-Free Gauss-Seidel**: Constraints are greedy-colored at build time into independent batches — parallel CPU threads and GPU compute invocations solve every batch with **zero atomics and deterministic convergence**.
4. **RDNA 2 Wave-64 Compute Shaders**: All GLSL 450 compute shaders use `local_size_x = 64` (1 full Wave64 / 2 Wave32s on RDNA 2) and bounded atomic linked-list spatial hashing (`max_steps = 48`) so particle pileups can never stall the GPU.
5. **Zero CPU↔GPU Readback**: Both GPU Cloth (`Texture2DRD`) and GPU Fluid (`multimesh_get_buffer_rd_rid`) keep simulation and rendering 100% resident on the GPU — essential for Steam Deck's shared LPDDR5 bandwidth.
6. **Runtime Presets (`XPBDWorld3D.performance_profile`)**:
   - `PROFILE_STEAM_DECK_60FPS` (≤ 3.5 ms physics budget, 16k GPU fluid / 128×128 GPU cloth / 48×48 CPU cloth)
   - `PROFILE_STEAM_DECK_90FPS` (≤ 2.2 ms OLED 90 Hz budget, 8k GPU fluid / 96×96 GPU cloth / 36×36 CPU cloth)
   - `PROFILE_DESKTOP_HIGH` (65k GPU fluid / 256×256 GPU cloth / self-collision enabled)

---

## Project Layout

```text
├── CMakeLists.txt & CMakePresets.json     # Builds xpbd_core, xpbd_physics GDExtension, tests, benchmarks
├── docker/Dockerfile.steamdeck            # Reproducible Ubuntu 22.04 / glibc 2.35 x86_64 Zen 2 builder
├── scripts/build_steamdeck.sh             # One-command Steam Deck Linux x86_64 build script
├── src/
│   ├── core/                              # Pure C++20 XPBD + PBF engine (zero Godot dependency)
│   ├── gpu/                               # Godot 4.7 RenderingDevice Vulkan compute pipelines
│   └── godot/                             # GDExtension nodes & RenderingServer buffer synchronization
├── tests/
│   ├── test_xpbd_core.cpp                 # Unit tests (coloring, constraints, tearing, fluids, oct-normals)
│   └── bench_steamdeck.cpp                # Steam Deck minspec workload benchmark
└── demo/                                  # Ready-to-run Godot 4.7+ showcase project (1280x800)
    ├── bin/xpbd_physics.gdextension
    ├── addons/xpbd_physics/shaders/       # GLSL 450 compute shaders + Texture2DRD Spatial shaders & .gdshaderinc
    └── scenes/main_showcase.tscn & .gd    # Interactive scene + live Steam Deck budget HUD
```

---

## Building

### Prerequisites
- CMake 3.21+, Ninja, Clang/GCC (C++20), Python 3
- `godot-cpp` (branch `master` with Godot 4.7 API) cloned into `thirdparty/godot-cpp`:
  ```bash
  git clone --depth 1 --branch master https://github.com/godotengine/godot-cpp.git thirdparty/godot-cpp
  ```

### Build on macOS ARM64 (Local Dev + Tests + Benchmark)
```bash
cmake --preset macos-arm64-release
cmake --build --preset macos-arm64-release -j
ctest --test-dir build/macos-arm64-release --output-on-failure
./build/macos-arm64-release/bench_steamdeck
```

### Build for Steam Deck (Linux `x86_64` Zen 2 / SteamOS 3)
On Linux `x86_64` directly, or from macOS via Docker (`--platform linux/amd64`):
```bash
chmod +x scripts/build_steamdeck.sh
./scripts/build_steamdeck.sh
```
This emits `demo/bin/libxpbd_physics.linux.template_release.x86_64.so` and `template_debug.x86_64.so` compiled with `-O3 -march=x86-64-v3 -mtune=znver2`.

---

## Automated Multi-Platform Builds (GitHub Actions) & Easy Godot Install

[`.github/workflows/build_release.yml`](.github/workflows/build_release.yml) automatically builds and tests **all 6 Godot 4.7+ binaries** on every push/PR and publishes a drop-in zip on version tags (`v*`):
- **Linux `x86_64` (Steam Deck Zen 2 AVX2+FMA / SteamOS 3 glibc 2.35)**: `template_debug` + `template_release`
- **macOS Universal (`arm64` + `x86_64`)**: `template_debug` + `template_release`
- **Windows `x86_64` (MSVC static CRT `/MT`)**: `template_debug` + `template_release`

### Installing Into Your Own Godot 4.7+ Game (30 Seconds)
1. Download `xpbd_physics-godot4.7-addon.zip` from **GitHub Actions → Artifacts** (or **GitHub Releases** on any `v*` tag).
2. Extract it into your Godot project root so `res://addons/xpbd_physics/` exists.
3. Enable **XPBD Physics** in **Project → Project Settings → Plugins** (and reload the project once).
4. Click **Project → Tools → XPBD: Setup Destruction Rig in Current Scene** (or drop in `res://addons/xpbd_physics/prefabs/destruction_level_rig.tscn`), put your character/environment `CollisionShape3D`s or `PhysicsBody3D`s into group **`xpbd_collider`**, and add **`XPBDDestructibleStructure3D`** / **`XPBDCloth3D`** / **`XPBDRope3D`** children!

> For the full Structural Destruction baking, SDF crater carving, `.tres` preset, and custom shader guide, see **[docs/DESTRUCTION_GUIDE.md](docs/DESTRUCTION_GUIDE.md)**.

## Drop-In Godot 4.7+ Addon (`demo/addons/xpbd_physics/`)

Copy the self-contained folder `demo/addons/xpbd_physics/` into any Godot 4.7+ project's `addons/` directory and enable **XPBD Physics** in **Project → Project Settings → Plugins**:

- **Automatic `CollisionShape3D` / `PhysicsBody3D` Sync**: Add any `StaticBody3D`, `CharacterBody3D`, `RigidBody3D`, or `CollisionShape3D` (`SphereShape3D`, `CapsuleShape3D`, `BoxShape3D` with full OBB rotation, `WorldBoundaryShape3D`) to the `"xpbd_collider"` group — `XPBDWorld3D` syncs poses every tick with **continuous substep interpolation** and **two-way `RigidBody3D` impulse feedback**.
- **Arbitrary `ArrayMesh` / GLTF & GPU-Skinned `Skeleton3D` Cloth**: Assign any `Mesh` (+ optional `Skin` & `surface_index`) to `XPBDCloth3D.source_mesh` and a `Skeleton3D` to `skeleton_path` on **either GPU Compute or CPU**. Uses 3×3×3 neighbor-checked UV-seam welding, smooth-hem bending, cross-panel seam stitching (`panel_join_distance`, `panel_join_min_y_ratio`), Havok/Chaos-style **max-distance tether, backstop sphere & hem max-rise cap** (`max_distance_scale`, `backstop_radius`, `max_rise_height`), **standing-safe rest-pose collider relief + bone-attached capsules** (`add_bone_capsule_collider`, `enable_rest_collider_relief`, `standing_collider_scale`), automatic teleport handling, and camera-distance LOD/freeze.
  - **Vertex Color Channel Convention (`ARRAY_COLOR` / glTF `COLOR_0`)**:
    | Painting Style | Pinning (`inv_mass = 0`) | Tether Slack (`max_distance = weight * max_distance_scale`) |
    |---|---|---|
    | **Green-only** (`R = 0`, `G ∈ [0, 1]`) | `G ≤ 0.005` pins particle | `G` directly (no Red required; `auto_pin_top_band` disabled) |
    | **Red + Green** (`R > 0.5` pin, `G ∈ [0, 1]` tether) | `R > 0.5` or `G ≤ 0.005` | `0` when pinned, else `G` |
    | **Red-only on black** (`R ∈ [0, 1]`, `G = 0`) | `R > 0.5` | `1 - R` |
    | **Red on default white `(1,1,1)`** (`G = 0` where painted) | `G ≤ 0.005` | `G` (unpainted white skirt stays free) |
    | **Grayscale weight map** (`R ≈ G ∈ [0, 1]`) | `G ≤ 0.005` | `G` (`0` = pinned, `1` = full slack) |
    | **No colors / uniform `(1,1,1)` or `(0,0,0)`** | Falls back to `auto_pin_top_band` | `1.0` everywhere |
    > Coincident vertices across welded UV seams take `min(tether_weight)` so the tightest constraint always wins.
  - **Runtime Cloth Controls (CPU + GPU Compute)**:
    - **Dynamic pin strength (zero rebuild)**: `cloth.pin_strength = 0.0..1.0` smoothly loosens/tightens all pinned vertices (0 = free, 1 = rigid pin, intermediate values smoothly pull post-collision with no snap), or override per particle with `cloth.set_particle_pin_strength(index, value)` (uses dirty-range GPU SSBO uploads).
    - **Oriented ellipsoid colliders & collider fade**: non-uniformly scaled `SphereShape3D` nodes auto-convert to oriented ellipsoids, or register explicitly via `world.add_ellipsoid_collider(center, radii, rot, ...)` / `cloth.add_bone_ellipsoid_collider(bone, local_center, radii, local_rot)`. Fade any collider in/out cleanly (`0.0..1.0`) via `world.set_collider_strength(id, s)`, `world.set_shape_collider_strength(node, s)`, `cloth.set_bone_collider_strength(idx, s)`, or `node.set_meta("xpbd_collider_strength", s)`.
    - **Frame motion carry & radial impulses**: `cloth.motion_carry = 0.0..1.0` carries free particles by a fraction of the cloth node's per-frame translation + SLERP rotation (ideal for fast lunges without neck stretching), and `cloth.apply_impulse(world_center, radius, strength)` applies localized radial bursts on both CPU and GPU paths with zero readback.
  - **Custom GPU Cloth Shaders (`custom_gpu_shader` escape hatch)**:
    The built-in GPU cloth surface shader auto-forwards `StandardMaterial3D` PBR properties (including `specular`, `ao_texture`/`ao_light_affect`, and `rim`/`rim_tint`/`rim_texture`). To write your own fragment lighting/effects without modifying the extension, assign a `.gdshader` to `cloth.custom_gpu_shader` and `#include` the vertex helper:
    ```glsl
    shader_type spatial;
    render_mode cull_disabled;

    #include "res://addons/xpbd_physics/shaders/xpbd_gpu_cloth_vertex.gdshaderinc"

    uniform vec4 albedo_color : source_color = vec4(1.0);
    uniform float roughness_val = 0.85;

    void vertex() {
        xpbd_cloth_apply_vertex(VERTEX, NORMAL, UV2);
    }

    void fragment() {
        ALBEDO = albedo_color.rgb;
        ROUGHNESS = roughness_val;
    }
    ```
    All `Texture2DRD` uniforms (`pos_tex`, `norm_tex`, `tex_size`, `is_world_space`, `object_world_pos`) and any matching `StandardMaterial3D` uniforms are bound automatically; read `cloth.get_gpu_shader_material()` to set your own custom uniforms.
- **Production Ropes & Interlocking Metal Chains (`XPBDRope3D`)**: Switch `render_mode` between smooth Bishop-frame **TubeMesh** and single-draw-call instanced **ChainLinks (`MultiMesh`)** with alternating 90° interlocking links. Bind `start_anchor` / `end_anchor` `NodePath`s to any moving `Node3D` / `RigidBody3D` with optional two-way taut-rope tension coupling (`two_way_anchor_tension`).

## Running the Real-Game Use-Case Demo
1. Open `demo/project.godot` in **Godot 4.7+** (Forward+ or Mobile Vulkan).
2. Run the default scene `res://scenes/real_use_case_game.tscn` (playable third-person Hero with custom `ArrayMesh` cape, auto-synced capsule/OBB colliders, two-way `RigidBody3D` crates, tearable banners, destructible crate, swinging rope, and GPU PBF water basin) — or `res://scenes/main_showcase.tscn`.
3. Controls:
   - `WASD` / Left Stick: Move Hero (`Shift`: 12 m/s Dash, `Space`: Jump)
   - `E` / Left Click: Slash-tear banners & blast destructible crate
   - `Q`: Toss a dynamic rotating OBB `RigidBody3D` crate into the courtyard
   - `1` / `2` / `3`: Switch between **Steam Deck 60 FPS**, **Steam Deck 90 FPS**, and **Desktop High** profiles
   - `F`: Toggle PBF Fluid between **GPU Compute (Zero-Readback MultiMesh RD)** and **CPU Multi-Threaded**
   - `R`: Reset all simulations

---

## Disclaimer

`godot-XPBD` is a personal, open-source project developed in the author's
spare time, on personal equipment. It is not affiliated with, sponsored or
endorsed by, and does not represent any current or former employer of the
author; the views and code here are the author's own. Names of
third-party projects and platforms (Godot Engine, `godot-cpp`, Vulkan,
Metal, Steam Deck / SteamOS) are used only to identify the components and
targets this project supports and do not imply endorsement by their owners.

Generative AI tools were used in developing this project, including code
and documentation.

`godot-XPBD` is provided "as is", without warranty of any kind (see the
[license](LICENSE)). To the maximum extent permitted by applicable law, the author
accepts no liability for any damages or losses arising from its use. You are responsible for
validating it for your use case and target hardware.
