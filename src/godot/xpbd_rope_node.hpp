#pragma once

#include "../core/vertex_packer.hpp"
#include "../core/xpbd_solver.hpp"

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/node_path.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <memory>

namespace xpbd {

// Production XPBD Rope & Chain Node:
// - Dual render modes: Smooth Bishop-frame Tube Mesh OR Instanced Interlocking Metal Chain Links (MultiMesh!)
// - Designer-friendly Inspector NodePath anchors (`start_anchor`, `end_anchor`) supporting moving Node3D/RigidBody3D
// - Two-way taut-rope tension coupling back onto attached RigidBody3D anchors (hanging lanterns/crates!)
// - Automatic teleport guard & Steam Deck camera-distance LOD freeze
class XPBDRope3D : public godot::Node3D {
    GDCLASS(XPBDRope3D, godot::Node3D)

public:
    enum RenderMode {
        RENDER_TUBE_MESH = 0,
        RENDER_CHAIN_LINKS = 1
    };

    XPBDRope3D() = default;
    ~XPBDRope3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void rebuild_rope();
    void teleport_reset();
    void set_start_pin_world_position(const godot::Vector3& world_pos);
    void set_end_pin_world_position(const godot::Vector3& world_pos);
    void apply_impulse(const godot::Vector3& world_center, float radius, float strength);
    godot::Dictionary get_stats() const;

    // Render mode & Chain-Link MultiMesh settings
    void set_render_mode(int mode);
    int get_render_mode() const { return static_cast<int>(render_mode_); }

    void set_link_mesh(const godot::Ref<godot::Mesh>& mesh);
    godot::Ref<godot::Mesh> get_link_mesh() const { return link_mesh_; }

    void set_link_thickness_scale(float s) { link_thickness_scale_ = std::clamp(s, 0.01f, 1.0f); }
    float get_link_thickness_scale() const { return link_thickness_scale_; }

    void set_link_length_scale(float s) { link_length_scale_ = std::clamp(s, 0.3f, 2.5f); }
    float get_link_length_scale() const { return link_length_scale_; }

    // NodePath Anchors & Two-Way RigidBody3D Tension Coupling
    void set_start_anchor(const godot::NodePath& path) { start_anchor_ = path; }
    godot::NodePath get_start_anchor() const { return start_anchor_; }

    void set_end_anchor(const godot::NodePath& path) { end_anchor_ = path; }
    godot::NodePath get_end_anchor() const { return end_anchor_; }

    void set_two_way_anchor_tension(bool enabled) { two_way_anchor_tension_ = enabled; }
    bool get_two_way_anchor_tension() const { return two_way_anchor_tension_; }

    void set_anchor_tension_strength(float s) { anchor_tension_strength_ = std::clamp(s, 0.0f, 100.0f); }
    float get_anchor_tension_strength() const { return anchor_tension_strength_; }

    // LOD & Teleport
    void set_lod_freeze_distance(float d) { lod_freeze_distance_ = std::max(2.0f, d); }
    float get_lod_freeze_distance() const { return lod_freeze_distance_; }

    void set_segments(int s) { segments_ = std::clamp(s, 3, 256); }
    int get_segments() const { return segments_; }
    void set_radial_segments(int s) { radial_segments_ = std::clamp(s, 4, 24); }
    int get_radial_segments() const { return radial_segments_; }
    void set_rope_length(float l) { rope_length_ = std::max(0.2f, l); }
    float get_rope_length() const { return rope_length_; }
    void set_tube_radius(float r) { tube_radius_ = std::max(0.005f, r); }
    float get_tube_radius() const { return tube_radius_; }
    void set_pin_start(bool p) { pin_start_ = p; }
    bool get_pin_start() const { return pin_start_; }
    void set_pin_end(bool p) { pin_end_ = p; }
    bool get_pin_end() const { return pin_end_; }
    void set_stretch_compliance(float c) { stretch_compliance_ = std::max(0.0f, c); }
    float get_stretch_compliance() const { return stretch_compliance_; }
    void set_bend_compliance(float c) { bend_compliance_ = std::max(0.0f, c); }
    float get_bend_compliance() const { return bend_compliance_; }

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    void create_tube_mesh();
    void create_chain_multimesh();
    void sync_visuals_to_rendering_server();
    void sync_nodepath_anchors_and_tension(float dt);
    void free_rendering_resources();

    RenderMode render_mode_ = RENDER_TUBE_MESH;
    godot::Ref<godot::Mesh> link_mesh_;
    float link_thickness_scale_ = 0.065f;
    float link_length_scale_ = 0.72f;

    godot::NodePath start_anchor_;
    godot::NodePath end_anchor_;
    bool two_way_anchor_tension_ = true;
    float anchor_tension_strength_ = 18.0f;
    float lod_freeze_distance_ = 40.0f;

    int segments_ = 32;
    int radial_segments_ = 8;
    float rope_length_ = 3.2f;
    float tube_radius_ = 0.045f;
    bool pin_start_ = true;
    bool pin_end_ = true;
    float stretch_compliance_ = 0.00001f;
    float bend_compliance_ = 0.01f;

    std::unique_ptr<XPBDSolver> solver_;
    godot::RID mesh_rid_;
    godot::RID multimesh_rid_;
    godot::RID instance_rid_;
    godot::Ref<godot::Material> material_;

    MeshVertexLayout vertex_layout_{};
    godot::PackedByteArray vertex_bytes_;
    godot::PackedFloat32Array chain_mm_buffer_;

    AlignedVector<float> tube_px_, tube_py_, tube_pz_;
    AlignedVector<float> tube_nx_, tube_ny_, tube_nz_;
    std::vector<Collider> local_colliders_;
};

} // namespace xpbd

VARIANT_ENUM_CAST(xpbd::XPBDRope3D::RenderMode);
