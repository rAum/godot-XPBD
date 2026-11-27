#pragma once

#include "../core/vertex_packer.hpp"
#include "../core/xpbd_solver.hpp"

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector3i.hpp>

#include <memory>

namespace xpbd {

// Destructible / Soft-Body Tetrahedral XPBD Mesh node.
// Simulates volumetric preservation + strain-fracturable edges, updating vertex AND index buffers
// directly via RenderingServer without reallocating GPU mesh buffers mid-frame.
class XPBDDestructibleMesh3D : public godot::Node3D {
    GDCLASS(XPBDDestructibleMesh3D, godot::Node3D)

public:
    XPBDDestructibleMesh3D() = default;
    ~XPBDDestructibleMesh3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void rebuild_mesh();
    int fracture_blast(const godot::Vector3& world_center, float radius, float impulse_strength);
    godot::Dictionary get_stats() const;

    void set_subdivisions(const godot::Vector3i& sub) {
        subdivisions_ = godot::Vector3i(
            std::clamp(sub.x, 1, 16),
            std::clamp(sub.y, 1, 16),
            std::clamp(sub.z, 1, 16)
        );
    }
    godot::Vector3i get_subdivisions() const { return subdivisions_; }

    void set_box_size(const godot::Vector3& sz) {
        box_size_ = godot::Vector3(std::max(0.1f, sz.x), std::max(0.1f, sz.y), std::max(0.1f, sz.z));
    }
    godot::Vector3 get_box_size() const { return box_size_; }

    void set_edge_compliance(float c) { edge_compliance_ = std::max(0.0f, c); }
    float get_edge_compliance() const { return edge_compliance_; }
    void set_volume_compliance(float c) { volume_compliance_ = std::max(0.0f, c); }
    float get_volume_compliance() const { return volume_compliance_; }
    void set_break_strain(float s) { break_strain_ = std::max(0.0f, s); }
    float get_break_strain() const { return break_strain_; }

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    void create_surface_mesh(const std::vector<uint32_t>& indices, const std::vector<float>& uvs);
    void sync_to_rendering_server();
    void free_rendering_resources();

    godot::Vector3i subdivisions_{4, 4, 4};
    godot::Vector3 box_size_{1.2f, 1.2f, 1.2f};
    float edge_compliance_ = 0.0008f;
    float volume_compliance_ = 0.0004f;
    float break_strain_ = 0.35f;

    std::unique_ptr<XPBDSolver> solver_;
    godot::RID mesh_rid_;
    godot::RID instance_rid_;
    godot::Ref<godot::Material> material_;

    MeshVertexLayout vertex_layout_{};
    godot::PackedByteArray vertex_bytes_;
    godot::PackedByteArray index_bytes_;
    bool index_is_16bit_ = false;

    AlignedVector<float> norm_x_, norm_y_, norm_z_;
    std::vector<Collider> local_colliders_;
};

} // namespace xpbd
