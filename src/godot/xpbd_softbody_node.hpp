#pragma once

#include "../core/mesh_generators.hpp"
#include "../core/vertex_packer.hpp"
#include "../core/xpbd_solver.hpp"

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector3i.hpp>

#include <memory>
#include <vector>

namespace xpbd {

// Production XPBD Soft Body node supporting:
// 1. MODE_PRESSURE_SURFACE: Closed-mesh overpressure inflatables (balloons, tires, slimes, cushions)
//    on any artist ArrayMesh or procedural icosphere, with puncture deflation!
// 2. MODE_NEO_HOOKEAN_TET: Stable Neo-Hookean FEM volumetric soft bodies (Macklin & Müller 2021)
//    with Poisson bulging, 100% inversion recovery, optional plastic denting, and automatic
//    coarse tet-cage barycentric skinning for arbitrary high-res GLTF/ArrayMesh geometry!
class XPBDSoftBody3D : public godot::Node3D {
    GDCLASS(XPBDSoftBody3D, godot::Node3D)

public:
    enum SimulationMode {
        MODE_PRESSURE_SURFACE = 0,
        MODE_NEO_HOOKEAN_TET  = 1
    };

    XPBDSoftBody3D() = default;
    ~XPBDSoftBody3D() override;

    void _ready() override;
    void _exit_tree() override;
    void _physics_process(double delta) override;

    void rebuild_softbody();
    void apply_impulse(const godot::Vector3& world_center, float radius, float strength);
    int puncture_at(const godot::Vector3& world_center, float radius, float impulse_strength);
    godot::Dictionary get_stats() const;

    void set_simulation_mode(int m) { mode_ = static_cast<SimulationMode>(std::clamp(m, 0, 1)); }
    int get_simulation_mode() const { return static_cast<int>(mode_); }

    void set_source_mesh(const godot::Ref<godot::Mesh>& mesh) { source_mesh_ = mesh; }
    godot::Ref<godot::Mesh> get_source_mesh() const { return source_mesh_; }

    // Pressure surface mode properties
    void set_icosphere_subdivisions(int s) { icosphere_subdivisions_ = std::clamp(s, 1, 4); }
    int get_icosphere_subdivisions() const { return icosphere_subdivisions_; }
    void set_radius(float r) { radius_ = std::max(0.05f, r); }
    float get_radius() const { return radius_; }
    void set_pressure_factor(float p) { pressure_factor_ = std::clamp(p, 0.1f, 4.0f); }
    float get_pressure_factor() const { return pressure_factor_; }
    void set_pressure_compliance(float c) { pressure_compliance_ = std::max(0.0f, c); }
    float get_pressure_compliance() const { return pressure_compliance_; }
    void set_stretch_compliance(float c) { stretch_compliance_ = std::max(0.0f, c); }
    float get_stretch_compliance() const { return stretch_compliance_; }
    void set_bend_compliance(float c) { bend_compliance_ = std::max(0.0f, c); }
    float get_bend_compliance() const { return bend_compliance_; }
    void set_tearing_enabled(bool e) { tearing_enabled_ = e; }
    bool is_tearing_enabled() const { return tearing_enabled_; }
    void set_break_strain(float s) { break_strain_ = std::max(0.0f, s); }
    float get_break_strain() const { return break_strain_; }
    void set_deflate_on_puncture(bool d) { deflate_on_puncture_ = d; }
    bool get_deflate_on_puncture() const { return deflate_on_puncture_; }
    void set_deflate_rate(float r) { deflate_rate_ = std::max(0.0f, r); }
    float get_deflate_rate() const { return deflate_rate_; }

    // Neo-Hookean volumetric mode properties
    void set_cage_subdivisions(const godot::Vector3i& sub) {
        cage_subdivisions_ = godot::Vector3i(
            std::clamp(sub.x, 1, 10),
            std::clamp(sub.y, 1, 10),
            std::clamp(sub.z, 1, 10)
        );
    }
    godot::Vector3i get_cage_subdivisions() const { return cage_subdivisions_; }
    void set_box_size(const godot::Vector3& sz) {
        box_size_ = godot::Vector3(std::max(0.1f, sz.x), std::max(0.1f, sz.y), std::max(0.1f, sz.z));
    }
    godot::Vector3 get_box_size() const { return box_size_; }
    void set_youngs_modulus(float e) { youngs_modulus_ = std::max(50.0f, e); }
    float get_youngs_modulus() const { return youngs_modulus_; }
    void set_poisson_ratio(float nu) { poisson_ratio_ = std::clamp(nu, 0.01f, 0.495f); }
    float get_poisson_ratio() const { return poisson_ratio_; }
    void set_plastic_yield(float y) { plastic_yield_ = std::max(0.0f, y); }
    float get_plastic_yield() const { return plastic_yield_; }
    void set_plastic_rate(float r) { plastic_rate_ = std::max(0.0f, r); }
    float get_plastic_rate() const { return plastic_rate_; }

    void set_material(const godot::Ref<godot::Material>& mat);
    godot::Ref<godot::Material> get_material() const { return material_; }

protected:
    static void _bind_methods();

private:
    void create_surface_mesh(
        const std::vector<Vec3>& render_verts,
        const std::vector<uint32_t>& render_indices,
        const std::vector<float>& render_uvs
    );
    void sync_to_rendering_server();
    void free_rendering_resources();

    SimulationMode mode_ = MODE_PRESSURE_SURFACE;
    godot::Ref<godot::Mesh> source_mesh_;

    int icosphere_subdivisions_ = 3;
    float radius_ = 0.65f;
    float pressure_factor_ = 1.08f;
    float pressure_compliance_ = 0.00005f;
    float stretch_compliance_ = 0.0004f;
    float bend_compliance_ = 0.015f;
    bool tearing_enabled_ = true;
    float break_strain_ = 1.6f;
    bool deflate_on_puncture_ = true;
    float deflate_rate_ = 1.5f;

    godot::Vector3i cage_subdivisions_{3, 3, 3};
    godot::Vector3 box_size_{1.1f, 1.1f, 1.1f};
    float youngs_modulus_ = 18000.0f;
    float poisson_ratio_ = 0.42f;
    float plastic_yield_ = 0.0f;
    float plastic_rate_ = 0.0f;

    std::unique_ptr<XPBDSolver> solver_;
    bool using_cage_embedding_ = false;
    CageEmbedding cage_embedding_;
    ParticleSystemSoA embedded_render_pts_;
    std::vector<uint32_t> render_to_particle_;
    std::vector<uint32_t> render_triangles_;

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

VARIANT_ENUM_CAST(xpbd::XPBDSoftBody3D::SimulationMode);
