#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/packed_vector4_array.hpp>
#include <godot_cpp/variant/vector3.hpp>

namespace xpbd {

/// A chain of points with a fixed spacing whose last point (the head) is pinned to a goal,
/// for a snake, a tentacle or a tail that comes out of a hole in the ground.
///
/// Each step, every point is pulled softly to a posed curve at its own distance from the
/// head, then the spacing, standing capsules, the floor, loose obstacle points and the shaft
/// under the hole are enforced by position-based dynamics. Body that the pose does not use
/// hangs down the shaft. `pack_tube` then gives the ring centres and frames a skin shader
/// needs, so the caller does no per-point work in script.
class XPBDGuidedChain : public godot::RefCounted {
    GDCLASS(XPBDGuidedChain, godot::RefCounted)

public:
    void setup(int32_t count, float segment);
    void reset(const godot::Vector3& head, const godot::Vector3& direction);
    int32_t get_count() const { return static_cast<int32_t>(x_.size()); }

    /// Collision radius of each point, first point (tail) to last (head).
    void set_radii(const godot::PackedFloat32Array& radii);
    /// Drawn radius against the exposed fraction (0 at the floor, 1 at the head), sampled evenly.
    void set_profile(const godot::PackedFloat32Array& profile);
    void set_shaft(float radius, float settle_inner, float settle_outer);
    void set_pull(float tail_rate, float head_rate, float damping);
    void set_iterations(int32_t n) { iterations_ = n < 1 ? 1 : n; }
    /// Fraction of the chain (from the tail) where collisions start to fade, and where they end.
    void set_free_head(float from, float to);

    /// Upright capsules to stay out of: `feet` positions, `heights`, one body radius for all.
    void set_capsules(const godot::PackedVector3Array& feet, const godot::PackedFloat32Array& heights, float radius);
    /// Loose points to keep `gap` away from (other chains).
    void set_obstacles(const godot::PackedVector3Array& points, float gap);

    void step(float dt, const godot::PackedVector3Array& pose, const godot::Vector3& base);
    godot::PackedVector3Array get_positions() const { return x_; }
    godot::Vector3 get_point(int32_t i) const;

    /// Fills the spine (xyz centre relative to `base`, w radius) and frame (xyz axis carried
    /// down from `head_axis`, w exposed fraction) arrays. Returns the first point above the floor.
    int32_t pack_tube(const godot::Vector3& base, const godot::Vector3& head_axis);
    godot::PackedVector4Array get_spine() const { return spine_; }
    godot::PackedVector4Array get_frame() const { return frame_; }

protected:
    static void _bind_methods();

private:
    godot::PackedVector3Array x_, prev_, want_;
    godot::PackedFloat32Array radii_, profile_, heights_;
    godot::PackedVector3Array feet_, obstacles_;
    godot::PackedVector4Array spine_, frame_;
    float segment_ = 0.1f;
    float shaft_ = 0.25f, settle_in_ = 0.45f, settle_out_ = 1.1f;
    float tail_rate_ = 10.0f, head_rate_ = 45.0f, damping_ = 0.8f;
    float free_from_ = 0.84f, free_to_ = 0.97f;
    float capsule_radius_ = 0.34f, gap_ = 0.2f;
    int32_t iterations_ = 4;
};

} // namespace xpbd
