#include "xpbd_guided_chain.hpp"

#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <cmath>

namespace xpbd {

using godot::Vector3;

namespace {

inline float smooth(float a, float b, float v) {
    float t = std::clamp((v - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

void XPBDGuidedChain::setup(int32_t count, float segment) {
    count = std::max(count, 2);
    segment_ = std::max(segment, 1e-5f);
    x_.resize(count);
    prev_.resize(count);
    want_.resize(count);
    spine_.resize(count);
    frame_.resize(count);
    if (radii_.size() != count) {
        radii_.resize(count);
        radii_.fill(0.1f);
    }
    reset(Vector3(), Vector3(0, 1, 0));
}

void XPBDGuidedChain::reset(const Vector3& head, const Vector3& direction) {
    const int32_t n = get_count();
    Vector3* x = x_.ptrw();
    Vector3* pv = prev_.ptrw();
    for (int32_t j = 0; j < n; ++j) {
        x[j] = head - direction * (static_cast<float>(n - 1 - j) * segment_);
        pv[j] = x[j];
    }
}

void XPBDGuidedChain::set_radii(const godot::PackedFloat32Array& radii) {
    if (radii.size() == x_.size()) radii_ = radii;
}

void XPBDGuidedChain::set_profile(const godot::PackedFloat32Array& profile) { profile_ = profile; }

void XPBDGuidedChain::set_shaft(float radius, float settle_inner, float settle_outer) {
    shaft_ = radius;
    settle_in_ = settle_inner;
    settle_out_ = std::max(settle_outer, settle_inner + 1e-4f);
}

void XPBDGuidedChain::set_pull(float tail_rate, float head_rate, float damping) {
    tail_rate_ = tail_rate;
    head_rate_ = head_rate;
    damping_ = damping;
}

void XPBDGuidedChain::set_free_head(float from, float to) {
    free_from_ = from;
    free_to_ = std::max(to, from + 1e-4f);
}

void XPBDGuidedChain::set_capsules(const godot::PackedVector3Array& feet, const godot::PackedFloat32Array& heights, float radius) {
    feet_ = feet;
    heights_ = heights;
    capsule_radius_ = radius;
}

void XPBDGuidedChain::set_obstacles(const godot::PackedVector3Array& points, float gap) {
    obstacles_ = points;
    gap_ = gap;
}

Vector3 XPBDGuidedChain::get_point(int32_t i) const {
    return (i >= 0 && i < x_.size()) ? x_[i] : Vector3();
}

void XPBDGuidedChain::step(float dt, const godot::PackedVector3Array& pose_arr, const Vector3& base) {
    const int32_t n = get_count();
    const int32_t last = static_cast<int32_t>(pose_arr.size()) - 1;
    if (n < 2 || last < 1) return;
    const Vector3* pose = pose_arr.ptr();
    Vector3* x = x_.ptrw();
    Vector3* pv = prev_.ptrw();
    Vector3* want = want_.ptrw();
    const float* radii = radii_.ptr();
    const float seg = segment_;

    // where each point belongs on the posed curve, by its distance from the head
    want[n - 1] = pose[last];
    float acc = 0.0f;
    int32_t k = last;
    for (int32_t j = n - 2; j >= 0; --j) {
        const float d = static_cast<float>(n - 1 - j) * seg;
        while (k > 0) {
            const float l = pose[k].distance_to(pose[k - 1]);
            if (acc + l >= d) break;
            acc += l;
            --k;
        }
        if (k > 0) {
            const float l = std::max(static_cast<float>(pose[k].distance_to(pose[k - 1])), 1e-5f);
            want[j] = pose[k].lerp(pose[k - 1], (d - acc) / l);
        } else {
            want[j] = pose[0] + Vector3(0, -(d - acc), 0);
        }
    }
    for (int32_t j = 0; j < n - 1; ++j) {
        const float u = static_cast<float>(j) / static_cast<float>(n - 1);
        const Vector3 vel = (x[j] - pv[j]) * damping_;
        pv[j] = x[j];
        float pull = 1.0f - std::exp(-dt * (tail_rate_ + (head_rate_ - tail_rate_) * u * u));
        if (want[j].y < base.y) pull = 1.0f;
        x[j] = (x[j] + vel).lerp(want[j], pull);
    }
    x[n - 1] = want[n - 1];

    const int32_t caps = static_cast<int32_t>(std::min(feet_.size(), heights_.size()));
    const Vector3* feet = feet_.ptr();
    const float* heights = heights_.ptr();
    const int32_t obs = static_cast<int32_t>(obstacles_.size());
    const Vector3* obstacle = obstacles_.ptr();
    for (int32_t it = 0; it < iterations_; ++it) {
        for (int32_t j = n - 2; j >= 0; --j) {
            const Vector3 d = x[j] - x[j + 1];
            const float l = d.length();
            if (l > 1e-5f) {
                const Vector3 corr = d * ((l - seg) / l);
                if (j == n - 2) {
                    x[j] -= corr;
                } else {
                    x[j] -= corr * 0.5f;
                    x[j + 1] += corr * 0.5f;
                }
            }
        }
        for (int32_t j = 0; j < n - 1; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(n - 1);
            Vector3 p = x[j];
            const float r = radii[j];
            float ox = p.x - base.x, oz = p.z - base.z;
            const float off = std::sqrt(ox * ox + oz * oz);
            if (p.y < base.y) {
                // in the ground the body stays in its shaft
                if (off > shaft_) {
                    p.x = base.x + ox / off * shaft_;
                    p.z = base.z + oz / off * shaft_;
                }
            } else {
                const float floor_y = std::max(static_cast<float>(p.y), static_cast<float>(base.y) + r * 0.92f);
                p.y += (floor_y - p.y) * smooth(settle_in_, settle_out_, off);
            }
            // the head end is left free to bite
            const float free_k = 1.0f - smooth(free_from_, free_to_, u);
            for (int32_t c = 0; c < caps; ++c) {
                const Vector3& fp = feet[c];
                if (p.y > fp.y + heights[c] + r || p.y < fp.y - r) continue;
                float ax = p.x - fp.x, az = p.z - fp.z;
                const float keep = capsule_radius_ + r;
                float l = std::sqrt(ax * ax + az * az);
                if (l < keep) {
                    if (l < 1e-3f) {
                        ax = 1.0f;
                        az = 0.0f;
                        l = 1.0f;
                    }
                    const float push = (keep - std::sqrt((p.x - fp.x) * (p.x - fp.x) + (p.z - fp.z) * (p.z - fp.z))) * free_k / l;
                    p.x += ax * push;
                    p.z += az * push;
                }
            }
            if (it == 0 && p.y > base.y) {
                const float need = r + gap_;
                for (int32_t q = 0; q < obs; ++q) {
                    const Vector3 gap = p - obstacle[q];
                    const float g2 = gap.length_squared();
                    if (g2 < need * need && g2 > 1e-6f) {
                        const float g = std::sqrt(g2);
                        p += gap * ((need - g) * 0.5f * free_k / g);
                    }
                }
            }
            x[j] = p;
        }
    }
}

int32_t XPBDGuidedChain::pack_tube(const Vector3& base, const Vector3& head_axis) {
    const int32_t n = get_count();
    const Vector3* x = x_.ptr();
    godot::Vector4* spine = spine_.ptrw();
    godot::Vector4* frame = frame_.ptrw();
    int32_t out_from = 0;
    for (int32_t j = 0; j < n; ++j) {
        if (x[j].y > base.y) {
            out_from = j;
            break;
        }
    }
    const int32_t samples = static_cast<int32_t>(profile_.size());
    const float* profile = profile_.ptr();
    const float span = std::max(1.0f, static_cast<float>(n - 1 - out_from));
    Vector3 axis = head_axis;
    for (int32_t j = n - 1; j >= 0; --j) {
        const Vector3 tangent = (x[std::min(j + 1, n - 1)] - x[std::max(j - 1, 0)]).normalized();
        const Vector3 slid = axis - tangent * axis.dot(tangent);
        if (slid.length() > 1e-3f) axis = slid.normalized();
        const float u = std::clamp(static_cast<float>(j - out_from) / span, 0.0f, 1.0f);
        float radius = 0.1f;
        if (samples == 1) {
            radius = profile[0];
        } else if (samples > 1) {
            const float f = u * static_cast<float>(samples - 1);
            const int32_t i = std::min(static_cast<int32_t>(f), samples - 2);
            radius = profile[i] + (profile[i + 1] - profile[i]) * (f - static_cast<float>(i));
        }
        const Vector3 p = x[j] - base;
        spine[j] = godot::Vector4(p.x, p.y, p.z, radius);
        frame[j] = godot::Vector4(axis.x, axis.y, axis.z, u);
    }
    return out_from;
}

void XPBDGuidedChain::_bind_methods() {
    using godot::ClassDB;
    using godot::D_METHOD;
    ClassDB::bind_method(D_METHOD("setup", "count", "segment"), &XPBDGuidedChain::setup);
    ClassDB::bind_method(D_METHOD("reset", "head", "direction"), &XPBDGuidedChain::reset);
    ClassDB::bind_method(D_METHOD("get_count"), &XPBDGuidedChain::get_count);
    ClassDB::bind_method(D_METHOD("set_radii", "radii"), &XPBDGuidedChain::set_radii);
    ClassDB::bind_method(D_METHOD("set_profile", "profile"), &XPBDGuidedChain::set_profile);
    ClassDB::bind_method(D_METHOD("set_shaft", "radius", "settle_inner", "settle_outer"), &XPBDGuidedChain::set_shaft);
    ClassDB::bind_method(D_METHOD("set_pull", "tail_rate", "head_rate", "damping"), &XPBDGuidedChain::set_pull);
    ClassDB::bind_method(D_METHOD("set_iterations", "n"), &XPBDGuidedChain::set_iterations);
    ClassDB::bind_method(D_METHOD("set_free_head", "from", "to"), &XPBDGuidedChain::set_free_head);
    ClassDB::bind_method(D_METHOD("set_capsules", "feet", "heights", "radius"), &XPBDGuidedChain::set_capsules);
    ClassDB::bind_method(D_METHOD("set_obstacles", "points", "gap"), &XPBDGuidedChain::set_obstacles);
    ClassDB::bind_method(D_METHOD("step", "dt", "pose", "base"), &XPBDGuidedChain::step);
    ClassDB::bind_method(D_METHOD("get_positions"), &XPBDGuidedChain::get_positions);
    ClassDB::bind_method(D_METHOD("get_point", "index"), &XPBDGuidedChain::get_point);
    ClassDB::bind_method(D_METHOD("pack_tube", "base", "head_axis"), &XPBDGuidedChain::pack_tube);
    ClassDB::bind_method(D_METHOD("get_spine"), &XPBDGuidedChain::get_spine);
    ClassDB::bind_method(D_METHOD("get_frame"), &XPBDGuidedChain::get_frame);
}

} // namespace xpbd
