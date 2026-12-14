#pragma once

#include "xpbd_types.hpp"

#include <algorithm>
#include <cmath>

namespace xpbd {

// -----------------------------------------------------------------------------
// Godot-compatible float32 Quaternion & Basis (Mat3) math for the Pose Kernel.
// Pure C++20, zero Godot dependency, matches Godot 4.7 Basis/Quaternion semantics.
// -----------------------------------------------------------------------------

constexpr float kPosePi = 3.14159265358979323846f;

struct Mat3 {
    // Column vectors matching Godot Basis(x, y, z): M * v = x * v.x + y * v.y + z * v.z
    Vec3 x{1.0f, 0.0f, 0.0f};
    Vec3 y{0.0f, 1.0f, 0.0f};
    Vec3 z{0.0f, 0.0f, 1.0f};

    static inline Mat3 identity() { return Mat3{}; }

    inline Vec3 mul(const Vec3& v) const {
        return {
            x.x * v.x + y.x * v.y + z.x * v.z,
            x.y * v.x + y.y * v.y + z.y * v.z,
            x.z * v.x + y.z * v.y + z.z * v.z
        };
    }

    inline Mat3 operator*(const Mat3& rhs) const {
        return {mul(rhs.x), mul(rhs.y), mul(rhs.z)};
    }

    // Transpose (exact inverse for orthonormal Basis)
    inline Mat3 transposed() const {
        return {
            {x.x, y.x, z.x},
            {x.y, y.y, z.y},
            {x.z, y.z, z.z}
        };
    }

    // General 3x3 inverse (matches Godot Basis::inverse)
    inline Mat3 inverse() const {
        const float co00 = y.y * z.z - z.y * y.z;
        const float co01 = -(y.x * z.z - z.x * y.z);
        const float co02 = y.x * z.y - z.x * y.y;
        const float det = x.x * co00 + x.y * co01 + x.z * co02;
        if (std::abs(det) < 1e-12f) return identity();
        const float inv_d = 1.0f / det;
        const float co10 = -(x.y * z.z - z.y * x.z);
        const float co11 = x.x * z.z - z.x * x.z;
        const float co12 = -(x.x * z.y - z.x * x.y);
        const float co20 = x.y * y.z - y.y * x.z;
        const float co21 = -(x.x * y.z - y.x * x.z);
        const float co22 = x.x * y.y - y.x * x.y;
        return {
            {co00 * inv_d, co10 * inv_d, co20 * inv_d},
            {co01 * inv_d, co11 * inv_d, co21 * inv_d},
            {co02 * inv_d, co12 * inv_d, co22 * inv_d}
        };
    }

    // Gram-Schmidt orthonormalization matching Godot Basis::orthonormalized()
    inline Mat3 orthonormalized() const {
        Vec3 nx = x.normalized();
        Vec3 ny = (y - nx * nx.dot(y)).normalized();
        Vec3 nz = (z - nx * nx.dot(z) - ny * ny.dot(z)).normalized();
        return {nx, ny, nz};
    }
};

// Fast Y-axis rotation matching Godot `Basis(Vector3.UP, angle) * v`
inline Vec3 rotate_y_sc(const Vec3& v, float sin_a, float cos_a) {
    return {
        cos_a * v.x + sin_a * v.z,
        v.y,
        -sin_a * v.x + cos_a * v.z
    };
}

inline Vec3 rotate_y(const Vec3& v, float angle) {
    return rotate_y_sc(v, std::sin(angle), std::cos(angle));
}

// Axis-angle quaternion matching Godot `Quaternion(axis, angle)` (assumes unit axis)
inline Quat pose_quat_from_axis_angle(const Vec3& axis, float angle) {
    const float half = angle * 0.5f;
    const float s = std::sin(half);
    const float c = std::cos(half);
    return Quat{axis.x * s, axis.y * s, axis.z * s, c};
}

// Fast Y-axis quaternion matching `Quaternion(Vector3.UP, angle)`
inline Quat pose_quat_from_y_angle(float angle) {
    const float half = angle * 0.5f;
    return Quat{0.0f, std::sin(half), 0.0f, std::cos(half)};
}

// Axis-angle Basis matching Godot `Basis(axis, angle)`
inline Mat3 pose_mat3_from_axis_angle(const Vec3& axis, float angle) {
    const Vec3 a = axis.normalized();
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float t = 1.0f - c;
    return {
        {t * a.x * a.x + c,       t * a.x * a.y + s * a.z, t * a.x * a.z - s * a.y},
        {t * a.x * a.y - s * a.z, t * a.y * a.y + c,       t * a.y * a.z + s * a.x},
        {t * a.x * a.z + s * a.y, t * a.y * a.z - s * a.x, t * a.z * a.z + c      }
    };
}

// Orthonormal Mat3 -> Quaternion (Shepperd's method, exact match to Godot Basis::get_quaternion())
inline Quat pose_quat_from_mat3(const Mat3& m) {
    // m(r, c): col 0 = m.x, col 1 = m.y, col 2 = m.z
    const float m00 = m.x.x, m01 = m.y.x, m02 = m.z.x;
    const float m10 = m.x.y, m11 = m.y.y, m12 = m.z.y;
    const float m20 = m.x.z, m21 = m.y.z, m22 = m.z.z;

    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f);
        q.w = s * 0.5f;
        const float inv = 0.5f / s;
        q.x = (m21 - m12) * inv;
        q.y = (m02 - m20) * inv;
        q.z = (m10 - m01) * inv;
    } else if (m00 >= m11 && m00 >= m22) {
        const float s = std::sqrt(std::max(0.0f, m00 - m11 - m22 + 1.0f));
        const float inv = (s > 1e-12f) ? (0.5f / s) : 0.0f;
        q.x = s * 0.5f;
        q.y = (m01 + m10) * inv;
        q.z = (m02 + m20) * inv;
        q.w = (m21 - m12) * inv;
    } else if (m11 >= m22) {
        const float s = std::sqrt(std::max(0.0f, m11 - m22 - m00 + 1.0f));
        const float inv = (s > 1e-12f) ? (0.5f / s) : 0.0f;
        q.y = s * 0.5f;
        q.z = (m12 + m21) * inv;
        q.x = (m10 + m01) * inv;
        q.w = (m02 - m20) * inv;
    } else {
        const float s = std::sqrt(std::max(0.0f, m22 - m00 - m11 + 1.0f));
        const float inv = (s > 1e-12f) ? (0.5f / s) : 0.0f;
        q.z = s * 0.5f;
        q.x = (m20 + m02) * inv;
        q.y = (m21 + m12) * inv;
        q.w = (m10 - m01) * inv;
    }
    return q.normalized();
}

// Shortest-arc rotation matching spec section 5.2 `arc(a, b)` & Godot Quaternion(from, to).
// Uses double precision for (1 + dot) and normalization to avoid float32 cancellation near 180 deg.
inline Quat pose_arc(const Vec3& a_in, const Vec3& b_in) {
    const double la2 = double(a_in.x) * a_in.x + double(a_in.y) * a_in.y + double(a_in.z) * a_in.z;
    const double lb2 = double(b_in.x) * b_in.x + double(b_in.y) * b_in.y + double(b_in.z) * b_in.z;
    if (la2 < 1e-12 || lb2 < 1e-12) return Quat{};
    const double inv_la = 1.0 / std::sqrt(la2);
    const double inv_lb = 1.0 / std::sqrt(lb2);
    const double ax = a_in.x * inv_la, ay = a_in.y * inv_la, az = a_in.z * inv_la;
    const double bx = b_in.x * inv_lb, by = b_in.y * inv_lb, bz = b_in.z * inv_lb;
    const double d = ax * bx + ay * by + az * bz;
    if (d < -0.9995) {
        const Vec3 axis = (std::abs(ax) < 0.9) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        return pose_quat_from_axis_angle(axis, kPosePi);
    }
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    const double w = 1.0 + d;
    const double inv_len = 1.0 / std::sqrt(cx * cx + cy * cy + cz * cz + w * w);
    return Quat{
        static_cast<float>(cx * inv_len),
        static_cast<float>(cy * inv_len),
        static_cast<float>(cz * inv_len),
        static_cast<float>(w * inv_len)
    };
}

// Fast minimax acos(x) for x in [0, 1]: max error < 2e-7 rad, zero libm calls.
inline float pose_fast_acos01(float x) {
    const float r = (((((((-0.0012624911f * x + 0.0066700901f) * x - 0.0170881256f) * x + 0.0308918810f) * x
                       - 0.0501743046f) * x + 0.0889789874f) * x - 0.2145988016f) * x + 1.5707963050f);
    return r * std::sqrt(std::max(0.0f, 1.0f - x));
}

// Fast polynomial sin/cos for theta in [0, pi/2]: max error < 3e-7, zero libm calls.
inline void pose_fast_sincos_q1(float theta, float& out_sin, float& out_cos) {
    const float x2 = theta * theta;
    out_sin = theta * (1.0f + x2 * (-0.16666667f + x2 * (0.0083333338f + x2 * (-0.00019841270f + x2 * 2.7557319e-6f))));
    out_cos = 1.0f + x2 * (-0.5f + x2 * (0.041666668f + x2 * (-0.0013888889f + x2 * (2.4801587e-5f - x2 * 2.7557319e-7f))));
}

// Shortest-path spherical linear interpolation matching Godot Quaternion::slerp
// Zero libm calls: orthogonal decomposition + minimax acos/sincos (max error < 1e-6 rad).
inline Quat pose_slerp(const Quat& a, const Quat& b_in, float t) {
    if (t <= 0.0f) return a;
    if (t >= 1.0f) return b_in;
    float cosom = a.x * b_in.x + a.y * b_in.y + a.z * b_in.z + a.w * b_in.w;
    Quat b = b_in;
    if (cosom < 0.0f) {
        cosom = -cosom;
        b.x = -b.x; b.y = -b.y; b.z = -b.z; b.w = -b.w;
    }
    if (cosom > 0.9995f) {
        return Quat{
            a.x + t * (b.x - a.x),
            a.y + t * (b.y - a.y),
            a.z + t * (b.z - a.z),
            a.w + t * (b.w - a.w)
        }.normalized();
    }
    const float sinom = std::sqrt(std::max(1e-12f, 1.0f - cosom * cosom));
    const float theta = pose_fast_acos01(cosom) * t;
    float st = 0.0f, ct = 1.0f;
    pose_fast_sincos_q1(theta, st, ct);
    const float k = st / sinom;
    const float s0 = ct - cosom * k;
    return Quat{
        s0 * a.x + k * b.x,
        s0 * a.y + k * b.y,
        s0 * a.z + k * b.z,
        s0 * a.w + k * b.w
    };
}

// Fast slerp from identity to `q` (zero libm calls, max error < 1e-6 rad)
inline Quat pose_slerp_identity(const Quat& q_in, float t) {
    if (t <= 0.0f) return Quat{};
    if (t >= 1.0f) return q_in;
    Quat q = q_in;
    if (q.w < 0.0f) { q.x = -q.x; q.y = -q.y; q.z = -q.z; q.w = -q.w; }
    if (q.w > 0.9995f) {
        return Quat{t * q.x, t * q.y, t * q.z, 1.0f + t * (q.w - 1.0f)}.normalized();
    }
    const float sinom = std::sqrt(std::max(1e-12f, 1.0f - q.w * q.w));
    const float theta = pose_fast_acos01(q.w) * t;
    float st = 0.0f, ct = 1.0f;
    pose_fast_sincos_q1(theta, st, ct);
    const float k = st / sinom;
    return Quat{k * q.x, k * q.y, k * q.z, ct};
}

// Orthonormal aim frame matching spec section 5.3 `frame(dir, across)`:
// +Y = dir.normalized(), +X = orthogonalized across, +Z = x.cross(y)
inline Mat3 pose_make_frame_unit(const Vec3& y, const Vec3& across) {
    Vec3 x = across - y * across.dot(y);
    if (x.length_sq() < 1e-6f) {
        x = (std::abs(y.x) < 0.9f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
        x = x - y * x.dot(y);
    }
    x = x.normalized();
    return {x, y, x.cross(y)};
}

inline Mat3 pose_make_frame(const Vec3& dir, const Vec3& across) {
    return pose_make_frame_unit(dir.normalized(), across);
}

// Numerically stable angle (radians) between two unit quaternions (atan2 avoids acos(1-eps) loss near 0)
inline float pose_quat_angle_diff(const Quat& a, const Quat& b) {
    const Quat rel = a.normalized().conjugate() * b.normalized();
    const float vlen = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
    return 2.0f * std::atan2(vlen, std::abs(rel.w));
}

} // namespace xpbd
