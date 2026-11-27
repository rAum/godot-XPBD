#include "structural_destruction.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <queue>

namespace xpbd {

namespace {

using Clock = std::chrono::steady_clock;

constexpr float kPi = 3.14159265358979323846f;

inline Vec3 clamp_vec_length(const Vec3& v, float max_len) {
    float l2 = v.length_sq();
    if (!std::isfinite(l2) || l2 > max_len * max_len) {
        if (!std::isfinite(l2) || l2 <= 1e-12f) return {0, 0, 0};
        return v * (max_len / std::sqrt(l2));
    }
    return v;
}

inline Vec3 box_local_inertia(float mass, const Vec3& h) {
    float sx = 2.0f * h.x;
    float sy = 2.0f * h.y;
    float sz = 2.0f * h.z;
    float c = mass / 12.0f;
    return {
        std::max(1e-4f, c * (sy * sy + sz * sz)),
        std::max(1e-4f, c * (sx * sx + sz * sz)),
        std::max(1e-4f, c * (sx * sx + sy * sy))
    };
}

inline void quat_to_mat3(const Quat& q, float m[9]) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    // Row-major 3x3
    m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy - wz);        m[2] = 2.0f * (xz + wy);
    m[3] = 2.0f * (xy + wz);        m[4] = 1.0f - 2.0f * (xx + zz); m[5] = 2.0f * (yz - wx);
    m[6] = 2.0f * (xz - wy);        m[7] = 2.0f * (yz + wx);        m[8] = 1.0f - 2.0f * (xx + yy);
}

inline Vec3 world_inv_inertia_mul(const Quat& rot, const Vec3& inv_i_local, const Vec3& v_world) {
    Vec3 v_local = rot.inv_rotate(v_world);
    Vec3 scaled{v_local.x * inv_i_local.x, v_local.y * inv_i_local.y, v_local.z * inv_i_local.z};
    return rot.rotate(scaled);
}

// Compute approximate world AABB of an oriented box
inline AABB obb_world_aabb(const Vec3& pos, const Quat& rot, const Vec3& h) {
    float m[9];
    quat_to_mat3(rot, m);
    Vec3 ext{
        std::abs(m[0]) * h.x + std::abs(m[1]) * h.y + std::abs(m[2]) * h.z,
        std::abs(m[3]) * h.x + std::abs(m[4]) * h.y + std::abs(m[5]) * h.z,
        std::abs(m[6]) * h.x + std::abs(m[7]) * h.y + std::abs(m[8]) * h.z
    };
    AABB box;
    box.min_pt = pos - ext;
    box.max_pt = pos + ext;
    return box;
}

inline Vec3 hash_jitter(uint32_t idx, float t, float amp) {
    float p = static_cast<float>(idx) * 1.713f + t * 42.0f;
    return {std::sin(p) * amp, std::cos(p * 1.37f) * amp * 0.5f, std::sin(p * 0.83f + 1.1f) * amp};
}

} // namespace

void StructuralDestructionSolver::clear() {
    chunks_.clear();
    bonds_.clear();
    chunk_bonds_.clear();
    islands_.clear();
    pending_debris_.clear();
    pending_events_.clear();
    stats_ = {};
    intact_ = true;
    graph_dirty_ = false;
    adjacency_dirty_ = true;
    elapsed_time_ = 0.0f;
}

float StructuralDestructionSolver::next_rand_signed() {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    float u = static_cast<float>(rng_state_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return u * 2.0f - 1.0f;
}

uint32_t StructuralDestructionSolver::add_chunk(
    const Vec3& pos,
    const Quat& rot,
    const Vec3& half_extents,
    DestructionMaterialType material,
    ChunkRole role,
    uint16_t flags,
    int32_t parent_chunk
) {
    DestructibleChunk c;
    c.rest_pos = pos;
    c.rest_rot = rot.normalized();
    c.pos = pos;
    c.rot = c.rest_rot;
    c.half_extents = {
        std::max(0.015f, half_extents.x),
        std::max(0.015f, half_extents.y),
        std::max(0.015f, half_extents.z)
    };
    c.role = role;
    c.material = material;
    c.flags = flags;
    c.parent_chunk = parent_chunk;

    const auto mat = DestructionMaterial::preset(material);
    float volume = 8.0f * c.half_extents.x * c.half_extents.y * c.half_extents.z;
    c.mass = std::max(0.5f, volume * mat.density);
    for (int i = 0; i < 4; ++i) c.color[i] = mat.color[i];

    // Subtle per-chunk color variation so masonry/planks read crisply
    float tint = 1.0f + 0.06f * next_rand_signed();
    c.color[0] = std::clamp(c.color[0] * tint, 0.0f, 1.0f);
    c.color[1] = std::clamp(c.color[1] * tint, 0.0f, 1.0f);
    c.color[2] = std::clamp(c.color[2] * tint, 0.0f, 1.0f);

    if (role == ChunkRole::VISUAL_ONLY && parent_chunk >= 0 &&
        parent_chunk < static_cast<int32_t>(chunks_.size())) {
        const auto& p = chunks_[static_cast<uint32_t>(parent_chunk)];
        c.rider_local_pos = p.rest_rot.inv_rotate(pos - p.rest_pos);
        c.rider_local_rot = (p.rest_rot.conjugate() * c.rest_rot).normalized();
    }

    uint32_t idx = static_cast<uint32_t>(chunks_.size());
    chunks_.push_back(c);
    adjacency_dirty_ = true;
    return idx;
}

uint32_t StructuralDestructionSolver::add_bond(
    uint32_t chunk_a,
    uint32_t chunk_b,
    const Vec3& contact_point,
    const Vec3& contact_normal,
    float contact_area,
    float strength_scale
) {
    if (chunk_a >= chunks_.size() || chunk_b >= chunks_.size() || chunk_a == chunk_b) {
        return UINT32_MAX;
    }
    const auto& ca = chunks_[chunk_a];
    const auto& cb = chunks_[chunk_b];
    if (ca.role == ChunkRole::VISUAL_ONLY || cb.role == ChunkRole::VISUAL_ONLY) {
        return UINT32_MAX;
    }

    const auto ma = DestructionMaterial::preset(ca.material);
    const auto mb = DestructionMaterial::preset(cb.material);
    float area = std::max(0.02f, contact_area);
    float scale = std::max(0.05f, strength_scale);

    // Bond takes the weaker of the two joined materials (classic mortar/interface rule)
    StructuralBond b;
    b.chunk_a = chunk_a;
    b.chunk_b = chunk_b;
    b.contact_point = contact_point;
    b.contact_normal = contact_normal.normalized();
    b.contact_area = area;
    b.max_compression = std::min(ma.compressive_strength, mb.compressive_strength) * area * scale;
    b.max_tension     = std::min(ma.tensile_strength,     mb.tensile_strength)     * area * scale;
    b.max_shear       = std::min(ma.shear_strength,       mb.shear_strength)       * area * scale;
    b.max_bending     = std::min(ma.bending_strength,     mb.bending_strength)     * area * scale;

    uint32_t idx = static_cast<uint32_t>(bonds_.size());
    bonds_.push_back(b);
    adjacency_dirty_ = true;
    return idx;
}

uint32_t StructuralDestructionSolver::auto_generate_bonds(float gap_tolerance, float strength_scale) {
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    std::vector<AABB> boxes(n);
    for (uint32_t i = 0; i < n; ++i) {
        boxes[i] = obb_world_aabb(chunks_[i].rest_pos, chunks_[i].rest_rot, chunks_[i].half_extents);
    }

    uint32_t created = 0;
    const float tol = std::max(0.005f, gap_tolerance);

    // 1. Connect adjacent physical chunks
    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].role == ChunkRole::VISUAL_ONLY) continue;
        for (uint32_t j = i + 1; j < n; ++j) {
            if (chunks_[j].role == ChunkRole::VISUAL_ONLY) continue;

            // Overlap along each axis (negative = gap)
            float ox = std::min(boxes[i].max_pt.x, boxes[j].max_pt.x) - std::max(boxes[i].min_pt.x, boxes[j].min_pt.x);
            float oy = std::min(boxes[i].max_pt.y, boxes[j].max_pt.y) - std::max(boxes[i].min_pt.y, boxes[j].min_pt.y);
            float oz = std::min(boxes[i].max_pt.z, boxes[j].max_pt.z) - std::max(boxes[i].min_pt.z, boxes[j].min_pt.z);

            if (ox < -tol || oy < -tol || oz < -tol) continue;

            // Require at least two axes to have meaningful positive overlap (face contact, not corner kiss)
            int pos_axes = (ox > 0.02f ? 1 : 0) + (oy > 0.02f ? 1 : 0) + (oz > 0.02f ? 1 : 0);
            if (pos_axes < 2) continue;

            // Contact area is the product of the two largest overlaps
            float ov[3] = {std::max(0.02f, ox), std::max(0.02f, oy), std::max(0.02f, oz)};
            std::sort(ov, ov + 3);
            float area = ov[1] * ov[2];

            Vec3 delta = chunks_[j].rest_pos - chunks_[i].rest_pos;
            Vec3 normal = delta.normalized();
            Vec3 contact_pt{
                0.5f * (std::max(boxes[i].min_pt.x, boxes[j].min_pt.x) + std::min(boxes[i].max_pt.x, boxes[j].max_pt.x)),
                0.5f * (std::max(boxes[i].min_pt.y, boxes[j].min_pt.y) + std::min(boxes[i].max_pt.y, boxes[j].max_pt.y)),
                0.5f * (std::max(boxes[i].min_pt.z, boxes[j].min_pt.z) + std::min(boxes[i].max_pt.z, boxes[j].max_pt.z))
            };

            add_bond(i, j, contact_pt, normal, area, strength_scale);
            ++created;
        }
    }

    // 2. Link any unparented VISUAL_ONLY riders to their nearest physical structural chunk
    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].role != ChunkRole::VISUAL_ONLY || chunks_[i].parent_chunk >= 0) continue;
        int32_t best = -1;
        float best_d2 = 1e30f;
        for (uint32_t j = 0; j < n; ++j) {
            if (chunks_[j].role == ChunkRole::VISUAL_ONLY) continue;
            float d2 = (chunks_[j].rest_pos - chunks_[i].rest_pos).length_sq();
            if (d2 < best_d2) {
                best_d2 = d2;
                best = static_cast<int32_t>(j);
            }
        }
        if (best >= 0) {
            chunks_[i].parent_chunk = best;
            const auto& p = chunks_[static_cast<uint32_t>(best)];
            chunks_[i].rider_local_pos = p.rest_rot.inv_rotate(chunks_[i].rest_pos - p.rest_pos);
            chunks_[i].rider_local_rot = (p.rest_rot.conjugate() * chunks_[i].rest_rot).normalized();
        }
    }

    rebuild_adjacency();
    return created;
}

void StructuralDestructionSolver::build_wooden_barrel(
    const Vec3& origin,
    float radius,
    float height,
    uint32_t staves
) {
    clear();
    staves = std::clamp(staves, 6u, 16u);
    radius = std::max(0.20f, radius);
    height = std::max(0.45f, height);

    const float stave_thickness = 0.045f;
    const float chord = (2.0f * kPi * radius) / static_cast<float>(staves);
    const float stave_half_w = chord * 0.48f;
    const float stave_half_h = height * 0.48f;

    // Grounded base lid (splits into 2 physical halves)
    uint32_t bot_l = add_chunk(
        origin + Vec3{-radius * 0.36f, 0.045f, 0.0f}, Quat{},
        {radius * 0.38f, 0.045f, radius * 0.72f},
        DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_GROUNDED
    );
    uint32_t bot_r = add_chunk(
        origin + Vec3{radius * 0.36f, 0.045f, 0.0f}, Quat{},
        {radius * 0.38f, 0.045f, radius * 0.72f},
        DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_GROUNDED
    );
    add_bond(bot_l, bot_r, origin + Vec3{0, 0.045f, 0}, {1, 0, 0}, 0.08f, 0.35f);

    // Top lid (2 physical halves)
    uint32_t top_l = add_chunk(
        origin + Vec3{-radius * 0.36f, height - 0.045f, 0.0f}, Quat{},
        {radius * 0.38f, 0.045f, radius * 0.72f},
        DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
    );
    uint32_t top_r = add_chunk(
        origin + Vec3{radius * 0.36f, height - 0.045f, 0.0f}, Quat{},
        {radius * 0.38f, 0.045f, radius * 0.72f},
        DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
    );
    add_bond(top_l, top_r, origin + Vec3{0, height - 0.045f, 0}, {1, 0, 0}, 0.08f, 0.35f);

    // Ring of physical curved-layout wooden staves
    std::vector<uint32_t> stave_ids;
    stave_ids.reserve(staves);
    for (uint32_t i = 0; i < staves; ++i) {
        float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(staves);
        Vec3 radial{std::cos(ang), 0.0f, std::sin(ang)};
        Quat rot = Quat::from_axis_angle({0, 1, 0}, -ang);
        Vec3 pos = origin + Vec3{radial.x * radius, height * 0.5f, radial.z * radius};
        uint32_t s_id = add_chunk(
            pos, rot,
            {stave_thickness * 0.5f, stave_half_h, stave_half_w},
            DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
        );
        stave_ids.push_back(s_id);

        // Bond stave to bottom & top lids
        uint32_t b_lid = (radial.x < 0.0f) ? bot_l : bot_r;
        uint32_t t_lid = (radial.x < 0.0f) ? top_l : top_r;
        add_bond(b_lid, s_id, origin + Vec3{radial.x * radius, 0.06f, radial.z * radius}, {0, 1, 0}, 0.05f, 0.32f);
        add_bond(s_id, t_lid, origin + Vec3{radial.x * radius, height - 0.06f, radial.z * radius}, {0, 1, 0}, 0.05f, 0.32f);

        // Layer 3 VISUAL_ONLY riders: 2 dark iron barrel hoop segments per stave!
        for (int hoop = 0; hoop < 2; ++hoop) {
            float hy = (hoop == 0) ? (height * 0.25f) : (height * 0.75f);
            Vec3 hpos = origin + Vec3{radial.x * (radius + 0.028f), hy, radial.z * (radius + 0.028f)};
            uint32_t hid = add_chunk(
                hpos, rot,
                {0.014f, 0.032f, stave_half_w * 1.04f},
                DestructionMaterialType::STEEL, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(s_id)
            );
            chunks_[hid].color[0] = 0.20f;
            chunks_[hid].color[1] = 0.22f;
            chunks_[hid].color[2] = 0.25f;
        }
    }

    // Ring bonds between adjacent staves
    for (uint32_t i = 0; i < staves; ++i) {
        uint32_t a = stave_ids[i];
        uint32_t b = stave_ids[(i + 1u) % staves];
        Vec3 mid = (chunks_[a].rest_pos + chunks_[b].rest_pos) * 0.5f;
        Vec3 n = (chunks_[b].rest_pos - chunks_[a].rest_pos).normalized();
        add_bond(a, b, mid, n, stave_thickness * height * 0.6f, 0.28f);
    }

    // Wooden barrel joinery breaks crisply under impacts/blasts (lower durability than brick/concrete)
    for (auto& b : bonds_) {
        b.health = 0.55f;
    }

    rebuild_adjacency();
    analyze_structure();
}

void StructuralDestructionSolver::build_wooden_crate(const Vec3& origin, const Vec3& size) {
    clear();
    float sx = std::max(0.4f, size.x);
    float sy = std::max(0.4f, size.y);
    float sz = std::max(0.4f, size.z);
    float hx = sx * 0.5f;
    float hz = sz * 0.5f;
    float board_t = 0.055f;
    float post_w = 0.08f;

    // Grounded base pallet panel
    uint32_t base_id = add_chunk(
        origin + Vec3{0.0f, board_t * 0.5f, 0.0f}, Quat{},
        {hx, board_t * 0.5f, hz},
        DestructionMaterialType::WOOD, ChunkRole::STRUCTURAL, CHUNK_GROUNDED
    );

    // 4 Corner vertical framing posts
    const float px[2] = {-hx + post_w * 0.5f, hx - post_w * 0.5f};
    const float pz[2] = {-hz + post_w * 0.5f, hz - post_w * 0.5f};
    uint32_t posts[4];
    int pi = 0;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iz = 0; iz < 2; ++iz) {
            uint32_t pid = add_chunk(
                origin + Vec3{px[ix], board_t + (sy - 2.0f * board_t) * 0.5f, pz[iz]}, Quat{},
                {post_w * 0.5f, (sy - 2.0f * board_t) * 0.5f, post_w * 0.5f},
                DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
            posts[pi++] = pid;

            // Layer 3 VISUAL_ONLY steel corner brackets (top & bottom) riding on each post
            for (int tb = 0; tb < 2; ++tb) {
                float by = (tb == 0) ? (board_t + 0.06f) : (sy - board_t - 0.06f);
                uint32_t bid = add_chunk(
                    origin + Vec3{px[ix] * 1.03f, by, pz[iz] * 1.03f}, Quat{},
                    {0.052f, 0.045f, 0.052f},
                    DestructionMaterialType::STEEL, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(pid)
                );
                chunks_[bid].color[0] = 0.24f; chunks_[bid].color[1] = 0.26f; chunks_[bid].color[2] = 0.30f;
            }
        }
    }

    // 3 horizontal side slats on each of the 4 sides (12 physical planks!)
    float inner_h = sy - 2.0f * board_t;
    float slat_h = inner_h / 3.0f;
    for (int r = 0; r < 3; ++r) {
        float y = board_t + (static_cast<float>(r) + 0.5f) * slat_h;
        // Front & Back slats
        for (int s = -1; s <= 1; s += 2) {
            add_chunk(
                origin + Vec3{0.0f, y, s * (hz - board_t * 0.5f)}, Quat{},
                {hx - post_w * 0.3f, slat_h * 0.46f, board_t * 0.5f},
                DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
            // Left & Right slats
            add_chunk(
                origin + Vec3{s * (hx - board_t * 0.5f), y, 0.0f}, Quat{},
                {board_t * 0.5f, slat_h * 0.46f, hz - post_w * 0.3f},
                DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
        }
    }

    // Top lid split into 2 physical boards
    add_chunk(origin + Vec3{-hx * 0.5f, sy - board_t * 0.5f, 0.0f}, Quat{},
              {hx * 0.49f, board_t * 0.5f, hz}, DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE);
    add_chunk(origin + Vec3{ hx * 0.5f, sy - board_t * 0.5f, 0.0f}, Quat{},
              {hx * 0.49f, board_t * 0.5f, hz}, DestructionMaterialType::WOOD, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE);

    (void)base_id;
    (void)posts;
    auto_generate_bonds(0.05f, 0.45f);
    for (auto& b : bonds_) b.health = 0.60f;
    analyze_structure();
}

void StructuralDestructionSolver::build_brick_wall(
    const Vec3& origin,
    uint32_t cols,
    uint32_t rows,
    float brick_w,
    float brick_h,
    float brick_d
) {
    clear();
    cols = std::clamp(cols, 3u, 16u);
    rows = std::clamp(rows, 2u, 12u);

    const float total_w = static_cast<float>(cols) * brick_w;
    std::vector<uint32_t> top_row_ids;

    for (uint32_t r = 0; r < rows; ++r) {
        bool stagger = (r % 2u == 1u);
        uint32_t count = stagger ? (cols - 1u) : cols;
        float row_offset = stagger ? (0.5f * brick_w) : 0.0f;
        uint16_t flags = (r == 0u) ? CHUNK_GROUNDED : CHUNK_NONE;

        for (uint32_t c = 0; c < count; ++c) {
            float x = -0.5f * total_w + row_offset + (static_cast<float>(c) + 0.5f) * brick_w;
            float y = (static_cast<float>(r) + 0.5f) * brick_h;
            uint32_t bid = add_chunk(
                origin + Vec3{x, y, 0.0f}, Quat{},
                {brick_w * 0.495f, brick_h * 0.495f, brick_d * 0.5f},
                DestructionMaterialType::BRICK,
                (r == 0 || c == 0 || c + 1 == count) ? ChunkRole::STRUCTURAL : ChunkRole::PHYSICAL_DEBRIS,
                flags
            );
            if (r + 1u == rows) top_row_ids.push_back(bid);
        }
    }

    // Layer 3 VISUAL_ONLY decorative stone coping/cornice slabs riding on top row
    for (uint32_t tid : top_row_ids) {
        const auto& top_brick = chunks_[tid];
        uint32_t cid = add_chunk(
            top_brick.rest_pos + Vec3{0.0f, brick_h * 0.5f + 0.045f, 0.0f}, Quat{},
            {brick_w * 0.50f, 0.045f, brick_d * 0.62f},
            DestructionMaterialType::CONCRETE, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(tid)
        );
        chunks_[cid].color[0] = 0.72f;
        chunks_[cid].color[1] = 0.70f;
        chunks_[cid].color[2] = 0.66f;
    }

    auto_generate_bonds(0.04f, 0.55f);
    analyze_structure();
}

void StructuralDestructionSolver::build_multi_story_building(
    const Vec3& origin,
    uint32_t floors,
    float width,
    float depth,
    float floor_height
) {
    clear();
    floors = std::clamp(floors, 1u, 3u);
    width = std::max(3.6f, width);
    depth = std::max(3.2f, depth);
    floor_height = std::max(2.0f, floor_height);

    const float hw = width * 0.5f;
    const float hd = depth * 0.5f;
    const float col_r = 0.24f;     // Column half-width (0.48m x 0.48m concrete columns)
    const float slab_h = 0.24f;    // Floor/roof slab thickness
    const float wall_t = 0.22f;    // Infill brick wall thickness
    const float found_h = 0.28f;   // Grounded foundation plinth height

    // 4 Corner X/Z positions
    const Vec3 corners[4] = {
        {-hw + col_r, 0.0f, -hd + col_r},
        { hw - col_r, 0.0f, -hd + col_r},
        { hw - col_r, 0.0f,  hd - col_r},
        {-hw + col_r, 0.0f,  hd - col_r}
    };

    // 1. Grounded foundation plinths under each corner column + perimeter foundation strips
    uint32_t found_corner[4];
    for (int c = 0; c < 4; ++c) {
        found_corner[c] = add_chunk(
            origin + Vec3{corners[c].x, found_h * 0.5f, corners[c].z}, Quat{},
            {col_r * 1.15f, found_h * 0.5f, col_r * 1.15f},
            DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED
        );
    }

    // Perimeter foundation grade-beams (grounded)
    const float span_x = (width - 4.0f * col_r) * 0.5f;
    const float span_z = (depth - 4.0f * col_r) * 0.5f;
    add_chunk(origin + Vec3{0.0f, found_h * 0.5f, -hd + col_r}, Quat{}, {span_x, found_h * 0.5f, col_r * 0.9f},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{0.0f, found_h * 0.5f,  hd - col_r}, Quat{}, {span_x, found_h * 0.5f, col_r * 0.9f},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{-hw + col_r, found_h * 0.5f, 0.0f}, Quat{}, {col_r * 0.9f, found_h * 0.5f, span_z},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);
    add_chunk(origin + Vec3{ hw - col_r, found_h * 0.5f, 0.0f}, Quat{}, {col_r * 0.9f, found_h * 0.5f, span_z},
              DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_GROUNDED);

    // 2. Build each floor: 4 segmented columns (2 segments each), perimeter brick walls + visual windows,
    //    perimeter load-bearing beams, and 2x2 concrete floor/roof slab panels!
    for (uint32_t f = 0; f < floors; ++f) {
        float y_base = found_h + static_cast<float>(f) * floor_height;
        float clear_h = floor_height - slab_h;
        float seg_h = clear_h * 0.5f;

        // Corner load-bearing columns (2 stacked concrete segments per corner so blasting the base snaps the pillar!)
        uint32_t col_top[4];
        for (int c = 0; c < 4; ++c) {
            uint32_t c_lo = add_chunk(
                origin + Vec3{corners[c].x, y_base + seg_h * 0.5f, corners[c].z}, Quat{},
                {col_r, seg_h * 0.5f, col_r},
                DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_NONE
            );
            uint32_t c_hi = add_chunk(
                origin + Vec3{corners[c].x, y_base + seg_h * 1.5f, corners[c].z}, Quat{},
                {col_r, seg_h * 0.5f, col_r},
                DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_NONE
            );
            col_top[c] = c_hi;
            (void)c_lo;
        }

        // Front & Back brick infill walls (split into left/right piers + under-window sill + visual glass pane!)
        for (int side = 0; side < 2; ++side) {
            float wz = (side == 0) ? (-hd + col_r) : (hd - col_r);
            float win_w = span_x * 0.72f;
            float pier_w = std::max(0.25f, span_x - win_w * 0.5f);
            float sill_h = clear_h * 0.36f;

            // Left & right brick piers
            add_chunk(
                origin + Vec3{-hw + 2.0f * col_r + pier_w * 0.5f, y_base + clear_h * 0.5f, wz}, Quat{},
                {pier_w * 0.5f, clear_h * 0.5f, wall_t * 0.5f},
                DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
            add_chunk(
                origin + Vec3{ hw - 2.0f * col_r - pier_w * 0.5f, y_base + clear_h * 0.5f, wz}, Quat{},
                {pier_w * 0.5f, clear_h * 0.5f, wall_t * 0.5f},
                DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
            // Center sill wall below window
            uint32_t sill_id = add_chunk(
                origin + Vec3{0.0f, y_base + sill_h * 0.5f, wz}, Quat{},
                {win_w * 0.5f, sill_h * 0.5f, wall_t * 0.5f},
                DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
            );
            // Layer 3 VISUAL_ONLY window glass pane + sill trim (zero physics cost until sill breaks!)
            float glass_h = clear_h - sill_h - 0.14f;
            if (glass_h > 0.25f) {
                add_chunk(
                    origin + Vec3{0.0f, y_base + sill_h + glass_h * 0.5f, wz}, Quat{},
                    {win_w * 0.46f, glass_h * 0.48f, 0.025f},
                    DestructionMaterialType::GLASS, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(sill_id)
                );
            }
        }

        // Left & Right solid brick infill wall panels (2x2 panels per side for partial hole blowing!)
        for (int side = 0; side < 2; ++side) {
            float wx = (side == 0) ? (-hw + col_r) : (hw - col_r);
            float pz_half = span_z * 0.5f;
            for (int iz = 0; iz < 2; ++iz) {
                float zc = (iz == 0) ? (-pz_half) : (pz_half);
                for (int iy = 0; iy < 2; ++iy) {
                    float yc = y_base + (static_cast<float>(iy) + 0.5f) * seg_h;
                    add_chunk(
                        origin + Vec3{wx, yc, zc}, Quat{},
                        {wall_t * 0.5f, seg_h * 0.5f, pz_half},
                        DestructionMaterialType::BRICK, ChunkRole::PHYSICAL_DEBRIS, CHUNK_NONE
                    );
                }
            }
        }

        // Floor / Roof slab divided into 4 quadrants (2x2 concrete structural panels)
        float slab_y = y_base + clear_h + slab_h * 0.5f;
        float qx = width * 0.25f;
        float qz = depth * 0.25f;
        uint32_t slab_ids[4];
        const Vec3 slab_centers[4] = {
            {-qx, slab_y, -qz},
            { qx, slab_y, -qz},
            { qx, slab_y,  qz},
            {-qx, slab_y,  qz}
        };
        for (int q = 0; q < 4; ++q) {
            slab_ids[q] = add_chunk(
                origin + slab_centers[q], Quat{},
                {qx * 0.995f, slab_h * 0.5f, qz * 0.995f},
                DestructionMaterialType::CONCRETE, ChunkRole::STRUCTURAL, CHUNK_NONE
            );
            // Slightly lighter concrete tone for floor slabs
            chunks_[slab_ids[q]].color[0] = 0.64f;
            chunks_[slab_ids[q]].color[1] = 0.64f;
            chunks_[slab_ids[q]].color[2] = 0.66f;
        }

        // Layer 3 VISUAL_ONLY roof parapet cornice on the top floor
        if (f + 1u == floors) {
            float py = slab_y + slab_h * 0.5f + 0.14f;
            for (int q = 0; q < 4; ++q) {
                float sx = (slab_centers[q].x < 0.0f) ? (-hw + 0.10f) : (hw - 0.10f);
                float sz = (slab_centers[q].z < 0.0f) ? (-hd + 0.10f) : (hd - 0.10f);
                uint32_t p1 = add_chunk(
                    origin + Vec3{slab_centers[q].x, py, sz}, Quat{},
                    {qx * 0.96f, 0.14f, 0.10f},
                    DestructionMaterialType::CONCRETE, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(slab_ids[q])
                );
                uint32_t p2 = add_chunk(
                    origin + Vec3{sx, py, slab_centers[q].z}, Quat{},
                    {0.10f, 0.14f, qz * 0.96f},
                    DestructionMaterialType::CONCRETE, ChunkRole::VISUAL_ONLY, CHUNK_NONE, static_cast<int32_t>(slab_ids[q])
                );
                chunks_[p1].color[0] = 0.45f; chunks_[p1].color[1] = 0.46f; chunks_[p1].color[2] = 0.50f;
                chunks_[p2].color[0] = 0.45f; chunks_[p2].color[1] = 0.46f; chunks_[p2].color[2] = 0.50f;
            }
        }
        (void)col_top;
    }

    (void)found_corner;
    // Generate structural bonds with calibrated building strength:
    // Intact 2-story building holds comfortably (<0.55 stress ratio),
    // but removing 2+ load-bearing columns triggers genuine cantilever/compression overload!
    auto_generate_bonds(0.05f, 1.35f);
    analyze_structure();
}

void StructuralDestructionSolver::rebuild_adjacency() {
    chunk_bonds_.assign(chunks_.size(), {});
    for (uint32_t bi = 0; bi < bonds_.size(); ++bi) {
        const auto& b = bonds_[bi];
        if (b.chunk_a < chunks_.size()) chunk_bonds_[b.chunk_a].push_back(bi);
        if (b.chunk_b < chunks_.size()) chunk_bonds_[b.chunk_b].push_back(bi);
    }
    adjacency_dirty_ = false;
}

void StructuralDestructionSolver::emit_bond_break_debris(const StructuralBond& b, const Vec3& blast_vel) {
    const auto& ca = chunks_[b.chunk_a];
    const auto mat = DestructionMaterial::preset(ca.material);
    uint32_t count = mat.debris_burst_count;

    // Emit bond broken event for audio / dust VFX hooks
    DestructionEvent ev;
    ev.type = DestructionEvent::BOND_BROKEN;
    ev.pos = b.contact_point;
    ev.normal = b.contact_normal;
    ev.intensity = std::clamp(0.4f + blast_vel.length() * 0.12f, 0.3f, 2.5f);
    ev.material = ca.material;
    pending_events_.push_back(ev);

    for (uint32_t k = 0; k < count; ++k) {
        DebrisSpawnRequest req;
        Vec3 jitter{next_rand_signed() * 0.18f, next_rand_signed() * 0.15f, next_rand_signed() * 0.18f};
        req.pos = b.contact_point + jitter;
        Vec3 scatter{next_rand_signed() * 2.8f, 1.2f + std::abs(next_rand_signed()) * 2.6f, next_rand_signed() * 2.8f};
        req.vel = blast_vel * 0.65f + scatter;
        req.rot = Quat{next_rand_signed(), next_rand_signed(), next_rand_signed(), 1.0f}.normalized();
        req.ang_vel = {next_rand_signed() * 11.0f, next_rand_signed() * 11.0f, next_rand_signed() * 11.0f};
        req.material = ca.material;
        req.restitution = mat.restitution + 0.12f;
        req.friction = mat.friction;
        req.lifetime = 3.2f + std::abs(next_rand_signed()) * 3.0f;

        // Shape visual chips to match material (splinters for wood, shards for glass, rubble for brick/concrete)
        if (ca.material == DestructionMaterialType::WOOD) {
            req.scale = {0.03f + std::abs(next_rand_signed()) * 0.03f,
                         0.02f,
                         0.14f + std::abs(next_rand_signed()) * 0.14f};
        } else if (ca.material == DestructionMaterialType::GLASS) {
            req.scale = {0.08f + std::abs(next_rand_signed()) * 0.08f,
                         0.012f,
                         0.08f + std::abs(next_rand_signed()) * 0.08f};
        } else {
            float sz = 0.045f + std::abs(next_rand_signed()) * 0.065f;
            req.scale = {sz, sz * (0.6f + 0.4f * std::abs(next_rand_signed())), sz * (0.7f + 0.5f * std::abs(next_rand_signed()))};
        }

        for (int c = 0; c < 4; ++c) req.color[c] = ca.color[c];
        pending_debris_.push_back(req);
    }
}

void StructuralDestructionSolver::demote_chunk_to_visual_debris(
    uint32_t chunk_idx,
    const Vec3& vel,
    const Vec3& ang_vel
) {
    auto& ch = chunks_[chunk_idx];
    if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) return;
    ch.flags |= CHUNK_DEMOTED;
    ch.flags &= ~CHUNK_DYNAMIC;
    ch.island_index = -1;

    const auto mat = DestructionMaterial::preset(ch.material);
    // Spawn 1 primary visual piece matching chunk size + 2..4 secondary chips
    DebrisSpawnRequest main_req;
    main_req.pos = ch.pos;
    main_req.vel = vel;
    main_req.rot = ch.rot;
    main_req.ang_vel = ang_vel;
    main_req.scale = ch.half_extents * 2.0f;
    main_req.lifetime = 5.5f + std::abs(next_rand_signed()) * 2.5f;
    main_req.restitution = mat.restitution + 0.08f;
    main_req.friction = mat.friction;
    main_req.material = ch.material;
    for (int i = 0; i < 4; ++i) main_req.color[i] = ch.color[i];
    pending_debris_.push_back(main_req);

    uint32_t extra = (ch.material == DestructionMaterialType::GLASS) ? 8u : 3u;
    for (uint32_t k = 0; k < extra; ++k) {
        DebrisSpawnRequest chip = main_req;
        chip.pos = ch.pos + Vec3{
            next_rand_signed() * ch.half_extents.x,
            next_rand_signed() * ch.half_extents.y,
            next_rand_signed() * ch.half_extents.z
        };
        chip.vel = vel * 0.85f + Vec3{next_rand_signed() * 3.0f, 1.0f + std::abs(next_rand_signed()) * 2.5f, next_rand_signed() * 3.0f};
        chip.ang_vel = {next_rand_signed() * 14.0f, next_rand_signed() * 14.0f, next_rand_signed() * 14.0f};
        chip.scale = ch.half_extents * (0.35f + 0.30f * std::abs(next_rand_signed()));
        chip.lifetime = 3.0f + std::abs(next_rand_signed()) * 2.5f;
        pending_debris_.push_back(chip);
    }
}

RaycastChunkHit StructuralDestructionSolver::raycast(
    const Vec3& local_origin,
    const Vec3& local_dir,
    float max_dist
) const {
    RaycastChunkHit best;
    best.distance = max_dist;
    Vec3 dir = local_dir.normalized();

    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        const auto& ch = chunks_[i];
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;

        // Transform ray into chunk OBB local space
        Vec3 ro = ch.rot.inv_rotate(local_origin - ch.pos);
        Vec3 rd = ch.rot.inv_rotate(dir);
        const Vec3& he = ch.half_extents;

        float tmin = 0.0f;
        float tmax = best.distance;
        Vec3 hit_n_local{0, 1, 0};

        const float ro_a[3] = {ro.x, ro.y, ro.z};
        const float rd_a[3] = {rd.x, rd.y, rd.z};
        const float he_a[3] = {he.x, he.y, he.z};

        bool miss = false;
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(rd_a[axis]) < 1e-6f) {
                if (ro_a[axis] < -he_a[axis] || ro_a[axis] > he_a[axis]) {
                    miss = true;
                    break;
                }
            } else {
                float inv_d = 1.0f / rd_a[axis];
                float t1 = (-he_a[axis] - ro_a[axis]) * inv_d;
                float t2 = ( he_a[axis] - ro_a[axis]) * inv_d;
                float sign = -1.0f;
                if (t1 > t2) { std::swap(t1, t2); sign = 1.0f; }
                if (t1 > tmin) {
                    tmin = t1;
                    hit_n_local = {0, 0, 0};
                    if (axis == 0) hit_n_local.x = sign;
                    else if (axis == 1) hit_n_local.y = sign;
                    else hit_n_local.z = sign;
                }
                tmax = std::min(tmax, t2);
                if (tmin > tmax) { miss = true; break; }
            }
        }

        if (!miss && tmin >= 0.0f && tmin < best.distance) {
            best.hit = true;
            best.chunk_index = i;
            best.distance = tmin;
            best.point = local_origin + dir * tmin;
            best.normal = ch.rot.rotate(hit_n_local).normalized();
        }
    }
    return best;
}

uint32_t StructuralDestructionSolver::process_dynamic_collider_impacts(
    float min_trigger_speed,
    std::vector<ColliderImpulseFeedback>* out_feedback
) {
    if (chunks_.empty() || colliders_.empty()) return 0;
    uint32_t total_broken = 0;
    const float min_spd2 = min_trigger_speed * min_trigger_speed;

    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) continue;
        float spd2 = col.velocity.length_sq();
        if (spd2 < min_spd2) continue;

        float col_r = (col.type == ColliderType::BOX) ? col.pos_b.length() : col.radius;
        float spd = std::sqrt(spd2);

        // Find closest intact/static chunk overlapped by this fast moving collider
        int32_t hit_chunk = -1;
        float best_d2 = 1e30f;
        for (uint32_t i = 0; i < chunks_.size(); ++i) {
            const auto& ch = chunks_[i];
            if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            float sum_r = col_r + ch.half_extents.length();
            float d2 = (ch.pos - col.pos_a).length_sq();
            if (d2 < sum_r * sum_r && d2 < best_d2) {
                best_d2 = d2;
                hit_chunk = static_cast<int32_t>(i);
            }
        }

        if (hit_chunk >= 0) {
            float dmg = std::clamp((spd - min_trigger_speed) * 0.28f + 0.95f, 0.8f, 3.0f);
            float rad = std::clamp(col_r * 2.1f, 0.55f, 2.2f);
            uint32_t b = apply_impact(col.pos_a, col.velocity * 0.85f, rad, dmg);
            total_broken += b;

            if (out_feedback && col.body_instance_id != 0) {
                ColliderImpulseFeedback fb;
                fb.body_instance_id = col.body_instance_id;
                fb.impulse = -col.velocity * (col.feedback_scale * (b > 0 ? 0.45f : 0.75f));
                fb.local_point = col.pos_a;
                fb.hit_count = 1;
                out_feedback->push_back(fb);
            }
        }
    }
    return total_broken;
}

uint32_t StructuralDestructionSolver::apply_blast(
    const Vec3& local_center,
    float radius,
    float impulse_strength,
    float damage
) {
    if (chunks_.empty() || radius <= 0.001f) return 0;
    if (adjacency_dirty_) rebuild_adjacency();

    uint32_t newly_broken = 0;
    const float inv_r = 1.0f / radius;

    // 1. Damage bonds within blast sphere
    for (auto& b : bonds_) {
        if (b.broken) continue;
        Vec3 diff = b.contact_point - local_center;
        float dist = diff.length();
        if (dist > radius) continue;

        float falloff = 1.0f - (dist * inv_r);
        float dmg = damage * (0.45f + 0.55f * falloff);
        b.health -= dmg;
        if (b.health <= 0.0f) {
            b.health = 0.0f;
            b.broken = true;
            ++newly_broken;
            Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
            emit_bond_break_debris(b, dir * (impulse_strength * falloff * 0.55f));
        }
    }

    // 2. Direct shatter of brittle/visual chunks or heavily hit chunks near blast core
    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        auto& ch = chunks_[i];
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;
        Vec3 diff = ch.pos - local_center;
        float dist = diff.length();
        if (dist > radius * 1.15f) continue;

        float falloff = std::max(0.0f, 1.0f - dist / (radius * 1.15f));
        Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
        Vec3 blast_v = (dir + Vec3{0, 0.35f, 0}).normalized() * (impulse_strength * falloff);

        // VISUAL_ONLY riders (glass panes, iron hoops, trim) detach straight into Layer 2 GPU debris!
        if (ch.role == ChunkRole::VISUAL_ONLY) {
            float thresh = (ch.material == DestructionMaterialType::GLASS) ? 0.15f : 0.45f;
            if (damage * falloff >= thresh) {
                demote_chunk_to_visual_debris(i, blast_v * 1.2f, {next_rand_signed() * 12.0f, next_rand_signed() * 12.0f, next_rand_signed() * 12.0f});
                intact_ = false;
            }
            continue;
        }

        // Extreme point-blank overkill can pulverize small non-grounded chunks directly into visual debris;
        // normal blasts break their bonds so they detach as real physical rigid islands/chunks!
        if (!(ch.flags & CHUNK_GROUNDED) && dist < radius * 0.42f && damage * falloff * falloff > 2.4f) {
            ch.health -= damage * falloff * falloff * 0.45f;
            if (ch.health <= 0.0f) {
                // Break all incident bonds
                for (uint32_t bi : chunk_bonds_[i]) {
                    if (!bonds_[bi].broken) {
                        bonds_[bi].broken = true;
                        bonds_[bi].health = 0.0f;
                        ++newly_broken;
                    }
                }
                demote_chunk_to_visual_debris(i, blast_v, {next_rand_signed() * 10.0f, next_rand_signed() * 10.0f, next_rand_signed() * 10.0f});
                ch.flags |= CHUNK_DESTROYED;
            }
        }
    }

    // 3. Apply radial blast impulse to already-dynamic islands
    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        Vec3 diff = isl.pos - local_center;
        float dist = diff.length();
        if (dist > radius * 1.6f) continue;
        float falloff = 1.0f - dist / (radius * 1.6f);
        Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
        isl.vel += (dir + Vec3{0, 0.35f, 0}).normalized() * (impulse_strength * falloff);
        isl.ang_vel += Vec3{next_rand_signed(), next_rand_signed(), next_rand_signed()} * (falloff * 4.5f);
        isl.sleeping = false;
        isl.sleep_timer = 0.0f;
    }

    if (newly_broken > 0 || !intact_) {
        intact_ = false;
        graph_dirty_ = true;
        // Immediately resolve newly detached islands and impart blast velocity to them!
        const size_t prev_island_count = islands_.size();
        analyze_structure();
        for (size_t k = prev_island_count; k < islands_.size(); ++k) {
            auto& isl = islands_[k];
            Vec3 diff = isl.pos - local_center;
            float dist = diff.length();
            float falloff = std::max(0.15f, 1.0f - dist / (radius * 2.2f));
            Vec3 dir = (dist > 1e-4f) ? (diff / dist) : Vec3{0, 1, 0};
            // Heavier compound chunks get proportionally scaled velocity so roofs tilt rather than orbit!
            float mass_damp = std::clamp(220.0f / std::max(40.0f, isl.mass), 0.18f, 1.35f);
            isl.vel += (dir + Vec3{0, 0.25f, 0}).normalized() * (impulse_strength * falloff * mass_damp);
            Vec3 lever = isl.pos - local_center;
            Vec3 torque_dir = lever.cross(dir + Vec3{0, 0.4f, 0});
            isl.ang_vel += torque_dir * (0.4f * falloff * mass_damp) + Vec3{next_rand_signed(), next_rand_signed(), next_rand_signed()} * (1.2f * mass_damp);
        }
    }

    return newly_broken;
}

uint32_t StructuralDestructionSolver::apply_impact(
    const Vec3& local_point,
    const Vec3& impulse_vec,
    float radius,
    float damage
) {
    float mag = impulse_vec.length();
    uint32_t broken = apply_blast(local_point, radius, mag * 0.65f, damage);
    Vec3 dir = impulse_vec.normalized();
    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        float dist = (isl.pos - local_point).length();
        if (dist <= radius * 1.5f) {
            float falloff = 1.0f - dist / (radius * 1.5f);
            float mass_damp = std::clamp(180.0f / std::max(30.0f, isl.mass), 0.2f, 1.4f);
            isl.vel += dir * (mag * falloff * 0.55f * mass_damp);
            isl.sleeping = false;
            isl.sleep_timer = 0.0f;
        }
    }
    return broken;
}

uint32_t StructuralDestructionSolver::active_physical_island_count() const {
    uint32_t count = 0;
    for (const auto& isl : islands_) {
        if (isl.alive && !isl.sleeping) ++count;
    }
    return count;
}

void StructuralDestructionSolver::promote_component_to_island(
    const std::vector<uint32_t>& comp,
    const Vec3& extra_impulse,
    const Vec3& impulse_origin
) {
    if (comp.empty()) return;

    // Check Steam Deck Layer-1 active island budget!
    // If we're at cap AND this is a small non-structural cluster, spill over to Layer 2 visual debris!
    bool has_structural = false;
    float total_mass = 0.0f;
    Vec3 com{0, 0, 0};
    for (uint32_t ci : comp) {
        if (chunks_[ci].role == ChunkRole::STRUCTURAL) has_structural = true;
        total_mass += chunks_[ci].mass;
        com += chunks_[ci].pos * chunks_[ci].mass;
    }
    com = com / std::max(1e-4f, total_mass);

    const uint32_t active_now = active_physical_island_count();
    if (active_now >= config_.max_active_physical_islands && (!has_structural || comp.size() == 1)) {
        for (uint32_t ci : comp) {
            Vec3 v = extra_impulse + Vec3{next_rand_signed() * 1.8f, 0.8f, next_rand_signed() * 1.8f};
            demote_chunk_to_visual_debris(ci, v, {next_rand_signed() * 8.0f, next_rand_signed() * 8.0f, next_rand_signed() * 8.0f});
        }
        return;
    }

    // Create Compound Rigid Body Island
    DynamicIsland isl;
    isl.pos = com;
    isl.prev_pos = com;
    isl.rot = {0, 0, 0, 1};
    isl.prev_rot = {0, 0, 0, 1};
    isl.mass = std::max(1.0f, total_mass);
    isl.inv_mass = 1.0f / isl.mass;
    isl.chunks = comp;

    Vec3 inertia_diag{0, 0, 0};
    float max_r = 0.1f;
    float rest_sum = 0.0f;
    float fric_sum = 0.0f;

    uint32_t island_id = static_cast<uint32_t>(islands_.size());
    for (uint32_t ci : comp) {
        auto& ch = chunks_[ci];
        ch.flags |= CHUNK_DYNAMIC;
        ch.island_index = static_cast<int32_t>(island_id);
        ch.island_local_pos = ch.pos - com;
        ch.island_local_rot = ch.rot;
        ch.stress_ratio = 0.0f;

        // Parallel-axis theorem for compound inertia tensor diagonal approximation
        Vec3 local_i = box_local_inertia(ch.mass, ch.half_extents);
        Vec3 r = ch.island_local_pos;
        inertia_diag.x += local_i.x + ch.mass * (r.y * r.y + r.z * r.z);
        inertia_diag.y += local_i.y + ch.mass * (r.x * r.x + r.z * r.z);
        inertia_diag.z += local_i.z + ch.mass * (r.x * r.x + r.y * r.y);

        float cr = r.length() + ch.half_extents.length();
        max_r = std::max(max_r, cr);

        const auto mat = DestructionMaterial::preset(ch.material);
        rest_sum += mat.restitution;
        fric_sum += mat.friction;
    }

    isl.inv_inertia_local = {
        1.0f / std::max(0.01f, inertia_diag.x),
        1.0f / std::max(0.01f, inertia_diag.y),
        1.0f / std::max(0.01f, inertia_diag.z)
    };
    isl.bounding_radius = max_r;
    isl.restitution = rest_sum / static_cast<float>(comp.size());
    isl.friction = fric_sum / static_cast<float>(comp.size());

    if (extra_impulse.length_sq() > 1e-6f) {
        isl.vel = extra_impulse;
        Vec3 arm = isl.pos - impulse_origin;
        isl.ang_vel = arm.cross(extra_impulse) * 0.25f;
    } else {
        // Subtle natural tipping torque when a cantilevered structure detaches under gravity
        isl.ang_vel = {next_rand_signed() * 0.35f, next_rand_signed() * 0.15f, next_rand_signed() * 0.35f};
    }

    islands_.push_back(std::move(isl));

    DestructionEvent ev;
    ev.type = DestructionEvent::ISLAND_DETACHED;
    ev.pos = com;
    ev.normal = {0, 1, 0};
    ev.intensity = std::clamp(total_mass / 500.0f, 0.25f, 3.0f);
    ev.material = chunks_[comp[0]].material;
    pending_events_.push_back(ev);
}

void StructuralDestructionSolver::analyze_structure() {
    auto t0 = Clock::now();
    if (adjacency_dirty_) rebuild_adjacency();

    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    if (n == 0) {
        graph_dirty_ = false;
        return;
    }

    // 1. BFS from all static GROUNDED physical chunks to find grounded connectivity & load-path depth
    std::vector<int32_t> depth(n, -1);
    std::vector<uint8_t> grounded_reach(n, 0);
    std::queue<uint32_t> q;

    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
        if (ch.flags & CHUNK_GROUNDED) {
            depth[i] = 0;
            grounded_reach[i] = 1;
            q.push(i);
        }
    }

    while (!q.empty()) {
        uint32_t u = q.front();
        q.pop();
        for (uint32_t bi : chunk_bonds_[u]) {
            const auto& b = bonds_[bi];
            if (b.broken) continue;
            uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
            const auto& cv = chunks_[v];
            if (cv.role == ChunkRole::VISUAL_ONLY) continue;
            if (cv.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
            if (!grounded_reach[v]) {
                grounded_reach[v] = 1;
                depth[v] = depth[u] + 1;
                q.push(v);
            }
        }
    }

    // 2. Extract every disconnected static component -> promote to Compound Rigid Body Island!
    std::vector<uint8_t> visited(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& ch = chunks_[i];
        if (ch.role == ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED | CHUNK_INDESTRUCTIBLE)) continue;
        if (grounded_reach[i] || visited[i]) continue;

        std::vector<uint32_t> comp;
        std::queue<uint32_t> cq;
        visited[i] = 1;
        cq.push(i);
        while (!cq.empty()) {
            uint32_t u = cq.front();
            cq.pop();
            comp.push_back(u);
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (visited[v] || grounded_reach[v]) continue;
                if (chunks_[v].flags & (CHUNK_DYNAMIC | CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;
                visited[v] = 1;
                cq.push(v);
            }
        }
        promote_component_to_island(comp, {0, 0, 0}, {0, 0, 0});
    }

    // 3. Simplified Top-Down Structural Load-Flow & Cantilever Stress Check on remaining grounded graph
    if (config_.enable_stress_analysis) {
        run_load_flow_analysis(depth, grounded_reach);
    }

    // 4. Sync or detach Layer 3 VISUAL_ONLY riders whose parents detached/broke
    update_visual_riders();

    // Refresh structural counts immediately so intact Tier-0 structures report accurate bond/chunk telemetry!
    uint32_t struct_c = 0, vis_c = 0, demoted_c = 0;
    for (const auto& ch : chunks_) {
        if (ch.role == ChunkRole::STRUCTURAL) ++struct_c;
        else if (ch.role == ChunkRole::VISUAL_ONLY) ++vis_c;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) ++demoted_c;
    }
    uint32_t intact_b = 0, broken_b = 0, over_b = 0;
    for (const auto& b : bonds_) {
        if (b.broken) ++broken_b;
        else {
            ++intact_b;
            if (b.stress_ratio > 1.0f) ++over_b;
        }
    }
    stats_.total_chunks = static_cast<uint32_t>(chunks_.size());
    stats_.structural_chunks = struct_c;
    stats_.visual_rider_chunks = vis_c;
    stats_.intact_bonds = intact_b;
    stats_.broken_bonds = broken_b;
    stats_.overloaded_bonds = over_b;
    stats_.demoted_visual_chunks = demoted_c;

    graph_dirty_ = false;
    stats_.analysis_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void StructuralDestructionSolver::run_load_flow_analysis(
    const std::vector<int32_t>& depth,
    const std::vector<uint8_t>& grounded_reach
) {
    const uint32_t n = static_cast<uint32_t>(chunks_.size());
    const float g_mag = std::max(0.1f, config_.gravity.length()) * config_.load_scale;

    // Reset bond & chunk stress ratios
    for (auto& b : bonds_) b.stress_ratio = 0.0f;
    for (auto& ch : chunks_) {
        if (!(ch.flags & CHUNK_DYNAMIC)) ch.stress_ratio = 0.0f;
    }

    // Collect grounded non-foundation chunks sorted top-down (highest path depth, then highest Y)
    std::vector<uint32_t> order;
    order.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (grounded_reach[i] && depth[i] > 0) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (depth[a] != depth[b]) return depth[a] > depth[b];
        return chunks_[a].rest_pos.y > chunks_[b].rest_pos.y;
    });

    // Accumulated downward weight (N) and 2D horizontal cantilever bending moment vector (N*m) per chunk.
    // Using vector moments + support-centroid overhang ensures symmetric masonry & arches cancel out
    // naturally (zero spurious cantilever torque), while asymmetric overhangs accumulate true hinge torque!
    std::vector<float> accum_load(n, 0.0f);
    std::vector<float> accum_mx(n, 0.0f);
    std::vector<float> accum_mz(n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        if (grounded_reach[i]) {
            accum_load[i] = chunks_[i].mass * g_mag;
        }
    }

    uint32_t overloaded = 0;

    for (uint32_t u : order) {
        const auto& cu = chunks_[u];
        const float load_u = accum_load[u];
        const float mx_u = accum_mx[u];
        const float mz_u = accum_mz[u];

        // Find supporting bonds (neighbors strictly closer to ground, or equal depth and lower Y)
        struct SupportEdge {
            uint32_t bond_idx;
            uint32_t neighbor;
            float weight;
            float align_down;
            float dx;
            float dz;
        };
        std::vector<SupportEdge> supports;
        float total_w = 0.0f;
        float centroid_x = 0.0f;
        float centroid_z = 0.0f;

        for (uint32_t bi : chunk_bonds_[u]) {
            const auto& b = bonds_[bi];
            if (b.broken) continue;
            uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
            if (!grounded_reach[v]) continue;

            bool is_support = (depth[v] < depth[u]) ||
                              (depth[v] == depth[u] && chunks_[v].rest_pos.y + 0.05f < cu.rest_pos.y);
            if (!is_support) continue;

            Vec3 to_v = chunks_[v].rest_pos - cu.rest_pos;
            float dist = std::max(0.05f, to_v.length());
            Vec3 dir_to_v = to_v / dist;
            // Alignment with downward gravity (1 = directly below column, 0 = horizontal cantilever beam, <0 = hanging in tension)
            float align_down = -dir_to_v.y;

            // Stiff vertical paths attract more load than horizontal overhangs!
            float stiffness_w = b.contact_area * (0.25f + 1.8f * std::max(0.0f, align_down));
            supports.push_back({bi, v, stiffness_w, align_down, to_v.x, to_v.z});
            total_w += stiffness_w;
            centroid_x += stiffness_w * chunks_[v].rest_pos.x;
            centroid_z += stiffness_w * chunks_[v].rest_pos.z;
        }

        if (supports.empty() || total_w <= 1e-6f) continue;

        // Net overhang vector from support centroid -> chunk center of mass
        centroid_x /= total_w;
        centroid_z /= total_w;
        float overhang_x = cu.rest_pos.x - centroid_x;
        float overhang_z = cu.rest_pos.z - centroid_z;

        // Total vector cantilever moment at u's support interface
        float total_mx = mx_u + load_u * overhang_x * config_.cantilever_scale;
        float total_mz = mz_u + load_u * overhang_z * config_.cantilever_scale;

        for (const auto& s : supports) {
            float share = s.weight / total_w;
            float bond_load = load_u * share;
            float b_mx = total_mx * share;
            float b_mz = total_mz * share;
            float bond_moment = std::sqrt(b_mx * b_mx + b_mz * b_mz);

            // Propagate downward to supporting neighbor
            accum_load[s.neighbor] += bond_load;
            float moment_carry = (s.align_down > 0.65f) ? 0.30f : 0.90f;
            accum_mx[s.neighbor] += b_mx * moment_carry;
            accum_mz[s.neighbor] += b_mz * moment_carry;

            auto& b = bonds_[s.bond_idx];
            float comp_force  = bond_load * std::max(0.0f, s.align_down);
            float tens_force  = bond_load * std::max(0.0f, -s.align_down);
            // Horizontal shear only builds when load is NOT balanced symmetrically across supports
            float overhang_ratio = std::clamp(std::sqrt(overhang_x * overhang_x + overhang_z * overhang_z) / 0.65f, 0.0f, 1.0f);
            float lateral_factor = std::sqrt(std::max(0.0f, 1.0f - s.align_down * s.align_down)) * overhang_ratio;
            float shear_force = bond_load * lateral_factor;

            float r_comp  = comp_force  / std::max(1.0f, b.max_compression);
            float r_tens  = tens_force  / std::max(1.0f, b.max_tension);
            float r_shear = shear_force / std::max(1.0f, b.max_shear);
            float r_bend  = bond_moment / std::max(1.0f, b.max_bending);

            float ratio = std::max({r_comp, r_tens, r_shear, r_bend});
            b.stress_ratio = std::max(b.stress_ratio, ratio);
            chunks_[u].stress_ratio = std::max(chunks_[u].stress_ratio, b.stress_ratio);
            chunks_[s.neighbor].stress_ratio = std::max(chunks_[s.neighbor].stress_ratio, b.stress_ratio * 0.85f);
        }
    }

    for (const auto& b : bonds_) {
        if (!b.broken && b.stress_ratio > 1.0f) ++overloaded;
    }
    stats_.overloaded_bonds = overloaded;
}

void StructuralDestructionSolver::step_stress_cascade(float dt) {
    if (!config_.enable_stress_analysis || intact_) return;

    // Collect overloaded bonds, highest stress first
    std::vector<uint32_t> overloaded_idx;
    for (uint32_t i = 0; i < bonds_.size(); ++i) {
        if (!bonds_[i].broken && bonds_[i].stress_ratio > 1.0f) {
            overloaded_idx.push_back(i);
        }
    }
    if (overloaded_idx.empty()) return;

    std::sort(overloaded_idx.begin(), overloaded_idx.end(), [&](uint32_t a, uint32_t b) {
        return bonds_[a].stress_ratio > bonds_[b].stress_ratio;
    });

    uint32_t breaks_this_tick = 0;
    for (uint32_t bi : overloaded_idx) {
        auto& b = bonds_[bi];
        float excess = b.stress_ratio - 1.0f;
        b.health -= excess * config_.stress_cascade_rate * dt;

        if (b.health <= 0.0f && breaks_this_tick < config_.max_cascade_breaks_per_tick) {
            b.health = 0.0f;
            b.broken = true;
            ++breaks_this_tick;
            emit_bond_break_debris(b, {0.0f, -0.6f, 0.0f});
            graph_dirty_ = true;
        } else if (excess > 0.15f && next_rand_signed() > 0.72f) {
            // Emit creak + trickling dust signifier before bond snaps!
            DestructionEvent ev;
            ev.type = DestructionEvent::STRESS_CREAK;
            ev.pos = b.contact_point;
            ev.normal = b.contact_normal;
            ev.intensity = std::clamp(excess, 0.2f, 2.0f);
            ev.material = chunks_[b.chunk_a].material;
            pending_events_.push_back(ev);
        }
    }
}

void StructuralDestructionSolver::update_visual_riders() {
    for (uint32_t i = 0; i < chunks_.size(); ++i) {
        auto& ch = chunks_[i];
        if (ch.role != ChunkRole::VISUAL_ONLY) continue;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) continue;

        if (ch.parent_chunk < 0 || ch.parent_chunk >= static_cast<int32_t>(chunks_.size())) {
            demote_chunk_to_visual_debris(i, {0, 0.5f, 0}, {2.0f, 3.0f, 1.5f});
            continue;
        }

        const auto& parent = chunks_[static_cast<uint32_t>(ch.parent_chunk)];
        if (parent.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
            // Parent shattered -> convert cosmetic rider into Layer 2 ballistic debris!
            demote_chunk_to_visual_debris(
                i,
                {next_rand_signed() * 2.5f, 1.2f, next_rand_signed() * 2.5f},
                {next_rand_signed() * 9.0f, next_rand_signed() * 9.0f, next_rand_signed() * 9.0f}
            );
            continue;
        }

        // Follow parent chunk transform at zero physics cost!
        ch.pos = parent.pos + parent.rot.rotate(ch.rider_local_pos);
        ch.rot = (parent.rot * ch.rider_local_rot).normalized();
        ch.stress_ratio = parent.stress_ratio;

        // If parent is moving fast in a dynamic island, brittle glass/trim detaches into visual debris!
        if ((parent.flags & CHUNK_DYNAMIC) && parent.island_index >= 0 &&
            parent.island_index < static_cast<int32_t>(islands_.size())) {
            const auto& isl = islands_[static_cast<uint32_t>(parent.island_index)];
            float spd = isl.vel.length();
            if ((ch.material == DestructionMaterialType::GLASS && spd > 1.8f) || spd > 5.5f) {
                demote_chunk_to_visual_debris(
                    i,
                    isl.vel + Vec3{next_rand_signed() * 2.0f, 0.8f, next_rand_signed() * 2.0f},
                    isl.ang_vel + Vec3{next_rand_signed() * 10.0f, next_rand_signed() * 10.0f, next_rand_signed() * 10.0f}
                );
            }
        }
    }
}

void StructuralDestructionSolver::resolve_island_world_collisions(
    DynamicIsland& isl,
    float h,
    float& out_max_impulse,
    Vec3& out_hit_point
) {
    // Check 8 OBB corners of every member chunk against floor & analytical colliders
    auto resolve_point = [&](const Vec3& pt, const Vec3& normal, float pen, float col_fric, float col_rest) {
        if (pen <= 0.0f) return;
        Vec3 r = pt - isl.pos;
        Vec3 r_cross_n = r.cross(normal);
        Vec3 ang_term = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r_cross_n);
        float w_eff = isl.inv_mass + r_cross_n.dot(ang_term);
        if (w_eff <= 1e-8f) return;

        // Positional projection (XPBD rigid contact)
        float lambda_pos = pen / w_eff;
        isl.pos += normal * (lambda_pos * isl.inv_mass);
        Vec3 d_theta = world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r.cross(normal * lambda_pos));
        if (d_theta.length_sq() > 1e-12f) {
            Quat dq{0.5f * d_theta.x, 0.5f * d_theta.y, 0.5f * d_theta.z, 0.0f};
            Quat q_new = isl.rot;
            Quat delta_q = dq * q_new;
            q_new.x += delta_q.x; q_new.y += delta_q.y; q_new.z += delta_q.z; q_new.w += delta_q.w;
            isl.rot = q_new.normalized();
        }

        // Velocity bounce + Coulomb friction
        Vec3 v_pt = isl.vel + isl.ang_vel.cross(r);
        float vn = v_pt.dot(normal);
        if (vn < 0.0f) {
            float e = (vn < -1.2f) ? std::max(isl.restitution, col_rest) : 0.0f;
            float j_n = -(1.0f + e) * vn / w_eff;
            Vec3 imp_n = normal * j_n;
            isl.vel += imp_n * isl.inv_mass;
            isl.ang_vel += world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r.cross(imp_n));

            if (j_n > out_max_impulse) {
                out_max_impulse = j_n;
                out_hit_point = pt;
            }

            // Tangential friction
            Vec3 vt = v_pt - normal * vn;
            float vt_len = vt.length();
            if (vt_len > 1e-4f) {
                Vec3 t_dir = vt / vt_len;
                Vec3 r_cross_t = r.cross(t_dir);
                float wt = isl.inv_mass + r_cross_t.dot(world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r_cross_t));
                float mu = std::sqrt(isl.friction * std::max(0.05f, col_fric));
                float j_t = std::min(vt_len / std::max(1e-6f, wt), mu * j_n);
                Vec3 imp_t = t_dir * (-j_t);
                isl.vel += imp_t * isl.inv_mass;
                isl.ang_vel += world_inv_inertia_mul(isl.rot, isl.inv_inertia_local, r.cross(imp_t));
            }
        }
    };

    (void)h;
    bool has_plane_collider = false;
    for (const auto& col : colliders_) {
        if (col.type == ColliderType::PLANE) { has_plane_collider = true; break; }
    }

    for (uint32_t ci : isl.chunks) {
        const auto& ch = chunks_[ci];
        Vec3 c_pos = isl.pos + isl.rot.rotate(ch.island_local_pos);
        Quat c_rot = (isl.rot * ch.island_local_rot).normalized();
        const Vec3& he = ch.half_extents;

        // 8 corners of chunk OBB
        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sy = -1; sy <= 1; sy += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    Vec3 pt = c_pos + c_rot.rotate({sx * he.x, sy * he.y, sz * he.z});

                    // Fallback floor plane
                    if (!has_plane_collider && pt.y < config_.ground_y) {
                        resolve_point(pt, {0, 1, 0}, config_.ground_y - pt.y, 0.72f, 0.08f);
                    }

                    for (const auto& col : colliders_) {
                        if (col.type == ColliderType::PLANE) {
                            float d = pt.dot(col.pos_a) - col.radius;
                            if (d < 0.0f) resolve_point(pt, col.pos_a, -d, col.friction, col.restitution);
                        } else if (col.type == ColliderType::SPHERE) {
                            Vec3 diff = pt - col.pos_a;
                            float dist = diff.length();
                            if (dist < col.radius && dist > 1e-5f) {
                                resolve_point(pt, diff / dist, col.radius - dist, col.friction, col.restitution);
                            }
                        } else if (col.type == ColliderType::BOX) {
                            Vec3 lp = col.rot.inv_rotate(pt - col.pos_a);
                            const Vec3& bhe = col.pos_b;
                            if (std::abs(lp.x) < bhe.x && std::abs(lp.y) < bhe.y && std::abs(lp.z) < bhe.z) {
                                float dx = bhe.x - std::abs(lp.x);
                                float dy = bhe.y - std::abs(lp.y);
                                float dz = bhe.z - std::abs(lp.z);
                                Vec3 ln{0, 1, 0};
                                float pen = dy;
                                if (dx <= dy && dx <= dz) { ln = {lp.x >= 0 ? 1.0f : -1.0f, 0, 0}; pen = dx; }
                                else if (dz <= dx && dz <= dy) { ln = {0, 0, lp.z >= 0 ? 1.0f : -1.0f}; pen = dz; }
                                else { ln = {0, lp.y >= 0 ? 1.0f : -1.0f, 0}; pen = dy; }
                                resolve_point(pt, col.rot.rotate(ln), pen, col.friction, col.restitution);
                            }
                        }
                    }
                }
            }
        }
    }
}

void StructuralDestructionSolver::resolve_island_pair_collisions() {
    if (!config_.enable_island_collisions || islands_.size() < 2) return;
    const size_t m = islands_.size();
    for (size_t i = 0; i < m; ++i) {
        auto& a = islands_[i];
        if (!a.alive) continue;
        for (size_t j = i + 1; j < m; ++j) {
            auto& b = islands_[j];
            if (!b.alive || (a.sleeping && b.sleeping)) continue;

            Vec3 diff = b.pos - a.pos;
            float r_sum = (a.bounding_radius + b.bounding_radius) * 0.72f;
            float d2 = diff.length_sq();
            if (d2 >= r_sum * r_sum || d2 < 1e-8f) continue;

            float d = std::sqrt(d2);
            Vec3 n = diff / d;
            float pen = r_sum - d;
            float w_sum = a.inv_mass + b.inv_mass;
            if (w_sum <= 1e-8f) continue;

            // Positional separation
            float corr = (pen * 0.65f) / w_sum;
            a.pos -= n * (corr * a.inv_mass);
            b.pos += n * (corr * b.inv_mass);

            // Relative velocity impulse
            Vec3 rv = b.vel - a.vel;
            float vn = rv.dot(n);
            if (vn < 0.0f) {
                float e = 0.12f;
                float jn = -(1.0f + e) * vn / w_sum;
                a.vel -= n * (jn * a.inv_mass);
                b.vel += n * (jn * b.inv_mass);
                a.sleeping = false; b.sleeping = false;
                a.sleep_timer = 0.0f; b.sleep_timer = 0.0f;
            }
        }
    }
}

void StructuralDestructionSolver::split_island_on_impact(
    uint32_t island_idx,
    const Vec3& hit_point,
    float impact_impulse
) {
    if (island_idx >= islands_.size()) return;
    auto& isl = islands_[island_idx];
    if (!isl.alive || isl.chunks.size() <= 1) return;

    // Break internal bonds inside this compound island near the impact point!
    const float shatter_r = std::max(0.85f, isl.bounding_radius * 0.85f);
    uint32_t broken_internal = 0;

    std::vector<uint32_t> member_chunks = isl.chunks;
    Vec3 parent_vel = isl.vel;
    Vec3 parent_ang = isl.ang_vel;

    // Sync exact world positions of member chunks first
    for (uint32_t ci : member_chunks) {
        chunks_[ci].pos = isl.pos + isl.rot.rotate(chunks_[ci].island_local_pos);
        chunks_[ci].rot = (isl.rot * chunks_[ci].island_local_rot).normalized();
    }

    for (uint32_t ci : member_chunks) {
        for (uint32_t bi : chunk_bonds_[ci]) {
            auto& b = bonds_[bi];
            if (b.broken) continue;
            Vec3 bp = (chunks_[b.chunk_a].pos + chunks_[b.chunk_b].pos) * 0.5f;
            float d = (bp - hit_point).length();
            if (d <= shatter_r) {
                b.broken = true;
                b.health = 0.0f;
                b.contact_point = bp;
                ++broken_internal;
                emit_bond_break_debris(b, parent_vel * 0.4f + Vec3{0, 1.4f, 0});
            }
        }
    }

    if (broken_internal == 0) return;

    DestructionEvent ev;
    ev.type = DestructionEvent::IMPACT_SHATTER;
    ev.pos = hit_point;
    ev.normal = {0, 1, 0};
    ev.intensity = std::clamp(impact_impulse / std::max(1.0f, isl.mass), 0.5f, 4.0f);
    ev.material = chunks_[member_chunks[0]].material;
    pending_events_.push_back(ev);

    // Retire parent island and re-split its member chunks into connected sub-islands
    isl.alive = false;
    isl.chunks.clear();
    for (uint32_t ci : member_chunks) {
        chunks_[ci].flags &= ~CHUNK_DYNAMIC;
        chunks_[ci].island_index = -1;
    }

    // BFS connected sub-components within member_chunks
    std::vector<uint8_t> is_member(chunks_.size(), 0);
    std::vector<uint8_t> vis(chunks_.size(), 0);
    for (uint32_t ci : member_chunks) is_member[ci] = 1;

    for (uint32_t ci : member_chunks) {
        if (vis[ci]) continue;
        std::vector<uint32_t> sub;
        std::queue<uint32_t> q;
        vis[ci] = 1;
        q.push(ci);
        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            sub.push_back(u);
            for (uint32_t bi : chunk_bonds_[u]) {
                const auto& b = bonds_[bi];
                if (b.broken) continue;
                uint32_t v = (b.chunk_a == u) ? b.chunk_b : b.chunk_a;
                if (!is_member[v] || vis[v]) continue;
                vis[v] = 1;
                q.push(v);
            }
        }
        Vec3 scatter{next_rand_signed() * 1.4f, 0.7f, next_rand_signed() * 1.4f};
        promote_component_to_island(sub, parent_vel * 0.55f + scatter, hit_point);
        if (!islands_.empty() && islands_.back().alive) {
            islands_.back().ang_vel += parent_ang * 0.5f;
        }
    }
}

void StructuralDestructionSolver::step_island_physics(float dt) {
    if (islands_.empty()) return;

    const uint32_t substeps = std::max(1u, config_.substeps);
    const float h = dt / static_cast<float>(substeps);
    const float lin_damp = std::exp(-config_.linear_damping * h);
    const float ang_damp = std::exp(-config_.angular_damping * h);

    std::vector<std::tuple<uint32_t, Vec3, float>> pending_splits;

    for (uint32_t s = 0; s < substeps; ++s) {
        for (uint32_t ii = 0; ii < islands_.size(); ++ii) {
            auto& isl = islands_[ii];
            if (!isl.alive || isl.sleeping) continue;

            isl.prev_pos = isl.pos;
            isl.prev_rot = isl.rot;

            isl.vel = (isl.vel + config_.gravity * h) * lin_damp;
            isl.ang_vel = isl.ang_vel * ang_damp;

            isl.vel = clamp_vec_length(isl.vel, config_.max_linear_velocity);
            isl.ang_vel = clamp_vec_length(isl.ang_vel, config_.max_angular_velocity);

            isl.pos += isl.vel * h;

            Quat dq{0.5f * isl.ang_vel.x * h, 0.5f * isl.ang_vel.y * h, 0.5f * isl.ang_vel.z * h, 0.0f};
            Quat delta_q = dq * isl.rot;
            isl.rot.x += delta_q.x;
            isl.rot.y += delta_q.y;
            isl.rot.z += delta_q.z;
            isl.rot.w += delta_q.w;
            isl.rot = isl.rot.normalized();

            float max_imp = 0.0f;
            Vec3 hit_pt = isl.pos;
            resolve_island_world_collisions(isl, h, max_imp, hit_pt);

            // Secondary impact fracture for heavy compound islands hitting the ground hard!
            if (isl.chunks.size() > 1 && max_imp > isl.mass * config_.impact_fracture_speed) {
                pending_splits.emplace_back(ii, hit_pt, max_imp);
            }

            // NaN firewall
            if (!isl.pos.is_finite() || !isl.vel.is_finite() || !isl.rot.is_finite() || !isl.ang_vel.is_finite()) {
                isl.pos = isl.prev_pos;
                isl.rot = isl.prev_rot.normalized();
                isl.vel = {0, 0, 0};
                isl.ang_vel = {0, 0, 0};
            }
        }

        resolve_island_pair_collisions();
    }

    // Apply secondary impact fractures after substep loop (safe vector growth)
    for (const auto& [ii, hit_pt, imp] : pending_splits) {
        split_island_on_impact(ii, hit_pt, imp);
    }

    // Update member chunk transforms & aggressive sleep detection
    for (auto& isl : islands_) {
        if (!isl.alive) continue;
        isl.age += dt;
        if (!isl.sleeping) {
            if (isl.vel.length() < config_.sleep_linear_threshold &&
                isl.ang_vel.length() < config_.sleep_angular_threshold) {
                isl.sleep_timer += dt;
                if (isl.sleep_timer >= config_.sleep_delay) {
                    isl.sleeping = true;
                    isl.vel = {0, 0, 0};
                    isl.ang_vel = {0, 0, 0};
                }
            } else {
                isl.sleep_timer = 0.0f;
            }
        }

        for (uint32_t ci : isl.chunks) {
            auto& ch = chunks_[ci];
            ch.pos = isl.pos + isl.rot.rotate(ch.island_local_pos);
            ch.rot = (isl.rot * ch.island_local_rot).normalized();
        }
    }
}

void StructuralDestructionSolver::step(float dt) {
    if (dt <= 0.0f || chunks_.empty()) return;
    dt = std::min(dt, 1.0f / 30.0f);
    elapsed_time_ += dt;

    auto t_start = Clock::now();
    const size_t debris_before = pending_debris_.size();
    stats_.analysis_ms = 0.0;

    // 1. Cascading structural stress failure (amortized)
    step_stress_cascade(dt);

    // 2. Event-driven graph connectivity & load-flow re-analysis
    if (graph_dirty_) {
        analyze_structure();
    }

    // 3. Step active physical compound islands
    auto t_phys = Clock::now();
    step_island_physics(dt);
    update_visual_riders();
    stats_.physics_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_phys).count();
    stats_.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

    // Update telemetry stats
    uint32_t struct_c = 0, vis_c = 0, demoted_c = 0;
    for (const auto& ch : chunks_) {
        if (ch.role == ChunkRole::STRUCTURAL) ++struct_c;
        else if (ch.role == ChunkRole::VISUAL_ONLY) ++vis_c;
        if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) ++demoted_c;
    }
    uint32_t intact_b = 0, broken_b = 0, over_b = 0;
    for (const auto& b : bonds_) {
        if (b.broken) ++broken_b;
        else {
            ++intact_b;
            if (b.stress_ratio > 1.0f) ++over_b;
        }
    }
    uint32_t active_i = 0, sleep_i = 0;
    for (const auto& isl : islands_) {
        if (!isl.alive) continue;
        if (isl.sleeping) ++sleep_i;
        else ++active_i;
    }

    stats_.total_chunks = static_cast<uint32_t>(chunks_.size());
    stats_.structural_chunks = struct_c;
    stats_.visual_rider_chunks = vis_c;
    stats_.intact_bonds = intact_b;
    stats_.broken_bonds = broken_b;
    stats_.overloaded_bonds = over_b;
    stats_.active_physical_islands = active_i;
    stats_.sleeping_islands = sleep_i;
    stats_.demoted_visual_chunks = demoted_c;
    stats_.spawned_debris_this_step = static_cast<uint32_t>(pending_debris_.size() - debris_before);
}

void StructuralDestructionSolver::export_active_colliders(std::vector<Collider>& out_colliders) const {
    for (const auto& isl : islands_) {
        if (!isl.alive || isl.sleeping) continue;
        // Export moving heavy structural chunks as OBB colliders for two-way coupling (ragdolls, fluid, cloth)
        for (uint32_t ci : isl.chunks) {
            const auto& ch = chunks_[ci];
            if (ch.role != ChunkRole::STRUCTURAL) continue;
            Collider col;
            col.type = ColliderType::BOX;
            col.pos_a = ch.pos;
            col.pos_b = ch.half_extents;
            col.rot = ch.rot;
            col.velocity = isl.vel;
            col.friction = isl.friction;
            col.restitution = isl.restitution;
            out_colliders.push_back(col);
        }
    }
}

void StructuralDestructionSolver::pack_multimesh_buffer(
    float* out_floats,
    bool include_color,
    bool show_stress_tint
) const {
    if (!out_floats) return;
    const uint32_t stride = include_color ? 16u : 12u;
    const uint32_t n = static_cast<uint32_t>(chunks_.size());

    auto pack_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const auto& ch = chunks_[i];
            float* dst = out_floats + static_cast<size_t>(i) * stride;

            // Hide demoted or destroyed chunks cleanly with zero-scale degenerate transform (no GPU realloc)
            if (ch.flags & (CHUNK_DEMOTED | CHUNK_DESTROYED)) {
                for (uint32_t k = 0; k < 12; ++k) dst[k] = 0.0f;
                dst[3] = 0.0f; dst[7] = -1000.0f; dst[11] = 0.0f;
                if (include_color) { dst[12] = 0.0f; dst[13] = 0.0f; dst[14] = 0.0f; dst[15] = 0.0f; }
                continue;
            }

            Vec3 p = ch.pos;
            // Subtle pre-collapse tremor on visibly overloaded chunks!
            if (config_.enable_stress_visual_jitter && !(ch.flags & CHUNK_DYNAMIC) && ch.stress_ratio > 0.92f) {
                float amp = std::min(0.018f, (ch.stress_ratio - 0.92f) * 0.025f);
                p += hash_jitter(i, elapsed_time_, amp);
            }

            float m[9];
            quat_to_mat3(ch.rot, m);
            const float sx = ch.half_extents.x * 2.0f;
            const float sy = ch.half_extents.y * 2.0f;
            const float sz = ch.half_extents.z * 2.0f;

            // Godot 4 MultiMesh 3D transform: 3 rows of vec4 (basis * scale | translation)
            dst[0] = m[0] * sx; dst[1] = m[1] * sy; dst[2]  = m[2] * sz; dst[3]  = p.x;
            dst[4] = m[3] * sx; dst[5] = m[4] * sy; dst[6]  = m[5] * sz; dst[7]  = p.y;
            dst[8] = m[6] * sx; dst[9] = m[7] * sy; dst[10] = m[8] * sz; dst[11] = p.z;

            if (include_color) {
                float r = ch.color[0];
                float g = ch.color[1];
                float b = ch.color[2];
                float a = ch.color[3];
                if (show_stress_tint && !(ch.flags & CHUNK_DYNAMIC) && ch.role != ChunkRole::VISUAL_ONLY) {
                    float s = std::clamp(ch.stress_ratio, 0.0f, 1.3f);
                    // Green (safe) -> Amber (loaded) -> Bright Red (failing!)
                    if (s > 0.1f) {
                        float t = std::clamp((s - 0.1f) / 1.0f, 0.0f, 1.0f);
                        float tr = std::min(1.0f, t * 1.8f);
                        float tg = (t < 0.5f) ? 0.85f : std::max(0.12f, 0.85f * (1.0f - (t - 0.5f) * 1.9f));
                        float tb = 0.15f * (1.0f - t);
                        r = r * 0.35f + tr * 0.65f;
                        g = g * 0.35f + tg * 0.65f;
                        b = b * 0.35f + tb * 0.65f;
                    }
                }
                dst[12] = r; dst[13] = g; dst[14] = b; dst[15] = a;
            }
        }
    };

    if (jobs_ && n >= 256u) {
        jobs_->parallel_for(n, 64u, pack_range);
    } else {
        pack_range(0u, n);
    }
}

void StructuralDestructionSolver::drain_debris_requests(std::vector<DebrisSpawnRequest>& out) {
    out.insert(out.end(), pending_debris_.begin(), pending_debris_.end());
    pending_debris_.clear();
}

void StructuralDestructionSolver::drain_events(std::vector<DestructionEvent>& out) {
    out.insert(out.end(), pending_events_.begin(), pending_events_.end());
    pending_events_.clear();
}

} // namespace xpbd
