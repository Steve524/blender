/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `polyfill_2d.blood`.
 *
 * Blood is only faster for larger polygons with concave corners. So this includes the upstream
 * file as it is, and uses that for small and convex ones. */

#include "BLI_polyfill_2d.hh"

namespace blender {

static void upstream_calc_arena(const float (*coords)[2],
                                uint32_t coords_num,
                                int coords_sign,
                                uint32_t (*r_tris)[3],
                                MemArena *arena);
static void upstream_calc(const float (*coords)[2],
                          uint32_t coords_num,
                          int coords_sign,
                          uint32_t (*r_tris)[3]);

}  // namespace blender

#define BLI_polyfill_calc_arena upstream_calc_arena
#define BLI_polyfill_calc upstream_calc
#include "intern/polyfill_2d.cc"
#undef BLI_polyfill_calc_arena
#undef BLI_polyfill_calc

#include "blender_blood.h"

namespace blender {

using Point = blender_polyfill_2d_FillPoint;
using Tri = blender_polyfill_2d_FillTri;
using Index = blender_polyfill_2d_FillIndex;
using Node = blender_polyfill_2d_FillNode;

static_assert(sizeof(Point) == sizeof(float[2]));
static_assert(sizeof(Tri) == sizeof(uint32_t[3]));

/** Polygons with fewer corners than this stay in C++. */
static constexpr uint32_t BLOOD_COORDS_MIN = 16;

static void blood_calc(const float (*coords)[2],
                       const uint32_t coords_num,
                       const int coords_sign,
                       uint32_t (*r_tris)[3],
                       Index *indices,
                       Node *nodes)
{
  bld_polyfill_2d_calc(reinterpret_cast<const Point *>(coords),
                       coords_num,
                       coords_sign,
                       reinterpret_cast<Tri *>(r_tris),
                       coords_num - 2,
                       indices,
                       coords_num,
                       nodes,
                       coords_num);
}

/** Fills the polygon here if it has no concave corners. That is as fast in C++. */
static bool fill_if_convex(const float (*coords)[2],
                           const uint32_t coords_num,
                           const int coords_sign,
                           uint32_t (*r_tris)[3],
                           PolyIndex *indices)
{
  PolyFill pf;
  polyfill_prepare(&pf, coords, coords_num, coords_sign, r_tris, indices);
  if (pf.coords_num_concave) {
    return false;
  }
  pf.kdtree.node_num = 0;
  polyfill_calc(&pf);
  return true;
}

void BLI_polyfill_calc_arena(const float (*coords)[2],
                             const uint32_t coords_num,
                             const int coords_sign,
                             uint32_t (*r_tris)[3],

                             MemArena *arena)
{
  if (coords_num < BLOOD_COORDS_MIN) {
    upstream_calc_arena(coords, coords_num, coords_sign, r_tris, arena);
    return;
  }
  PolyIndex *upstream_indices = BLI_memarena_alloc<PolyIndex>(arena, coords_num);
  if (fill_if_convex(coords, coords_num, coords_sign, r_tris, upstream_indices)) {
    return;
  }
  blood_calc(coords,
             coords_num,
             coords_sign,
             r_tris,
             BLI_memarena_alloc<Index>(arena, coords_num),
             BLI_memarena_alloc<Node>(arena, coords_num));
}

void BLI_polyfill_calc(const float (*coords)[2],
                       const uint32_t coords_num,
                       const int coords_sign,
                       uint32_t (*r_tris)[3])
{
  if (coords_num < BLOOD_COORDS_MIN) {
    upstream_calc(coords, coords_num, coords_sign, r_tris);
    return;
  }
  /* Fall back to heap memory for large allocations.
   * Avoid running out of stack memory on systems with 512kb stack (macOS).
   * This happens at around 13,000 points, use a much lower value to be safe. */
  if (coords_num > 8192) [[unlikely]] {
    /* Any caller that relies on this frequently should use #BLI_polyfill_calc_arena directly. */
    MemArena *arena = BLI_memarena_new(sizeof(Index) * coords_num, __func__);
    BLI_polyfill_calc_arena(coords, coords_num, coords_sign, r_tris, arena);
    BLI_memarena_free(arena);
    return;
  }

  PolyIndex *upstream_indices = BLI_array_alloca(upstream_indices, coords_num);
  if (fill_if_convex(coords, coords_num, coords_sign, r_tris, upstream_indices)) {
    return;
  }
  Index *indices = BLI_array_alloca(indices, coords_num);
  Node *nodes = BLI_array_alloca(nodes, coords_num);
  blood_calc(coords, coords_num, coords_sign, r_tris, indices, nodes);
}

}  // namespace blender
