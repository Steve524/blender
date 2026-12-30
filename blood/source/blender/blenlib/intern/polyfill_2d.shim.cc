/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `polyfill_2d.blood`. */

#include "BLI_alloca.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"

#include "blender_blood.h"

namespace blender {

using Point = blender_polyfill_2d_FillPoint;
using Tri = blender_polyfill_2d_FillTri;
using Index = blender_polyfill_2d_FillIndex;
using Node = blender_polyfill_2d_FillNode;

static_assert(sizeof(Point) == sizeof(float[2]));
static_assert(sizeof(Tri) == sizeof(uint32_t[3]));

static void polyfill_calc(const float (*coords)[2],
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
                       coords_num > 2 ? coords_num - 2 : 0,
                       indices,
                       coords_num,
                       nodes,
                       coords_num);
}

void BLI_polyfill_calc_arena(const float (*coords)[2],
                             const uint32_t coords_num,
                             const int coords_sign,
                             uint32_t (*r_tris)[3],

                             MemArena *arena)
{
  polyfill_calc(coords,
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

  Index *indices = BLI_array_alloca(indices, coords_num);
  Node *nodes = BLI_array_alloca(nodes, coords_num);
  polyfill_calc(coords, coords_num, coords_sign, r_tris, indices, nodes);
}

}  // namespace blender
