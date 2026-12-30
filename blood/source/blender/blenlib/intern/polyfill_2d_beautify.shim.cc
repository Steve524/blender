/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `polyfill_2d_beautify.blood`. */

#include "BLI_assert.hh"
#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d_beautify.hh"
#include "BLI_sys_types.hh"
#include "BLI_utildefines.hh"

#include "blender_blood.h"

namespace blender {

using Point = blender_polyfill_2d_beautify_TidyPoint;
using Vec3 = blender_polyfill_2d_beautify_TidyVec3;
using Tri = blender_polyfill_2d_beautify_TidyTri;
using HalfEdge = blender_polyfill_2d_beautify_TidyHalfEdge;
using OrderEdge = blender_polyfill_2d_beautify_TidyOrderEdge;
using HeapEdge = blender_polyfill_2d_beautify_TidyHeapEdge;

static_assert(sizeof(Point) == sizeof(float[2]));
static_assert(sizeof(Vec3) == sizeof(float[3]));
static_assert(sizeof(Tri) == sizeof(uint[3]));

float BLI_polyfill_beautify_quad_rotate_calc_ex(const float v1[2],
                                                const float v2[2],
                                                const float v3[2],
                                                const float v4[2],
                                                const bool lock_degenerate,
                                                float *r_area)
{
  const blender_polyfill_2d_beautify_TidyCost result = bld_polyfill_2d_beautify_quad_rotate_cost(
      reinterpret_cast<const Point *>(v1),
      reinterpret_cast<const Point *>(v2),
      reinterpret_cast<const Point *>(v3),
      reinterpret_cast<const Point *>(v4),
      lock_degenerate);
  if (r_area) {
    *r_area = result.area;
  }
  return result.cost;
}

float BLI_polyfill_edge_calc_rotate_beauty__area(const float v1[3],
                                                 const float v2[3],
                                                 const float v3[3],
                                                 const float v4[3],
                                                 const bool lock_degenerate)
{
  return bld_polyfill_2d_beautify_edge_rotate_cost(reinterpret_cast<const Vec3 *>(v1),
                                                   reinterpret_cast<const Vec3 *>(v2),
                                                   reinterpret_cast<const Vec3 *>(v3),
                                                   reinterpret_cast<const Vec3 *>(v4),
                                                   lock_degenerate);
}

void BLI_polyfill_beautify(const float (*coords)[2],
                           const uint coords_num,
                           uint (*tris)[3],

                           /* structs for reuse */
                           MemArena *arena,
                           Heap *eheap)
{
  /* The port keeps its own heap, so the caller's stays empty. */
  BLI_assert(BLI_heap_is_empty(eheap));
  UNUSED_VARS_NDEBUG(eheap);

  const uint tris_num = coords_num - 2;
  /* Internal edges only (between 2 triangles). */
  const uint edges_num = tris_num - 1;
  bld_polyfill_2d_beautify_calc(reinterpret_cast<const Point *>(coords),
                                coords_num,
                                reinterpret_cast<Tri *>(tris),
                                tris_num,
                                BLI_memarena_alloc<HalfEdge>(arena, size_t(tris_num) * 3),
                                size_t(tris_num) * 3,
                                BLI_memarena_alloc<OrderEdge>(arena, size_t(edges_num) * 2),
                                size_t(edges_num) * 2,
                                BLI_memarena_alloc<HeapEdge>(arena, edges_num),
                                edges_num);
}

}  // namespace blender
