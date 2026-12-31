/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `polyfill_2d_beautify.blood`.
 *
 * Small polygons and the cost of a single edge are too short to pay for the call to Blood. So this
 * includes the upstream file as it is, and uses that for them. */

#include "BLI_heap.hh"
#include "BLI_polyfill_2d_beautify.hh"
#include "BLI_sys_types.hh"

namespace blender {

static void upstream_beautify(
    const float (*coords)[2], uint coords_num, uint (*tris)[3], MemArena *arena, Heap *eheap);

}  // namespace blender

#define BLI_polyfill_beautify upstream_beautify
#include "intern/polyfill_2d_beautify.cc"
#undef BLI_polyfill_beautify

#include "blender_blood.h"

namespace blender {

using Point = blender_polyfill_2d_beautify_TidyPoint;
using Tri = blender_polyfill_2d_beautify_TidyTri;
using BloodHalfEdge = blender_polyfill_2d_beautify_TidyHalfEdge;
using BloodOrderEdge = blender_polyfill_2d_beautify_TidyOrderEdge;
using HeapEdge = blender_polyfill_2d_beautify_TidyHeapEdge;

static_assert(sizeof(Point) == sizeof(float[2]));
static_assert(sizeof(Tri) == sizeof(uint[3]));

/** Polygons with fewer corners than this stay in C++. */
static constexpr uint BLOOD_COORDS_MIN = 8;

void BLI_polyfill_beautify(const float (*coords)[2],
                           const uint coords_num,
                           uint (*tris)[3],

                           /* structs for reuse */
                           MemArena *arena,
                           Heap *eheap)
{
  if (coords_num < BLOOD_COORDS_MIN) {
    upstream_beautify(coords, coords_num, tris, arena, eheap);
    return;
  }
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
                                BLI_memarena_alloc<BloodHalfEdge>(arena, size_t(tris_num) * 3),
                                size_t(tris_num) * 3,
                                BLI_memarena_alloc<BloodOrderEdge>(arena, size_t(edges_num) * 2),
                                size_t(edges_num) * 2,
                                BLI_memarena_alloc<HeapEdge>(arena, edges_num),
                                edges_num);
}

}  // namespace blender
