/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* Shared by the C++ sides of `sort.blood` and `split.blood`. */

#include "bvh/params.h"
#include "bvh/unaligned.h"

#include "util/vector.h"

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(BVHReference) == sizeof(cycles_boundbox_Reference));
static_assert(sizeof(BoundBox) == sizeof(cycles_boundbox_Stored));

inline cycles_boundbox_Reference *to_blood(BVHReference *refs)
{
  return reinterpret_cast<cycles_boundbox_Reference *>(refs);
}

inline cycles_boundbox_Stored *to_blood(BoundBox *bounds)
{
  return reinterpret_cast<cycles_boundbox_Stored *>(bounds);
}

inline BoundBox from_blood(const cycles_boundbox_Stored &bounds)
{
  return *reinterpret_cast<const BoundBox *>(&bounds);
}

/* Bounds in the aligned space, which depend on the curves. Empty when there is no such space. */
inline vector<BoundBox> aligned_bounds(const BVHReference *refs,
                                       const int size,
                                       const BVHUnaligned *unaligned_heuristic,
                                       const Transform *aligned_space)
{
  vector<BoundBox> aligned;
  if (aligned_space != nullptr) {
    aligned.reserve(size);
    for (int i = 0; i < size; i++) {
      aligned.push_back(
          unaligned_heuristic->compute_aligned_prim_boundbox(refs[i], *aligned_space));
    }
  }
  return aligned;
}

/* Below this, references are sorted in one thread. */
constexpr int BVH_SORT_THRESHOLD = 4096;

/* Sorts keys of references, with multiple threads when there are many. */
void bvh_sort_keys(const BVHReference *refs, int size, cycles_bvh_sort_Key *keys);

CCL_NAMESPACE_END
