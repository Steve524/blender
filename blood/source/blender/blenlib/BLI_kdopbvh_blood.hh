/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* What `BLI_kdopbvh.shim.cc` has in addition to `BLI_kdopbvh.hh`. */

#include "BLI_function_ref.hh"
#include "BLI_index_range.hh"
#include "BLI_math_vector_types.hh"

namespace blender {

struct BVHTree;

/**
 * The same as #BLI_bvhtree_update_node for every leaf, and then #BLI_bvhtree_update_tree. Faster,
 * because it uses all threads.
 *
 * Several cloths can update the tree of the same collider at the same time, while others search in
 * it. So this only ever replaces bounds by finished bounds, and keeps nothing else in the tree.
 * Only for trees that use all 13 axes (26-DOP).
 *
 * \param points_num: Points per leaf, at most #BVH_MAX_LEAF_POINTS.
 * \param get_points: Writes all points of a range of leafs, one leaf after the other.
 */
void BLI_bvhtree_update_leafs(BVHTree *tree,
                              int leafs_num,
                              int points_num,
                              FunctionRef<void(IndexRange leafs, float3 *r_points)> get_points);

/** Two positions of a triangle. */
constexpr int BVH_MAX_LEAF_POINTS = 6;

}  // namespace blender
