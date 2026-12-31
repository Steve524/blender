/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* What `BLI_kdopbvh.shim.cc` has in addition to `BLI_kdopbvh.hh`. */

#include "BLI_math_vector_types.hh"

namespace blender {

struct BVHTree;

/**
 * The same as #BLI_bvhtree_update_node for every triangle, and then #BLI_bvhtree_update_tree.
 *
 * Several cloths can update the tree of the same collider at the same time, while others search in
 * it. So this only ever replaces bounds by finished bounds, and keeps nothing else in the tree.
 * Only for trees that use all 13 axes (26-DOP).
 *
 * \param positions_moving: Also include these positions of the triangles, can be null.
 */
void BLI_bvhtree_update_triangles(BVHTree *tree,
                                  const float (*positions)[3],
                                  const float (*positions_moving)[3],
                                  const int3 *tris,
                                  int tris_num);

}  // namespace blender
