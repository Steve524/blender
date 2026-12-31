/* SPDX-FileCopyrightText: 2006 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `BLI_kdopbvh.blood`.
 *
 * Only updating a tree that uses all 13 axes is in Blood, which is what cloth and collision do in
 * every step. A single query is too short to pay for the call to Blood. So this includes the
 * upstream file as it is, and uses that for the rest. */

#include "BLI_kdopbvh.hh"

namespace blender {

static bool upstream_update_node(
    BVHTree *tree, int index, const float co[3], const float co_moving[3], int numpoints);
static void upstream_update_tree(BVHTree *tree);

}  // namespace blender

#define BLI_bvhtree_update_node upstream_update_node
#define BLI_bvhtree_update_tree upstream_update_tree
#include "intern/BLI_kdopbvh.cc"
#undef BLI_bvhtree_update_node
#undef BLI_bvhtree_update_tree

#include <cstddef>
#include <cstring>

#include "BLI_index_range.hh"
#include "BLI_task.hh"

#include "blender_blood.h"

namespace blender {

using BloodNode = blender_kdopbvh_BvhNode;
static_assert(sizeof(BVHNode) == sizeof(BloodNode));
static_assert(offsetof(BVHNode, bv) == offsetof(BloodNode, bv));
static_assert(offsetof(BVHNode, node_num) == offsetof(BloodNode, node_num));
static_assert(offsetof(BVHNode, main_axis) == offsetof(BloodNode, main_axis));

static constexpr int BOUNDS_NUM = 26;

bool BLI_bvhtree_update_node(
    BVHTree *tree, int index, const float co[3], const float co_moving[3], int numpoints)
{
  if (tree->axis != BOUNDS_NUM || index >= tree->leaf_num) {
    return upstream_update_node(tree, index, co, co_moving, numpoints);
  }
  BVHNode &node = tree->nodearray[index];
  const int points_num = co_moving ? numpoints * 2 : numpoints;
  if (points_num <= 0 || points_num * 3 > BOUNDS_NUM) {
    /* Forget points that still wait from an earlier call. */
    node.main_axis = 0;
    return upstream_update_node(tree, index, co, co_moving, numpoints);
  }
  /* Only keep the points, in the place of the bounds. #BLI_bvhtree_update_tree has to be called
   * before the tree is used again, and does the calculation for all leafs at once. */
  const size_t floats_num = size_t(numpoints) * 3;
  memcpy(node.bv, co, sizeof(float) * floats_num);
  if (co_moving) {
    memcpy(node.bv + floats_num, co_moving, sizeof(float) * floats_num);
  }
  node.main_axis = char(points_num);
  return true;
}

void BLI_bvhtree_update_tree(BVHTree *tree)
{
  if (tree->axis != BOUNDS_NUM || tree->leaf_num == 0) {
    upstream_update_tree(tree);
    return;
  }
  threading::parallel_for(IndexRange(tree->leaf_num), 2048, [&](const IndexRange range) {
    bld_kdopbvh_update_leafs(tree->epsilon,
                             reinterpret_cast<BloodNode *>(tree->nodearray + range.first()),
                             size_t(range.size()),
                             tree->nodebv + range.first() * BOUNDS_NUM,
                             size_t(range.size()) * BOUNDS_NUM);
  });
  const size_t nodes_num = size_t(tree->leaf_num) + size_t(tree->branch_num);
  const size_t tree_type = size_t(tree->tree_type);
  bld_kdopbvh_update_branches(uint64_t(tree->nodearray),
                              tree_type,
                              size_t(tree->leaf_num),
                              reinterpret_cast<const uint64_t *>(tree->nodechild),
                              nodes_num * tree_type,
                              tree->nodebv,
                              nodes_num * BOUNDS_NUM);
}

}  // namespace blender
