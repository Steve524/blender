/* SPDX-FileCopyrightText: 2006 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `BLI_kdopbvh.blood`.
 *
 * Only updating and overlapping trees that use all 13 axes is in Blood, which is what cloth and
 * collision do in every step. A single query is too short to pay for the call to Blood. So this
 * includes the upstream file as it is, and uses that for the rest. */

/* Before the upstream file, because that turns on strict warnings for all headers after it. */
#include <atomic>
#include <cstddef>
#include <cstring>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "../BLI_kdopbvh_blood.hh"

namespace blender {

static bool upstream_update_node(
    BVHTree *tree, int index, const float co[3], const float co_moving[3], int numpoints);
static void upstream_update_tree(BVHTree *tree);
static BVHTreeOverlap *upstream_overlap_ex(const BVHTree *tree1,
                                           const BVHTree *tree2,
                                           uint *r_overlap_num,
                                           BVHTree_OverlapCallback callback,
                                           void *userdata,
                                           uint max_interactions,
                                           int flag);
/* These call the function above, so they are defined again below. */
[[maybe_unused]] static BVHTreeOverlap *upstream_overlap(const BVHTree *tree1,
                                                         const BVHTree *tree2,
                                                         uint *r_overlap_num,
                                                         BVHTree_OverlapCallback callback,
                                                         void *userdata);
[[maybe_unused]] static BVHTreeOverlap *upstream_overlap_self(const BVHTree *tree,
                                                              uint *r_overlap_num,
                                                              BVHTree_OverlapCallback callback,
                                                              void *userdata);

}  // namespace blender

#define BLI_bvhtree_update_node upstream_update_node
#define BLI_bvhtree_update_tree upstream_update_tree
#define BLI_bvhtree_overlap_ex upstream_overlap_ex
#define BLI_bvhtree_overlap upstream_overlap
#define BLI_bvhtree_overlap_self upstream_overlap_self
#include "intern/BLI_kdopbvh.cc"
#undef BLI_bvhtree_update_node
#undef BLI_bvhtree_update_tree
#undef BLI_bvhtree_overlap_ex
#undef BLI_bvhtree_overlap
#undef BLI_bvhtree_overlap_self

#include "blender_blood.h"

namespace blender {

using BloodNode = blender_kdopbvh_BvhNode;
static_assert(sizeof(BVHNode) == sizeof(BloodNode));
static_assert(offsetof(BVHNode, bv) == offsetof(BloodNode, bv));
static_assert(offsetof(BVHNode, index) == offsetof(BloodNode, index));
static_assert(offsetof(BVHNode, node_num) == offsetof(BloodNode, node_num));
static_assert(offsetof(BVHNode, main_axis) == offsetof(BloodNode, main_axis));

/* `BvhOverlap` in Blood. */
static_assert(sizeof(BVHTreeOverlap) == sizeof(int[2]));
static_assert(offsetof(BVHTreeOverlap, indexA) == 0);
static_assert(offsetof(BVHTreeOverlap, indexB) == sizeof(int));

static constexpr int BOUNDS_NUM = 26;

/* -------------------------------------------------------------------- */
/** \name Update
 * \{ */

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
  /* Only keep the points, in the place of the bounds. #BLI_bvhtree_update_tree calculates all
   * bounds at once. Until then a query would read these points as if they were bounds, but the
   * header already forbids that: it says to call #BLI_bvhtree_update_tree after updating nodes.
   *
   * So this isn't safe for a tree that several threads update or search at the same time. Cloth
   * only uses it for its own trees. Those of colliders are shared by all cloths, and use
   * #BLI_bvhtree_update_triangles. */
  const size_t floats_num = size_t(numpoints) * 3;
  memcpy(node.bv, co, sizeof(float) * floats_num);
  if (co_moving) {
    memcpy(node.bv + floats_num, co_moving, sizeof(float) * floats_num);
  }
  node.main_axis = char(points_num);
  return true;
}

static void update_branches(BVHTree *tree)
{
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
  update_branches(tree);
}

void BLI_bvhtree_update_triangles(BVHTree *tree,
                                  const float (*positions)[3],
                                  const float (*positions_moving)[3],
                                  const int3 *tris,
                                  const int tris_num)
{
  BLI_assert(tree->axis == BOUNDS_NUM);
  if (tree->leaf_num == 0) {
    return;
  }
  /* Also without triangles, the branches still have to be updated. */
  const int leafs_num = std::clamp(tris_num, 0, tree->leaf_num);
  /* All points of a leaf, first those in `positions`. */
  const size_t floats_num = positions_moving ? 18 : 9;
  constexpr int64_t chunk_size = 128;
  threading::parallel_for(IndexRange(leafs_num), 2048, [&](const IndexRange range) {
    float points[chunk_size * 18];
    for (int64_t start = range.first(); start < range.one_after_last(); start += chunk_size) {
      const int64_t num = std::min(chunk_size, range.one_after_last() - start);
      for (int64_t i = 0; i < num; i++) {
        float *leaf_points = points + size_t(i) * floats_num;
        for (int corner = 0; corner < 3; corner++) {
          const int vert = tris[start + i][corner];
          copy_v3_v3(leaf_points + corner * 3, positions[vert]);
          if (positions_moving) {
            copy_v3_v3(leaf_points + 9 + corner * 3, positions_moving[vert]);
          }
        }
      }
      bld_kdopbvh_set_leafs(tree->epsilon,
                            points,
                            size_t(num) * floats_num,
                            floats_num,
                            tree->nodebv + start * BOUNDS_NUM,
                            size_t(num) * BOUNDS_NUM);
    }
  });
  update_branches(tree);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Overlap
 * \{ */

/** The most pairs that one call stores before asking the callback, 32 MB. */
static constexpr int64_t MAX_CANDIDATES = 4 * 1024 * 1024;

/** Two nodes to overlap, or the pairs within `node1` if `node2` is null. */
struct OverlapItem {
  const BVHNode *node1;
  const BVHNode *node2;
  /** Child of the root this belongs to, which is the thread number that callbacks get. */
  int thread;
};

/** Splits every item into the items of its children, which find the same pairs in the same order. */
static Vector<OverlapItem> split_items(const Span<OverlapItem> items,
                                       const axis_t start_axis,
                                       const axis_t stop_axis)
{
  Vector<OverlapItem> result;
  for (const OverlapItem &item : items) {
    if (item.node2 == nullptr) {
      const Span<BVHNode *> children(item.node1->children, item.node1->node_num);
      for (const int64_t i : children.index_range()) {
        result.append({children[i], nullptr, item.thread});
        for (const BVHNode *other : children.drop_front(i + 1)) {
          result.append({children[i], other, item.thread});
        }
      }
    }
    else if (tree_overlap_test(item.node1, item.node2, start_axis, stop_axis)) {
      if (item.node1->node_num) {
        for (const BVHNode *child : Span(item.node1->children, item.node1->node_num)) {
          result.append({child, item.node2, item.thread});
        }
      }
      else if (item.node2->node_num) {
        for (const BVHNode *child : Span(item.node2->children, item.node2->node_num)) {
          result.append({item.node1, child, item.thread});
        }
      }
      else {
        result.append(item);
      }
    }
  }
  return result;
}

/** Pairs that wait for the callback. */
struct Candidates {
  Vector<BVHTreeOverlap> pairs;
  /** There were too many to store, so #pairs is empty. */
  bool is_full = false;
};

struct CandidatesOutput {
  Candidates &candidates;
  /** Number of pairs that all items store together. */
  std::atomic<int64_t> &stored_num;
};

static bool store_candidates(void *userdata, const BVHTreeOverlap *pairs, size_t num)
{
  CandidatesOutput &output = *static_cast<CandidatesOutput *>(userdata);
  Vector<BVHTreeOverlap> &stored = output.candidates.pairs;
  if (output.stored_num.fetch_add(int64_t(num)) + int64_t(num) > MAX_CANDIDATES) {
    output.stored_num.fetch_sub(stored.size() + int64_t(num));
    stored.clear_and_shrink();
    output.candidates.is_full = true;
    return false;
  }
  stored.extend(pairs, int64_t(num));
  return true;
}

struct AcceptedOutput {
  BVHTree_OverlapCallback callback;
  void *userdata;
  int thread;
  BLI_Stack *accepted;
};

/** Stores the pairs that the callback accepts. */
static bool store_accepted(void *userdata, const BVHTreeOverlap *pairs, size_t num)
{
  const AcceptedOutput &output = *static_cast<const AcceptedOutput *>(userdata);
  for (const BVHTreeOverlap &pair : Span(pairs, int64_t(num))) {
    if (!output.callback ||
        output.callback(output.userdata, pair.indexA, pair.indexB, output.thread))
    {
      BLI_stack_push(output.accepted, &pair);
    }
  }
  return true;
}

using OverlapOutputFn = bool (*)(void *userdata, const BVHTreeOverlap *pairs, size_t num);

/** Finds the leafs that overlap, until \a output returns false. */
static void find_overlaps(const BVHTree *tree1,
                          const BVHTree *tree2,
                          const OverlapItem &item,
                          OverlapOutputFn output,
                          void *output_data)
{
  const auto size = [](const BVHTree *tree) {
    blender_kdopbvh_BvhSize result = {};
    result.nodes_start = uint64_t(tree->nodearray);
    result.leaf_num = uint64_t(tree->leaf_num);
    result.tree_type = uint64_t(tree->tree_type);
    return result;
  };
  const blender_kdopbvh_BvhSize size1 = size(tree1);
  const blender_kdopbvh_BvhSize size2 = size(tree2);
  const size_t num1 = size_t(tree1->leaf_num) + size_t(tree1->branch_num);
  const size_t num2 = size_t(tree2->leaf_num) + size_t(tree2->branch_num);
  bld_kdopbvh_overlap(&size1,
                      reinterpret_cast<const BloodNode *>(tree1->nodearray),
                      num1,
                      reinterpret_cast<const uint64_t *>(tree1->nodechild),
                      num1 * size1.tree_type,
                      tree1->nodebv,
                      num1 * BOUNDS_NUM,
                      uint64_t(item.node1 - tree1->nodearray),
                      &size2,
                      reinterpret_cast<const BloodNode *>(tree2->nodearray),
                      num2,
                      reinterpret_cast<const uint64_t *>(tree2->nodechild),
                      num2 * size2.tree_type,
                      tree2->nodebv,
                      num2 * BOUNDS_NUM,
                      item.node2 ? uint64_t(item.node2 - tree2->nodearray) : 0,
                      item.node2 == nullptr,
                      uint64_t(output),
                      uint64_t(output_data));
}

BVHTreeOverlap *BLI_bvhtree_overlap_ex(const BVHTree *tree1,
                                       const BVHTree *tree2,
                                       uint *r_overlap_num,
                                       BVHTree_OverlapCallback callback,
                                       void *userdata,
                                       const uint max_interactions,
                                       const int flag)
{
  /* Small trees aren't worth splitting. */
  if (tree1->axis != BOUNDS_NUM || tree2->axis != BOUNDS_NUM || max_interactions != 0 ||
      !(flag & BVH_OVERLAP_RETURN_PAIRS) || !(flag & BVH_OVERLAP_USE_THREADING) ||
      tree1->leaf_num <= KDOPBVH_THREAD_LEAF_THRESHOLD || tree2->leaf_num == 0)
  {
    return upstream_overlap_ex(
        tree1, tree2, r_overlap_num, callback, userdata, max_interactions, flag);
  }
  const BVHNode *root1 = tree1->nodes[tree1->leaf_num];
  const BVHNode *root2 = tree2->nodes[tree2->leaf_num];
  const axis_t start_axis = tree1->start_axis;
  const axis_t stop_axis = tree1->stop_axis;
  if (!tree_overlap_test(root1, root2, start_axis, stop_axis)) {
    return nullptr;
  }

  const bool use_self = (flag & BVH_OVERLAP_SELF) && tree1 == tree2;
  const int thread_num = BLI_bvhtree_overlap_thread_num(tree1);
  Vector<OverlapItem> items;
  for (int i = 0; i < thread_num; i++) {
    if (use_self) {
      items.append({root1->children[i], nullptr, i});
      for (int j = i + 1; j < thread_num; j++) {
        items.append({root1->children[i], root1->children[j], i});
      }
    }
    else {
      items.append({root1->children[i], root2, i});
    }
  }
  /* The amount of work per item varies a lot, so make many more than there are threads. */
  for (int i = 0; i < 4 && items.size() < 256; i++) {
    items = split_items(items, start_axis, stop_axis);
  }

  /* Find the pairs of all items at the same time, before asking the callback. It may reject nearly
   * all of them, so only store a limited number. */
  std::atomic<int64_t> stored_num = 0;
  Array<Candidates> candidates(items.size());
  threading::parallel_for(items.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      CandidatesOutput output = {candidates[i], stored_num};
      find_overlaps(tree1, tree2, items[i], store_candidates, &output);
    }
  });

  /* Callbacks may use the thread number to store data, so calls with the same number can't run at
   * the same time. They also keep their order. */
  Array<BLI_Stack *> accepted(thread_num);
  threading::parallel_for(IndexRange(thread_num), 1, [&](const IndexRange range) {
    for (const int64_t thread : range) {
      accepted[thread] = BLI_stack_new(sizeof(BVHTreeOverlap), __func__);
      AcceptedOutput output = {callback, userdata, int(thread), accepted[thread]};
      for (const int64_t i : items.index_range()) {
        if (items[i].thread != thread) {
          continue;
        }
        if (candidates[i].is_full) {
          /* Start again, this time without storing them first. */
          find_overlaps(tree1, tree2, items[i], store_accepted, &output);
        }
        else {
          store_accepted(&output, candidates[i].pairs.data(), size_t(candidates[i].pairs.size()));
          candidates[i].pairs.clear_and_shrink();
        }
      }
    }
  });

  /* The rest is the same as upstream, where the last pair of each thread comes first. */
  size_t total = 0;
  for (BLI_Stack *stack : accepted) {
    total += BLI_stack_count(stack);
  }
  BVHTreeOverlap *result = MEM_new_array_uninitialized<BVHTreeOverlap>(total, __func__);
  BVHTreeOverlap *to = result;
  for (BLI_Stack *stack : accepted) {
    const uint count = uint(BLI_stack_count(stack));
    BLI_stack_pop_n(stack, to, count);
    BLI_stack_free(stack);
    to += count;
  }
  *r_overlap_num = uint(total);
  return result;
}

BVHTreeOverlap *BLI_bvhtree_overlap(const BVHTree *tree1,
                                    const BVHTree *tree2,
                                    uint *r_overlap_num,
                                    BVHTree_OverlapCallback callback,
                                    void *userdata)
{
  return BLI_bvhtree_overlap_ex(tree1,
                                tree2,
                                r_overlap_num,
                                callback,
                                userdata,
                                0,
                                BVH_OVERLAP_USE_THREADING | BVH_OVERLAP_RETURN_PAIRS);
}

BVHTreeOverlap *BLI_bvhtree_overlap_self(const BVHTree *tree,
                                         uint *r_overlap_num,
                                         BVHTree_OverlapCallback callback,
                                         void *userdata)
{
  return BLI_bvhtree_overlap_ex(tree,
                                tree,
                                r_overlap_num,
                                callback,
                                userdata,
                                0,
                                BVH_OVERLAP_USE_THREADING | BVH_OVERLAP_RETURN_PAIRS |
                                    BVH_OVERLAP_SELF);
}

/** \} */

}  // namespace blender
