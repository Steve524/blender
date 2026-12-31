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

#define BLI_bvhtree_overlap_ex upstream_overlap_ex
#define BLI_bvhtree_overlap upstream_overlap
#define BLI_bvhtree_overlap_self upstream_overlap_self
#include "intern/BLI_kdopbvh.cc"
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

/* `BvhOverlap` in Blood. */
static_assert(sizeof(BVHTreeOverlap) == sizeof(int[2]));
static_assert(offsetof(BVHTreeOverlap, indexA) == 0);
static_assert(offsetof(BVHTreeOverlap, indexB) == sizeof(int));

static constexpr int BOUNDS_NUM = 26;

/* -------------------------------------------------------------------- */
/** \name Update
 * \{ */

/** The root is branch 1. Its children start with branch 2, and so on. */
static int first_child(const BVHTree *tree, const int branch)
{
  return branch * tree->tree_type + 2 - tree->tree_type;
}

/** Updates the branches from `first` to the last one, one level of the tree after the other. */
static void update_branches(BVHTree *tree, const int first)
{
  const int next = first_child(tree, first);
  if (next <= tree->branch_num) {
    update_branches(tree, next);
  }
  const int end = std::min(next, tree->branch_num + 1);
  /* Index of the node of branch 0, which doesn't exist. */
  const int64_t offset = int64_t(tree->leaf_num) - 1;
  const size_t tree_type = size_t(tree->tree_type);
  threading::parallel_for(IndexRange(first, end - first), 256, [&](const IndexRange range) {
    bld_kdopbvh_update_branches(
        uint64_t(tree->nodearray),
        tree_type,
        reinterpret_cast<const uint64_t *>(tree->nodearray[offset + range.first()].children),
        size_t(range.size()) * tree_type,
        tree->nodebv,
        size_t(tree->leaf_num) * BOUNDS_NUM,
        uint64_t(offset + end),
        tree->nodebv + (offset + end) * BOUNDS_NUM,
        size_t(tree->branch_num + 1 - end) * BOUNDS_NUM,
        tree->nodebv + (offset + range.first()) * BOUNDS_NUM,
        size_t(range.size()) * BOUNDS_NUM);
  });
}

void BLI_bvhtree_update_leafs(
    BVHTree *tree,
    const int leafs_num,
    const int points_num,
    const FunctionRef<void(IndexRange leafs, float3 *r_points)> get_points)
{
  BLI_assert(tree->axis == BOUNDS_NUM && points_num <= BVH_MAX_LEAF_POINTS);
  constexpr int64_t chunk_size = 128;
  threading::parallel_for(
      IndexRange(std::clamp(leafs_num, 0, tree->leaf_num)), 1024, [&](const IndexRange range) {
        float3 points[chunk_size * BVH_MAX_LEAF_POINTS];
        for (int64_t start = range.first(); start < range.one_after_last(); start += chunk_size) {
          const IndexRange leafs = IndexRange::from_begin_end(
              start, std::min(start + chunk_size, range.one_after_last()));
          get_points(leafs, points);
          bld_kdopbvh_set_leafs(tree->epsilon,
                                &points[0].x,
                                size_t(leafs.size() * points_num) * 3,
                                size_t(points_num) * 3,
                                tree->nodebv + start * BOUNDS_NUM,
                                size_t(leafs.size()) * BOUNDS_NUM);
        }
      });
  /* Also without leafs to update, as upstream does. */
  if (tree->branch_num > 0) {
    update_branches(tree, 1);
  }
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

/** The pairs of an #OverlapItem. */
struct ItemPairs {
  Vector<BVHTreeOverlap> pairs;
  /** There were too many to store before asking the callback, so #pairs is empty. */
  bool is_full = false;
};

struct CandidatesOutput {
  ItemPairs &item;
  /** Number of pairs that all items store together. */
  std::atomic<int64_t> &stored_num;
};

static bool store_candidates(void *userdata, const BVHTreeOverlap *pairs, size_t num)
{
  CandidatesOutput &output = *static_cast<CandidatesOutput *>(userdata);
  Vector<BVHTreeOverlap> &stored = output.item.pairs;
  if (output.stored_num.fetch_add(int64_t(num)) + int64_t(num) > MAX_CANDIDATES) {
    output.stored_num.fetch_sub(stored.size() + int64_t(num));
    stored.clear_and_shrink();
    output.item.is_full = true;
    return false;
  }
  stored.extend(pairs, int64_t(num));
  return true;
}

struct AcceptedOutput {
  BVHTree_OverlapCallback callback;
  void *userdata;
  int thread;
  ItemPairs &item;
};

/** Stores the pairs that the callback accepts, or all if there is none. */
static bool store_accepted(void *userdata, const BVHTreeOverlap *pairs, size_t num)
{
  const AcceptedOutput &output = *static_cast<const AcceptedOutput *>(userdata);
  if (output.callback == nullptr) {
    output.item.pairs.extend(pairs, int64_t(num));
    return true;
  }
  for (const BVHTreeOverlap &pair : Span(pairs, int64_t(num))) {
    if (output.callback(output.userdata, pair.indexA, pair.indexB, output.thread)) {
      output.item.pairs.append(pair);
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

  /* Callbacks may use the thread number to store data, so calls with the same number can't run at
   * the same time. Then all items first store their pairs, and the callback is asked later. */
  const bool ask_later = callback && !(flag & BVH_OVERLAP_ANY_THREAD);
  std::atomic<int64_t> stored_num = 0;
  Array<ItemPairs> item_pairs(items.size());
  threading::parallel_for(items.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      if (ask_later) {
        CandidatesOutput output = {item_pairs[i], stored_num};
        find_overlaps(tree1, tree2, items[i], store_candidates, &output);
      }
      else {
        AcceptedOutput output = {callback, userdata, items[i].thread, item_pairs[i]};
        find_overlaps(tree1, tree2, items[i], store_accepted, &output);
      }
    }
  });
  if (ask_later) {
    threading::parallel_for(IndexRange(thread_num), 1, [&](const IndexRange range) {
      for (const int64_t i : items.index_range()) {
        const int thread = items[i].thread;
        if (!range.contains(thread)) {
          continue;
        }
        if (item_pairs[i].is_full) {
          /* Start again, this time without storing them first. */
          AcceptedOutput output = {callback, userdata, thread, item_pairs[i]};
          find_overlaps(tree1, tree2, items[i], store_accepted, &output);
        }
        else {
          item_pairs[i].pairs.remove_if([&](const BVHTreeOverlap &pair) {
            return !callback(userdata, pair.indexA, pair.indexB, thread);
          });
        }
      }
    });
  }

  /* The items of a thread are next to each other. Upstream takes the pairs of each thread from a
   * stack, so the last one comes first. */
  Array<int64_t> starts(items.size());
  int64_t total = 0;
  for (int64_t begin = 0, end = 0; begin < items.size(); begin = end) {
    while (end < items.size() && items[end].thread == items[begin].thread) {
      end++;
    }
    for (int64_t i = end - 1; i >= begin; i--) {
      starts[i] = total;
      total += item_pairs[i].pairs.size();
    }
  }
  BVHTreeOverlap *result = MEM_new_array_uninitialized<BVHTreeOverlap>(size_t(total), __func__);
  threading::parallel_for(items.index_range(), 32, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const Vector<BVHTreeOverlap> &pairs = item_pairs[i].pairs;
      std::reverse_copy(pairs.begin(), pairs.end(), result + starts[i]);
    }
  });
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
