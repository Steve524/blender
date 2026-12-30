/* SPDX-FileCopyrightText: 2006 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `BLI_kdopbvh.blood`. */

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstring>

#include "BLI_array.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "blender_blood.h"

namespace blender {

using Info = blender_kdopbvh_BvhInfo;
using Node = blender_kdopbvh_BvhNode;
using Vec3 = blender_kdopbvh_BvhVec3;
using Plane = blender_kdopbvh_BvhPlane;
using Nearest = blender_kdopbvh_BvhNearest;
using Ray = blender_kdopbvh_BvhRay;
using Hit = blender_kdopbvh_BvhHit;
using Projection = blender_kdopbvh_BvhProjection;

/* These are passed on to the callbacks. */
static_assert(sizeof(BVHTreeNearest) == sizeof(Nearest));
static_assert(offsetof(BVHTreeNearest, dist_sq) == offsetof(Nearest, dist_sq));
static_assert(sizeof(BVHTreeRay) == sizeof(Ray));
static_assert(offsetof(BVHTreeRay, isect_precalc) == offsetof(Ray, isect_precalc));
static_assert(sizeof(BVHTreeRayHit) == sizeof(Hit));
static_assert(offsetof(BVHTreeRayHit, dist) == offsetof(Hit, dist));
static_assert(sizeof(DistProjectedAABBPrecalc) == sizeof(Projection));
static_assert(offsetof(DistProjectedAABBPrecalc, mval) == offsetof(Projection, mval));
static_assert(sizeof(float[4]) == sizeof(Plane));

#ifndef NDEBUG
/* Setting zero so we can catch bugs in threading. */
static constexpr int THREAD_LEAF_THRESHOLD = 0;
#else
static constexpr int THREAD_LEAF_THRESHOLD = 1024;
#endif

/** Also in `BLI_kdopbvh.blood`. */
const float bvhtree_kdop_axes[13][3] = {
    {1.0, 0, 0},
    {0, 1.0, 0},
    {0, 0, 1.0},
    {1.0, 1.0, 1.0},
    {1.0, -1.0, 1.0},
    {1.0, 1.0, -1.0},
    {1.0, -1.0, -1.0},
    {1.0, 1.0, 0},
    {1.0, 0, 1.0},
    {0, 1.0, 1.0},
    {1.0, -1.0, 0},
    {1.0, 0, -1.0},
    {0, 1.0, -1.0},
};

struct BVHTree {
  Info info;
  Array<Node, 0> nodes;
  /** Bounds that aren't in the nodes. */
  Array<float, 0> extra;
  Array<uint32_t, 0> children;

  /** False until the tree is balanced, there is no root then. */
  bool has_root() const
  {
    return info.branch_num != 0;
  }
};

/** The arguments every query starts with. */
#define TREE_ARGS(tree) \
  &(tree)->info, (tree)->nodes.data(), size_t((tree)->nodes.size()), (tree)->children.data(), \
      size_t((tree)->children.size())
/** Also with the bounds that aren't in the nodes. */
#define TREE_ARGS_EXTRA(tree) \
  &(tree)->info, (tree)->nodes.data(), size_t((tree)->nodes.size()), (tree)->extra.data(), \
      size_t((tree)->extra.size()), (tree)->children.data(), size_t((tree)->children.size())

static const Vec3 *vec3_ptr(const float *co)
{
  return reinterpret_cast<const Vec3 *>(co);
}

/* -------------------------------------------------------------------- */
/** \name Build
 * \{ */

BVHTree *BLI_bvhtree_new(int maxsize, float epsilon, char tree_type, char axis)
{
  const Info info = bld_kdopbvh_info_init(maxsize, epsilon, tree_type, axis);
  if (info.nodes_num_alloc == 0) {
    BLI_assert_unreachable();
    return nullptr;
  }
  BVHTree *tree = MEM_new<BVHTree>(__func__);
  tree->info = info;
  tree->nodes = Array<Node, 0>(info.nodes_num_alloc, Node{});
  tree->extra = Array<float, 0>(int64_t(info.nodes_num_alloc) * info.extra_num, 0.0f);
  tree->children = Array<uint32_t, 0>(int64_t(info.nodes_num_alloc) * tree_type, 0);
  return tree;
}

void BLI_bvhtree_free(BVHTree *tree)
{
  if (tree) {
    MEM_delete(tree);
  }
}

static void set_leaf_bounds(BVHTree *tree,
                            const int node,
                            const float co[3],
                            const float co_moving[3],
                            const int numpoints)
{
  bld_kdopbvh_leaf_bounds(&tree->info,
                          &tree->nodes[node],
                          tree->extra.data() + int64_t(node) * tree->info.extra_num,
                          size_t(tree->info.extra_num),
                          vec3_ptr(co),
                          size_t(numpoints),
                          vec3_ptr(co_moving),
                          co_moving ? size_t(numpoints) : 0);
}

void BLI_bvhtree_insert(BVHTree *tree, int index, const float co[3], int numpoints)
{
  /* Insert should only possible as long as the tree isn't balanced. */
  BLI_assert(!tree->has_root());
  const int node = tree->info.leaf_num++;
  tree->nodes[node].index = index;
  set_leaf_bounds(tree, node, co, nullptr, numpoints);
}

void BLI_bvhtree_balance(BVHTree *tree)
{
  BLI_assert(!tree->has_root());
  Info &info = tree->info;
  Array<uint32_t, 0> order(info.leaf_num);
  for (const int64_t i : order.index_range()) {
    order[i] = uint32_t(i);
  }
  /* These pointers can't be null, even if they aren't used. */
  uint32_t dummy_order;
  float dummy_extra;
  uint32_t *order_ptr = order.is_empty() ? &dummy_order : order.data();
  float *extra_ptr = tree->extra.is_empty() ? &dummy_extra : tree->extra.data();

  /* Build level by level. A level only depends on the ones above, so its branches can be built
   * in parallel. */
  const blender_kdopbvh_BvhBuilder builder = bld_kdopbvh_builder_init(&info);
  const int k = info.tree_type;
  for (int start = 1, depth = 1; start <= builder.branches_num; start = start * k + 2 - k, depth++)
  {
    const int stop = std::min(start * k + 2 - k, builder.branches_num + 1);
    const auto build = [&](const IndexRange range) {
      bld_kdopbvh_build_branches(&info,
                                 &builder,
                                 depth,
                                 start,
                                 int(range.first()),
                                 int(range.one_after_last()),
                                 tree->nodes.data(),
                                 extra_ptr,
                                 tree->children.data(),
                                 order_ptr);
    };
    const IndexRange branches = IndexRange::from_begin_end(start, stop);
    if (info.leaf_num > THREAD_LEAF_THRESHOLD) {
      /* About a thousand leafs per task. */
      const int64_t grain_size = std::max<int64_t>(1, branches.size() * 1024 / info.leaf_num);
      threading::parallel_for(branches, grain_size, build);
    }
    else {
      build(branches);
    }
  }
  info.branch_num = builder.branches_num;
}

bool BLI_bvhtree_update_node(
    BVHTree *tree, int index, const float co[3], const float co_moving[3], int numpoints)
{
  if (index > tree->info.leaf_num) {
    return false;
  }
  set_leaf_bounds(tree, index, co, co_moving, numpoints);
  return true;
}

void BLI_bvhtree_update_tree(BVHTree *tree)
{
  bld_kdopbvh_update_branches(TREE_ARGS_EXTRA(tree));
}

int BLI_bvhtree_get_len(const BVHTree *tree)
{
  return tree->info.leaf_num;
}

int BLI_bvhtree_get_tree_type(const BVHTree *tree)
{
  return tree->info.tree_type;
}

float BLI_bvhtree_get_epsilon(const BVHTree *tree)
{
  return tree->info.epsilon;
}

void BLI_bvhtree_get_bounding_box(const BVHTree *tree, float r_bb_min[3], float r_bb_max[3])
{
  if (!tree->has_root()) {
    BLI_assert(false);
    std::fill_n(r_bb_min, 3, 0.0f);
    std::fill_n(r_bb_max, 3, 0.0f);
    return;
  }
  const float *bv = tree->nodes[tree->info.leaf_num].box;
  for (int i = 0; i < 3; i++) {
    r_bb_min[i] = bv[2 * i];
    r_bb_max[i] = bv[2 * i + 1];
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Overlap & Plane Intersection
 * \{ */

template<typename T>
static void store_result(const uint64_t user_data, const T *items, const size_t items_num)
{
  reinterpret_cast<Vector<T> *>(user_data)->extend(Span<T>(items, int64_t(items_num)));
}

/** Copy to an array for the caller. The last result comes first. */
template<typename T> static T *result_to_array(const Span<Vector<T>> results, uint *r_num)
{
  int64_t total = 0;
  for (const Vector<T> &result : results) {
    total += result.size();
  }
  T *array = MEM_new_array_uninitialized<T>(size_t(total), __func__);
  T *dst = array;
  for (const Vector<T> &result : results) {
    dst = std::reverse_copy(result.begin(), result.end(), dst);
  }
  *r_num = uint(total);
  return array;
}

int BLI_bvhtree_overlap_thread_num(const BVHTree *tree)
{
  return std::min<int>(tree->info.tree_type, tree->nodes[tree->info.leaf_num].num);
}

BVHTreeOverlap *BLI_bvhtree_overlap_ex(
    const BVHTree *tree1,
    const BVHTree *tree2,
    uint *r_overlap_num,
    /* optional callback to test the overlap before adding (must be thread-safe!) */
    BVHTree_OverlapCallback callback,
    void *userdata,
    const uint max_interactions,
    const int flag)
{
  const bool overlap_pairs = (flag & BVH_OVERLAP_RETURN_PAIRS) != 0;
  const bool use_threading = (flag & BVH_OVERLAP_USE_THREADING) != 0 &&
                             (tree1->info.leaf_num > THREAD_LEAF_THRESHOLD);
  const bool use_self = (flag & BVH_OVERLAP_SELF) != 0 && tree1 == tree2;

  /* 'RETURN_PAIRS' was not implemented without 'max_interactions'. */
  BLI_assert(overlap_pairs || max_interactions);
  /* Self-overlap does not support max interactions (it's not symmetrical). */
  BLI_assert((flag & BVH_OVERLAP_SELF) == 0 || (tree1 == tree2 && !max_interactions));

  /* Check for compatibility of both trees (can't compare 14-DOP with 18-DOP). */
  const int axis1 = tree1->info.axis;
  const int axis2 = tree2->info.axis;
  if ((axis1 == 14 && axis2 == 18) || (axis1 == 18 && axis2 == 14)) [[unlikely]] {
    BLI_assert(0);
    return nullptr;
  }

  const int task_num = use_threading ? BLI_bvhtree_overlap_thread_num(tree1) : 1;
  Array<Vector<BVHTreeOverlap>, 1> results(task_num);
  /* The same for all branches. */
  std::atomic<bool> bounds_overlap = false;
  const auto run = [&](const int branch) {
    const bool result = bld_kdopbvh_overlap(
        TREE_ARGS_EXTRA(tree1),
        TREE_ARGS_EXTRA(tree2),
        tree1 == tree2,
        use_self,
        max_interactions,
        branch,
        uint64_t(callback),
        uint64_t(userdata),
        overlap_pairs ? uint64_t(&store_result<BVHTreeOverlap>) : 0,
        uint64_t(&results[std::max(branch, 0)]));
    bounds_overlap.store(result, std::memory_order_relaxed);
  };
  if (use_threading) {
    threading::parallel_for(IndexRange(task_num), 1, [&](const IndexRange range) {
      for (const int64_t branch : range) {
        run(int(branch));
      }
    });
  }
  else {
    run(-1);
  }

  if (!overlap_pairs || !bounds_overlap) {
    return nullptr;
  }
  return result_to_array(results.as_span(), r_overlap_num);
}

BVHTreeOverlap *BLI_bvhtree_overlap(
    const BVHTree *tree1,
    const BVHTree *tree2,
    uint *r_overlap_num,
    /* optional callback to test the overlap before adding (must be thread-safe!) */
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

BVHTreeOverlap *BLI_bvhtree_overlap_self(
    const BVHTree *tree,
    uint *r_overlap_num,
    /* optional callback to test the overlap before adding (must be thread-safe!) */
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

int *BLI_bvhtree_intersect_plane(const BVHTree *tree, float plane[4], uint *r_intersect_num)
{
  *r_intersect_num = 0;
  if (!tree->info.leaf_num) {
    return nullptr;
  }
  Vector<int> result;
  bld_kdopbvh_intersect_plane(TREE_ARGS(tree),
                              reinterpret_cast<const Plane *>(plane),
                              uint64_t(&store_result<int>),
                              uint64_t(&result));
  if (result.is_empty()) {
    return nullptr;
  }
  return result_to_array(Span<Vector<int>>(&result, 1), r_intersect_num);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Nearest & Range Query
 * \{ */

int BLI_bvhtree_find_nearest_ex(const BVHTree *tree,
                                const float co[3],
                                BVHTreeNearest *nearest,
                                BVHTree_NearestPointCallback callback,
                                void *userdata,
                                int flag)
{
  BVHTreeNearest local;
  if (!nearest) {
    local.index = -1;
    local.dist_sq = FLT_MAX;
    nearest = &local;
  }
  if (tree->has_root()) {
    bld_kdopbvh_find_nearest(TREE_ARGS(tree),
                             vec3_ptr(co),
                             (flag & BVH_NEAREST_OPTIMAL_ORDER) != 0,
                             reinterpret_cast<Nearest *>(nearest),
                             uint64_t(callback),
                             uint64_t(userdata));
  }
  return nearest->index;
}

int BLI_bvhtree_find_nearest(const BVHTree *tree,
                             const float co[3],
                             BVHTreeNearest *nearest,
                             BVHTree_NearestPointCallback callback,
                             void *userdata)
{
  return BLI_bvhtree_find_nearest_ex(tree, co, nearest, callback, userdata, 0);
}

int BLI_bvhtree_find_nearest_first(const BVHTree *tree,
                                   const float co[3],
                                   const float dist_sq,
                                   BVHTree_NearestPointCallback callback,
                                   void *userdata)
{
  BVHTreeNearest nearest;
  nearest.index = -1;
  nearest.dist_sq = dist_sq;
  if (tree->has_root()) {
    bld_kdopbvh_find_nearest_first(TREE_ARGS(tree),
                                   vec3_ptr(co),
                                   reinterpret_cast<Nearest *>(&nearest),
                                   uint64_t(callback),
                                   uint64_t(userdata));
  }
  return nearest.index;
}

int BLI_bvhtree_range_query(const BVHTree *tree,
                            const float co[3],
                            float radius,
                            BVHTree_RangeQuery callback,
                            void *userdata)
{
  if (!tree->has_root()) {
    return 0;
  }
  return bld_kdopbvh_range_query(
      TREE_ARGS(tree), vec3_ptr(co), radius, uint64_t(callback), uint64_t(userdata));
}

int BLI_bvhtree_find_nearest_projected(const BVHTree *tree,
                                       float projmat[4][4],
                                       float winsize[2],
                                       float mval[2],
                                       float (*clip_plane)[4],
                                       int clip_plane_len,
                                       BVHTreeNearest *nearest,
                                       BVHTree_NearestProjectedCallback callback,
                                       void *userdata)
{
  if (!tree->has_root()) {
    return -1;
  }
  DistProjectedAABBPrecalc precalc;
  dist_squared_to_projected_aabb_precalc(&precalc, projmat, winsize, mval);

  float near_plane[1][4];
  if (!clip_plane) {
    planes_from_projmat(projmat, nullptr, nullptr, nullptr, nullptr, near_plane[0], nullptr);
    clip_plane = near_plane;
    clip_plane_len = 1;
  }

  BVHTreeNearest local;
  if (!nearest) {
    local.index = -1;
    local.dist_sq = FLT_MAX;
    nearest = &local;
  }
  bld_kdopbvh_find_nearest_projected(TREE_ARGS(tree),
                                     reinterpret_cast<const Projection *>(&precalc),
                                     reinterpret_cast<const Plane *>(clip_plane),
                                     size_t(clip_plane_len),
                                     uint64_t(clip_plane),
                                     reinterpret_cast<Nearest *>(nearest),
                                     uint64_t(callback),
                                     uint64_t(userdata));
  return nearest->index;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Ray Cast
 * \{ */

static void ray_cast(const BVHTree *tree,
                     const float co[3],
                     const float dir[3],
                     const float radius,
                     const bool all,
                     BVHTreeRayHit *hit,
                     BVHTree_RayCastCallback callback,
                     void *userdata,
                     const int flag)
{
  if (!tree->has_root()) {
    return;
  }
  BVHTreeRay ray;
  std::copy_n(co, 3, ray.origin);
  std::copy_n(dir, 3, ray.direction);
  ray.radius = radius;
  ray.isect_precalc = nullptr;
  IsectRayPrecalc isect_precalc;
  if (flag & BVH_RAYCAST_WATERTIGHT) {
    isect_ray_tri_watertight_v3_precalc(&isect_precalc, dir);
    ray.isect_precalc = &isect_precalc;
  }
  bld_kdopbvh_ray_cast(TREE_ARGS(tree),
                       reinterpret_cast<const Ray *>(&ray),
                       all,
                       reinterpret_cast<Hit *>(hit),
                       uint64_t(callback),
                       uint64_t(userdata));
}

int BLI_bvhtree_ray_cast_ex(const BVHTree *tree,
                            const float co[3],
                            const float dir[3],
                            float radius,
                            BVHTreeRayHit *hit,
                            BVHTree_RayCastCallback callback,
                            void *userdata,
                            int flag)
{
  BVHTreeRayHit local;
  if (!hit) {
    local.index = -1;
    local.dist = BVH_RAYCAST_DIST_MAX;
    hit = &local;
  }
  ray_cast(tree, co, dir, radius, false, hit, callback, userdata, flag);
  return hit->index;
}

int BLI_bvhtree_ray_cast(const BVHTree *tree,
                         const float co[3],
                         const float dir[3],
                         float radius,
                         BVHTreeRayHit *hit,
                         BVHTree_RayCastCallback callback,
                         void *userdata)
{
  return BLI_bvhtree_ray_cast_ex(
      tree, co, dir, radius, hit, callback, userdata, BVH_RAYCAST_DEFAULT);
}

float BLI_bvhtree_bb_raycast(const float bv[6],
                             const float light_start[3],
                             const float light_end[3],
                             float pos[3])
{
  Node node{};
  std::copy_n(bv, 6, node.box);
  Vec3 result;
  const float dist = bld_kdopbvh_bb_ray_cast(
      &node, vec3_ptr(light_start), vec3_ptr(light_end), BVH_RAYCAST_DIST_MAX, &result);
  pos[0] = result.x;
  pos[1] = result.y;
  pos[2] = result.z;
  return dist;
}

void BLI_bvhtree_ray_cast_all_ex(const BVHTree *tree,
                                 const float co[3],
                                 const float dir[3],
                                 float radius,
                                 float hit_dist,
                                 BVHTree_RayCastCallback callback,
                                 void *userdata,
                                 int flag)
{
  BLI_assert(callback != nullptr);
  BVHTreeRayHit hit;
  hit.index = -1;
  hit.dist = hit_dist;
  ray_cast(tree, co, dir, radius, true, &hit, callback, userdata, flag);
}

void BLI_bvhtree_ray_cast_all(const BVHTree *tree,
                              const float co[3],
                              const float dir[3],
                              float radius,
                              float hit_dist,
                              BVHTree_RayCastCallback callback,
                              void *userdata)
{
  BLI_bvhtree_ray_cast_all_ex(
      tree, co, dir, radius, hit_dist, callback, userdata, BVH_RAYCAST_DEFAULT);
}

/** \} */

}  // namespace blender
