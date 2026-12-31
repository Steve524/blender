/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `binning.blood`. */

#include "bvh/binning.h"

#include "util/vector.h"

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(BVHReference) == sizeof(cycles_boundbox_Reference));
static_assert(sizeof(BoundBox) == sizeof(cycles_boundbox_Stored));

static cycles_boundbox_Reference *to_blood(BVHReference *refs)
{
  return reinterpret_cast<cycles_boundbox_Reference *>(refs);
}

static const cycles_boundbox_Stored *to_blood(const BoundBox &bounds)
{
  return reinterpret_cast<const cycles_boundbox_Stored *>(&bounds);
}

static BoundBox from_blood(const cycles_boundbox_Stored &bounds)
{
  return *reinterpret_cast<const BoundBox *>(&bounds);
}

BVHObjectBinning::BVHObjectBinning(const BVHRange &job,
                                   BVHReference *prims,
                                   const BVHUnaligned *unaligned_heuristic,
                                   const Transform *aligned_space)
    : BVHRange(job),
      splitSAH(FLT_MAX),
      dim(0),
      pos(0),
      unaligned_heuristic_(unaligned_heuristic),
      aligned_space_(aligned_space)
{
  /* Bounds in the aligned space depend on the curves, so they are calculated here. */
  vector<BoundBox> aligned;
  if (aligned_space_ == nullptr) {
    bounds_ = bounds();
    cent_bounds_ = cent_bounds();
  }
  else {
    bounds_ = BoundBox::empty;
    cent_bounds_ = BoundBox::empty;
    aligned.reserve(size());
    for (int i = start(); i < end(); i++) {
      aligned.push_back(get_prim_bounds(prims[i]));
      bounds_.grow(aligned.back());
      cent_bounds_.grow(aligned.back().center2());
    }
  }

  cycles_bvh_binning_Result result = {};
  bld_bvh_binning_bin(to_blood(prims + start()),
                      size(),
                      reinterpret_cast<const cycles_boundbox_Stored *>(aligned.data()),
                      aligned.size(),
                      to_blood(bounds_),
                      to_blood(cent_bounds_),
                      &result);
  splitSAH = result.split_sah;
  leafSAH = result.leaf_sah;
  dim = result.dim;
  pos = result.pos;
  num_bins = result.bins;
  scale = make_float3(result.scale.x, result.scale.y, result.scale.z);
}

void BVHObjectBinning::split(BVHReference *prims,
                             BVHObjectBinning &left_o,
                             BVHObjectBinning &right_o) const
{
  vector<BoundBox> aligned;
  if (aligned_space_ != nullptr) {
    aligned.reserve(size());
    for (int i = start(); i < end(); i++) {
      aligned.push_back(get_prim_bounds(prims[i]));
    }
  }

  cycles_bvh_binning_Split split = {};
  split.parent.dim = dim;
  split.parent.pos = pos;
  split.parent.scale = {scale.x, scale.y, scale.z, 0.0f};
  split.cent_min = to_blood(cent_bounds_)->min;
  bld_bvh_binning_split(&split,
                        to_blood(prims + start()),
                        size(),
                        reinterpret_cast<cycles_boundbox_Stored *>(aligned.data()),
                        aligned.size());

  /* Both sides are binned already. */
  const auto set_side =
      [&](BVHObjectBinning &side, const cycles_bvh_binning_Side &from, const int start) {
        static_cast<BVHRange &>(side) = BVHRange(
            from_blood(from.bounds), from_blood(from.cent_bounds), start, int(from.size));
        side.splitSAH = from.result.split_sah;
        side.leafSAH = from.result.leaf_sah;
        side.dim = from.result.dim;
        side.pos = from.result.pos;
        side.num_bins = from.result.bins;
        side.scale = make_float3(from.result.scale.x, from.result.scale.y, from.result.scale.z);
        side.bounds_ = side.bounds();
        side.cent_bounds_ = side.cent_bounds();
        side.unaligned_heuristic_ = nullptr;
        side.aligned_space_ = nullptr;
      };
  set_side(left_o, split.left, start());
  set_side(right_o, split.right, start() + int(split.left.size));
}

CCL_NAMESPACE_END
