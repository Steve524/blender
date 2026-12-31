/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `split.blood`. */

#include "bvh/split.h"

#include "bvh/build.h"
#include "bvh/sort.h"

#include "scene/hair.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"

#include "sort.hh"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(Transform) == sizeof(cycles_transform_Transform));
static_assert(sizeof(packed_float3) == sizeof(cycles_transform_P3));

/* Object Split */

BVHObjectSplit::BVHObjectSplit(BVHBuild *builder,
                               BVHSpatialStorage *storage,
                               const BVHRange &range,
                               vector<BVHReference> &references,
                               const float nodeSAH,
                               const BVHUnaligned *unaligned_heuristic,
                               const Transform *aligned_space)
    : sah(FLT_MAX),
      dim(0),
      num_left(0),
      left_bounds(BoundBox::empty),
      right_bounds(BoundBox::empty),
      storage_(storage),
      references_(&references),
      unaligned_heuristic_(unaligned_heuristic),
      aligned_space_(aligned_space)
{
  const int size = range.size();
  if (size < 2) {
    return;
  }
  BVHReference *refs = &references[range.start()];
  const cycles_bvh_split_Cost cost = {nodeSAH, builder->params.primitive_cost(1)};
  cycles_bvh_split_ObjectSplit best = {};
  best.sah = FLT_MAX;
  best.left = best.right = *to_blood(&left_bounds);

  /* Only grown, to not initialize it every time. */
  vector<BoundBox> &right = storage->right_bounds;
  const auto reserve = [&](const size_t num) {
    if (right.size() < num) {
      right.resize(num);
    }
  };

  if (size < BVH_SORT_THRESHOLD && aligned_space == nullptr) {
    /* The keys to sort are after the bounds. */
    static_assert(sizeof(BoundBox) == 4 * sizeof(cycles_bvh_sort_Key));
    reserve(size + (size + 3) / 4);
    bld_bvh_split_object(to_blood(refs),
                         size,
                         &cost,
                         reinterpret_cast<cycles_bvh_sort_Key *>(right.data() + size),
                         size,
                         to_blood(right.data()),
                         size,
                         &best);
  }
  else {
    vector<BoundBox> aligned = aligned_bounds(refs, size, unaligned_heuristic, aligned_space);
    vector<cycles_bvh_sort_Key> keys(size);
    for (int i = 0; i < 3; i++) {
      bld_bvh_sort_fill(to_blood(refs),
                        size,
                        to_blood(aligned.data()),
                        aligned.size(),
                        i,
                        i == 0,
                        keys.data(),
                        size);
      bvh_sort_keys(refs, size, keys.data());
      /* Resize must be called after every sort, as sorting may use a task pool for large ranges.
       * This may cause another BVHObjectSplit to use and resize the storage on the same thread. */
      reserve(size);
      bld_bvh_split_sweep(to_blood(refs),
                          size,
                          to_blood(aligned.data()),
                          aligned.size(),
                          keys.data(),
                          size,
                          i,
                          &cost,
                          to_blood(right.data()),
                          size,
                          &best);
    }
    bld_bvh_sort_apply(to_blood(refs), size, keys.data(), size);
  }

  sah = best.sah;
  dim = best.dim;
  num_left = best.num_left;
  left_bounds = from_blood(best.left);
  right_bounds = from_blood(best.right);
}

static BoundBox bounds_of(const BVHReference *refs, const int size)
{
  BoundBox bounds = BoundBox::empty;
  for (int i = 0; i < size; i++) {
    bounds.grow(refs[i].bounds());
  }
  return bounds;
}

void BVHObjectSplit::split(BVHRange &left, BVHRange &right, const BVHRange &range)
{
  assert(!references_->empty());
  /* sort references according to split */
  BVHReference *refs = references_->data();
  bvh_reference_sort(
      range.start(), range.end(), refs, this->dim, unaligned_heuristic_, aligned_space_);

  const int num_right = range.size() - this->num_left;
  BoundBox effective_left_bounds = left_bounds;
  BoundBox effective_right_bounds = right_bounds;
  if (aligned_space_ != nullptr) {
    effective_left_bounds = bounds_of(refs + range.start(), this->num_left);
    effective_right_bounds = bounds_of(refs + range.start() + this->num_left, num_right);
  }

  /* split node ranges */
  left = BVHRange(effective_left_bounds, range.start(), this->num_left);
  right = BVHRange(effective_right_bounds, left.end(), num_right);
}

/* Spatial Split */

/* Splits all primitives of an object. */
static void split_object(const Object *object,
                         const Transform *aligned_space,
                         const int dim,
                         const float pos,
                         cycles_boundbox_Stored *left,
                         cycles_boundbox_Stored *right)
{
  cycles_bvh_split_Plane plane = {};
  plane.object = reinterpret_cast<const cycles_transform_Transform &>(object->get_tfm());
  if (aligned_space != nullptr) {
    plane.space = reinterpret_cast<const cycles_transform_Transform &>(*aligned_space);
    plane.has_space = true;
  }
  plane.dim = dim;
  plane.pos = pos;

  Geometry *geom = object->get_geometry();
  const auto *positions = reinterpret_cast<const cycles_transform_P3 *>(geom->get_position());

  if (geom->is_mesh() || geom->is_volume()) {
    Mesh *mesh = static_cast<Mesh *>(geom);
    if (mesh->num_triangles() != 0) {
      const array<int> &triangles = mesh->get_triangles();
      bld_bvh_split_triangles(
          triangles.data(), triangles.size(), positions, mesh->num_verts(), &plane, left, right);
    }
  }
  else if (geom->is_hair()) {
    Hair *hair = static_cast<Hair *>(geom);
    for (int curve_idx = 0; curve_idx < hair->num_curves(); ++curve_idx) {
      const Hair::Curve curve = hair->get_curve(curve_idx);
      if (curve.num_keys > 1) {
        bld_bvh_split_curve(positions + curve.first_key, curve.num_keys, &plane, left, right);
      }
    }
  }
  else if (geom->is_pointcloud()) {
    PointCloud *pointcloud = static_cast<PointCloud *>(geom);
    const size_t num_points = pointcloud->num_points();
    if (num_points != 0) {
      bld_bvh_split_points(
          positions, num_points, pointcloud->get_radius(), num_points, &plane, left, right);
    }
  }
}

/* `Shape`, which the callback fills in. */
struct Shape {
  int kind;
  float radius;
  cycles_boundbox_V4 points[3];
  cycles_boundbox_Stored left;
  cycles_boundbox_Stored right;
};

/* What `get_shape` needs. */
struct ShapeContext {
  Object *const *objects;
  const BVHReference *refs;
  const Transform *aligned_space;
  Shape shape;
};

static void get_shape(ShapeContext *context, const uint64_t index, const int dim, const float pos)
{
  Shape &shape = context->shape;
  const BVHReference &ref = context->refs[index];
  const Object *object = context->objects[ref.prim_object()];
  if (dim >= 0) {
    BoundBox empty = BoundBox::empty;
    shape.left = shape.right = *to_blood(&empty);
    split_object(object, context->aligned_space, dim, pos, &shape.left, &shape.right);
    return;
  }

  Geometry *geom = object->get_geometry();
  const packed_float3 *positions = geom->get_position();
  const auto set_point = [&](const int i, const int position) {
    float3 point = positions[position];
    if (context->aligned_space != nullptr) {
      point = transform_point(context->aligned_space, point);
    }
    shape.points[i] = {point.x, point.y, point.z, 0.0f};
  };

  if (ref.prim_type() & PRIMITIVE_TRIANGLE) {
    const Mesh::Triangle t = static_cast<Mesh *>(geom)->get_triangle(ref.prim_index());
    shape.kind = 1;
    for (int i = 0; i < 3; i++) {
      set_point(i, t.v[i]);
    }
  }
  else if (ref.prim_type() & PRIMITIVE_CURVE) {
    const Hair::Curve curve = static_cast<Hair *>(geom)->get_curve(ref.prim_index());
    const int key = curve.first_key + PRIMITIVE_UNPACK_SEGMENT(ref.prim_type());
    shape.kind = 2;
    set_point(0, key);
    set_point(1, key + 1);
  }
  else if (ref.prim_type() & PRIMITIVE_ANY_POINT) {
    shape.kind = 3;
    shape.radius = static_cast<PointCloud *>(geom)->get_radius()[ref.prim_index()];
    set_point(0, ref.prim_index());
  }
  else {
    shape.kind = 0;
  }
}

static cycles_bvh_split_Shapes to_blood(ShapeContext &context)
{
  return {reinterpret_cast<uint64_t>(get_shape),
          reinterpret_cast<uint64_t>(&context),
          reinterpret_cast<uint64_t>(&context.shape)};
}

BVHSpatialSplit::BVHSpatialSplit(const BVHBuild &builder,
                                 BVHSpatialStorage *storage,
                                 const BVHRange &range,
                                 vector<BVHReference> &references,
                                 const float nodeSAH,
                                 const BVHUnaligned *unaligned_heuristic,
                                 const Transform *aligned_space)
    : sah(FLT_MAX),
      dim(0),
      pos(0.0f),
      storage_(storage),
      references_(&references),
      unaligned_heuristic_(unaligned_heuristic),
      aligned_space_(aligned_space)
{
  BoundBox range_bounds = range.bounds();
  if (aligned_space != nullptr) {
    range_bounds = unaligned_heuristic->compute_aligned_boundbox(
        range, references.data(), *aligned_space);
  }

  BVHReference *refs = references.data() + range.start();
  vector<BoundBox> aligned = aligned_bounds(
      refs, range.size(), unaligned_heuristic, aligned_space);
  ShapeContext context = {builder.objects.data(), refs, aligned_space, {}};
  const cycles_bvh_split_Shapes shapes = to_blood(context);
  const cycles_bvh_split_Cost cost = {nodeSAH, builder.params.primitive_cost(1)};
  cycles_bvh_split_SpatialSplit best = {};
  best.sah = FLT_MAX;
  bld_bvh_split_spatial(to_blood(refs),
                        range.size(),
                        to_blood(aligned.data()),
                        aligned.size(),
                        to_blood(&range_bounds),
                        &cost,
                        &shapes,
                        &best);
  sah = best.sah;
  dim = best.dim;
  pos = best.pos;
}

void BVHSpatialSplit::split(BVHBuild *builder,
                            BVHRange &left,
                            BVHRange &right,
                            const BVHRange &range)
{
  vector<BVHReference> &refs = *references_;
  BVHReference *range_refs = refs.data() + range.start();
  vector<BoundBox> aligned = aligned_bounds(
      range_refs, range.size(), unaligned_heuristic_, aligned_space_);
  cycles_bvh_split_Division division = {};
  bld_bvh_split_categorize(to_blood(range_refs),
                           range.size(),
                           to_blood(aligned.data()),
                           aligned.size(),
                           this->dim,
                           this->pos,
                           &division);

  /* Duplication happens into a temporary pre-allocated vector in order to
   * reduce number of `memmove()` calls happening in `vector.insert()`. */
  const int num_both = division.right_start - division.left_end;
  if (num_both != 0) {
    vector<BVHReference> &new_refs = storage_->new_references;
    if (new_refs.size() < size_t(num_both)) {
      new_refs.resize(num_both);
    }
    ShapeContext context = {builder->objects.data(), range_refs, aligned_space_, {}};
    const cycles_bvh_split_Shapes shapes = to_blood(context);
    const cycles_bvh_split_Cost cost = {0.0f, builder->params.primitive_cost(1)};
    bld_bvh_split_divide(to_blood(range_refs),
                         range.size(),
                         to_blood(aligned.data()),
                         aligned.size(),
                         this->dim,
                         this->pos,
                         &cost,
                         &shapes,
                         to_blood(new_refs.data()),
                         num_both,
                         &division);
    /* Insert duplicated references into actual array in one go. */
    refs.insert(refs.begin() + range.end(),
                new_refs.begin(),
                new_refs.begin() + (division.right_end - range.size()));
  }

  const int left_start = range.start();
  const int left_end = left_start + division.left_end;
  const int right_start = left_start + division.right_start;
  const int right_end = left_start + division.right_end;
  BoundBox left_bounds = from_blood(division.left);
  BoundBox right_bounds = from_blood(division.right);
  if (aligned_space_ != nullptr) {
    /* The ends of these loops are the same as in C++. */
    left_bounds = right_bounds = BoundBox::empty;
    for (int i = left_start; i < left_end - left_start; ++i) {
      left_bounds.grow(refs.at(i).bounds());
    }
    for (int i = right_start; i < right_end - right_start; ++i) {
      right_bounds.grow(refs.at(i).bounds());
    }
  }
  left = BVHRange(left_bounds, left_start, left_end - left_start);
  right = BVHRange(right_bounds, right_start, right_end - right_start);
}

CCL_NAMESPACE_END
