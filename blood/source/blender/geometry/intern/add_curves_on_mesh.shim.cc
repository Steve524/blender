/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `add_curves_on_mesh.blood`: finding the surface and the neighbors of new curves,
 * other attributes, and the threading. */

#include "BLI_math_vector.hh"

#include "BLI_kdtree_new.hh"
#include "BLI_math_matrix.hh"
#include "BLI_task.hh"

#include "BKE_attribute_math.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_sample.hh"

#include "GEO_add_curves_on_mesh.hh"
#include "GEO_reverse_uv_sampler.hh"

#include "../curve_shim.hh"

/**
 * The code below uses a suffix naming convention to indicate the coordinate space:
 * cu: Local space of the curves object that is being edited.
 * su: Local space of the surface object.
 */

namespace blender::geometry {

using bke::CurvesGeometry;

struct NeighborCurve {
  /* Curve index of the neighbor. */
  int index;
  /* The weights of all neighbors of a new curve add up to 1. */
  float weight;
};

static constexpr int max_neighbors = 5;
using NeighborCurves = Vector<NeighborCurve, max_neighbors>;

float3 compute_surface_point_normal(const int3 &corner_tri,
                                    const float3 &bary_coord,
                                    const Span<float3> corner_normals)
{
  const float3 value = bke::mesh_surface_sample::sample_corner_attribute_with_bary_coords(
      bary_coord, corner_tri, corner_normals);
  return math::normalize(value);
}

static void find_curve_neighbors(const Span<float3> root_positions,
                                 const KDTree<float3> &old_roots_kdtree,
                                 Vector<int> &offset_data,
                                 Vector<int> &index_data,
                                 Vector<float> &weight_data)
{
  PRF_scope(ProfileCategory::Default);
  const int tot_added_curves = root_positions.size();
  Array<NeighborCurves> neighbors_per_curve(tot_added_curves);
  threading::parallel_for(IndexRange(tot_added_curves), 128, [&](const IndexRange range) {
    for (const int i : range) {
      const float3 root = root_positions[i];
      std::array<KDTree<float3>::Nearest, max_neighbors> nearest_n;
      const int found_neighbors = old_roots_kdtree.find_nearest_n(
          root, std::numeric_limits<float>::max(), nearest_n);
      float tot_weight = 0.0f;
      for (const int neighbor_i : IndexRange(found_neighbors)) {
        const KDTree<float3>::Nearest &nearest = nearest_n[neighbor_i];
        const float weight = 1.0f / std::max(std::sqrt(nearest.distance_sq), 0.00001f);
        tot_weight += weight;
        neighbors_per_curve[i].append({nearest.index, weight});
      }
      /* Normalize weights. */
      for (NeighborCurve &neighbor : neighbors_per_curve[i]) {
        neighbor.weight /= tot_weight;
      }
    }
  });
  offset_data.resize(tot_added_curves + 1);
  threading::parallel_for(neighbors_per_curve.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      offset_data[i] = neighbors_per_curve[i].size();
    }
  });
  const OffsetIndices offsets = offset_indices::accumulate_counts_to_offsets(offset_data);
  index_data.resize(offsets.total_size());
  weight_data.resize(offsets.total_size());
  threading::parallel_for(offsets.index_range(), 2048, [&](const IndexRange range) {
    for (const int dst_i : range) {
      const IndexRange neighbor_range = offsets[dst_i];
      for (const int i : neighbor_range.index_range()) {
        index_data[neighbor_range[i]] = neighbors_per_curve[dst_i][i].index;
        weight_data[neighbor_range[i]] = neighbors_per_curve[dst_i][i].weight;
      }
    }
  });
}

static blender_add_curves_Matrix to_blood(const float4x4 &matrix)
{
  blender_add_curves_Matrix result = {};
  static_assert(sizeof(result) == sizeof(float4x4));
  memcpy(&result, &matrix, sizeof(float4x4));
  return result;
}

/**
 * Calls the function with parts of the new curves and the points that belong to them.
 *
 * Samples can differ in the last bit depending on where sampling starts, so curves with many
 * points are split exactly like in #length_parameterize::sample_at_lengths.
 */
static void foreach_part(
    const OffsetIndices<int> points_by_curve,
    const int old_curves_num,
    const IndexRange new_curves,
    const FunctionRef<void(const blender_add_curves_Part &part, IndexRange points)> fn)
{
  constexpr int64_t sample_grain_size = 512;
  threading::parallel_for(new_curves, 256, [&](const IndexRange range) {
    const auto call = [&](const IndexRange curves, const IndexRange points, const int64_t first) {
      blender_add_curves_Part part = {};
      part.start = curves.start();
      part.end = curves.one_after_last();
      part.old_curves = old_curves_num;
      part.first_point = first;
      fn(part, points);
    };
    int64_t start = range.start();
    const auto call_until = [&](const int64_t end) {
      if (start < end) {
        const IndexRange curves = IndexRange::from_begin_end(start, end);
        call(curves, points_by_curve[curves.shift(old_curves_num)], 0);
      }
    };
    for (const int64_t i : range) {
      const IndexRange points = points_by_curve[old_curves_num + i];
      if (points.size() <= sample_grain_size) {
        continue;
      }
      call_until(i);
      threading::parallel_for(
          points.index_range(), sample_grain_size, [&](const IndexRange sub_range) {
            call(IndexRange(i, 1), points.slice(sub_range), sub_range.start());
          });
      start = i + 1;
    }
    call_until(range.one_after_last());
  });
}

/** The surface normal below each neighbor, or NaN where the surface isn't found. */
static Array<float3> find_neighbor_normals(const Span<int> neighbor_indices,
                                           const Span<float2> uv_coords,
                                           const Span<int3> corner_tris,
                                           const ReverseUVSampler &reverse_uv_sampler,
                                           const Span<float3> corner_normals_su)
{
  Array<float3> normals(neighbor_indices.size());
  threading::parallel_for(neighbor_indices.index_range(), 512, [&](const IndexRange range) {
    for (const int i : range) {
      const ReverseUVSampler::Result result = reverse_uv_sampler.sample(
          uv_coords[neighbor_indices[i]]);
      normals[i] = result.type == ReverseUVSampler::ResultType::Ok ?
                       compute_surface_point_normal(corner_tris[result.tri_index],
                                                    result.bary_weights,
                                                    corner_normals_su) :
                       float3(std::numeric_limits<float>::quiet_NaN());
    }
  });
  return normals;
}

/** Without neighbors the new curves are straight. */
static void calc_positions(CurvesGeometry &curves,
                           const int old_curves_num,
                           const Span<float3> root_positions_cu,
                           const Span<float> new_lengths_cu,
                           const Span<float3> new_normals_su,
                           const float4x4 &surface_to_curves_normal_mat,
                           const Span<int> neighbor_offsets,
                           const Span<int> neighbor_indices,
                           const Span<float> neighbor_weights,
                           const Span<float3> neighbor_normals_su)
{
  PRF_scope(ProfileCategory::Default);
  const OffsetIndices points_by_curve = curves.points_by_curve();
  const int old_points_num = points_by_curve[IndexRange(old_curves_num)].size();
  MutableSpan<float3> positions_cu = curves.positions_for_write();
  const Span<float3> old_positions_cu = positions_cu.take_front(old_points_num);
  const blender_add_curves_Matrix normals_to_curves = to_blood(surface_to_curves_normal_mat);
  foreach_part(
      points_by_curve,
      old_curves_num,
      root_positions_cu.index_range(),
      [&](const blender_add_curves_Part &part, const IndexRange points) {
        bld_add_curves_positions(&part,
                                 BLD_SPAN(points_by_curve.data()),
                                 BLD_FLOAT3(root_positions_cu),
                                 BLD_SPAN(new_lengths_cu),
                                 BLD_FLOAT3(new_normals_su),
                                 &normals_to_curves,
                                 BLD_SPAN(neighbor_offsets),
                                 BLD_SPAN(neighbor_indices),
                                 BLD_SPAN(neighbor_weights),
                                 BLD_FLOAT3(neighbor_normals_su),
                                 BLD_FLOAT3(old_positions_cu),
                                 BLD_FLOAT3_MUT(positions_cu.slice(points)));
      });
}

static void calc_radius_without_interpolation(CurvesGeometry &curves,
                                              const IndexRange new_points_range,
                                              const float radius)
{
  const VArray<float> radii = curves.radius();
  if (const std::optional<float> single = radii.get_if_single()) {
    if (compare_ff_relative(*single, radius, FLT_EPSILON, 16)) {
      return;
    }
  }
  curves.radius_for_write().slice(new_points_range).fill(radius);
  curves.tag_radii_changed();
}

static void calc_radius_with_interpolation(CurvesGeometry &curves,
                                           const int old_curves_num,
                                           const float radius,
                                           const Span<float> new_lengths_cu,
                                           const OffsetIndices<int> neighbor_offsets,
                                           const Span<int> neighbor_indices,
                                           const Span<float> neighbor_weights)
{
  const OffsetIndices points_by_curve = curves.points_by_curve();
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter radius_attr = attributes.lookup_for_write_span<float>("radius");
  if (!radius_attr) {
    return;
  }

  const int old_points_num = points_by_curve[IndexRange(old_curves_num)].size();
  const Span<float3> old_positions_cu = curves.positions().take_front(old_points_num);
  MutableSpan<float> radii_cu = radius_attr.span;
  const Span<float> old_radii_cu = radii_cu.take_front(old_points_num);

  foreach_part(
      points_by_curve,
      old_curves_num,
      new_lengths_cu.index_range(),
      [&](const blender_add_curves_Part &part, const IndexRange points) {
        bld_add_curves_radii(&part,
                             BLD_SPAN(points_by_curve.data()),
                             BLD_SPAN(new_lengths_cu),
                             radius,
                             BLD_SPAN(neighbor_offsets.data()),
                             BLD_SPAN(neighbor_indices),
                             BLD_SPAN(neighbor_weights),
                             BLD_FLOAT3(old_positions_cu),
                             BLD_SPAN(old_radii_cu),
                             BLD_SPAN(radii_cu.slice(points)));
      });
  radius_attr.finish();
}

AddCurvesOnMeshOutputs add_curves_on_mesh(CurvesGeometry &curves,
                                          const AddCurvesOnMeshInputs &inputs)
{
  PRF_scope(ProfileCategory::Default);
  AddCurvesOnMeshOutputs outputs;

  const bool use_interpolation = inputs.interpolate_length || inputs.interpolate_point_count ||
                                 inputs.interpolate_radius || inputs.interpolate_shape ||
                                 inputs.interpolate_resolution;

  Vector<float3> bary_coords;
  Vector<int> tri_indices;
  Vector<float2> used_uvs;

  /* Find faces that the passed in uvs belong to. */
  const Span<float3> surface_positions = inputs.surface->vert_positions();
  const Span<int> surface_corner_verts = inputs.surface->corner_verts();
  for (const int i : inputs.uvs.index_range()) {
    const float2 &uv = inputs.uvs[i];
    const ReverseUVSampler::Result result = inputs.reverse_uv_sampler->sample(uv);
    if (result.type != ReverseUVSampler::ResultType::Ok) {
      outputs.uv_error = true;
      continue;
    }
    bary_coords.append(result.bary_weights);
    tri_indices.append(result.tri_index);
    used_uvs.append(uv);
  }
  Array<float3> root_positions_cu(used_uvs.size());
  /* Without roots, the transforms may be null. */
  if (!used_uvs.is_empty()) {
    const blender_add_curves_Matrix surface_to_curves = to_blood(
        inputs.transforms->surface_to_curves);
    bld_add_curves_roots(reinterpret_cast<const int (*)[3]>(inputs.surface_corner_tris.data()),
                         inputs.surface_corner_tris.size(),
                         BLD_SPAN(tri_indices),
                         BLD_FLOAT3(bary_coords),
                         BLD_SPAN(surface_corner_verts),
                         BLD_FLOAT3(surface_positions),
                         &surface_to_curves,
                         BLD_FLOAT3_MUT(root_positions_cu));
  }

  Vector<int> curve_neighbor_offset_data;
  Vector<int> curve_neighbor_index_data;
  Vector<float> curve_neighbor_weight_data;
  if (use_interpolation) {
    BLI_assert(inputs.old_roots_kdtree != nullptr);
    find_curve_neighbors(root_positions_cu,
                         *inputs.old_roots_kdtree,
                         curve_neighbor_offset_data,
                         curve_neighbor_index_data,
                         curve_neighbor_weight_data);
  }

  const int added_curves_num = root_positions_cu.size();
  const int old_points_num = curves.points_num();
  const int old_curves_num = curves.curves_num();
  const int new_curves_num = old_curves_num + added_curves_num;

  /* Grow number of curves first, so that the offsets array can be filled. */
  curves.resize(old_points_num, new_curves_num);
  if (new_curves_num == 0) {
    return outputs;
  }

  /* Compute new curve offsets. */
  MutableSpan<int> curve_offsets = curves.offsets_for_write();
  Array<int> new_point_counts_per_curve(added_curves_num);
  if (inputs.interpolate_point_count && old_curves_num > 0) {
    const OffsetIndices<int> old_points_by_curve{curve_offsets.take_front(old_curves_num + 1)};
    Array<int> sizes(old_curves_num);
    offset_indices::copy_group_sizes(old_points_by_curve, sizes.index_range(), sizes);
    bke::attribute_math::mix_groups(sizes.as_span(),
                                    OffsetIndices(curve_neighbor_offset_data.as_span()),
                                    curve_neighbor_index_data.as_span(),
                                    curve_neighbor_weight_data.as_span(),
                                    new_point_counts_per_curve.as_mutable_span());
  }
  else {
    new_point_counts_per_curve.fill(inputs.fallback_point_count);
  }
  curve_offsets[old_curves_num] = old_points_num;
  int offset = old_points_num;
  for (const int i : new_point_counts_per_curve.index_range()) {
    const int point_count_in_curve = new_point_counts_per_curve[i];
    curve_offsets[old_curves_num + i + 1] = offset + point_count_in_curve;
    offset += point_count_in_curve;
  }

  const int new_points_num = curves.offsets().last();
  curves.resize(new_points_num, new_curves_num);
  const OffsetIndices points_by_curve = curves.points_by_curve();

  /* The new elements are added at the end of the arrays. */
  outputs.new_points_range = curves.points_range().drop_front(old_points_num);
  outputs.new_curves_range = curves.curves_range().drop_front(old_curves_num);

  /* Initialize attachment information. */
  MutableSpan<float2> surface_uv_coords = curves.surface_uv_coords_for_write();
  surface_uv_coords.take_back(added_curves_num).copy_from(used_uvs);

  /* Determine length of new curves. */
  Span<float3> positions_cu = curves.positions();
  Array<float> new_lengths_cu(added_curves_num);
  if (inputs.interpolate_length) {
    Array<float> lengths(old_curves_num);
    threading::parallel_for(IndexRange(old_curves_num), 256, [&](const IndexRange range) {
      bld_add_curves_lengths(BLD_SPAN(points_by_curve.data()),
                             BLD_FLOAT3(positions_cu),
                             range.start(),
                             BLD_SPAN(lengths.as_mutable_span().slice(range)));
    });
    bke::attribute_math::mix_groups(lengths.as_span(),
                                    OffsetIndices(curve_neighbor_offset_data.as_span()),
                                    curve_neighbor_index_data.as_span(),
                                    curve_neighbor_weight_data.as_span(),
                                    new_lengths_cu.as_mutable_span());
  }
  else {
    new_lengths_cu.fill(inputs.fallback_curve_length);
  }

  /* Find surface normal at root points. */
  Array<float3> new_normals_su(added_curves_num);
  bke::mesh_surface_sample::sample_corner_normals(inputs.surface_corner_tris,
                                                  tri_indices,
                                                  bary_coords,
                                                  inputs.corner_normals_su,
                                                  IndexMask(added_curves_num),
                                                  new_normals_su);

  /* Initialize position attribute. */
  if (inputs.interpolate_shape) {
    const Array<float3> neighbor_normals_su = find_neighbor_normals(curve_neighbor_index_data,
                                                                    *curves.surface_uv_coords(),
                                                                    inputs.surface_corner_tris,
                                                                    *inputs.reverse_uv_sampler,
                                                                    inputs.corner_normals_su);
    calc_positions(curves,
                   old_curves_num,
                   root_positions_cu,
                   new_lengths_cu,
                   new_normals_su,
                   inputs.transforms->surface_to_curves_normal,
                   curve_neighbor_offset_data,
                   curve_neighbor_index_data,
                   curve_neighbor_weight_data,
                   neighbor_normals_su);
  }
  else {
    calc_positions(curves,
                   old_curves_num,
                   root_positions_cu,
                   new_lengths_cu,
                   new_normals_su,
                   inputs.transforms->surface_to_curves_normal,
                   {},
                   {},
                   {},
                   {});
  }

  /* Initialize radius attribute */
  if (inputs.interpolate_radius) {
    calc_radius_with_interpolation(curves,
                                   old_curves_num,
                                   inputs.fallback_curve_radius,
                                   new_lengths_cu,
                                   OffsetIndices(curve_neighbor_offset_data.as_span()),
                                   curve_neighbor_index_data.as_span(),
                                   curve_neighbor_weight_data.as_span());
  }
  else {
    calc_radius_without_interpolation(
        curves, outputs.new_points_range, inputs.fallback_curve_radius);
  }

  curves.fill_curve_types(outputs.new_curves_range, CURVE_TYPE_CATMULL_ROM);

  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();

  if (bke::SpanAttributeWriter<int> resolution = attributes.lookup_for_write_span<int>(
          "resolution"))
  {
    if (inputs.interpolate_resolution) {
      bke::attribute_math::mix_groups(resolution.span,
                                      OffsetIndices(curve_neighbor_offset_data.as_span()),
                                      curve_neighbor_index_data.as_span(),
                                      curve_neighbor_weight_data.as_span(),
                                      resolution.span.take_back(added_curves_num));
      resolution.finish();
    }
    else {
      resolution.span.take_back(added_curves_num).fill(12);
    }
  }

  /* Explicitly set all other attributes besides those processed above to default values. */
  bke::fill_attribute_range_default(attributes,
                                    bke::AttrDomain::Point,
                                    bke::attribute_filter_from_skip_ref({"position", "radius"}),
                                    outputs.new_points_range);
  bke::fill_attribute_range_default(
      attributes,
      bke::AttrDomain::Curve,
      bke::attribute_filter_from_skip_ref({"curve_type", "surface_uv_coordinate", "resolution"}),
      outputs.new_curves_range);

  return outputs;
}

}  // namespace blender::geometry
