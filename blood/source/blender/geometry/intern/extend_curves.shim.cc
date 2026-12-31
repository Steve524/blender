/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `extend_curves.blood`: creating the new curves, copying attributes to them, and the
 * threading. */

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_curves_utils.hh"
#include "BKE_geometry_set.hh"

#include "GEO_extend_curves.hh"

#include "../curve_shim.hh"

namespace blender::geometry {

bke::CurvesGeometry extend_curves(bke::CurvesGeometry &src_curves,
                                  const IndexMask &selection,
                                  const VArray<float> &start_lengths,
                                  const VArray<float> &end_lengths,
                                  const float overshoot_fac,
                                  const bool follow_curvature,
                                  const float point_density,
                                  const float segment_influence,
                                  const float max_angle,
                                  const bool invert_curvature,
                                  const GeometryNodeCurveSampleMode sample_mode,
                                  const bke::AttributeFilter &attribute_filter)
{
  if (src_curves.points_num() < 2) {
    return src_curves;
  }
  if (selection.is_empty()) {
    return src_curves;
  }

  const int src_curves_num = src_curves.curves_num();

  /* Extra point count at the start/end of extended strokes. For straight extension, or for strokes
   * with only 2 points (thus unable to curve), the value of their respective index should be set
   * to 1 to allow #extend_curves_straight() to identify strokes to work on. */
  Array<int> start_points(src_curves_num, 0);
  Array<int> end_points(src_curves_num, 0);

  Array<float> use_start_lengths(src_curves_num);
  Array<float> use_end_lengths(src_curves_num);

  const OffsetIndices<int> points_by_curve = src_curves.points_by_curve();

  const OffsetIndices<int> evaluated_points_by_curve = src_curves.evaluated_points_by_curve();
  const Span<float> evaluated_lengths = src_curves.evaluated_lengths();
  start_lengths.materialize(selection, use_start_lengths);
  end_lengths.materialize(selection, use_end_lengths);
  if (sample_mode == GEO_NODE_CURVE_SAMPLE_FACTOR) {
    selection.foreach_segment([&](const IndexMaskSegment segment) {
      bld_extend_curves_scale_lengths(BLD_SPAN(segment.base_span()),
                                      segment.offset(),
                                      BLD_SPAN(evaluated_points_by_curve.data()),
                                      BLD_SPAN(evaluated_lengths),
                                      BLD_SPAN(use_start_lengths),
                                      BLD_SPAN(use_end_lengths));
    });
  }

  bke::CurvesGeometry dst_curves;

  if (!follow_curvature) {
    /* Use the old curves when extending straight when no new points are added. */
    dst_curves = std::move(src_curves);
    /* Enable affected curves for #extend_curves_straight(). */
    index_mask::masked_fill<int>(start_points, 1, selection);
    index_mask::masked_fill<int>(end_points, 1, selection);
  }
  else {
    /* Copy only curves domain since we are not changing the number of curves here. */
    dst_curves = bke::curves::copy_only_curve_domain(src_curves);
    MutableSpan<int> dst_points_by_curve = dst_curves.offsets_for_write();
    offset_indices::copy_group_sizes(
        src_curves.points_by_curve(), src_curves.curves_range(), dst_points_by_curve);
    /* Count how many points we need. */
    selection.foreach_segment([&](const IndexMaskSegment segment) {
      bld_extend_curves_count_points(BLD_SPAN(segment.base_span()),
                                     segment.offset(),
                                     BLD_SPAN(use_start_lengths),
                                     BLD_SPAN(use_end_lengths),
                                     point_density,
                                     BLD_SPAN(start_points),
                                     BLD_SPAN(end_points),
                                     BLD_SPAN(dst_points_by_curve));
    });

    offset_indices::accumulate_counts_to_offsets(dst_points_by_curve);
    int target_point_count = dst_points_by_curve.last();

    /* Make destination to source map for points. */
    Array<int> dst_to_src_point(target_point_count);
    bld_extend_curves_source_points(BLD_SPAN(points_by_curve.data()),
                                    BLD_SPAN(dst_points_by_curve),
                                    BLD_SPAN(start_points),
                                    BLD_SPAN(dst_to_src_point));

    dst_curves.resize(target_point_count, src_curves_num);

    const bke::AttributeAccessor src_attributes = src_curves.attributes();
    bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();

    /* Transfer point attributes. */
    gather_attributes(src_attributes,
                      bke::AttrDomain::Point,
                      bke::AttrDomain::Point,
                      attribute_filter,
                      dst_to_src_point,
                      dst_attributes);
  }

  MutableSpan<float3> positions = dst_curves.positions_for_write();

  const OffsetIndices<int> new_points_by_curve = dst_curves.points_by_curve();
  blender_extend_curves_Options options = {};
  /* Must always be finite and non-zero. */
  options.used_factor = math::clamp(isfinite(overshoot_fac) ? overshoot_fac : 0.1f, 1e-4f, 1.0f);
  options.max_angle = max_angle;
  options.segment_influence = segment_influence;
  options.invert_curvature = invert_curvature;
  options.follow_curvature = follow_curvature;
  /* Without following the curvature, the old curves were moved to the new ones. */
  const Span<int> old_offsets = follow_curvature ? points_by_curve.data() :
                                                   new_points_by_curve.data();
  threading::parallel_for(dst_curves.curves_range(), 512, [&](const IndexRange curves_range) {
    bld_extend_curves_extend(&options,
                             curves_range.start(),
                             curves_range.one_after_last(),
                             BLD_SPAN(old_offsets),
                             BLD_SPAN(new_points_by_curve.data()),
                             BLD_SPAN(start_points),
                             BLD_SPAN(end_points),
                             BLD_SPAN(use_start_lengths),
                             BLD_SPAN(use_end_lengths),
                             BLD_FLOAT3_MUT(positions));
  });
  if (src_curves.nurbs_has_custom_knots()) {
    bke::curves::nurbs::update_custom_knot_modes(
        dst_curves.curves_range(), NURBS_KNOT_MODE_NORMAL, NURBS_KNOT_MODE_NORMAL, dst_curves);
  }
  return dst_curves;
}

}  // namespace blender::geometry
