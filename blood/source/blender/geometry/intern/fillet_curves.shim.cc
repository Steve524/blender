/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `fillet_curves.blood`. */

#include "BKE_curves.hh"
#include "BKE_curves_utils.hh"

#include "BLI_array_utils.hh"
#include "BLI_task.hh"

#include "GEO_fillet_curves.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodFloat3 = blender_fillet_curves_Float3;
static_assert(sizeof(float3) == sizeof(BloodFloat3));

/* Every slice is a pointer and a size. */
#define SLICE(span) (span).data(), size_t((span).size())
#define VECS(span) reinterpret_cast<const BloodFloat3 *>((span).data()), size_t((span).size())
#define VECS_MUT(span) reinterpret_cast<BloodFloat3 *>((span).data()), size_t((span).size())

static void duplicate_fillet_point_data(const OffsetIndices<int> src_points_by_curve,
                                        const OffsetIndices<int> dst_points_by_curve,
                                        const IndexMask &curve_selection,
                                        const Span<int> all_point_offsets,
                                        const GSpan src,
                                        GMutableSpan dst)
{
  curve_selection.foreach_index(
      [&](const int curve_i) {
        const IndexRange src_points = src_points_by_curve[curve_i];
        const IndexRange dst_points = dst_points_by_curve[curve_i];
        const IndexRange offsets_range = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                    curve_i);
        array_utils::gather_to_groups(all_point_offsets.slice(offsets_range),
                                      IndexRange(src_points.size()),
                                      src.slice(src_points),
                                      dst.slice(dst_points));
      },
      exec_mode::grain_size(512));
}

static void calculate_result_offsets(const OffsetIndices<int> src_points_by_curve,
                                     const IndexMask &selection,
                                     const IndexMask &unselected,
                                     const VArray<float> &radii,
                                     const VArray<int> &counts,
                                     const Span<bool> cyclic,
                                     MutableSpan<int> dst_curve_offsets,
                                     MutableSpan<int> dst_point_offsets)
{
  /* Fill the offsets array with the curve point counts, then accumulate them to form offsets. */
  offset_indices::copy_group_sizes(src_points_by_curve, unselected, dst_curve_offsets);
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        Array<float> radii_buffer;
        for (const int curve_i : segment) {
          const IndexRange src_points = src_points_by_curve[curve_i];
          const IndexRange offsets_range = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                      curve_i);

          MutableSpan<int> point_offsets = dst_point_offsets.slice(offsets_range);
          MutableSpan<int> point_counts = point_offsets.drop_back(1);

          counts.materialize_compressed(src_points, point_counts);
          radii_buffer.reinitialize(src_points.size());
          radii.materialize_compressed(src_points, radii_buffer);
          bld_fillet_curves_point_counts(
              cyclic[curve_i], SLICE(radii_buffer), SLICE(point_counts));

          offset_indices::accumulate_counts_to_offsets(point_offsets);

          dst_curve_offsets[curve_i] = point_offsets.last();
        }
      },
      exec_mode::grain_size(512));
  offset_indices::accumulate_counts_to_offsets(dst_curve_offsets);
}

static bke::CurvesGeometry fillet_curves(const bke::CurvesGeometry &src_curves,
                                         const IndexMask &curve_selection,
                                         const VArray<float> &radius_input,
                                         const VArray<int> &counts,
                                         const bool limit_radius,
                                         const bool use_bezier_mode,
                                         const bke::AttributeFilter &attribute_filter)
{
  if (src_curves.is_empty()) {
    return src_curves;
  }
  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  const Span<float3> positions = src_curves.positions();
  const VArraySpan<bool> cyclic{src_curves.cyclic()};
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  IndexMaskMemory memory;
  const IndexMask unselected = curve_selection.complement(src_curves.curves_range(), memory);

  bke::CurvesGeometry dst_curves = bke::curves::copy_only_curve_domain(src_curves);
  /* Stores the offset of every result point for every original point.
   * The extra length is used in order to store an extra zero for every curve. */
  Array<int> dst_point_offsets(src_curves.points_num() + src_curves.curves_num());
  calculate_result_offsets(src_points_by_curve,
                           curve_selection,
                           unselected,
                           radius_input,
                           counts,
                           cyclic,
                           dst_curves.offsets_for_write(),
                           dst_point_offsets);
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();
  const Span<int> all_point_offsets = dst_point_offsets.as_span();

  dst_curves.resize(dst_curves.offsets().last(), dst_curves.curves_num());
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  MutableSpan<float3> dst_positions = dst_curves.positions_for_write();

  VArraySpan<int8_t> src_types_l;
  VArraySpan<int8_t> src_types_r;
  Span<float3> src_handles_l;
  Span<float3> src_handles_r;
  MutableSpan<int8_t> dst_types_l;
  MutableSpan<int8_t> dst_types_r;
  MutableSpan<float3> dst_handles_l;
  MutableSpan<float3> dst_handles_r;
  if (src_curves.has_curve_with_type(CURVE_TYPE_BEZIER)) {
    src_types_l = src_curves.handle_types_left();
    src_types_r = src_curves.handle_types_right();
    src_handles_l = *src_curves.handle_positions_left();
    src_handles_r = *src_curves.handle_positions_right();

    dst_types_l = dst_curves.handle_types_left_for_write();
    dst_types_r = dst_curves.handle_types_right_for_write();
    dst_handles_l = dst_curves.handle_positions_left_for_write();
    dst_handles_r = dst_curves.handle_positions_right_for_write();
  }

  curve_selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        Array<float3> directions;
        Array<float> angles;
        Array<float> radii;

        for (const int curve_i : segment) {
          const IndexRange src_points = src_points_by_curve[curve_i];
          const IndexRange offsets_range = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                      curve_i);
          const Span<int> offsets = all_point_offsets.slice(offsets_range);
          const IndexRange dst_points = dst_points_by_curve[curve_i];
          const Span<float3> src_positions = positions.slice(src_points);

          directions.reinitialize(src_points.size());
          angles.reinitialize(src_points.size());
          radii.reinitialize(src_points.size());
          radius_input.materialize_compressed(src_points, radii);
          bld_fillet_curves_prepare(VECS(src_positions),
                                    cyclic[curve_i],
                                    limit_radius,
                                    VECS_MUT(directions),
                                    SLICE(angles),
                                    SLICE(radii));

          const IndexRange src_range = src_positions.index_range();
          threading::parallel_for(src_range, 512, [&](const IndexRange range) {
            bld_fillet_curves_positions(range.start(),
                                        range.one_after_last(),
                                        VECS(src_positions),
                                        SLICE(angles),
                                        SLICE(radii),
                                        VECS(directions),
                                        SLICE(offsets),
                                        VECS_MUT(dst_positions.slice(dst_points)));
          });

          if (src_curves.has_curve_with_type(CURVE_TYPE_BEZIER)) {
            threading::parallel_for(src_range, 512, [&](const IndexRange range) {
              bld_fillet_curves_handles(use_bezier_mode,
                                        range.start(),
                                        range.one_after_last(),
                                        VECS(src_handles_l.slice(src_points)),
                                        VECS(src_handles_r.slice(src_points)),
                                        SLICE(src_types_l.slice(src_points)),
                                        SLICE(src_types_r.slice(src_points)),
                                        SLICE(angles),
                                        SLICE(radii),
                                        VECS(directions),
                                        SLICE(offsets),
                                        VECS(dst_positions.slice(dst_points)),
                                        VECS_MUT(dst_handles_l.slice(dst_points)),
                                        VECS_MUT(dst_handles_r.slice(dst_points)),
                                        SLICE(dst_types_l.slice(dst_points)),
                                        SLICE(dst_types_r.slice(dst_points)));
            });
          }
        }
      },
      exec_mode::grain_size(512));

  for (auto &attribute : bke::retrieve_attributes_for_transfer(
           src_attributes,
           dst_attributes,
           {bke::AttrDomain::Point},
           bke::attribute_filter_with_skip_ref(attribute_filter,
                                               {"position",
                                                "handle_type_left",
                                                "handle_type_right",
                                                "handle_right",
                                                "handle_left"})))
  {
    duplicate_fillet_point_data(src_points_by_curve,
                                dst_points_by_curve,
                                curve_selection,
                                all_point_offsets,
                                attribute.src,
                                attribute.dst.span);
    attribute.dst.finish();
  }

  bke::copy_attributes_group_to_group(src_attributes,
                                      bke::AttrDomain::Point,
                                      bke::AttrDomain::Point,
                                      attribute_filter,
                                      src_points_by_curve,
                                      dst_points_by_curve,
                                      unselected,
                                      dst_attributes);
  if (src_curves.nurbs_has_custom_knots()) {
    bke::curves::nurbs::update_custom_knot_modes(
        dst_curves.curves_range(), NURBS_KNOT_MODE_NORMAL, NURBS_KNOT_MODE_NORMAL, dst_curves);
  }
  dst_curves.calculate_bezier_auto_handles();
  return dst_curves;
}

bke::CurvesGeometry fillet_curves_poly(const bke::CurvesGeometry &src_curves,
                                       const IndexMask &curve_selection,
                                       const VArray<float> &radius,
                                       const VArray<int> &count,
                                       const bool limit_radius,
                                       const bke::AttributeFilter &attribute_filter)
{
  return fillet_curves(
      src_curves, curve_selection, radius, count, limit_radius, false, attribute_filter);
}

bke::CurvesGeometry fillet_curves_bezier(const bke::CurvesGeometry &src_curves,
                                         const IndexMask &curve_selection,
                                         const VArray<float> &radius,
                                         const bool limit_radius,
                                         const bke::AttributeFilter &attribute_filter)
{
  return fillet_curves(src_curves,
                       curve_selection,
                       radius,
                       VArray<int>::from_single(1, src_curves.points_num()),
                       limit_radius,
                       true,
                       attribute_filter);
}

}  // namespace blender::geometry
