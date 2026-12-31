/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `set_curve_type.blood`: creating the new curves, copying attributes, and the
 * threading. */

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_curves_utils.hh"
#include "BKE_deform.hh"

#include "BLI_array_utils.hh"
#include "BLI_task.hh"

#include "GEO_set_curve_type.hh"

#include "../curve_shim.hh"

namespace blender::geometry {

/** Calls `fn` with each part of the selection, and all of its result points. */
template<typename Fn>
static void foreach_part(const IndexMask &selection,
                         const OffsetIndices<int> dst_points_by_curve,
                         const int64_t grain_size,
                         const Fn &fn)
{
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange points = blood::segment_points(dst_points_by_curve, segment);
        const blender_curve_math_Part part = blood::make_part(segment, points);
        fn(segment.base_span(), points, part);
      },
      exec_mode::grain_size(grain_size));
}

static void find_point_sizes(const IndexMask &selection,
                             const OffsetIndices<int> src_points_by_curve,
                             const VArray<int8_t> &src_types,
                             const bool with_catmull_rom,
                             MutableSpan<int> sizes)
{
  const VArraySpan<int8_t> types = src_types;
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        bld_set_curve_type_point_sizes(BLD_SPAN(segment.base_span()),
                                       segment.offset(),
                                       BLD_SPAN(src_points_by_curve.data()),
                                       BLD_SPAN(types),
                                       with_catmull_rom,
                                       BLD_SPAN(sizes.slice(blood::segment_bounds(segment))));
      },
      exec_mode::grain_size(1024));
}

static void bezier_to_points(const bke::CurvesGeometry &src_curves,
                             const OffsetIndices<int> dst_points_by_curve,
                             const IndexMask &selection,
                             MutableSpan<float3> dst_positions)
{
  const Span<float3> src_positions = src_curves.positions();
  const Span<float3> src_handles_l = *src_curves.handle_positions_left();
  const Span<float3> src_handles_r = *src_curves.handle_positions_right();
  foreach_part(selection,
               dst_points_by_curve,
               512,
               [&](const Span<int16_t> curves,
                   const IndexRange points,
                   const blender_curve_math_Part &part) {
                 bld_set_curve_type_bezier_to_points(BLD_SPAN(curves),
                                                     &part,
                                                     BLD_SPAN(src_curves.offsets()),
                                                     BLD_SPAN(dst_points_by_curve.data()),
                                                     BLD_FLOAT3(src_positions),
                                                     BLD_FLOAT3(src_handles_l),
                                                     BLD_FLOAT3(src_handles_r),
                                                     BLD_FLOAT3_MUT(dst_positions.slice(points)));
               });
}

static bke::CurvesGeometry convert_curves_to_bezier(const bke::CurvesGeometry &src_curves,
                                                    const IndexMask &selection,
                                                    const bke::AttributeFilter &attribute_filter)
{
  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  const VArraySpan<int8_t> src_knot_modes = src_curves.nurbs_knots_modes();
  const VArray<int8_t> src_types = src_curves.curve_types();
  const VArraySpan<bool> src_cyclic = src_curves.cyclic();
  const Span<float3> src_positions = src_curves.positions();
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  IndexMaskMemory memory;
  const IndexMask unselected = selection.complement(src_curves.curves_range(), memory);

  bke::CurvesGeometry dst_curves = bke::curves::copy_only_curve_domain(src_curves);
  /* Copy vertex groups from source curves to allow copying vertex group attributes. */
  BKE_defgroup_copy_list(&dst_curves.vertex_group_names, &src_curves.vertex_group_names);
  dst_curves.fill_curve_types(selection, CURVE_TYPE_BEZIER);

  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  offset_indices::copy_group_sizes(src_points_by_curve, unselected, dst_offsets);
  {
    const VArraySpan<int8_t> types = src_types;
    selection.foreach_segment(
        [&](const IndexMaskSegment segment) {
          bld_set_curve_type_bezier_sizes(
              BLD_SPAN(segment.base_span()),
              segment.offset(),
              BLD_SPAN(src_points_by_curve.data()),
              BLD_SPAN(types),
              BLD_BOOLS(src_cyclic),
              BLD_SPAN(src_knot_modes),
              BLD_SPAN(dst_offsets.slice(blood::segment_bounds(segment))));
        },
        exec_mode::grain_size(1024));
  }
  offset_indices::accumulate_counts_to_offsets(dst_offsets);
  dst_curves.resize(dst_offsets.last(), dst_curves.curves_num());
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  MutableSpan<float3> dst_positions = dst_curves.positions_for_write();
  MutableSpan<float3> dst_handles_l = dst_curves.handle_positions_left_for_write();
  MutableSpan<float3> dst_handles_r = dst_curves.handle_positions_right_for_write();
  MutableSpan<int8_t> dst_types_l = dst_curves.handle_types_left_for_write();
  MutableSpan<int8_t> dst_types_r = dst_curves.handle_types_right_for_write();
  Vector<bke::AttributeTransferData> generic_attributes = bke::retrieve_attributes_for_transfer(
      src_attributes, dst_attributes, {bke::AttrDomain::Point}, attribute_filter);
  Set<StringRef> attributes_to_skip = {
      "position", "handle_type_left", "handle_type_right", "handle_right", "handle_left"};
  if (!dst_curves.has_curve_with_type(CURVE_TYPE_NURBS)) {
    attributes_to_skip.add_new("nurbs_weight");
  }

  auto catmull_rom_to_bezier = [&](const IndexMask &selection) {
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_ALIGN, dst_types_l);
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_ALIGN, dst_types_r);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);

    foreach_part(selection,
                 dst_points_by_curve,
                 512,
                 [&](const Span<int16_t> curves,
                     const IndexRange points,
                     const blender_curve_math_Part &part) {
                   bld_set_curve_type_catmull_rom_to_bezier(
                       BLD_SPAN(curves),
                       &part,
                       BLD_SPAN(src_points_by_curve.data()),
                       BLD_SPAN(dst_points_by_curve.data()),
                       BLD_BOOLS(src_cyclic),
                       BLD_SPAN(blood::as_floats(GSpan(src_positions))),
                       BLD_SPAN(blood::as_floats(GMutableSpan(dst_handles_l.slice(points)))),
                       BLD_SPAN(blood::as_floats(GMutableSpan(dst_handles_r.slice(points)))));
                 });

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  auto poly_to_bezier = [&](const IndexMask &selection) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_VECTOR, dst_types_l);
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_VECTOR, dst_types_r);
    dst_curves.calculate_bezier_auto_handles();
    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  auto bezier_to_bezier = [&](const IndexMask &selection) {
    const VArraySpan<int8_t> src_types_l = src_curves.handle_types_left();
    const VArraySpan<int8_t> src_types_r = src_curves.handle_types_right();
    const Span<float3> src_handles_l = *src_curves.handle_positions_left();
    const Span<float3> src_handles_r = *src_curves.handle_positions_right();

    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_handles_l, dst_handles_l);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_handles_r, dst_handles_r);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_types_l, dst_types_l);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_types_r, dst_types_r);

    dst_curves.calculate_bezier_auto_handles();

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  auto nurbs_to_bezier = [&](const IndexMask &selection) {
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_ALIGN, dst_types_l);
    bke::curves::fill_points<int8_t>(
        dst_points_by_curve, selection, BEZIER_HANDLE_ALIGN, dst_types_r);

    foreach_part(selection,
                 dst_points_by_curve,
                 64,
                 [&](const Span<int16_t> curves,
                     const IndexRange points,
                     const blender_curve_math_Part &part) {
                   bld_set_curve_type_nurbs_to_bezier(BLD_SPAN(curves),
                                                      &part,
                                                      BLD_SPAN(src_points_by_curve.data()),
                                                      BLD_SPAN(dst_points_by_curve.data()),
                                                      BLD_BOOLS(src_cyclic),
                                                      BLD_SPAN(src_knot_modes),
                                                      BLD_FLOAT3(src_positions),
                                                      BLD_FLOAT3_MUT(dst_positions.slice(points)),
                                                      BLD_FLOAT3_MUT(dst_handles_l.slice(points)),
                                                      BLD_FLOAT3_MUT(dst_handles_r.slice(points)));
                 });

    const IndexMask selection_points = bke::curves::curve_to_point_selection(
        dst_points_by_curve, selection, memory);
    Array<int> src_point_by_dst_point(selection_points.min_array_size());
    foreach_part(selection,
                 dst_points_by_curve,
                 512,
                 [&](const Span<int16_t> curves,
                     const IndexRange points,
                     const blender_curve_math_Part &part) {
                   bld_set_curve_type_sources_for_bezier(
                       BLD_SPAN(curves),
                       &part,
                       BLD_SPAN(src_points_by_curve.data()),
                       BLD_SPAN(dst_points_by_curve.data()),
                       BLD_SPAN(src_knot_modes),
                       BLD_SPAN(src_point_by_dst_point.as_mutable_span().slice(points)));
                 });

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::gather(
          attribute.src, src_point_by_dst_point, selection_points, attribute.dst.span);
    }
  };

  bke::curves::foreach_curve_by_type(src_curves.curve_types(),
                                     src_curves.curve_type_counts(),
                                     selection,
                                     catmull_rom_to_bezier,
                                     poly_to_bezier,
                                     bezier_to_bezier,
                                     nurbs_to_bezier);

  for (bke::AttributeTransferData &attribute : generic_attributes) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, unselected, attribute.src, attribute.dst.span);

    attribute.dst.finish();
  }
  bke::curves::nurbs::copy_custom_knots(src_curves, selection, dst_curves);
  return dst_curves;
}

static bke::CurvesGeometry convert_curves_to_nurbs(const bke::CurvesGeometry &src_curves,
                                                   const IndexMask &selection,
                                                   const bke::AttributeFilter &attribute_filter)
{
  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  const VArray<int8_t> src_types = src_curves.curve_types();
  const VArray<bool> src_cyclic = src_curves.cyclic();
  const Span<float3> src_positions = src_curves.positions();
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  IndexMaskMemory memory;
  const IndexMask unselected = selection.complement(src_curves.curves_range(), memory);

  bke::CurvesGeometry dst_curves = bke::curves::copy_only_curve_domain(src_curves);
  /* Copy vertex groups from source curves to allow copying vertex group attributes. */
  BKE_defgroup_copy_list(&dst_curves.vertex_group_names, &src_curves.vertex_group_names);
  dst_curves.fill_curve_types(selection, CURVE_TYPE_NURBS);

  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  offset_indices::copy_group_sizes(src_points_by_curve, unselected, dst_offsets);
  find_point_sizes(selection, src_points_by_curve, src_types, true, dst_offsets);
  offset_indices::accumulate_counts_to_offsets(dst_offsets);
  dst_curves.resize(dst_offsets.last(), dst_curves.curves_num());
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  MutableSpan<float3> dst_positions = dst_curves.positions_for_write();
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  Vector<bke::AttributeTransferData> generic_attributes = bke::retrieve_attributes_for_transfer(
      src_attributes, dst_attributes, {bke::AttrDomain::Point}, attribute_filter);
  const Set<StringRef> attributes_to_skip = {"position",
                                             "handle_type_left",
                                             "handle_type_right",
                                             "handle_right",
                                             "handle_left",
                                             "nurbs_weight"};

  auto fill_weights_if_necessary = [&](const IndexMask &selection) {
    if (src_attributes.contains("nurbs_weight")) {
      bke::curves::fill_points(
          dst_points_by_curve, selection, 1.0f, dst_curves.nurbs_weights_for_write());
    }
  };

  auto bezier_to_nurbs_copy_attributes = [&](const IndexMask &selection) {
    const IndexMask selection_points = bke::curves::curve_to_point_selection(
        dst_points_by_curve, selection, memory);
    Array<int> src_point_by_dst_point(selection_points.min_array_size());
    foreach_part(selection,
                 dst_points_by_curve,
                 512,
                 [&](const Span<int16_t> curves,
                     const IndexRange points,
                     const blender_curve_math_Part &part) {
                   bld_set_curve_type_sources_for_points(
                       BLD_SPAN(curves),
                       &part,
                       BLD_SPAN(src_points_by_curve.data()),
                       BLD_SPAN(dst_points_by_curve.data()),
                       BLD_SPAN(src_point_by_dst_point.as_mutable_span().slice(points)));
                 });

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::gather(
          attribute.src, src_point_by_dst_point, selection_points, attribute.dst.span);
    }
  };

  auto catmull_rom_to_nurbs = [&](const IndexMask &selection) {
    index_mask::masked_fill<int8_t>(dst_curves.nurbs_orders_for_write(), 4, selection);
    index_mask::masked_fill<int8_t>(
        dst_curves.nurbs_knots_modes_for_write(), NURBS_KNOT_MODE_BEZIER, selection);
    fill_weights_if_necessary(selection);

    const VArraySpan<bool> cyclic = src_cyclic;
    foreach_part(selection,
                 dst_points_by_curve,
                 512,
                 [&](const Span<int16_t> curves,
                     const IndexRange points,
                     const blender_curve_math_Part &part) {
                   bld_set_curve_type_catmull_rom_to_points(
                       BLD_SPAN(curves),
                       &part,
                       BLD_SPAN(src_points_by_curve.data()),
                       BLD_SPAN(dst_points_by_curve.data()),
                       BLD_BOOLS(cyclic),
                       BLD_SPAN(blood::as_floats(GSpan(src_positions))),
                       BLD_FLOAT3_MUT(dst_positions.slice(points)));
                 });

    bezier_to_nurbs_copy_attributes(selection);
  };

  auto poly_to_nurbs = [&](const IndexMask &selection) {
    index_mask::masked_fill<int8_t>(dst_curves.nurbs_orders_for_write(), 4, selection);
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);
    fill_weights_if_necessary(selection);

    /* Avoid using "Endpoint" knots modes for cyclic curves, since it adds a sharp point at the
     * start/end. */
    if (src_cyclic.is_single()) {
      index_mask::masked_fill<int8_t>(dst_curves.nurbs_knots_modes_for_write(),
                                      src_cyclic.get_internal_single() ? NURBS_KNOT_MODE_NORMAL :
                                                                         NURBS_KNOT_MODE_ENDPOINT,
                                      selection);
    }
    else {
      VArraySpan<bool> cyclic{src_cyclic};
      MutableSpan<int8_t> knots_modes = dst_curves.nurbs_knots_modes_for_write();
      selection.foreach_segment(
          [&](const IndexMaskSegment segment) {
            bld_set_curve_type_knots_from_cyclic(BLD_SPAN(segment.base_span()),
                                                 segment.offset(),
                                                 BLD_BOOLS(cyclic),
                                                 BLD_SPAN(knots_modes));
          },
          exec_mode::grain_size(4096));
    }

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  auto bezier_to_nurbs = [&](const IndexMask &selection) {
    index_mask::masked_fill<int8_t>(dst_curves.nurbs_orders_for_write(), 4, selection);
    index_mask::masked_fill<int8_t>(
        dst_curves.nurbs_knots_modes_for_write(), NURBS_KNOT_MODE_BEZIER, selection);
    fill_weights_if_necessary(selection);

    bezier_to_points(src_curves, dst_points_by_curve, selection, dst_positions);

    bezier_to_nurbs_copy_attributes(selection);
  };

  auto nurbs_to_nurbs = [&](const IndexMask &selection) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);

    if (const std::optional<Span<float>> nurbs_weights = src_curves.nurbs_weights()) {
      array_utils::copy_group_to_group(src_points_by_curve,
                                       dst_points_by_curve,
                                       selection,
                                       *nurbs_weights,
                                       dst_curves.nurbs_weights_for_write());
    }

    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  bke::curves::foreach_curve_by_type(src_curves.curve_types(),
                                     src_curves.curve_type_counts(),
                                     selection,
                                     catmull_rom_to_nurbs,
                                     poly_to_nurbs,
                                     bezier_to_nurbs,
                                     nurbs_to_nurbs);

  for (bke::AttributeTransferData &attribute : generic_attributes) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, unselected, attribute.src, attribute.dst.span);

    attribute.dst.finish();
  }
  bke::curves::nurbs::copy_custom_knots(src_curves, IndexMask(), dst_curves);
  return dst_curves;
}

static bke::CurvesGeometry convert_curves_trivial(const bke::CurvesGeometry &src_curves,
                                                  const IndexMask &selection,
                                                  const CurveType dst_type)
{
  bke::CurvesGeometry dst_curves(src_curves);
  dst_curves.fill_curve_types(selection, dst_type);
  dst_curves.remove_attributes_based_on_types();
  return dst_curves;
}

static bke::CurvesGeometry convert_curves_to_catmull_rom_or_poly(
    const bke::CurvesGeometry &src_curves,
    const IndexMask &selection,
    const CurveType dst_type,
    const bke::AttributeFilter &attribute_filter,
    const ConvertCurvesOptions &options)
{
  const bool use_bezier_handles = (dst_type == CURVE_TYPE_CATMULL_ROM) ?
                                      options.convert_bezier_handles_to_catmull_rom_points :
                                      options.convert_bezier_handles_to_poly_points;
  if (!use_bezier_handles || !src_curves.has_curve_with_type(CURVE_TYPE_BEZIER)) {
    return convert_curves_trivial(src_curves, selection, dst_type);
  }

  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  const VArray<int8_t> src_types = src_curves.curve_types();
  const Span<float3> src_positions = src_curves.positions();
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  IndexMaskMemory memory;
  const IndexMask unselected = selection.complement(src_curves.curves_range(), memory);

  bke::CurvesGeometry dst_curves = bke::curves::copy_only_curve_domain(src_curves);
  /* Copy vertex groups from source curves to allow copying vertex group attributes. */
  BKE_defgroup_copy_list(&dst_curves.vertex_group_names, &src_curves.vertex_group_names);
  dst_curves.fill_curve_types(selection, dst_type);

  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  offset_indices::copy_group_sizes(src_points_by_curve, unselected, dst_offsets);
  find_point_sizes(selection, src_points_by_curve, src_types, false, dst_offsets);
  offset_indices::accumulate_counts_to_offsets(dst_offsets);
  dst_curves.resize(dst_offsets.last(), dst_curves.curves_num());
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  MutableSpan<float3> dst_positions = dst_curves.positions_for_write();
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  Vector<bke::AttributeTransferData> generic_attributes = bke::retrieve_attributes_for_transfer(
      src_attributes, dst_attributes, {bke::AttrDomain::Point}, attribute_filter);
  const Set<StringRef> attributes_to_skip = {"position",
                                             "handle_type_left",
                                             "handle_type_right",
                                             "handle_right",
                                             "handle_left",
                                             "nurbs_weight"};

  auto convert_from_catmull_rom_or_poly_or_nurbs = [&](const IndexMask &selection) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, selection, src_positions, dst_positions);
    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      array_utils::copy_group_to_group(
          src_points_by_curve, dst_points_by_curve, selection, attribute.src, attribute.dst.span);
    }
  };

  auto convert_from_bezier = [&](const IndexMask &selection) {
    bezier_to_points(src_curves, dst_points_by_curve, selection, dst_positions);

    /* Transfer attributes. The handles the same attribute values as their corresponding control
     * point. */
    for (bke::AttributeTransferData &attribute : generic_attributes) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      const CPPType &cpp_type = attribute.src.type();
      selection.foreach_index([&](const int curve_i) {
        const IndexRange src_points = src_points_by_curve[curve_i];
        const IndexRange dst_points = dst_points_by_curve[curve_i];
        for (const int i : src_points.index_range()) {
          const int src_point_i = src_points[i];
          const int dst_points_start = dst_points.start() + 3 * i;
          const void *src_value = attribute.src[src_point_i];
          cpp_type.fill_assign_n(src_value, attribute.dst.span[dst_points_start], 3);
        }
      });
    }
  };

  bke::curves::foreach_curve_by_type(src_curves.curve_types(),
                                     src_curves.curve_type_counts(),
                                     selection,
                                     convert_from_catmull_rom_or_poly_or_nurbs,
                                     convert_from_catmull_rom_or_poly_or_nurbs,
                                     convert_from_bezier,
                                     convert_from_catmull_rom_or_poly_or_nurbs);

  for (bke::AttributeTransferData &attribute : generic_attributes) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, unselected, attribute.src, attribute.dst.span);

    attribute.dst.finish();
  }
  bke::curves::nurbs::copy_custom_knots(src_curves, selection, dst_curves);
  return dst_curves;
}

/**
 * Converts some curves to poly curves before they are converted to nurbs. This is useful because
 * it discards the bezier/catmull-rom shape which is sometimes the desired behavior.
 */
static bke::CurvesGeometry convert_bezier_or_catmull_rom_to_poly_before_conversion_to_nurbs(
    const bke::CurvesGeometry &src_curves,
    const IndexMask &selection,
    const ConvertCurvesOptions &options)
{
  const VArray<int8_t> src_curve_types = src_curves.curve_types();
  IndexMaskMemory memory;
  const IndexMask mask = IndexMask::from_predicate(selection, memory, [&](const int curve_i) {
    const CurveType type = CurveType(src_curve_types[curve_i]);
    if (!options.keep_bezier_shape_as_nurbs && type == CURVE_TYPE_BEZIER) {
      return true;
    }
    if (!options.keep_catmull_rom_shape_as_nurbs && type == CURVE_TYPE_CATMULL_ROM) {
      return true;
    }
    return false;
  });
  return convert_curves_trivial(src_curves, mask, CURVE_TYPE_POLY);
}

bke::CurvesGeometry convert_curves(const bke::CurvesGeometry &src_curves,
                                   const IndexMask &selection,
                                   const CurveType dst_type,
                                   const bke::AttributeFilter &attribute_filter,
                                   const ConvertCurvesOptions &options)
{
  switch (dst_type) {
    case CURVE_TYPE_CATMULL_ROM:
    case CURVE_TYPE_POLY:
      return convert_curves_to_catmull_rom_or_poly(
          src_curves, selection, dst_type, attribute_filter, options);
    case CURVE_TYPE_BEZIER:
      return convert_curves_to_bezier(src_curves, selection, attribute_filter);
    case CURVE_TYPE_NURBS: {
      if (!options.keep_bezier_shape_as_nurbs || !options.keep_catmull_rom_shape_as_nurbs) {
        const bke::CurvesGeometry tmp_src_curves =
            convert_bezier_or_catmull_rom_to_poly_before_conversion_to_nurbs(
                src_curves, selection, options);
        return convert_curves_to_nurbs(tmp_src_curves, selection, attribute_filter);
      }
      return convert_curves_to_nurbs(src_curves, selection, attribute_filter);
    }
  }
  BLI_assert_unreachable();
  return {};
}

}  // namespace blender::geometry
