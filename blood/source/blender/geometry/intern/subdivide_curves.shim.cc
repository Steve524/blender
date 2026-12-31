/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `subdivide_curves.blood`: finding, copying and creating attributes, the
 * interpolation of attributes that aren't made of floats, and the threading. */

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"
#include "BKE_curves_utils.hh"
#include "BKE_deform.hh"

#include "BLI_array_utils.hh"
#include "BLI_task.hh"

#include "GEO_subdivide_curves.hh"

#include "../curve_shim.hh"

namespace blender::geometry {

/** Most curves are short. Only long ones are worth their own threads. */
static bool use_threads_per_curve(const IndexRange points, const int64_t curves_num)
{
  return points.size() > 4096 * curves_num;
}

static void calculate_result_offsets(const bke::CurvesGeometry &src_curves,
                                     const IndexMask &selection,
                                     const IndexMask &unselected,
                                     const VArray<int> &cuts,
                                     const Span<bool> cyclic,
                                     MutableSpan<int> dst_curve_offsets,
                                     MutableSpan<int> dst_point_offsets)
{
  /* Fill the array with each curve's point count, then accumulate them to the offsets. */
  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  offset_indices::copy_group_sizes(src_points_by_curve, unselected, dst_curve_offsets);
  const VArraySpan<int> cuts_span = cuts;
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange curves = blood::segment_bounds(segment);
        const IndexRange points = src_points_by_curve[curves];
        bld_subdivide_curves_offsets(
            BLD_SPAN(segment.base_span()),
            segment.offset(),
            BLD_SPAN(src_points_by_curve.data()),
            BLD_SPAN(cuts_span),
            BLD_BOOLS(cyclic),
            BLD_SPAN(dst_point_offsets.slice(points.start() + curves.start(),
                                             points.size() + curves.size())),
            BLD_SPAN(dst_curve_offsets.slice(curves)));
      },
      exec_mode::grain_size(1024));
  offset_indices::accumulate_counts_to_offsets(dst_curve_offsets);
}

/** For values that are `size` floats each. */
static void subdivide_attribute_floats(const OffsetIndices<int> src_points_by_curve,
                                       const OffsetIndices<int> dst_points_by_curve,
                                       const IndexMask &selection,
                                       const Span<int> all_point_offsets,
                                       const int size,
                                       const Span<float> src,
                                       MutableSpan<float> dst)
{
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange points = blood::segment_points(dst_points_by_curve, segment);
        if (!use_threads_per_curve(points, segment.size())) {
          const blender_curve_math_Part part = blood::make_part(segment, points);
          bld_subdivide_curves_linear(
              BLD_SPAN(segment.base_span()),
              &part,
              BLD_SPAN(src_points_by_curve.data()),
              BLD_SPAN(dst_points_by_curve.data()),
              BLD_SPAN(all_point_offsets),
              BLD_SPAN(src),
              size,
              BLD_SPAN(dst.slice(points.start() * size, points.size() * size)));
          return;
        }
        for (const int curve_i : segment) {
          const IndexRange src_points = src_points_by_curve[curve_i];
          const IndexRange dst_points = dst_points_by_curve[curve_i];
          const Span<int> offsets = all_point_offsets.slice(
              bke::curves::per_curve_point_offsets_range(src_points, curve_i));
          threading::parallel_for(src_points.index_range(), 1024, [&](const IndexRange range) {
            const IndexRange result = OffsetIndices<int>(offsets)[range].shift(dst_points.start());
            bld_subdivide_curves_linear_one(
                BLD_SPAN(src.slice(src_points.start() * size, src_points.size() * size)),
                size,
                BLD_SPAN(offsets),
                range.start(),
                range.one_after_last(),
                BLD_SPAN(dst.slice(result.start() * size, result.size() * size)));
          });
        }
      },
      exec_mode::grain_size(512));
}

template<typename T>
static inline void linear_interpolation(const T &a, const T &b, MutableSpan<T> dst)
{
  dst.first() = a;
  const float step = 1.0f / dst.size();
  for (const int i : dst.index_range().drop_front(1)) {
    dst[i] = bke::attribute_math::mix2(i * step, a, b);
  }
}

template<typename T>
static void subdivide_attribute_linear(const OffsetIndices<int> src_points_by_curve,
                                       const OffsetIndices<int> dst_points_by_curve,
                                       const IndexMask &selection,
                                       const Span<int> all_point_offsets,
                                       const Span<T> src,
                                       MutableSpan<T> dst)
{
  selection.foreach_index(
      [&](const int curve_i) {
        const IndexRange src_points = src_points_by_curve[curve_i];
        const IndexRange src_segments = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                   curve_i);
        const OffsetIndices<int> curve_offsets = all_point_offsets.slice(src_segments);
        const IndexRange dst_points = dst_points_by_curve[curve_i];
        const Span<T> curve_src = src.slice(src_points);
        MutableSpan<T> curve_dst = dst.slice(dst_points);

        threading::parallel_for(curve_src.index_range().drop_back(1), 1024, [&](IndexRange range) {
          for (const int i : range) {
            const IndexRange segment_points = curve_offsets[i];
            linear_interpolation(curve_src[i], curve_src[i + 1], curve_dst.slice(segment_points));
          }
        });

        const IndexRange dst_last_segment = dst_points.slice(curve_offsets[src_points.size() - 1]);
        linear_interpolation(curve_src.last(), curve_src.first(), dst.slice(dst_last_segment));
      },
      exec_mode::grain_size(512));
}

static void subdivide_attribute_linear(const OffsetIndices<int> src_points_by_curve,
                                       const OffsetIndices<int> dst_points_by_curve,
                                       const IndexMask &selection,
                                       const Span<int> all_point_offsets,
                                       const GSpan src,
                                       GMutableSpan dst)
{
  if (const int size = blood::floats_per_value(dst.type())) {
    subdivide_attribute_floats(src_points_by_curve,
                               dst_points_by_curve,
                               selection,
                               all_point_offsets,
                               size,
                               blood::as_floats(src),
                               blood::as_floats(dst));
    return;
  }
  bke::attribute_math::to_static_type(dst.type(), [&]<typename T>() {
    if constexpr (!std::is_same_v<T, std::string>) {
      subdivide_attribute_linear(src_points_by_curve,
                                 dst_points_by_curve,
                                 selection,
                                 all_point_offsets,
                                 src.typed<T>(),
                                 dst.typed<T>());
    }
  });
}

static void subdivide_attribute_catmull_rom(const OffsetIndices<int> src_points_by_curve,
                                            const OffsetIndices<int> dst_points_by_curve,
                                            const IndexMask &selection,
                                            const Span<int> all_point_offsets,
                                            const Span<bool> cyclic,
                                            const GSpan src,
                                            GMutableSpan dst)
{
  selection.foreach_index(
      [&](const int curve_i) {
        const IndexRange src_points = src_points_by_curve[curve_i];
        const IndexRange src_segments = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                   curve_i);
        const IndexRange dst_points = dst_points_by_curve[curve_i];
        bke::curves::catmull_rom::interpolate_to_evaluated(src.slice(src_points),
                                                           cyclic[curve_i],
                                                           all_point_offsets.slice(src_segments),
                                                           dst.slice(dst_points));
      },
      exec_mode::grain_size(512));
}

/** Subdivide one long curve. */
static void subdivide_bezier_positions(const Span<float3> src_positions,
                                       const Span<int8_t> src_types_l,
                                       const Span<int8_t> src_types_r,
                                       const Span<float3> src_handles_l,
                                       const Span<float3> src_handles_r,
                                       const OffsetIndices<int> evaluated_offsets,
                                       const bool cyclic,
                                       MutableSpan<float3> dst_positions,
                                       MutableSpan<int8_t> dst_types_l,
                                       MutableSpan<int8_t> dst_types_r,
                                       MutableSpan<float3> dst_handles_l,
                                       MutableSpan<float3> dst_handles_r)
{
  threading::parallel_for(
      src_positions.index_range().drop_back(1), 512, [&](const IndexRange range) {
        const IndexRange points = evaluated_offsets[range];
        /* The left handles of a segment are at its end. */
        const IndexRange next_points = points.shift(1);
        bld_subdivide_curves_bezier_segments(BLD_FLOAT3(src_positions),
                                             BLD_SPAN(src_types_l),
                                             BLD_SPAN(src_types_r),
                                             BLD_FLOAT3(src_handles_l),
                                             BLD_FLOAT3(src_handles_r),
                                             BLD_SPAN(evaluated_offsets.data()),
                                             range.start(),
                                             range.one_after_last(),
                                             BLD_FLOAT3_MUT(dst_positions.slice(points)),
                                             BLD_SPAN(dst_types_l.slice(next_points)),
                                             BLD_SPAN(dst_types_r.slice(points)),
                                             BLD_FLOAT3_MUT(dst_handles_l.slice(next_points)),
                                             BLD_FLOAT3_MUT(dst_handles_r.slice(points)));
      });
  bld_subdivide_curves_bezier_finish(BLD_FLOAT3(src_positions),
                                     BLD_SPAN(src_types_l),
                                     BLD_SPAN(src_types_r),
                                     BLD_FLOAT3(src_handles_l),
                                     BLD_FLOAT3(src_handles_r),
                                     BLD_SPAN(evaluated_offsets.data()),
                                     cyclic,
                                     BLD_FLOAT3_MUT(dst_positions),
                                     BLD_SPAN(dst_types_l),
                                     BLD_SPAN(dst_types_r),
                                     BLD_FLOAT3_MUT(dst_handles_l),
                                     BLD_FLOAT3_MUT(dst_handles_r));
  bke::curves::bezier::calculate_auto_handles(
      cyclic, dst_types_l, dst_types_r, dst_positions, dst_handles_l, dst_handles_r);
}

bke::CurvesGeometry subdivide_curves(const bke::CurvesGeometry &src_curves,
                                     const IndexMask &selection,
                                     const VArray<int> &cuts,
                                     const bke::AttributeFilter &attribute_filter)
{
  if (src_curves.is_empty()) {
    return src_curves;
  }

  const OffsetIndices src_points_by_curve = src_curves.points_by_curve();
  /* Cyclic is accessed a lot, it's probably worth it to make sure it's a span. */
  const VArraySpan<bool> cyclic{src_curves.cyclic()};
  IndexMaskMemory memory;
  const IndexMask unselected = selection.complement(src_curves.curves_range(), memory);

  bke::CurvesGeometry dst_curves = bke::curves::copy_only_curve_domain(src_curves);
  /* Copy vertex groups from source curves to allow copying vertex group attributes. */
  BKE_defgroup_copy_list(&dst_curves.vertex_group_names, &src_curves.vertex_group_names);

  /* For each point, this contains the point offset in the corresponding result curve,
   * starting at zero. For example for two curves with four points each, the values might
   * look like this:
   *
   * |                     | Curve 0           | Curve 1            |
   * | ------------------- |---|---|---|---|---|---|---|---|---|----|
   * | Cuts                | 0 | 3 | 0 | 0 | - | 2 | 0 | 0 | 4 | -  |
   * | New Point Count     | 1 | 4 | 1 | 1 | - | 3 | 1 | 1 | 5 | -  |
   * | Accumulated Offsets | 0 | 1 | 5 | 6 | 7 | 0 | 3 | 4 | 5 | 10 |
   *
   * Storing the leading zero is unnecessary but makes the array a bit simpler to use by avoiding
   * a check for the first segment, and because some existing utilities also use leading zeros. */
  Array<int> all_point_offset_data(src_curves.points_num() + src_curves.curves_num());
#ifndef NDEBUG
  all_point_offset_data.fill(-1);
#endif
  calculate_result_offsets(src_curves,
                           selection,
                           unselected,
                           cuts,
                           cyclic,
                           dst_curves.offsets_for_write(),
                           all_point_offset_data);
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  const Span<int> all_point_offsets(all_point_offset_data);

  dst_curves.resize(dst_curves.offsets().last(), dst_curves.curves_num());

  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();

  Vector<bke::AttributeTransferData> attributes_to_transfer =
      bke::retrieve_attributes_for_transfer(
          src_attributes, dst_attributes, {bke::AttrDomain::Point}, attribute_filter);

  auto subdivide_catmull_rom = [&](const IndexMask &selection) {
    for (auto &attribute : attributes_to_transfer) {
      subdivide_attribute_catmull_rom(src_points_by_curve,
                                      dst_points_by_curve,
                                      selection,
                                      all_point_offsets,
                                      cyclic,
                                      attribute.src,
                                      attribute.dst.span);
    }
  };

  auto subdivide_poly = [&](const IndexMask &selection) {
    for (auto &attribute : attributes_to_transfer) {
      subdivide_attribute_linear(src_points_by_curve,
                                 dst_points_by_curve,
                                 selection,
                                 all_point_offsets,
                                 attribute.src,
                                 attribute.dst.span);
    }
  };

  auto subdivide_bezier = [&](const IndexMask &selection) {
    const Span<float3> src_positions = src_curves.positions();
    const VArraySpan<int8_t> src_types_l{src_curves.handle_types_left()};
    const VArraySpan<int8_t> src_types_r{src_curves.handle_types_right()};
    const Span<float3> src_handles_l = *src_curves.handle_positions_left();
    const Span<float3> src_handles_r = *src_curves.handle_positions_right();

    MutableSpan<float3> dst_positions = dst_curves.positions_for_write();
    MutableSpan<int8_t> dst_types_l = dst_curves.handle_types_left_for_write();
    MutableSpan<int8_t> dst_types_r = dst_curves.handle_types_right_for_write();
    MutableSpan<float3> dst_handles_l = dst_curves.handle_positions_left_for_write();
    MutableSpan<float3> dst_handles_r = dst_curves.handle_positions_right_for_write();
    const OffsetIndices<int> dst_points_by_curve = dst_curves.points_by_curve();

    selection.foreach_segment(
        [&](const IndexMaskSegment segment) {
          const IndexRange points = blood::segment_points(dst_points_by_curve, segment);
          if (!use_threads_per_curve(points, segment.size())) {
            const blender_curve_math_Part part = blood::make_part(segment, points);
            bld_subdivide_curves_bezier(BLD_SPAN(segment.base_span()),
                                        &part,
                                        BLD_SPAN(src_points_by_curve.data()),
                                        BLD_SPAN(dst_points_by_curve.data()),
                                        BLD_SPAN(all_point_offsets),
                                        BLD_BOOLS(cyclic),
                                        BLD_FLOAT3(src_positions),
                                        BLD_SPAN(src_types_l),
                                        BLD_SPAN(src_types_r),
                                        BLD_FLOAT3(src_handles_l),
                                        BLD_FLOAT3(src_handles_r),
                                        BLD_FLOAT3_MUT(dst_positions.slice(points)),
                                        BLD_SPAN(dst_types_l.slice(points)),
                                        BLD_SPAN(dst_types_r.slice(points)),
                                        BLD_FLOAT3_MUT(dst_handles_l.slice(points)),
                                        BLD_FLOAT3_MUT(dst_handles_r.slice(points)));
            return;
          }
          for (const int curve_i : segment) {
            const IndexRange src_points = src_points_by_curve[curve_i];
            const IndexRange src_segments = bke::curves::per_curve_point_offsets_range(src_points,
                                                                                       curve_i);
            const IndexRange dst_points = dst_points_by_curve[curve_i];
            subdivide_bezier_positions(src_positions.slice(src_points),
                                       src_types_l.slice(src_points),
                                       src_types_r.slice(src_points),
                                       src_handles_l.slice(src_points),
                                       src_handles_r.slice(src_points),
                                       all_point_offsets.slice(src_segments),
                                       cyclic[curve_i],
                                       dst_positions.slice(dst_points),
                                       dst_types_l.slice(dst_points),
                                       dst_types_r.slice(dst_points),
                                       dst_handles_l.slice(dst_points),
                                       dst_handles_r.slice(dst_points));
          }
        },
        exec_mode::grain_size(512));

    /* Filter out positions and handles that are already interpolated. */
    const Set<StringRef> attributes_to_skip = {
        "position", "handle_type_left", "handle_type_right", "handle_right", "handle_left"};
    for (auto &attribute : attributes_to_transfer) {
      if (attributes_to_skip.contains(attribute.name)) {
        continue;
      }
      subdivide_attribute_linear(src_points_by_curve,
                                 dst_points_by_curve,
                                 selection,
                                 all_point_offsets,
                                 attribute.src,
                                 attribute.dst.span);
    }
  };

  /* NURBS curves are just treated as poly curves. NURBS subdivision that maintains
   * their shape may be possible, but probably wouldn't work with the "cuts" input. */
  auto subdivide_nurbs = subdivide_poly;

  bke::curves::foreach_curve_by_type(src_curves.curve_types(),
                                     src_curves.curve_type_counts(),
                                     selection,
                                     subdivide_catmull_rom,
                                     subdivide_poly,
                                     subdivide_bezier,
                                     subdivide_nurbs);

  for (auto &attribute : attributes_to_transfer) {
    array_utils::copy_group_to_group(
        src_points_by_curve, dst_points_by_curve, unselected, attribute.src, attribute.dst.span);
    attribute.dst.finish();
  }

  bke::curves::nurbs::copy_custom_knots(src_curves, selection, dst_curves);
  return dst_curves;
}

}  // namespace blender::geometry
