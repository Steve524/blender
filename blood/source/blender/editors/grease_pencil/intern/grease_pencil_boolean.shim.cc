/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `grease_pencil_boolean.blood`: the attributes. */

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_math_matrix.hh"
#include "BLI_offset_indices.hh"
#include "BLI_vector.hh"

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"
#include "BKE_grease_pencil_fills.hh"

#include "ED_grease_pencil.hh"
#include "ED_view3d.hh"

#include "grease_pencil_segments_blood.hh"

namespace blender::ed::greasepencil::boolean {

using namespace segment;

/**
 * Separate disjoint fill islands.
 *
 * Note: Nested islands of 3 or more curves will not be split, (i.e. an island inside a lake inside
 * a island, will stay the same fill id as the upper most parent island.)
 *
 * If a curve as been changed and it is not a child then update it's and it's children's fill ids.
 *
 * Note: Previously unchanged curves may have their fill id changed, if their parent curve id is
 * changed.
 */
static void separate_fill_islands(bke::CurvesGeometry &dst,
                                  const Span<bool> unchanged_curves,
                                  const ProjectionFunc project_fn)
{
  bke::SpanAttributeWriter<int> fill_ids = dst.attributes_for_write().lookup_for_write_span<int>(
      "fill_id");

  Array<float2> dst_positions_2d(dst.points_num());
  const Span<float3> positions = dst.positions();
  for (const int i : dst.points_range()) {
    dst_positions_2d[i] = project_fn(positions[i]);
  }

  bld_grease_pencil_boolean_separate_islands(
      BLOOD_POINTS(dst_positions_2d.as_span()),
      BLOOD_SPAN(dst.offsets()),
      BLOOD_SPAN(unchanged_curves),
      bke::greasepencil::get_next_available_fill_id(fill_ids.span),
      BLOOD_SPAN(fill_ids.span));

  fill_ids.finish();
}

struct BooleanData {
  Vector<Segment> segments;
  Vector<bool> segment_reversed;
  Vector<int> segment_offsets;
  Vector<bool> cyclic;
  Array<bool> unchanged_curves;
  Array<bool> is_segments_clipping;
  Array<int> dst_to_src_curves;
};

/* Called by Blood with the new curves. */
static void set_curves(const uint64_t userdata,
                       const BloodSegment *segments,
                       const size_t segments_num,
                       const int32_t *offsets,
                       const size_t offsets_num,
                       const bool *reversed,
                       const size_t /*num*/,
                       const bool *cyclic,
                       const size_t curves_num,
                       const bool *is_clipping,
                       const size_t /*num*/,
                       const int32_t *src_curves,
                       const size_t /*num*/,
                       const bool *unchanged,
                       const size_t /*num*/)
{
  BooleanData &data = *reinterpret_cast<BooleanData *>(userdata);
  data.segments = Span(reinterpret_cast<const Segment *>(segments), int64_t(segments_num));
  data.segment_offsets = Span(offsets, int64_t(offsets_num));
  data.segment_reversed = Span(reversed, int64_t(segments_num));
  data.cyclic = Span(cyclic, int64_t(curves_num));
  data.is_segments_clipping = Span(is_clipping, int64_t(segments_num));
  data.dst_to_src_curves = Span(src_curves, int64_t(curves_num));
  data.unchanged_curves = Span(unchanged, int64_t(curves_num));
}

static BooleanData execute_boolean(const CurveBooleanOpParameters op_params,
                                   const Span<float2> positions_2d,
                                   const OffsetIndices<int> points_by_curve,
                                   const IndexMask &editable_shapes,
                                   const IndexMask &clipping_shapes,
                                   const GroupedSpan<int> shapes,
                                   const VArray<int> &fill_ids,
                                   const VArray<bool> &is_cyclic)
{
  BooleanData data;
  if (points_by_curve.is_empty()) {
    return data;
  }
  Array<bool> editable(shapes.size());
  editable_shapes.to_bools(editable);
  Array<int> clipping(clipping_shapes.size());
  clipping_shapes.to_indices<int>(clipping);
  const VArraySpan<int> fill_ids_span(fill_ids);
  const VArraySpan<bool> cyclic_span(is_cyclic);
  bld_grease_pencil_boolean_clip(int(op_params.boolean_mode),
                                 BLOOD_POINTS(positions_2d),
                                 BLOOD_SPAN(points_by_curve.data()),
                                 BLOOD_SPAN(shapes.offsets.data()),
                                 BLOOD_SPAN(shapes.data),
                                 BLOOD_SPAN(editable),
                                 BLOOD_SPAN(clipping),
                                 BLOOD_SPAN(fill_ids_span),
                                 BLOOD_SPAN(cyclic_span),
                                 uint64_t(sort_parameters),
                                 uint64_t(set_curves),
                                 uint64_t(&data));
  return data;
}

namespace {
/* Same as `Copy` in Blood. */
struct BloodCopy {
  int32_t dst;
  int32_t src;
};
/* Same as `Mix` in Blood. */
struct BloodMix {
  int32_t dst;
  int32_t a;
  int32_t b;
  float factor;
};
struct PointMap {
  Array<int> offsets;
  Vector<bool> &is_clipping;
  Array<BloodCopy> copies;
  Array<BloodMix> mixes;
  Array<BloodMix> clipping_mixes;
};
}  // namespace

/* Called by Blood with where the new points come from. */
static void set_points(const uint64_t userdata,
                       const int32_t *offsets,
                       const size_t offsets_num,
                       const bool *is_clipping,
                       const size_t points_num,
                       const BloodCopy *copies,
                       const size_t copies_num,
                       const BloodMix *mixes,
                       const size_t mixes_num,
                       const BloodMix *clipping_mixes,
                       const size_t clipping_mixes_num)
{
  PointMap &map = *reinterpret_cast<PointMap *>(userdata);
  map.offsets = Span(offsets, int64_t(offsets_num));
  map.is_clipping.extend(Span(is_clipping, int64_t(points_num)));
  map.copies = Span(copies, int64_t(copies_num));
  map.mixes = Span(mixes, int64_t(mixes_num));
  map.clipping_mixes = Span(clipping_mixes, int64_t(clipping_mixes_num));
}

static bke::CurvesGeometry create_curves_from_segments(const bke::CurvesGeometry &src,
                                                       const Span<Segment> segments,
                                                       const Span<bool> segment_reversed,
                                                       const Span<bool> cyclic,
                                                       const Span<bool> is_segments_clipping,
                                                       const Span<int> dst_to_src_curves,
                                                       const OffsetIndices<int> segment_offsets,
                                                       const Span<bool> unchanged_curves,
                                                       const bool skip_clipping_attributes,
                                                       Vector<bool> &r_is_point_clipping)
{
  IndexMaskMemory memory;
  const IndexMask unchanged_curves_mask = IndexMask::from_bools(unchanged_curves, memory);

  PointMap map{{}, r_is_point_clipping, {}, {}, {}};
  bld_grease_pencil_boolean_map_points(BLOOD_SEGMENTS(segments),
                                       BLOOD_SPAN(segment_reversed),
                                       BLOOD_SPAN(cyclic),
                                       BLOOD_SPAN(is_segments_clipping),
                                       BLOOD_SPAN(dst_to_src_curves),
                                       BLOOD_SPAN(segment_offsets.data()),
                                       BLOOD_SPAN(unchanged_curves),
                                       BLOOD_SPAN(src.offsets()),
                                       uint64_t(set_points),
                                       uint64_t(&map));
  const OffsetIndices<int> dst_points_by_curve = OffsetIndices<int>(map.offsets);

  const bke::AttributeAccessor src_attributes = src.attributes();
  const VArray<bool> src_cyclic = src.cyclic();
  const OffsetIndices<int> src_points_by_curve = src.points_by_curve();
  bke::CurvesGeometry dst_curves(dst_points_by_curve.total_size(), dst_points_by_curve.size());
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();

  dst_curves.offsets_for_write().copy_from(dst_points_by_curve.data());

  bke::gather_attributes(src_attributes,
                         bke::AttrDomain::Curve,
                         bke::AttrDomain::Curve,
                         bke::attribute_filter_from_skip_ref({"cyclic"}),
                         dst_to_src_curves,
                         dst_attributes);

  MutableSpan<bool> dst_cyclic = dst_curves.cyclic_for_write();
  dst_cyclic.copy_from(cyclic);
  unchanged_curves_mask.foreach_index(
      [&](const int i) { dst_cyclic[i] = src_cyclic[dst_to_src_curves[i]]; });

  /* Copy/Interpolate point attributes. */
  for (auto &attribute : bke::retrieve_attributes_for_transfer(
           src_attributes, dst_attributes, {bke::AttrDomain::Point}, {}))
  {
    bke::attribute_math::to_static_type(attribute.dst.span.type(), [&]<typename T>() {
      auto src_attr = attribute.src.typed<T>();
      auto dst_attr = attribute.dst.span.typed<T>();

      for (const BloodMix &mix : map.mixes) {
        dst_attr[mix.dst] = bke::attribute_math::mix2<T>(
            mix.factor, src_attr[mix.a], src_attr[mix.b]);
      }
      for (const BloodCopy &copy : map.copies) {
        dst_attr[copy.dst] = src_attr[copy.src];
      }
    });

    attribute.dst.finish();
  }

  if (skip_clipping_attributes) {
    src_attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain != bke::AttrDomain::Point) {
        return;
      }
      if (iter.data_type == bke::AttrType::String) {
        return;
      }
      const GVArraySpan src = *iter.get(bke::AttrDomain::Point);
      bke::GSpanAttributeWriter dst = dst_attributes.lookup_or_add_for_write_only_span(
          iter.name, bke::AttrDomain::Point, iter.data_type);
      if (!dst) {
        return;
      }
      unchanged_curves_mask.foreach_index([&](const int i) {
        dst.span.slice(dst_points_by_curve[i])
            .copy_from(src.slice(src_points_by_curve[dst_to_src_curves[i]]));
      });

      if (iter.name != "position") {
        GMutableSpan attribute_data = dst.span;
        bke::attribute_math::to_static_type(attribute_data.type(), [&]<typename T>() {
          MutableSpan<T> span_data = attribute_data.typed<T>();

          for (const BloodMix &mix : map.clipping_mixes) {
            span_data[mix.dst] = bke::attribute_math::mix2<T>(
                mix.factor, span_data[mix.a], span_data[mix.b]);
          }
        });
      }

      dst.finish();
    });
  }

  return dst_curves;
}

static float4 transform_plane(const float4x4 &mat, const float4 &plane)
{
  float3 normal = float3(plane);
  float3 point = -normal * plane.w;

  normal = math::transform_direction(mat, normal);
  point = math::transform_point(mat, point);

  return float4(normal, -math::dot(normal, point));
}

CurveBooleanResult curve_boolean(const CurveBooleanOpParameters op_params,
                                 const bke::CurvesGeometry &curves,
                                 const ProjectionFunc project_fn,
                                 const GroupedSpan<int> shapes,
                                 const IndexMask &editable_shapes,
                                 const IndexMask &clipping_shapes)
{
  Array<float2> src_positions_2d(curves.points_num());
  const Span<float3> positions = curves.positions();
  for (const int i : curves.points_range()) {
    src_positions_2d[i] = project_fn(positions[i]);
  }

  const VArray<int> fill_ids = *curves.attributes().lookup<int>("fill_id", bke::AttrDomain::Curve);

  const BooleanData data = execute_boolean(op_params,
                                           src_positions_2d,
                                           curves.points_by_curve(),
                                           editable_shapes,
                                           clipping_shapes,
                                           shapes,
                                           fill_ids,
                                           curves.cyclic());

  if (data.segments.is_empty()) {
    CurveBooleanResult result;
    result.curves = bke::CurvesGeometry();
    return result;
  }

  const OffsetIndices<int> dst_segments_by_curve = OffsetIndices<int>(data.segment_offsets);

  Vector<bool> is_point_clipping;
  bke::CurvesGeometry dst_curves = create_curves_from_segments(curves,
                                                               data.segments,
                                                               data.segment_reversed,
                                                               data.cyclic,
                                                               data.is_segments_clipping,
                                                               data.dst_to_src_curves,
                                                               dst_segments_by_curve,
                                                               data.unchanged_curves,
                                                               op_params.skip_clipping_attributes,
                                                               is_point_clipping);

  if (!op_params.keep_caps) {
    cut_caps(dst_curves, data.segments, data.segment_reversed, data.cyclic, dst_segments_by_curve);
  }

  if (op_params.separate_islands) {
    separate_fill_islands(dst_curves, data.unchanged_curves, project_fn);
  }

  CurveBooleanResult result;
  result.curves = std::move(dst_curves);
  result.unchanged_curves = std::move(data.unchanged_curves);
  result.dst_to_src_curves = std::move(data.dst_to_src_curves);
  result.is_clipping_point = Array<bool>(is_point_clipping.as_span());

  return result;
}

void project_clipping_points_to_curve_planes(boolean::CurveBooleanResult &result,
                                             const Span<float4> curve_planes,
                                             const float4x4 &layer_to_world,
                                             const ARegion &region,
                                             const boolean::ProjectionFunc project_fn)
{
  bke::CurvesGeometry &curves = result.curves;
  const OffsetIndices<int> points_by_curve = curves.points_by_curve();
  MutableSpan<float3> positions = curves.positions_for_write();
  const float4x4 world_to_layer = math::invert(layer_to_world);

  for (const int curve_i : curves.curves_range()) {
    const int src_curve = result.dst_to_src_curves[curve_i];
    const float4 plane = transform_plane(layer_to_world, curve_planes[src_curve]);

    for (const int point_i : points_by_curve[curve_i]) {
      if (!result.is_clipping_point[point_i]) {
        continue;
      }
      const float2 position_2d = project_fn(positions[point_i]);
      ED_view3d_win_to_3d_on_plane(&region, plane, position_2d, false, positions[point_i]);
      positions[point_i] = math::transform_point(world_to_layer, positions[point_i]);
    }
  }
}

}  // namespace blender::ed::greasepencil::boolean
