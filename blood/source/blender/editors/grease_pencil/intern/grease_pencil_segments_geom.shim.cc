/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `grease_pencil_segments_geom.blood`: the containers, attributes and threads. */

#include "BLI_array_utils.hh"
#include "BLI_offset_indices.hh"
#include "BLI_sort.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"

#include "grease_pencil_segments_blood.hh"

namespace blender::ed::greasepencil::segment {

bool Segment::is_loop() const
{
  return full_wrap_loop;
}

bool Segment::has_intersection(const Side side) const
{
  return intersection_index[side] != -1;
}

int2 Segment::edge(const Side side) const
{
  return int2(points[side], this->wrap_index(points[side] + 1));
}

int Segment::wrap_index(const int i) const
{
  return math::mod_periodic(i - src_points.first(), src_points.size()) + src_points.first();
}

IndexRange Segment::point_range() const
{
  if (this->is_loop()) {
    return src_points;
  }

  if (!this->has_intersection(Side::Start) && this->has_intersection(Side::End)) {
    return IndexRange::from_begin_end_inclusive(src_points.first(), points[Side::End]);
  }

  if (!this->has_intersection(Side::Start) && !this->has_intersection(Side::End)) {
    return src_points;
  }

  /* If both intersection points are on the same edge, there's ether no points between or
   * all of the points are. */
  if (points[Side::Start] == points[Side::End]) {

    /* If both intersections points are the same, either the segment as nothing or the full
     * range. */
    if (intersection_factor[Side::Start] == intersection_factor[Side::End]) {
      if (this->is_loop()) {
        return src_points.shift(points[Side::Start] - src_points.first() + 1);
      }
      return IndexRange(0);
    }

    if (intersection_factor[Side::Start] > intersection_factor[Side::End]) {
      return src_points.shift(points[Side::Start] - src_points.first() + 1);
    }
    return IndexRange(0);
  }

  if (points[Side::Start] > points[Side::End]) {
    return IndexRange::from_begin_end_inclusive(points[Side::Start] + 1,
                                                points[Side::End] + src_points.size());
  }

  return IndexRange::from_begin_end_inclusive(points[Side::Start] + 1, points[Side::End]);
}

int Segment::points_num() const
{
  return this->point_range().size();
}

Segment Segment::from_curve(const int curve_i, const IndexRange points, const bool cyclic)
{
  Segment segment;
  segment.curve = curve_i;
  segment.src_points = points;

  segment.points[Side::Start] = points.first();
  segment.points[Side::End] = points.last();

  segment.intersection_factor[Side::Start] = 0.0f;
  segment.intersection_factor[Side::End] = cyclic ? 1.0f : 0.0f;

  segment.full_wrap_loop = cyclic;

  return segment;
}

Segment Segment::from_intersections(const int curve_i,
                                    const IndexRange points,
                                    const std::optional<int> point_start,
                                    const std::optional<int> point_end,
                                    const std::optional<float> factor_start,
                                    const std::optional<float> factor_end,
                                    const std::optional<int> inter_index_start,
                                    const std::optional<int> inter_index_end)
{
  Segment segment;
  segment.curve = curve_i;
  segment.src_points = points;

  if (point_start) {
    segment.points[Side::Start] = *point_start;
    segment.intersection_factor[Side::Start] = *factor_start;
  }
  else {
    segment.points[Side::Start] = points.first();
    segment.intersection_factor[Side::Start] = 0.0f;
  }

  if (inter_index_start) {
    segment.intersection_index[Side::Start] = *inter_index_start;
  }

  if (point_end) {
    segment.points[Side::End] = *point_end;
    segment.intersection_factor[Side::End] = *factor_end;
  }
  else {
    segment.points[Side::End] = points.last();
    segment.intersection_factor[Side::End] = 0.0f;
  }

  if (inter_index_end) {
    segment.intersection_index[Side::End] = *inter_index_end;
  }

  BLI_assert(points.contains(segment.points[Side::Start]));
  BLI_assert(points.contains(segment.points[Side::End]));

  return segment;
}

IntersectionPoint create_intersection(const int point_i,
                                      const int point_j,
                                      const float factor_i,
                                      const float factor_j,
                                      const int curve_i,
                                      const int curve_j)
{
  IntersectionPoint inter_point;
  inter_point.point_i = point_i;
  inter_point.point_j = point_j;
  inter_point.factor_i = factor_i;
  inter_point.factor_j = factor_j;
  inter_point.curve_i = curve_i;
  inter_point.curve_j = curve_j;

  return inter_point;
}

namespace {
struct Crossings {
  Array<Vector<int>> &by_curve;
  Vector<IntersectionPoint> &all;
};
}  // namespace

/* Called by Blood with what it found. */
static void add_crossings(const uint64_t userdata,
                          const BloodCrossing *crossings,
                          const size_t num)
{
  Crossings &result = *reinterpret_cast<Crossings *>(userdata);
  const int64_t offset = result.all.size();
  result.all.extend(Span(reinterpret_cast<const IntersectionPoint *>(crossings), int64_t(num)));
  for (const int64_t i : result.all.index_range().drop_front(offset)) {
    result.by_curve[result.all[i].curve_i].append(i);
    result.by_curve[result.all[i].curve_j].append(i);
  }
}

void find_intersections_between_all_curves(const Span<float2> screen_space_positions,
                                           const Span<Bounds<float2>> screen_space_bbox,
                                           const OffsetIndices<int> points_by_curve,
                                           const VArray<bool> &cyclic,
                                           const IndexMask &visible_curves,
                                           Array<Vector<int>> &r_inters_per_curves,
                                           Vector<IntersectionPoint> &r_intersections)
{
  if (visible_curves.is_empty()) {
    return;
  }
  Array<int> visible(visible_curves.size());
  visible_curves.to_indices<int>(visible);
  const VArraySpan<bool> cyclic_span(cyclic);
  Crossings result{r_inters_per_curves, r_intersections};
  bld_grease_pencil_segments_find_crossings(BLOOD_POINTS(screen_space_positions),
                                            BLOOD_BOXES(screen_space_bbox),
                                            BLOOD_SPAN(points_by_curve.data()),
                                            BLOOD_SPAN(cyclic_span),
                                            BLOOD_SPAN(visible),
                                            uint64_t(add_crossings),
                                            uint64_t(&result));
}

void store_segment_map_on_intersections(const Span<Segment> all_segments,
                                        MutableSpan<IntersectionPoint> intersections)
{
  bld_grease_pencil_segments_store(BLOOD_SEGMENTS(all_segments), BLOOD_CROSSINGS(intersections));
}

void sort_parameters(const float *parameters,
                     size_t /*num*/,
                     int32_t *order,
                     const size_t order_num)
{
  array_utils::fill_index_range(MutableSpan<int>(order, int64_t(order_num)));
  parallel_sort(order, order + order_num, [&](const int a, const int b) {
    return parameters[a] < parameters[b];
  });
}

int create_segments_from_intersections_single_curve(const int curve_k,
                                                    const Span<Vector<int>> inters_per_curves,
                                                    const OffsetIndices<int> points_by_curve,
                                                    const Span<IntersectionPoint> &intersections,
                                                    const VArray<bool> &cyclic,
                                                    Vector<Segment> &all_segments)
{
  const IndexRange points = points_by_curve[curve_k];
  const Span<int> inters = inters_per_curves[curve_k];

  Array<float> parameters(inters.size());
  bld_grease_pencil_segments_parameters(
      curve_k, BLOOD_SPAN(inters), BLOOD_CROSSINGS(intersections), BLOOD_SPAN(parameters));
  Array<int> order(inters.size());
  sort_parameters(parameters.data(), parameters.size(), order.data(), order.size());
  Array<int> sorted(inters.size());
  array_utils::gather(inters, order.as_span(), sorted.as_mutable_span());

  const int start_size = all_segments.size();
  all_segments.resize(start_size + inters.size() + 1);
  const int num = bld_grease_pencil_segments_split_curve(
      curve_k,
      int(points.start()),
      int(points.one_after_last()),
      cyclic[curve_k],
      BLOOD_SPAN(sorted),
      BLOOD_CROSSINGS(intersections),
      BLOOD_SEGMENTS(all_segments.as_mutable_span().drop_front(start_size)));
  all_segments.resize(start_size + num);
  return num;
}

void create_segments_from_intersections(const Span<Vector<int>> inters_per_curves,
                                        const OffsetIndices<int> points_by_curve,
                                        const Span<IntersectionPoint> &intersections,
                                        const VArray<bool> &cyclic,
                                        Vector<Segment> &all_segments,
                                        MutableSpan<int> segments_num_per_curve)
{
  for (const int curve_k : points_by_curve.index_range()) {
    segments_num_per_curve[curve_k] = create_segments_from_intersections_single_curve(
        curve_k, inters_per_curves, points_by_curve, intersections, cyclic, all_segments);
  }
}

void cut_caps(bke::CurvesGeometry &dst,
              const Span<Segment> segments,
              const Span<bool> segment_reversed,
              const Span<bool> cyclic,
              const OffsetIndices<int> segment_offsets)
{
  bke::MutableAttributeAccessor dst_attributes = dst.attributes_for_write();

  bke::SpanAttributeWriter dst_start_caps = dst_attributes.ensure_for_write_span<int8_t>(
      "start_cap", bke::AttrDomain::Curve);
  bke::SpanAttributeWriter dst_end_caps = dst_attributes.ensure_for_write_span<int8_t>(
      "end_cap", bke::AttrDomain::Curve);

  threading::parallel_for(segment_offsets.index_range(), 4096, [&](const IndexRange curves) {
    bld_grease_pencil_segments_flatten_caps(size_t(curves.start()),
                                            BLOOD_SEGMENTS(segments),
                                            BLOOD_SPAN(segment_reversed),
                                            BLOOD_SPAN(cyclic),
                                            BLOOD_SPAN(segment_offsets.data()),
                                            BLOOD_SPAN(dst_start_caps.span.slice(curves)),
                                            BLOOD_SPAN(dst_end_caps.span.slice(curves)));
  });

  dst_start_caps.finish();
  dst_end_caps.finish();
}

/* We store the side as sign, but because a segment with index zero is valid, we shift by one. */
EncodedConnection encode_index_and_side(const int index, const Side side)
{
  return side == Side::Start ? index + 1 : -(index + 1);
}

int decode_index(const EncodedConnection encoded)
{
  return math::abs(encoded) - 1;
}

Side decode_side(const EncodedConnection encoded)
{
  return encoded < 0 ? Side::End : Side::Start;
}

void create_connections_from_curves(const OffsetIndices<int> segments_by_curve,
                                    const Span<bool> segments_to_keep,
                                    const VArray<bool> &is_cyclic,
                                    MutableSpan<SegmentConnections> segment_connections)
{
  const VArraySpan<bool> cyclic(is_cyclic);
  MutableSpan<int> connections = segment_connections.cast<int>();
  threading::parallel_for(segments_by_curve.index_range(), 4096, [&](const IndexRange curves) {
    bld_grease_pencil_segments_connect_curves(size_t(curves.start()),
                                              size_t(curves.one_after_last()),
                                              BLOOD_SPAN(segments_by_curve.data()),
                                              BLOOD_SPAN(segments_to_keep),
                                              BLOOD_SPAN(cyclic),
                                              BLOOD_SPAN(connections));
  });
}

namespace {
struct NewCurves {
  Vector<Segment> &segments;
  Vector<int> &offsets;
  Vector<bool> &reversed;
  Vector<bool> &cyclic;
};
}  // namespace

/* Called by Blood with the new curves. */
static void set_curves(const uint64_t userdata,
                       const BloodSegment *segments,
                       const size_t segments_num,
                       const int32_t *offsets,
                       const size_t offsets_num,
                       const bool *reversed,
                       const size_t reversed_num,
                       const bool *cyclic,
                       const size_t curves_num)
{
  NewCurves &result = *reinterpret_cast<NewCurves *>(userdata);
  result.segments.extend(Span(reinterpret_cast<const Segment *>(segments), int64_t(segments_num)));
  result.offsets.extend(Span(offsets, int64_t(offsets_num)));
  result.reversed.extend(Span(reversed, int64_t(reversed_num)));
  result.cyclic.extend(Span(cyclic, int64_t(curves_num)));
}

void follow_segment_connections(const Span<Segment> all_segments,
                                const Span<bool> segments_to_keep,
                                const Span<SegmentConnections> segment_connections,
                                Vector<Segment> &segments,
                                Vector<int> &segment_offset_data,
                                Vector<bool> &segment_reversed,
                                Vector<bool> &cyclic)
{
  BLI_assert(all_segments.size() == segments_to_keep.size());
  BLI_assert(all_segments.size() == segment_connections.size());
  NewCurves result{segments, segment_offset_data, segment_reversed, cyclic};
  bld_grease_pencil_segments_follow(BLOOD_SEGMENTS(all_segments),
                                    BLOOD_SPAN(segments_to_keep),
                                    BLOOD_SPAN(segment_connections.cast<int>()),
                                    uint64_t(set_curves),
                                    uint64_t(&result));
}

void compute_bounding_boxes(const OffsetIndices<int> src_points_by_curve,
                            const Span<float2> screen_space_positions,
                            MutableSpan<Bounds<float2>> screen_space_bbox)
{
  threading::parallel_for(src_points_by_curve.index_range(), 512, [&](const IndexRange curves) {
    bld_grease_pencil_segments_curve_boxes(size_t(curves.start()),
                                           BLOOD_SPAN(src_points_by_curve.data()),
                                           BLOOD_POINTS(screen_space_positions),
                                           BLOOD_BOXES(screen_space_bbox.slice(curves)));
  });
}

void compute_bounding_boxes(const OffsetIndices<int> src_points_by_curve,
                            const GroupedSpan<int> shapes,
                            const Span<float2> screen_space_positions,
                            MutableSpan<Bounds<float2>> screen_space_bbox)
{
  threading::parallel_for(shapes.index_range(), 512, [&](const IndexRange range) {
    bld_grease_pencil_segments_shape_boxes(size_t(range.start()),
                                           BLOOD_SPAN(src_points_by_curve.data()),
                                           BLOOD_SPAN(shapes.offsets.data()),
                                           BLOOD_SPAN(shapes.data),
                                           BLOOD_POINTS(screen_space_positions),
                                           BLOOD_BOXES(screen_space_bbox.slice(range)));
  });
}

}  // namespace blender::ed::greasepencil::segment
