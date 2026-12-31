/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_bezier.blood`: threading, index masks, and the interpolation of attributes,
 * which is a template over all attribute types.
 *
 * The evaluated offsets and positions are the same as upstream. They run once for every curve, and
 * with many short curves the calls to Blood made them slower. */

#include <algorithm>

#include "BLI_task.hh"

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"

#include "blender_blood.h"

namespace blender::bke::curves::bezier {

using Float3 = float (*)[3];
using ConstFloat3 = const float (*)[3];

static ConstFloat3 data(const Span<float3> span)
{
  return ConstFloat3(span.data());
}

static Float3 data(MutableSpan<float3> span)
{
  return Float3(span.data());
}

bool segment_is_vector(const Span<int8_t> handle_types_left,
                       const Span<int8_t> handle_types_right,
                       const int segment_index)
{
  BLI_assert(handle_types_left.index_range().drop_back(1).contains(segment_index));
  return segment_is_vector(handle_types_right[segment_index],
                           handle_types_left[segment_index + 1]);
}

bool last_cyclic_segment_is_vector(const Span<int8_t> handle_types_left,
                                   const Span<int8_t> handle_types_right)
{
  return segment_is_vector(handle_types_right.last(), handle_types_left.first());
}

void calculate_evaluated_offsets(const Span<int8_t> handle_types_left,
                                 const Span<int8_t> handle_types_right,
                                 const bool cyclic,
                                 const int resolution,
                                 MutableSpan<int> evaluated_offsets)
{
  const int size = handle_types_left.size();
  BLI_assert(evaluated_offsets.size() == size + 1);

  evaluated_offsets.first() = 0;
  if (size == 1) {
    evaluated_offsets.last() = 1;
    return;
  }

  const int points_per_segment = std::max(1, resolution);

  int offset = 0;
  for (const int i : IndexRange(size - 1)) {
    evaluated_offsets[i] = offset;
    offset += segment_is_vector(handle_types_left, handle_types_right, i) ? 1 : points_per_segment;
  }

  evaluated_offsets.last(1) = offset;
  if (cyclic) {
    offset += last_cyclic_segment_is_vector(handle_types_left, handle_types_right) ?
                  1 :
                  points_per_segment;
  }
  else {
    offset++;
  }

  evaluated_offsets.last() = offset;
}

Insertion insert(const float3 &point_prev,
                 const float3 &handle_prev,
                 const float3 &handle_next,
                 const float3 &point_next,
                 float parameter)
{
  BLI_assert(parameter <= 1.0f && parameter >= 0.0f);
  static_assert(sizeof(Insertion) == sizeof(float3[5]));
  const float3 points[4] = {point_prev, handle_prev, handle_next, point_next};
  Insertion result;
  bld_curve_bezier_insert(ConstFloat3(points), 4, parameter, Float3(&result), 5);
  return result;
}

void set_handle_position(const float3 &position,
                         const HandleType type,
                         const HandleType type_other,
                         const float3 &new_handle,
                         float3 &handle,
                         float3 &handle_other)
{
  /* Don't bother when the handle positions are calculated automatically anyway. */
  if (ELEM(type, BEZIER_HANDLE_AUTO, BEZIER_HANDLE_VECTOR)) {
    return;
  }

  handle = new_handle;
  if (type_other == BEZIER_HANDLE_ALIGN) {
    bld_curve_bezier_aligned_handle(
        ConstFloat3(&position), 1, ConstFloat3(&handle), 1, Float3(&handle_other), 1);
  }
}

void calculate_single_aligned_handles(const IndexMask &selection,
                                      const Span<float3> positions,
                                      const Span<float3> align_with,
                                      MutableSpan<float3> align_handles)
{
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange range = IndexRange::from_begin_end_inclusive(segment[0], segment.last());
        bld_curve_bezier_align_single(segment.base_span().data(),
                                      segment.size(),
                                      data(positions.slice(range)),
                                      range.size(),
                                      data(align_with.slice(range)),
                                      range.size(),
                                      data(align_handles.slice(range)),
                                      range.size());
      },
      exec_mode::grain_size(4096));
}

void calculate_aligned_handles(const IndexMask &selection,
                               const Span<float3> positions,
                               const Span<float3> handles_left,
                               const Span<float3> handles_right,
                               MutableSpan<float3> align_handles_left,
                               MutableSpan<float3> align_handles_right)
{
  selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        /* The handles are aligned in place, since that is how this is used. */
        if (handles_left.data() != align_handles_left.data()) {
          for (const int64_t i : segment) {
            align_handles_left[i] = handles_left[i];
          }
        }
        if (handles_right.data() != align_handles_right.data()) {
          for (const int64_t i : segment) {
            align_handles_right[i] = handles_right[i];
          }
        }
        const IndexRange range = IndexRange::from_begin_end_inclusive(segment[0], segment.last());
        bld_curve_bezier_align_both(segment.base_span().data(),
                                    segment.size(),
                                    data(positions.slice(range)),
                                    range.size(),
                                    data(align_handles_left.slice(range)),
                                    range.size(),
                                    data(align_handles_right.slice(range)),
                                    range.size());
      },
      exec_mode::grain_size(4096));
}

void calculate_auto_handles(const bool cyclic,
                            const Span<int8_t> types_left,
                            const Span<int8_t> types_right,
                            const Span<float3> positions,
                            MutableSpan<float3> positions_left,
                            MutableSpan<float3> positions_right)
{
  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    bld_curve_bezier_auto_handles(cyclic,
                                  types_left.data(),
                                  types_left.size(),
                                  types_right.data(),
                                  types_right.size(),
                                  data(positions),
                                  positions.size(),
                                  range.start(),
                                  data(positions_left.slice(range)),
                                  range.size(),
                                  data(positions_right.slice(range)),
                                  range.size());
  });
}

template<typename T>
void evaluate_segment_ex(
    const T &point_0, const T &point_1, const T &point_2, const T &point_3, MutableSpan<T> result)
{
  BLI_assert(result.size() > 0);
  const float inv_len = 1.0f / float(result.size());
  const float inv_len_squared = inv_len * inv_len;
  const float inv_len_cubed = inv_len_squared * inv_len;

  const T rt1 = 3.0f * (point_1 - point_0) * inv_len;
  const T rt2 = 3.0f * (point_0 - 2.0f * point_1 + point_2) * inv_len_squared;
  const T rt3 = (point_3 - point_0 + 3.0f * (point_1 - point_2)) * inv_len_cubed;

  T q0 = point_0;
  T q1 = rt1 + rt2 + rt3;
  T q2 = 2.0f * rt2 + 6.0f * rt3;
  T q3 = 6.0f * rt3;
  for (const int i : result.index_range()) {
    result[i] = q0;
    q0 += q1;
    q1 += q2;
    q2 += q3;
  }
}
template<>
void evaluate_segment(const float3 &point_0,
                      const float3 &point_1,
                      const float3 &point_2,
                      const float3 &point_3,
                      MutableSpan<float3> result)
{
  evaluate_segment_ex<float3>(point_0, point_1, point_2, point_3, result);
}
template<>
void evaluate_segment(const float2 &point_0,
                      const float2 &point_1,
                      const float2 &point_2,
                      const float2 &point_3,
                      MutableSpan<float2> result)
{
  evaluate_segment_ex<float2>(point_0, point_1, point_2, point_3, result);
}

void calculate_evaluated_positions(const Span<float3> positions,
                                   const Span<float3> handles_left,
                                   const Span<float3> handles_right,
                                   const OffsetIndices<int> evaluated_offsets,
                                   MutableSpan<float3> evaluated_positions)
{
  BLI_assert(evaluated_offsets.total_size() == evaluated_positions.size());
  if (evaluated_offsets.total_size() == 1) {
    evaluated_positions.first() = positions.first();
    return;
  }

  /* Evaluate the first segment. */
  evaluate_segment(positions.first(),
                   handles_right.first(),
                   handles_left[1],
                   positions[1],
                   evaluated_positions.slice(evaluated_offsets[0]));

  /* Give each task fewer segments as the resolution gets larger. */
  const int grain_size = std::max<int>(evaluated_positions.size() / positions.size() * 32, 1);
  const IndexRange inner_segments = positions.index_range().drop_back(1).drop_front(1);
  threading::parallel_for(inner_segments, grain_size, [&](IndexRange range) {
    for (const int i : range) {
      const IndexRange evaluated_range = evaluated_offsets[i];
      if (evaluated_range.size() == 1) {
        evaluated_positions[evaluated_range.first()] = positions[i];
      }
      else {
        evaluate_segment(positions[i],
                         handles_right[i],
                         handles_left[i + 1],
                         positions[i + 1],
                         evaluated_positions.slice(evaluated_range));
      }
    }
  });

  /* Evaluate the final cyclic segment if necessary. */
  const IndexRange last_segment_points = evaluated_offsets[positions.index_range().last()];
  if (last_segment_points.size() == 1) {
    evaluated_positions.last() = positions.last();
  }
  else {
    evaluate_segment(positions.last(),
                     handles_right.last(),
                     handles_left.first(),
                     positions.first(),
                     evaluated_positions.slice(last_segment_points));
  }
}

template<typename T>
static inline void linear_interpolation(const T &a, const T &b, MutableSpan<T> dst)
{
  dst.first() = a;
  const float step = 1.0f / dst.size();
  for (const int i : dst.index_range().drop_front(1)) {
    dst[i] = attribute_math::mix2(i * step, a, b);
  }
}

template<typename T>
static void interpolate_to_evaluated(const Span<T> src,
                                     const OffsetIndices<int> evaluated_offsets,
                                     MutableSpan<T> dst)
{
  BLI_assert(!src.is_empty());
  BLI_assert(evaluated_offsets.total_size() == dst.size());
  if (src.size() == 1) {
    BLI_assert(dst.size() == 1);
    dst.first() = src.first();
    return;
  }

  threading::parallel_for(src.index_range(), 512, [&](const IndexRange range) {
    for (const int i : range) {
      const T &next = src[i + 1 < src.size() ? i + 1 : 0];
      linear_interpolation(src[i], next, dst.slice(evaluated_offsets[i]));
    }
  });
}

void interpolate_to_evaluated(const GSpan src,
                              const OffsetIndices<int> evaluated_offsets,
                              GMutableSpan dst)
{
  attribute_math::to_static_type(src.type(), [&]<typename T>() {
    if constexpr (!std::is_void_v<attribute_math::DefaultMixer<T>>) {
      interpolate_to_evaluated(src.typed<T>(), evaluated_offsets, dst.typed<T>());
    }
  });
}

}  // namespace blender::bke::curves::bezier
