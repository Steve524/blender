/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Shared by the C++ sides of the curve ports: passing parts of a selection and arrays to Blood. */

#include "BLI_index_mask.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_math.hh"

#include "blender_blood.h"

namespace blender::geometry::blood {

using Float3 = float (*)[3];
using ConstFloat3 = const float (*)[3];

/* A span as the pointer and size that Blood expects. */
#define BLD_SPAN(span) (span).data(), size_t((span).size())
#define BLD_FLOAT3(span) \
  blender::geometry::blood::ConstFloat3((span).data()), size_t((span).size())
#define BLD_FLOAT3_MUT(span) blender::geometry::blood::Float3((span).data()), size_t((span).size())

/**
 * Blood checks every value of a slice of `bool` on each call, which is slow for calls that only
 * use a part of a large array. So those are passed as bytes.
 */
#define BLD_BOOLS(span) \
  reinterpret_cast<const uint8_t *>((span).data()), size_t((span).size())

/** All curves from the first to the last of a segment. */
inline IndexRange segment_bounds(const IndexMaskSegment segment)
{
  return IndexRange::from_begin_end_inclusive(segment[0], segment.last());
}

/** The points of those curves. */
inline IndexRange segment_points(const OffsetIndices<int> points_by_curve,
                                 const IndexMaskSegment segment)
{
  return points_by_curve[segment_bounds(segment)];
}

inline blender_curve_math_Part make_part(const IndexMaskSegment segment,
                                         const IndexRange dst_points)
{
  blender_curve_math_Part part = {};
  part.base = segment.offset();
  part.dst_start = dst_points.start();
  return part;
}

/**
 * The number of floats in each value, or zero for types that aren't mixed as separate floats.
 * Quaternions and matrices also consist of floats, but have their own interpolation.
 */
inline int floats_per_value(const CPPType &type)
{
  if (type.is<float>()) {
    return 1;
  }
  if (type.is<float2>()) {
    return 2;
  }
  if (type.is<float3>()) {
    return 3;
  }
  if (type.is<float4>() || type.is<ColorGeometry4f>()) {
    return 4;
  }
  return 0;
}

inline Span<float> as_floats(const GSpan span)
{
  return {static_cast<const float *>(span.data()),
          span.size() * int64_t(span.type().size / sizeof(float))};
}

inline MutableSpan<float> as_floats(GMutableSpan span)
{
  return {static_cast<float *>(span.data()),
          span.size() * int64_t(span.type().size / sizeof(float))};
}

}  // namespace blender::geometry::blood
