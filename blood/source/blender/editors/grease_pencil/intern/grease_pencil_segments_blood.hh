/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* The types that `grease_pencil_segments_geom.blood` shares with C++. */

#pragma once

#include <cstddef>

#include "BLI_bounds_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

#include "blender_blood.h"

#include "../../../../../../source/blender/editors/grease_pencil/intern/grease_pencil_segments_intern.hh"

namespace blender::ed::greasepencil::segment {

using BloodSegment = blender_gp_segments_Segment;
using BloodCrossing = blender_gp_segments_Crossing;
using BloodBox = blender_gp_segments_Box;
using BloodPoint = blender_geom_V2;

static_assert(sizeof(BloodSegment) == sizeof(Segment));
static_assert(offsetof(BloodSegment, src_points) == offsetof(Segment, src_points));
static_assert(offsetof(BloodSegment, points) == offsetof(Segment, points));
static_assert(offsetof(BloodSegment, full_wrap_loop) == offsetof(Segment, full_wrap_loop));
static_assert(offsetof(BloodSegment, factor) == offsetof(Segment, intersection_factor));
static_assert(offsetof(BloodSegment, crossing) == offsetof(Segment, intersection_index));
static_assert(sizeof(BloodCrossing) == sizeof(IntersectionPoint));
static_assert(offsetof(BloodCrossing, factor_i) == offsetof(IntersectionPoint, factor_i));
static_assert(offsetof(BloodCrossing, curve_i) == offsetof(IntersectionPoint, curve_i));
static_assert(offsetof(BloodCrossing, segment_i) == offsetof(IntersectionPoint, segment_index_i));
static_assert(offsetof(BloodCrossing, segment_j) == offsetof(IntersectionPoint, segment_index_j));

template<typename BloodT, typename T> inline const BloodT *blood_cast(const Span<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<const BloodT *>(span.data());
}

template<typename BloodT, typename T> inline BloodT *blood_cast(const MutableSpan<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<BloodT *>(span.data());
}

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_CAST_SPAN(type, span) \
  blender::ed::greasepencil::segment::blood_cast<type>(span), size_t((span).size())
#define BLOOD_POINTS(span) BLOOD_CAST_SPAN(blender_geom_V2, span)
#define BLOOD_BOXES(span) BLOOD_CAST_SPAN(blender_gp_segments_Box, span)
#define BLOOD_SEGMENTS(span) BLOOD_CAST_SPAN(blender_gp_segments_Segment, span)
#define BLOOD_CROSSINGS(span) BLOOD_CAST_SPAN(blender_gp_segments_Crossing, span)

/** Fills `order` with the indices of the sorted parameters. */
void sort_parameters(const float *parameters, size_t num, int32_t *order, size_t order_num);

}  // namespace blender::ed::greasepencil::segment
