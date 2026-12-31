/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Types for the shims of the mesh extractors. */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"

#include "blender_blood.h"

namespace blender::draw {

inline const blender_geom_V3 *to_blood(const Span<float3> span)
{
  return reinterpret_cast<const blender_geom_V3 *>(span.data());
}
inline const blender_geom_V2 *to_blood(const Span<float2> span)
{
  return reinterpret_cast<const blender_geom_V2 *>(span.data());
}
inline const uint8_t *to_blood(const Span<bool> span)
{
  return reinterpret_cast<const uint8_t *>(span.data());
}

/** The offsets of some of the faces, with the end of the last one. */
inline Span<int> offsets_slice(const OffsetIndices<int> faces, const IndexRange range)
{
  return faces.data().slice(range.start(), range.size() + 1);
}

/** Part of an array with a value for each element. Attributes that don't exist stay empty. */
template<typename T> inline Span<T> optional_slice(const Span<T> span, const IndexRange range)
{
  return span.is_empty() ? span : span.slice(range);
}

}  // namespace blender::draw
