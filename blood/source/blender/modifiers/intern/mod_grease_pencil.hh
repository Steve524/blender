/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* What the shims of the Grease Pencil modifiers share, see `mod_grease_pencil.blood`. */

#include "BLI_array_utils.hh"
#include "BLI_color_types.hh"
#include "BLI_index_mask.hh"
#include "BLI_task.hh"
#include "BLI_virtual_array.hh"

#include "DNA_modifier_types.h"

#include "mod_shim.hh"

namespace blender {

static_assert(sizeof(blender_mod_grease_pencil_Color) == sizeof(ColorGeometry4f));

inline blender_mod_grease_pencil_Color *blood_colors(ColorGeometry4f *v)
{
  return reinterpret_cast<blender_mod_grease_pencil_Color *>(v);
}

template<typename T> Array<T> blood_values(const VArray<T> &varray)
{
  Array<T> values(varray.size());
  array_utils::copy(varray, values.as_mutable_span());
  return values;
}

/** Calls the function with the indices of some strokes, on several threads. */
template<typename Fn>
void blood_foreach_strokes(const IndexMask &mask, const int64_t grain_size, const Fn &fn)
{
  Array<int> strokes(mask.size());
  mask.to_indices(strokes.as_mutable_span());
  threading::parallel_for(strokes.index_range(), grain_size, [&](const IndexRange range) {
    fn(strokes.as_span().slice(range));
  });
}

inline blender_mod_grease_pencil_Influence blood_influence(
    const GreasePencilModifierInfluenceData &data)
{
  blender_mod_grease_pencil_Influence r = {};
  if (data.flag & GREASE_PENCIL_INFLUENCE_USE_CUSTOM_CURVE) {
    r.curve_fn = uint64_t(evaluate_falloff_curve);
    r.curve = uint64_t(data.custom_curve);
  }
  return r;
}

}  // namespace blender

#define BLOOD_COLORS(span) blood_colors((span).data()), size_t((span).size())
