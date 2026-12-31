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

#include "DNA_meshdata_types.h"
#include "DNA_modifier_types.h"

#include "BKE_curves.hh"
#include "BKE_deform.hh"

#include "MOD_grease_pencil_util.hh"

#include "../../blenkernel/intern/curve_mapping.hh"
#include "mod_shim.hh"

namespace blender {

static_assert(sizeof(blender_mod_grease_pencil_Color) == sizeof(ColorGeometry4f));
static_assert(sizeof(blender_mod_grease_pencil_CurvePoint) == sizeof(CurveMapPoint));

inline blender_mod_grease_pencil_Color *blood_colors(ColorGeometry4f *v)
{
  return reinterpret_cast<blender_mod_grease_pencil_Color *>(v);
}

inline const blender_mod_grease_pencil_Color *blood_colors(const ColorGeometry4f *v)
{
  return reinterpret_cast<const blender_mod_grease_pencil_Color *>(v);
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

/** The custom curve of a modifier. Without one, the table is empty. */
struct BloodCurve {
  blender_curve_mapping_Mapping mapping = {};
  Span<CurveMapPoint> table;

  explicit BloodCurve(const GreasePencilModifierInfluenceData &data)
  {
    if (!(data.flag & GREASE_PENCIL_INFLUENCE_USE_CUSTOM_CURVE) || !data.custom_curve) {
      return;
    }
    const CurveMap &curve = data.custom_curve->cm[0];
    mapping.curves[0] = blood_curve(curve);
    mapping.extrapolates = (data.custom_curve->flag & CUMA_EXTEND_EXTRAPOLATE) != 0;
    mapping.clips = (data.custom_curve->flag & CUMA_DO_CLIP) != 0;
    mapping.clip_min = data.custom_curve->clipr.ymin;
    mapping.clip_max = data.custom_curve->clipr.ymax;
    table = Span(curve.table, CM_TABLE + 1);
  }

 private:
  static blender_curve_mapping_Curve blood_curve(const CurveMap &curve)
  {
    blender_curve_mapping_Curve r = {};
    r.range = curve.range;
    r.start = curve.mintable;
    copy_v2_v2(r.before, curve.ext_in);
    copy_v2_v2(r.after, curve.ext_out);
    copy_v2_v2(r.first, &curve.table[0].x);
    copy_v2_v2(r.last, &curve.table[CM_TABLE].x);
    return r;
  }
};

/**
 * Calls the function with the indices of some strokes. Only a few at a time, so that the copies
 * stay small.
 */
template<typename Fn>
void blood_foreach_batches(const IndexMask &mask, const int64_t grain_size, const Fn &fn)
{
  constexpr int64_t batch_size = 512;
  threading::parallel_for(mask.index_range(), grain_size, [&](const IndexRange range) {
    Array<int, 64> strokes(std::min(batch_size, range.size()));
    for (int64_t start = range.start(); start < range.one_after_last(); start += batch_size) {
      const IndexMask batch = mask.slice(
          start, std::min(batch_size, range.one_after_last() - start));
      MutableSpan<int> batch_strokes = strokes.as_mutable_span().take_front(batch.size());
      batch.to_indices(batch_strokes);
      fn(batch_strokes.as_span());
    }
  });
}

/** The same as #modifier::greasepencil::get_influence_vertex_weights, for some points at a time. */
class BloodWeights {
  Span<MDeformVert> dverts_;
  int group_ = -1;
  /** Only without `dverts_`. */
  VArray<float> varray_;

 public:
  BloodWeights(const bke::CurvesGeometry &curves, const GreasePencilModifierInfluenceData &data)
  {
    if (data.vertex_group_name[0] && !(data.flag & GREASE_PENCIL_INFLUENCE_INVERT_VERTEX_GROUP)) {
      group_ = BKE_defgroup_name_index(&curves.vertex_group_names, data.vertex_group_name);
      if (group_ != -1) {
        dverts_ = curves.deform_verts();
      }
    }
    if (dverts_.is_empty()) {
      varray_ = modifier::greasepencil::get_influence_vertex_weights(curves, data);
    }
  }

  void copy(const IndexRange points, MutableSpan<float> r_weights) const
  {
    if (dverts_.is_empty()) {
      varray_.materialize_compressed(points, r_weights);
    }
    else {
      /* Much faster than the compressed version, which has a virtual call for each weight. */
      bke::varray_for_deform_verts(dverts_.slice(points), group_).materialize(r_weights);
    }
  }
};

/**
 * The same, with the first point of the first stroke, and the weights from that point on.
 */
template<typename Fn>
void blood_foreach_strokes(const IndexMask &mask,
                           const Span<int> offsets,
                           const BloodWeights &weights,
                           const int64_t grain_size,
                           const Fn &fn)
{
  blood_foreach_batches(mask, grain_size, [&](const Span<int> strokes) {
    const IndexRange points = IndexRange::from_begin_end(offsets[strokes.first()],
                                                         offsets[strokes.last() + 1]);
    Array<float, 1024> values(points.size());
    weights.copy(points, values);
    fn(strokes, int(points.start()), values.as_span());
  });
}

}  // namespace blender

#define BLOOD_CURVE(curve) \
  &(curve).mapping, \
      reinterpret_cast<const blender_mod_grease_pencil_CurvePoint *>((curve).table.data()), \
      size_t((curve).table.size())
/* As bytes, for calls that get the flags of all strokes many times. Blood checks every `bool` of a
 * slice in each call. */
#define BLOOD_FLAGS(span) \
  reinterpret_cast<const uint8_t *>((span).data()), size_t((span).size())
#define BLOOD_COLORS(span) blood_colors((span).data()), size_t((span).size())
