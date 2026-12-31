/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `crease.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

static void do_crease_or_blob_brush(const Depsgraph &depsgraph,
                                    const Sculpt &sd,
                                    const bool invert_strength,
                                    Object &object,
                                    const IndexMask &node_mask)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  const StrokeCache &cache = *ss.cache;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  /* Offset with as much as possible factored in already. */
  const float3 offset = cache.sculpt_normal_symm * cache.scale * cache.radius * cache.bstrength;

  /* We divide out the squared alpha and multiply by the squared crease
   * to give us the pinch strength. */
  float crease_correction = brush.crease_pinch_factor * brush.crease_pinch_factor;
  float brush_alpha = BKE_brush_alpha_get(&sd.paint, &brush);
  if (brush_alpha > 0.0f) {
    crease_correction /= brush_alpha * brush_alpha;
  }

  /* We always want crease to pinch or blob to relax even when draw is negative. */
  const float strength = std::abs(cache.bstrength) * crease_correction *
                         (invert_strength ? -1.0f : 1.0f);
  const float4x4 mat = cube_tip_init(object, brush);

  blender_sculpt_crease_Settings settings = {};
  settings.location = blood::to_blood(cache.location_symm);
  settings.view_normal = blood::to_blood(cache.view_normal_symm);
  settings.normal = blood::to_blood(cache.sculpt_normal_symm);
  settings.offset = blood::to_blood(offset);
  settings.strength = strength;
  settings.use_tube = brush.falloff_shape == PAINT_FALLOFF_SHAPE_TUBE;
  const blender_sculpt_Limits limits = blood::limits_get(sd, cache);
  blood::deform_nodes(depsgraph,
                      brush,
                      mat,
                      object,
                      node_mask,
                      [&](const blood::NodeNormals & /*normals*/, blood::LocalData &tls) {
                        bld_crease_translations(&settings,
                                                &limits,
                                                blood::to_blood(tls.positions),
                                                tls.positions.size(),
                                                tls.factors.data(),
                                                tls.factors.size(),
                                                blood::to_blood(tls.translations),
                                                tls.translations.size());
                      });
}

void do_crease_brush(const Depsgraph &depsgraph,
                     const Sculpt &sd,
                     Object &object,
                     const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  do_crease_or_blob_brush(depsgraph, sd, false, object, node_mask);
}

void do_blob_brush(const Depsgraph &depsgraph,
                   const Sculpt &sd,
                   Object &object,
                   const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  do_crease_or_blob_brush(depsgraph, sd, true, object, node_mask);
}

}  // namespace blender::ed::sculpt_paint::brushes
