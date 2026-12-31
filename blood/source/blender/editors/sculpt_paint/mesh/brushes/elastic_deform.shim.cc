/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `elastic_deform.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_elastic_deform_brush(const Depsgraph &depsgraph,
                             const Sculpt &sd,
                             Object &object,
                             const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const float strength = ss.cache->bstrength;

  const float3 grab_delta = grab_delta_get(brush, *ss.cache);

  float dir;
  if (ss.cache->mouse[0] > ss.cache->initial_mouse[0]) {
    dir = 1.0f;
  }
  else {
    dir = -1.0f;
  }

  if (brush.elastic_deform_type == BRUSH_ELASTIC_DEFORM_TWIST) {
    int symm = ss.cache->mirror_symmetry_pass;
    if (ELEM(symm, 1, 2, 4, 7)) {
      dir = -dir;
    }
  }

  KelvinletParams params;
  float force = math::length(grab_delta) * dir * strength;
  BKE_kelvinlet_init_params(
      &params, ss.cache->radius, force, 1.0f, brush.elastic_deform_volume_preservation);

  blender_sculpt_elastic_deform_Settings settings = {};
  settings.params = blood::to_blood(params);
  settings.kind = brush.elastic_deform_type;
  settings.location = blood::to_blood(ss.cache->location_symm);
  settings.offset = blood::to_blood(grab_delta);
  settings.normal = blood::to_blood(ss.cache->sculpt_normal_symm);
  settings.strength = strength * 20.0f;
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::foreach_node_with_original(depsgraph,
                                    object,
                                    node_mask,
                                    [&](auto &node,
                                        const Span<float3> positions,
                                        const Span<float3> orig_positions,
                                        const Span<float3> /*orig_normals*/,
                                        blood::LocalData &tls) {
                                      filter_region_clip_factors(ss, orig_positions, tls.factors);
                                      blood::automask_node(depsgraph, object, node, tls.factors);
                                      bld_elastic_deform_translations(
                                          &settings,
                                          &limits,
                                          blood::to_blood(positions),
                                          positions.size(),
                                          blood::to_blood(orig_positions),
                                          orig_positions.size(),
                                          tls.factors.data(),
                                          tls.factors.size(),
                                          blood::to_blood(tls.translations),
                                          tls.translations.size());
                                    });
}

}  // namespace blender::ed::sculpt_paint::brushes
