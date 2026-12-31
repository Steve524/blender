/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `thumb.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_thumb_brush(const Depsgraph &depsgraph,
                    const Sculpt &sd,
                    Object &object,
                    const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  const float3 &grab_delta = ss.cache->grab_delta_symm;
  const float3 &normal = ss.cache->sculpt_normal_symm;
  const float3 offset = math::cross(math::cross(normal, grab_delta), normal) * ss.cache->bstrength;
  const blender_geom_V3 offset_blood = blood::to_blood(offset);
  const blender_sculpt_Falloff falloff = blood::falloff_get(
      *ss.cache, brush, cube_tip_init(object, brush));
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::deform_nodes_from_original(depsgraph,
                                    brush,
                                    falloff,
                                    object,
                                    node_mask,
                                    [&](const Span<float3> positions,
                                        const Span<float3> /*orig_positions*/,
                                        const Span<float3> /*orig_normals*/,
                                        blood::LocalData &tls) {
                                      bld_thumb_translations(&offset_blood,
                                                             &limits,
                                                             blood::to_blood(positions),
                                                             positions.size(),
                                                             tls.factors.data(),
                                                             tls.factors.size(),
                                                             blood::to_blood(tls.translations),
                                                             tls.translations.size());
                                    });
}

}  // namespace blender::ed::sculpt_paint::brushes
