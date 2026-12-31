/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `inflate.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_inflate_brush(const Depsgraph &depsgraph,
                      const Sculpt &sd,
                      Object &object,
                      const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  const float3 scale = ss.cache->scale * ss.cache->radius * ss.cache->bstrength;
  const float4x4 mat = cube_tip_init(object, brush);

  const blender_geom_V3 scale_blood = blood::to_blood(scale);
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::deform_nodes(depsgraph,
                      brush,
                      mat,
                      object,
                      node_mask,
                      [&](const blood::NodeNormals &normals, blood::LocalData &tls) {
                        bld_inflate_translations(&scale_blood,
                                                 &limits,
                                                 blood::to_blood(tls.positions),
                                                 tls.positions.size(),
                                                 blood::to_blood(normals.normals),
                                                 normals.normals.size(),
                                                 blood::to_blood(normals.verts),
                                                 normals.verts.size(),
                                                 tls.factors.data(),
                                                 tls.factors.size(),
                                                 blood::to_blood(tls.translations),
                                                 tls.translations.size());
                      });
}

}  // namespace blender::ed::sculpt_paint::brushes
