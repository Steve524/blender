/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `rotate.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_rotate_brush(const Depsgraph &depsgraph,
                     const Sculpt &sd,
                     Object &object,
                     const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  constexpr std::array<int, 8> flip{1, -1, -1, 1, -1, 1, 1, -1};
  const float angle = ss.cache->vertex_rotation * flip[ss.cache->mirror_symmetry_pass];

  const blender_geom_V3 axis = blood::to_blood(ss.cache->sculpt_normal_symm);
  const blender_geom_V3 center = blood::to_blood(ss.cache->location_symm);
  /* This brush never has a square tip. */
  blender_sculpt_Falloff falloff = blood::falloff_get(*ss.cache, brush, float4x4::identity());
  falloff.use_square_tip = false;
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::deform_nodes_from_original(depsgraph,
                                    brush,
                                    falloff,
                                    object,
                                    node_mask,
                                    [&](const Span<float3> positions,
                                        const Span<float3> orig_positions,
                                        const Span<float3> /*orig_normals*/,
                                        blood::LocalData &tls) {
                                      bld_rotate_translations(&axis,
                                                              &center,
                                                              angle,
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
