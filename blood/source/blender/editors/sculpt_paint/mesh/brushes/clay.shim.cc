/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `clay.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"
#include "BLI_math_geom_c.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_clay_brush(const Depsgraph &depsgraph,
                   const Sculpt &sd,
                   Object &object,
                   const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  const float initial_radius = fabsf(ss.cache->initial_radius);
  const float offset = brush_plane_offset_get(brush, ss);

  /* This implementation skips a factor calculation as it currently has
   * no user-facing impact (i.e. is effectively a constant)
   * See: #123518 */
  float displace = fabsf(initial_radius * offset);

  const bool flip = ss.cache->bstrength < 0.0f;
  if (flip) {
    displace = -displace;
  }

  const float3 plane_normal = ss.cache->sculpt_normal_symm;
  const float3 modified_plane_center = ss.cache->location_symm +
                                       (plane_normal * ss.cache->scale * displace);

  float4 test_plane;
  plane_from_point_normal_v3(test_plane, modified_plane_center, plane_normal);
  BLI_ASSERT_UNIT_V3(test_plane);

  const float bstrength = fabsf(ss.cache->bstrength);
  const float4x4 mat = cube_tip_init(object, brush);
  const blender_geom_V3 normal = blood::to_blood(test_plane.xyz());
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::deform_nodes(depsgraph,
                      brush,
                      mat,
                      object,
                      node_mask,
                      [&](const blood::NodeNormals & /*normals*/, blood::LocalData &tls) {
                        bld_clay_translations(&normal,
                                              test_plane.w,
                                              bstrength,
                                              &limits,
                                              blood::to_blood(tls.positions),
                                              tls.positions.size(),
                                              tls.factors.data(),
                                              tls.factors.size(),
                                              blood::to_blood(tls.translations),
                                              tls.translations.size());
                      });
}

}  // namespace blender::ed::sculpt_paint::brushes
