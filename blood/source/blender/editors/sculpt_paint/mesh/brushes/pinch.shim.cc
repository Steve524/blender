/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `pinch.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_pinch_brush(const Depsgraph &depsgraph,
                    const Sculpt &sd,
                    Object &object,
                    const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  /* delay the first daub because grab delta is not setup */
  if (stroke_is_first_brush_step_of_symmetry_pass(*ss.cache)) {
    return;
  }

  if (math::is_zero(ss.cache->grab_delta_symm)) {
    return;
  }

  const float3 plane_normal = ss.cache->sculpt_normal_symm;

  /* Initialize `mat`. */
  float4x4 mat = float4x4::identity();
  mat.x_axis() = math::cross(plane_normal, ss.cache->grab_delta_symm);
  mat.y_axis() = math::cross(plane_normal, mat.x_axis());
  mat.z_axis() = plane_normal;
  mat.location() = ss.cache->location_symm;
  mat = math::normalize(mat);

  const std::array<float3, 2> stroke_xz{math::normalize(mat.x_axis()),
                                        math::normalize(mat.z_axis())};

  const float4x4 local_mat = cube_tip_init(object, brush);

  blender_sculpt_pinch_Settings settings = {};
  settings.location = blood::to_blood(ss.cache->location_symm);
  settings.view_normal = blood::to_blood(ss.cache->view_normal_symm);
  settings.stroke_x = blood::to_blood(stroke_xz[0]);
  settings.stroke_z = blood::to_blood(stroke_xz[1]);
  settings.strength = ss.cache->bstrength;
  settings.use_tube = brush.falloff_shape == PAINT_FALLOFF_SHAPE_TUBE;
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::deform_nodes(depsgraph,
                      brush,
                      local_mat,
                      object,
                      node_mask,
                      [&](const blood::NodeNormals & /*normals*/, blood::LocalData &tls) {
                        bld_pinch_translations(&settings,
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
