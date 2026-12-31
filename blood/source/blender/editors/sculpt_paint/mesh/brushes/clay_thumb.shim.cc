/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `clay_thumb.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include <numeric>

#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_clay_thumb_brush(const Depsgraph &depsgraph,
                         const Sculpt &sd,
                         Object &object,
                         const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const float3 &location = ss.cache->location_symm;

  const float3 plane_normal = ss.cache->sculpt_normal_symm;
  float3 normal = plane_normal;
  /* Ignore brush settings and recalculate the area normal. */
  if (brush.sculpt_plane != SCULPT_DISP_DIR_AREA || (brush.flag & BRUSH_ORIGINAL_NORMAL)) {
    normal = sample_plane_normal(depsgraph, brush, object, node_mask).value_or(float3(0));
  }

  /* Delay the first daub because grab delta is not setup. */
  if (stroke_is_first_brush_step_of_symmetry_pass(*ss.cache)) {
    ss.cache->clay_thumb_brush.front_angle = 0.0f;
    return;
  }

  /* Simulate the clay accumulation by increasing the plane angle as more samples are added to the
   * stroke. */
  if (stroke_is_main_symmetry_pass(*ss.cache)) {
    ss.cache->clay_thumb_brush.front_angle += 0.8f;
    ss.cache->clay_thumb_brush.front_angle = std::clamp(
        ss.cache->clay_thumb_brush.front_angle, 0.0f, 60.0f);
  }

  if (math::is_zero(ss.cache->grab_delta_symm)) {
    return;
  }

  /* Initialize brush local-space matrix. */
  float4x4 mat = float4x4::identity();
  mat.x_axis() = math::cross(normal, ss.cache->grab_delta_symm);
  mat.y_axis() = math::cross(normal, mat.x_axis());
  mat.z_axis() = normal;
  mat.location() = ss.cache->location_symm;
  /* NOTE: #math::normalize behaves differently for some reason. */
  normalize_m4(mat.ptr());

  /* Scale brush local space matrix. */
  float4x4 scale = math::from_scale<float4x4>(float3(ss.cache->radius));
  const float4x4 tmat = mat * scale;

  float3 normal_tilt;
  rotate_v3_v3v3fl(
      normal_tilt, plane_normal, tmat.x_axis(), DEG2RADF(-ss.cache->clay_thumb_brush.front_angle));

  /* Tilted plane (front part of the brush). */
  float4 plane_tilt;
  plane_from_point_normal_v3(plane_tilt, location, normal_tilt);

  const float clay_strength = ss.cache->bstrength * clay_thumb_get_stabilized_pressure(*ss.cache);
  /* This brush never has a square tip. */
  blender_sculpt_Falloff falloff = blood::falloff_get(*ss.cache, brush, float4x4::identity());
  falloff.use_square_tip = false;
  const blender_geom_V3 plane = blood::to_blood(plane_tilt.xyz());
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::foreach_node_current(
      depsgraph,
      object,
      node_mask,
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        blood::calc_factors(
            depsgraph, object, brush, falloff, tls.positions, tls.positions, normals, node, tls);
        bld_clay_thumb_translations(&plane,
                                    plane_tilt.w,
                                    clay_strength,
                                    &limits,
                                    blood::to_blood(tls.positions),
                                    tls.positions.size(),
                                    tls.factors.data(),
                                    tls.factors.size(),
                                    blood::to_blood(tls.translations),
                                    tls.translations.size());
      });
}

float clay_thumb_get_stabilized_pressure(const StrokeCache &cache)
{
  const float pressure_sum = std::accumulate(cache.clay_thumb_brush.pressure_stabilizer.begin(),
                                             cache.clay_thumb_brush.pressure_stabilizer.end(),
                                             0.0f);
  return pressure_sum / cache.clay_thumb_brush.pressure_stabilizer.size();
}

}  // namespace blender::ed::sculpt_paint::brushes
