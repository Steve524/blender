/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `clay_strips.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include <numbers>

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_clay_strips_brush(const Depsgraph &depsgraph,
                          const Sculpt &sd,
                          Object &object,
                          const IndexMask &node_mask,
                          const float3 &plane_normal,
                          const float3 &plane_center)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const bool flip = (ss.cache->bstrength < 0.0f);

  /* Note: This return has to happen *after* the call to calc_brush_plane for now, as
   * the method is not idempotent and sets variables inside the stroke cache. */
  if (math::is_zero(ss.cache->grab_delta_symm)) {
    return;
  }

  const float3 &tip_normal = eBrushFalloffShape(brush.falloff_shape) ==
                                     PAINT_FALLOFF_SHAPE_SPHERE ?
                                 plane_normal :
                                 ss.cache->view_normal_symm;
  const float4x4 mat = clay_strips::calc_local_matrix(
      brush, *ss.cache, tip_normal, plane_center, flip);

  const float3 offset = plane_normal * ss.cache->bstrength * ss.cache->radius;

  const blender_sculpt_Falloff falloff = blood::falloff_get(*ss.cache, brush, mat);
  const blender_geom_V3 offset_blood = blood::to_blood(offset);
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);
  blood::foreach_node_current(
      depsgraph,
      object,
      node_mask,
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        filter_region_clip_factors(ss, tls.positions, tls.factors);
        tls.distances.resize(tls.factors.size());
        bld_clay_strips_factors(&falloff,
                                brush.plane_offset,
                                (brush.flag & BRUSH_PLANE_TRIM) != 0,
                                brush.plane_trim,
                                blood::to_blood(tls.positions),
                                tls.positions.size(),
                                blood::to_blood(normals.normals),
                                normals.normals.size(),
                                blood::to_blood(normals.verts),
                                normals.verts.size(),
                                tls.factors.data(),
                                tls.factors.size(),
                                tls.distances.data(),
                                tls.distances.size());
        blood::apply_custom_curve(brush, 1.0f, tls.distances, tls.factors);
        blood::automask_node(depsgraph, object, node, tls.factors);
        calc_brush_texture_factors(PaintMode::Sculpt, ss, brush, tls.positions, tls.factors);
        bld_clay_strips_translations(&offset_blood,
                                     &limits,
                                     blood::to_blood(tls.positions),
                                     tls.positions.size(),
                                     tls.factors.data(),
                                     tls.factors.size(),
                                     blood::to_blood(tls.translations),
                                     tls.translations.size());
      });
}

namespace clay_strips {

float4x4 calc_local_matrix(const Brush &brush,
                           const StrokeCache &cache,
                           const float3 &tip_normal,
                           const float3 &plane_center,
                           const bool flip)
{
  /* TODO: the current calculations always behave as if Rake is enabled. Use similar logic to
   * calc_brush_local_mat in sculpt.cc to fix the issue. */

  float4x4 mat = float4x4::identity();
  mat.x_axis() = math::cross(tip_normal, cache.grab_delta_symm);
  mat.y_axis() = math::cross(tip_normal, mat.x_axis());
  mat.z_axis() = tip_normal;

  /* Flip the z-axis so that the vertices below the plane have positive z-coordinates. When the
   * brush is inverted, the affected z-coordinates are already positive. */
  if (!flip) {
    mat.z_axis() *= -1.0f;
  }

  mat.location() = plane_center;
  mat = math::normalize(mat);

  /* Scale brush local space matrix. */
  const float4x4 scale = math::from_scale<float4x4>(float3(cache.radius));
  float4x4 tmat = mat * scale;
  tmat.y_axis() *= brush.tip_scale_x;
  mat = math::invert(tmat);
  return mat;
}

CursorSampleResult calc_node_mask(const Depsgraph &depsgraph,
                                  Object &object,
                                  const Brush &brush,
                                  IndexMaskMemory &memory)
{
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const SculptSession &ss = *object.runtime->sculpt_session;

  const eBrushFalloffShape falloff_shape = eBrushFalloffShape(brush.falloff_shape);

  const bool flip = (ss.cache->bstrength < 0.0f);
  const float displace = ss.cache->radius * brush_plane_offset_get(brush, ss) *
                         (flip ? -1.0f : 1.0f);

  /* TODO: Test to see if the sqrt2 extra factor can be removed */
  const float initial_radius = ss.cache->radius * std::numbers::sqrt2;

  const bool use_original = !ss.cache->accum;
  const IndexMask initial_node_mask = gather_nodes(pbvh,
                                                   falloff_shape,
                                                   use_original,
                                                   ss.cache->location_symm,
                                                   initial_radius,
                                                   ss.cache->view_normal_symm,
                                                   memory);

  float3 plane_center;
  float3 plane_normal;
  calc_brush_plane(depsgraph, brush, object, initial_node_mask, plane_normal, plane_center);
  plane_normal = tilt_apply_to_normal(plane_normal, *ss.cache, brush.tilt_strength_factor);
  plane_center += plane_normal * ss.cache->scale * displace;

  if (math::is_zero(ss.cache->grab_delta_symm) || math::is_zero(plane_normal)) {
    /* The brush local matrix is degenerate: return an empty index mask. */
    return {IndexMask(), plane_center, plane_normal};
  }

  switch (falloff_shape) {
    case PAINT_FALLOFF_SHAPE_SPHERE: {
      const float4x4 mat = calc_local_matrix(brush, *ss.cache, plane_normal, plane_center, flip);
      const IndexMask plane_mask = bke::pbvh::search_nodes(
          pbvh, memory, [&](const bke::pbvh::Node &node) {
            if (node_fully_masked_or_hidden(node)) {
              return false;
            }
            return node_in_box_positive_z(mat, node.bounds());
          });
      return {plane_mask, plane_center, plane_normal};
    }

    case PAINT_FALLOFF_SHAPE_TUBE: {
      const float4x4 mat = calc_local_matrix(
          brush, *ss.cache, ss.cache->view_normal_symm, plane_center, flip);
      const IndexMask plane_mask = bke::pbvh::search_nodes(
          pbvh, memory, [&](const bke::pbvh::Node &node) {
            if (node_fully_masked_or_hidden(node)) {
              return false;
            }
            return node_in_box(mat, node.bounds(), float3(0.0f), float3(1.0f, 1.0f, 1.0f), false);
          });
      return {plane_mask, plane_center, plane_normal};
    }
  }

  BLI_assert_unreachable();
  return {};
}
}  // namespace clay_strips

}  // namespace blender::ed::sculpt_paint::brushes
