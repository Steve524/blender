/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `plane.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "BLI_math_geom_c.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_plane_brush(const Depsgraph &depsgraph,
                    const Sculpt &sd,
                    Object &object,
                    const IndexMask &node_mask,
                    const float3 &plane_normal,
                    const float3 &plane_center)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  if (math::is_zero(ss.cache->grab_delta_symm)) {
    return;
  }

  float3 normal = plane_normal;
  float3 center = plane_center;

  normal = tilt_apply_to_normal(normal, *ss.cache, brush.tilt_strength_factor);

  const bool flip = ss.cache->initial_direction_flipped;
  const float offset = brush_plane_offset_get(brush, ss);
  const float displace = ss.cache->radius * offset * (flip ? -1.0f : 1.0f);
  center += normal * ss.cache->scale * displace;

  float4x4 mat;
  float4x4 mat_inv;
  calc_brush_local_mat(normal,
                       ss.cache->tip_motion_normal_symm,
                       center,
                       ss.cache->radius,
                       mat.ptr(),
                       mat_inv.ptr());
  mat_inv.y_axis() *= brush.tip_scale_x;
  mat = math::invert(mat_inv);

  float strength = ss.cache->bstrength;
  float height = brush.plane_height;
  float depth = brush.plane_depth;

  if (flip) {
    switch (brush.plane_inversion_mode) {
      case BRUSH_PLANE_INVERT_DISPLACEMENT: {
        strength *= -1.0f;
        break;
      }
      case BRUSH_PLANE_SWAP_HEIGHT_AND_DEPTH: {
        std::swap(height, depth);
        break;
      }
    }
  }

  blender_sculpt_plane_Settings settings = {};
  settings.normal = blood::to_blood(normal);
  settings.strength = strength;
  settings.height = height;
  settings.depth = depth;
  const blender_sculpt_Falloff falloff = blood::falloff_get(*ss.cache, brush, mat);
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);

  const auto calc_node =
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        const MutableSpan<float3> positions = tls.positions;
        const MutableSpan<float> factors = tls.factors;
        filter_region_clip_factors(ss, positions, factors);
        tls.local_positions.resize(positions.size());
        tls.distances.resize(positions.size());
        bld_plane_factors(&falloff,
                          height,
                          depth,
                          blood::to_blood(positions),
                          positions.size(),
                          blood::to_blood(normals.normals),
                          normals.normals.size(),
                          blood::to_blood(normals.verts),
                          normals.verts.size(),
                          blood::to_blood(tls.local_positions),
                          positions.size(),
                          factors.data(),
                          factors.size(),
                          tls.distances.data(),
                          tls.distances.size());
        blood::apply_custom_curve(brush, 1.0f, tls.distances, factors);
        blood::automask_node(depsgraph, object, node, factors);
        calc_brush_texture_factors(PaintMode::Sculpt, ss, brush, positions, factors);
        bld_plane_translations(&settings,
                               ss.cache->radius,
                               &limits,
                               blood::to_blood(positions),
                               positions.size(),
                               blood::to_blood(tls.local_positions),
                               positions.size(),
                               factors.data(),
                               factors.size(),
                               blood::to_blood(tls.translations),
                               tls.translations.size());
      };
  blood::foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const blood::NodeNormals &normals,
          const MeshAttributeData & /*attribute_data*/,
          blood::LocalData &tls) { calc_node(node, normals, tls); },
      calc_node,
      calc_node);
}

namespace plane {
CursorSampleResult calc_node_mask(const Depsgraph &depsgraph,
                                  Object &ob,
                                  const Brush &brush,
                                  IndexMaskMemory &memory)
{
  const SculptSession &ss = *ob.runtime->sculpt_session;
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(ob);

  const bool use_original = !ss.cache->accum;
  const IndexMask initial_node_mask = gather_nodes(pbvh,
                                                   eBrushFalloffShape(brush.falloff_shape),
                                                   use_original,
                                                   ss.cache->location_symm,
                                                   ss.cache->radius,
                                                   ss.cache->view_normal_symm,
                                                   memory);

  float3 plane_center;
  float3 plane_normal;
  calc_brush_plane(depsgraph, brush, ob, initial_node_mask, plane_normal, plane_center);

  if (math::is_zero(ss.cache->grab_delta_symm) || math::is_zero(plane_normal)) {
    /* The brush local matrix is degenerate: return an empty index mask. */
    return {IndexMask(), plane_center, plane_normal};
  }

  /* The tip normal is the plane normal under spherical falloff, but when under projected
   * falloff, it is the view normal. */
  const float3 tip_normal = brush.falloff_shape == PAINT_FALLOFF_SHAPE_TUBE ?
                                ss.cache->view_normal_symm :
                                plane_normal;

  float4x4 brush_local_mat;
  float4x4 brush_local_mat_inv;
  calc_brush_local_mat(tip_normal,
                       ss.cache->tip_motion_normal_symm,
                       plane_center,
                       ss.cache->radius,
                       brush_local_mat.ptr(),
                       brush_local_mat_inv.ptr());
  brush_local_mat_inv.y_axis() *= brush.tip_scale_x;
  brush_local_mat = math::invert(brush_local_mat_inv);

  /* Recompute the node mask using the center of the brush plane as the center.
   *
   * The indices of the nodes in `cursor_node_mask` have been calculated based on the cursor
   * location. However, for the Plane brush, its effective center often deviates from the cursor
   * location. Calculating the affected nodes using the cursor location as the center can lead to
   * issues (see, for example, #123768). */
  const bool has_cube_tip = BKE_brush_has_cube_tip(&brush, PaintMode::Sculpt);
  IndexMask plane_mask;
  switch (brush.falloff_shape) {
    case PAINT_FALLOFF_SHAPE_SPHERE: {
      plane_mask = bke::pbvh::search_nodes(pbvh, memory, [&](const bke::pbvh::Node &node) {
        if (node_fully_masked_or_hidden(node)) {
          return false;
        }
        if (has_cube_tip) {
          return node_in_box(brush_local_mat, node.bounds());
        }
        return node_in_sphere(node, plane_center, ss.cache->radius, false);
      });
      break;
    }

    case PAINT_FALLOFF_SHAPE_TUBE: {
      const DistRayAABB_Precalc ray_dist_precalc = dist_squared_ray_to_aabb_v3_precalc(
          plane_center, ss.cache->view_normal_symm);
      plane_mask = bke::pbvh::search_nodes(pbvh, memory, [&](const bke::pbvh::Node &node) {
        if (node_fully_masked_or_hidden(node)) {
          return false;
        }
        if (has_cube_tip) {
          return node_in_box(
              brush_local_mat, node.bounds(), float3(0.0f), float3(1.0f, 1.0f, 1.0f), false);
        }
        return node_in_cylinder(ray_dist_precalc, node, ss.cache->radius, false);
      });
      break;
    }
  }

  return {plane_mask, plane_center, plane_normal};
}
}  // namespace plane
}  // namespace blender::ed::sculpt_paint::brushes
