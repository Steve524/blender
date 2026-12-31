/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_constraints.blood`: the threading, and finding where a ray hits the
 * surface. */

#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"

#include "GEO_curve_constraints.hh"

#include "BKE_bvh.hh"
#include "BKE_curves.hh"

#include "../curve_shim.hh"

namespace blender::geometry::curve_constraints {

void compute_segment_lengths(const OffsetIndices<int> points_by_curve,
                             const Span<float3> positions,
                             const IndexMask &curve_selection,
                             MutableSpan<float> r_segment_lengths)
{
  BLI_assert(r_segment_lengths.size() == points_by_curve.total_size());

  curve_selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange points = blood::segment_points(points_by_curve, segment);
        const blender_curve_math_Part part = blood::make_part(segment, points);
        bld_curve_constraints_segment_lengths(BLD_SPAN(segment.base_span()),
                                              &part,
                                              BLD_SPAN(points_by_curve.data()),
                                              BLD_FLOAT3(positions),
                                              BLD_SPAN(r_segment_lengths.slice(points)));
      },
      exec_mode::grain_size(256));
}

void solve_length_constraints(const OffsetIndices<int> points_by_curve,
                              const IndexMask &curve_selection,
                              const Span<float> segment_lenghts,
                              MutableSpan<float3> positions)
{
  BLI_assert(segment_lenghts.size() == points_by_curve.total_size());

  curve_selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange points = blood::segment_points(points_by_curve, segment);
        const blender_curve_math_Part part = blood::make_part(segment, points);
        bld_curve_constraints_solve_lengths(BLD_SPAN(segment.base_span()),
                                            &part,
                                            BLD_SPAN(points_by_curve.data()),
                                            BLD_SPAN(segment_lenghts),
                                            BLD_FLOAT3_MUT(positions.slice(points)));
      },
      exec_mode::grain_size(256));
}

void solve_length_and_collision_constraints(const OffsetIndices<int> points_by_curve,
                                            const IndexMask &curve_selection,
                                            const Span<float> segment_lengths_cu,
                                            const Span<float3> start_positions_cu,
                                            const Mesh &surface,
                                            const bke::CurvesSurfaceTransforms &transforms,
                                            MutableSpan<float3> positions_cu,
                                            const float surface_collision_distance)
{
  solve_length_constraints(points_by_curve, curve_selection, segment_lengths_cu, positions_cu);

  const bke::bvh::Tree &surface_bvh = surface.bvh_tris();

  const int max_collisions = 5;

  blender_curve_constraints_Transforms blood_transforms = {};
  static_assert(sizeof(blood_transforms.curves_to_surface) == sizeof(float4x4));
  memcpy(&blood_transforms.curves_to_surface, &transforms.curves_to_surface, sizeof(float4x4));
  memcpy(&blood_transforms.surface_to_curves, &transforms.surface_to_curves, sizeof(float4x4));
  memcpy(&blood_transforms.surface_to_curves_normal,
         &transforms.surface_to_curves_normal,
         sizeof(float4x4));
  blood_transforms.surface_distance = surface_collision_distance;

  curve_selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        Vector<blender_curve_constraints_Ray, 64> rays;
        for (const int curve_i : segment) {
          const IndexRange points = points_by_curve[curve_i];
          const Span<float3> starts_cu = start_positions_cu.slice(points);
          MutableSpan<float3> curve_positions_cu = positions_cu.slice(points);
          rays.resize(points.size());
          bld_curve_constraints_make_rays(
              &blood_transforms,
              BLD_FLOAT3(starts_cu),
              BLD_FLOAT3(curve_positions_cu),
              BLD_SPAN(rays));

          /* Sometimes not all collisions can be handled. This happens relatively rarely, but if it
           * happens it's better to just not to move the curve instead of going into the surface.
           */
          bool revert_curve = false;
          for (const int i : points.index_range().drop_front(1)) {
            blender_curve_constraints_Ray &ray = rays[i];
            int used_iterations = 0;
            for ([[maybe_unused]] const int iteration : IndexRange(max_collisions)) {
              used_iterations++;
              if (ray.skip != 0) {
                break;
              }
              /* Check if the point moved through a surface. */
              const std::optional<bke::bvh::RayHit> bvh_hit = surface_bvh.ray_intersect(
                  bke::bvh::Ray(float3(ray.origin), float3(ray.direction), ray.length));
              if (!bvh_hit) {
                break;
              }
              blender_curve_constraints_Hit hit = {};
              hit.distance = bvh_hit->distance;
              copy_v3_v3(hit.normal, bvh_hit->normal);
              if (!bld_curve_constraints_resolve_hit(&blood_transforms,
                                                     &hit,
                                                     segment_lengths_cu[points[i] - 1],
                                                     BLD_FLOAT3(starts_cu),
                                                     i,
                                                     BLD_FLOAT3_MUT(curve_positions_cu),
                                                     &ray))
              {
                break;
              }
            }
            if (used_iterations == max_collisions) {
              revert_curve = true;
              break;
            }
          }
          if (revert_curve) {
            curve_positions_cu.copy_from(starts_cu);
          }
        }
      },
      exec_mode::grain_size(64));
}

}  // namespace blender::geometry::curve_constraints
