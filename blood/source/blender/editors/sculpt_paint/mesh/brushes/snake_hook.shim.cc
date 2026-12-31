/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `snake_hook.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_snake_hook_brush(const Depsgraph &depsgraph,
                         const Sculpt &sd,
                         Object &object,
                         const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  BLI_assert(ss.cache->bstrength >= 0.0f);

  const float3 grab_delta = grab_delta_get(brush, *ss.cache);

  const StrokeCache &cache = *ss.cache;
  const bool do_elastic = brush.snake_hook_deform_type == BRUSH_SNAKE_HOOK_DEFORM_ELASTIC;

  blender_sculpt_snake_hook_Settings settings = {};
  settings.location = blood::to_blood(cache.location_symm);
  settings.view_normal = blood::to_blood(cache.view_normal);
  settings.grab_delta = blood::to_blood(grab_delta);
  settings.radius = cache.radius;
  settings.pinch_factor = brush.crease_pinch_factor;
  settings.use_tube = brush.falloff_shape == PAINT_FALLOFF_SHAPE_TUBE;
  if (cache.rake_rotation_symm) {
    settings.use_rake = true;
    settings.rake_axis = blood::to_blood(
        math::normalize(cache.rake_rotation_symm->imaginary_part()));
    settings.rake_half_angle = math::safe_acos(cache.rake_rotation_symm->w);
  }
  KelvinletParams params;
  BKE_kelvinlet_init_params(&params, cache.radius, cache.bstrength, 1.0f, 0.4f);
  const blender_kelvinlet_Params params_blood = blood::to_blood(params);
  /* This brush never has a square tip. */
  blender_sculpt_Falloff falloff = blood::falloff_get(cache, brush, float4x4::identity());
  falloff.use_square_tip = false;
  const blender_sculpt_Limits limits = blood::limits_get(sd, cache);

  blood::foreach_node_current(
      depsgraph,
      object,
      node_mask,
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        /* Elastic deformation only uses the mask at the end. */
        if (do_elastic) {
          tls.masks = tls.factors;
          tls.factors.fill(1.0f);
        }
        else {
          blood::calc_factors(
              depsgraph, object, brush, falloff, tls.positions, tls.positions, normals, node, tls);
          scale_factors(tls.factors, cache.bstrength);
        }
        bld_snake_hook_translations(&settings,
                                    blood::to_blood(tls.positions),
                                    tls.positions.size(),
                                    tls.factors.data(),
                                    tls.factors.size(),
                                    blood::to_blood(tls.translations),
                                    tls.translations.size());
        if (do_elastic) {
          const MutableSpan<float> factors = tls.masks;
          scale_factors(factors, cache.bstrength * 20.0f);
          blood::automask_node(depsgraph, object, node, factors);
          bld_snake_hook_elastic(&params_blood,
                                 &settings.location,
                                 blood::to_blood(tls.positions),
                                 tls.positions.size(),
                                 factors.data(),
                                 factors.size(),
                                 blood::to_blood(tls.translations),
                                 tls.translations.size());
        }
        bld_snake_hook_limit(&limits,
                             blood::to_blood(tls.positions),
                             tls.positions.size(),
                             blood::to_blood(tls.translations),
                             tls.translations.size());
      });
}

}  // namespace blender::ed::sculpt_paint::brushes
