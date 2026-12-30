/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mask_evaluate.blood`. */

#include <cstddef>

#include "MEM_guardedalloc.h"

#include "BLI_listbase.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_utildefines.hh"

#include "DNA_mask_types.h"

#include "BKE_mask.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "blender_blood.h"

namespace blender {

using BloodV2 = blender_geom_V2;
using BloodPoint = blender_mask_evaluate_Point;
static_assert(sizeof(BloodV2) == sizeof(float[2]));
static_assert(sizeof(BloodPoint) == sizeof(MaskSplinePoint));
static_assert(offsetof(BloodPoint, co) == offsetof(BezTriple, vec) + sizeof(float[3]));
static_assert(offsetof(BloodPoint, weight) == offsetof(BezTriple, weight));
static_assert(offsetof(BloodPoint, tot_uw) == offsetof(MaskSplinePoint, tot_uw));
static_assert(offsetof(BloodPoint, uw) == offsetof(MaskSplinePoint, uw));
/* `PointUW` in Blood. The header does not have it, because it only gets its address. */
static_assert(sizeof(MaskSplinePointUW) == 12);
static_assert(offsetof(MaskSplinePointUW, u) == 0);
static_assert(offsetof(MaskSplinePointUW, w) == 4);

static const BloodPoint *blood_points(const MaskSplinePoint *points)
{
  return reinterpret_cast<const BloodPoint *>(points);
}

static BloodV2 *blood_v2(float (*values)[2])
{
  return reinterpret_cast<BloodV2 *>(values);
}

static blender_mask_evaluate_Spline blood_spline(const MaskSpline *spline)
{
  blender_mask_evaluate_Spline result = {};
  result.is_cyclic = (spline->flag & MASK_SPLINE_CYCLIC) != 0;
  result.is_eased = spline->weight_interp == MASK_SPLINE_INTERP_EASE;
  return result;
}

int BKE_mask_spline_resolution(MaskSpline *spline, int width, int height)
{
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  return bld_mask_evaluate_resolution(
      blood_points(spline->points), size_t(spline->tot_point), &settings, width, height);
}

uint BKE_mask_spline_feather_resolution(MaskSpline *spline, int width, int height)
{
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  return uint(bld_mask_evaluate_feather_resolution(
      blood_points(spline->points), size_t(spline->tot_point), &settings, width, height));
}

int BKE_mask_spline_differentiate_calc_total(const MaskSpline *spline, const uint resol)
{
  if (spline->flag & MASK_SPLINE_CYCLIC) {
    return spline->tot_point * resol;
  }

  return ((spline->tot_point - 1) * resol) + 1;
}

float (*BKE_mask_spline_differentiate_with_resolution(MaskSpline *spline,
                                                      const uint resol,
                                                      uint *r_tot_diff_point))[2]
{
  const MaskSplinePoint *points_array = BKE_mask_spline_point_array(spline);
  const int tot = BKE_mask_spline_differentiate_calc_total(spline, resol);

  if (spline->tot_point <= 1) {
    /* nothing to differentiate */
    *r_tot_diff_point = 0;
    return nullptr;
  }

  /* One more, because every segment also writes its end. */
  *r_tot_diff_point = tot;
  float (*diff_points)[2] = MEM_new_array_zeroed<float[2]>(tot + 1, "mask spline vets");
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  bld_mask_evaluate_differentiate(blood_points(points_array),
                                  size_t(spline->tot_point),
                                  &settings,
                                  int(resol),
                                  blood_v2(diff_points),
                                  size_t(tot + 1));
  return diff_points;
}

float (*BKE_mask_spline_differentiate(
    MaskSpline *spline, int width, int height, uint *r_tot_diff_point))[2]
{
  int resol = BKE_mask_spline_resolution(spline, width, height);

  return BKE_mask_spline_differentiate_with_resolution(spline, resol, r_tot_diff_point);
}

void BKE_mask_spline_feather_collapse_inner_loops(MaskSpline *spline,
                                                  float (*feather_points)[2],
                                                  const uint tot_feather_point)
{
  bld_mask_evaluate_collapse_inner_loops(
      blood_v2(feather_points), tot_feather_point, (spline->flag & MASK_SPLINE_CYCLIC) != 0);
}

/** only called from #BKE_mask_spline_feather_differentiated_points_with_resolution() ! */
static float (
    *mask_spline_feather_differentiated_points(MaskSpline *spline,
                                               const uint resol,
                                               const bool do_feather_isect,
                                               decltype(bld_mask_evaluate_feather_even) &evaluate,
                                               uint *r_tot_feather_point))[2]
{
  const MaskSplinePoint *points_array = BKE_mask_spline_point_array(spline);
  const int tot = BKE_mask_spline_differentiate_calc_total(spline, resol);

  /* One more, because every segment also writes its end. */
  float (*feather)[2] = MEM_new_array_zeroed<float[2]>(tot + 1, "mask spline feather diff points");
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  evaluate(blood_points(points_array),
           size_t(spline->tot_point),
           &settings,
           int(resol),
           blood_v2(feather),
           size_t(tot + 1));

  *r_tot_feather_point = tot;

  if ((spline->flag & MASK_SPLINE_NOINTERSECT) && do_feather_isect) {
    BKE_mask_spline_feather_collapse_inner_loops(spline, feather, tot);
  }

  return feather;
}

float (
    *BKE_mask_spline_feather_differentiated_points_with_resolution(MaskSpline *spline,
                                                                   const uint resol,
                                                                   const bool do_feather_isect,
                                                                   uint *r_tot_feather_point))[2]
{
  switch (spline->offset_mode) {
    case MASK_SPLINE_OFFSET_EVEN:
      return mask_spline_feather_differentiated_points(
          spline, resol, do_feather_isect, bld_mask_evaluate_feather_even, r_tot_feather_point);
    case MASK_SPLINE_OFFSET_SMOOTH:
    default:
      if (spline->tot_point <= 1) {
        /* nothing to differentiate */
        *r_tot_feather_point = 0;
        return nullptr;
      }
      return mask_spline_feather_differentiated_points(
          spline, resol, do_feather_isect, bld_mask_evaluate_feather_smooth, r_tot_feather_point);
  }
}

float (*BKE_mask_spline_feather_points(MaskSpline *spline, int *r_tot_feather_point))[2]
{
  const MaskSplinePoint *points_array = BKE_mask_spline_point_array(spline);

  int tot = 0;
  for (int i = 0; i < spline->tot_point; i++) {
    tot += points_array[i].tot_uw + 1;
  }

  float (*feather)[2] = MEM_new_array_zeroed<float[2]>(tot, "mask spline feather points");
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  bld_mask_evaluate_feather_points(blood_points(points_array),
                                   size_t(spline->tot_point),
                                   &settings,
                                   blood_v2(feather),
                                   size_t(tot));

  *r_tot_feather_point = tot;

  return feather;
}

float *BKE_mask_point_segment_feather_diff(
    MaskSpline *spline, MaskSplinePoint *point, int width, int height, uint *r_tot_feather_point)
{
  const MaskSplinePoint *points_array = BKE_mask_spline_point_array_from_point(spline, point);
  const uint resol = BKE_mask_spline_feather_resolution(spline, width, height);

  float *feather = MEM_new_array_zeroed<float>(2 * resol, "mask point spline feather diff points");
  const blender_mask_evaluate_Spline settings = blood_spline(spline);
  bld_mask_evaluate_segment_feather(blood_points(points_array),
                                    size_t(spline->tot_point),
                                    &settings,
                                    size_t(point - points_array),
                                    reinterpret_cast<BloodV2 *>(feather),
                                    resol);

  *r_tot_feather_point = resol;

  return feather;
}

float *BKE_mask_point_segment_diff(
    MaskSpline *spline, MaskSplinePoint *point, int width, int height, uint *r_tot_diff_point)
{
  MaskSplinePoint *points_array = BKE_mask_spline_point_array_from_point(spline, point);
  const int resol = BKE_mask_spline_resolution(spline, width, height);

  /* The curve is the first member of a point. */
  static_assert(offsetof(MaskSplinePoint, bezt) == 0);
  const BezTriple *bezt_next = BKE_mask_spline_point_next_bezt(spline, points_array, point);

  if (!bezt_next) {
    return nullptr;
  }

  *r_tot_diff_point = resol + 1;
  float *diff_points = MEM_new_array_zeroed<float>(2 * (resol + 1), "mask segment vets");
  bld_mask_evaluate_segment(blood_points(point),
                            reinterpret_cast<const BloodPoint *>(bezt_next),
                            reinterpret_cast<BloodV2 *>(diff_points),
                            size_t(resol + 1));

  return diff_points;
}

static void mask_evaluate_apply_point_parent(MaskSplinePoint *point, float ctime)
{
  float parent_matrix[3][3];
  BKE_mask_point_parent_matrix_get(point, ctime, parent_matrix);
  mul_m3_v2(parent_matrix, point->bezt.vec[0]);
  mul_m3_v2(parent_matrix, point->bezt.vec[1]);
  mul_m3_v2(parent_matrix, point->bezt.vec[2]);
}

void BKE_mask_layer_evaluate_animation(MaskLayer *masklay, const float ctime)
{
  /* animation if available */
  MaskLayerShape *masklay_shape_a;
  MaskLayerShape *masklay_shape_b;
  int found = BKE_mask_layer_shape_find_frame_range(
      masklay, ctime, &masklay_shape_a, &masklay_shape_b);
  if (found) {
    if (found == 1) {
#if 0
      printf("%s: exact %d %d (%d)\n",
             __func__,
             int(ctime),
             masklay->splines_shapes.count(),
             masklay_shape_a->frame);
#endif
      BKE_mask_layer_shape_to_mask(masklay, masklay_shape_a);
    }
    else if (found == 2) {
      float w = masklay_shape_b->frame - masklay_shape_a->frame;
#if 0
      printf("%s: tween %d %d (%d %d)\n",
             __func__,
             int(ctime),
             masklay->splines_shapes.count(),
             masklay_shape_a->frame,
             masklay_shape_b->frame);
#endif
      BKE_mask_layer_shape_to_mask_interp(
          masklay, masklay_shape_a, masklay_shape_b, (ctime - masklay_shape_a->frame) / w);
    }
    else {
      /* always fail, should never happen */
      BLI_assert(found == 2);
    }
  }
}

void BKE_mask_layer_evaluate_deform(MaskLayer *masklay, const float ctime)
{
  BKE_mask_layer_calc_handles(masklay);
  for (MaskSpline &spline : masklay->splines) {
    bool need_handle_recalc = false;
    BKE_mask_spline_ensure_deform(&spline);
    for (int i = 0; i < spline.tot_point; i++) {
      MaskSplinePoint *point = &spline.points[i];
      MaskSplinePoint *point_deform = &spline.runtime->points_deform[i];
      BKE_mask_point_free(point_deform);
      *point_deform = *point;
      point_deform->uw = point->uw ? MEM_dupalloc(point->uw) : nullptr;
      mask_evaluate_apply_point_parent(point_deform, ctime);
      if (ELEM(point->bezt.h1, HD_AUTO, HD_VECT)) {
        need_handle_recalc = true;
      }
    }
    /* if the spline has auto or vector handles, these need to be
     * recalculated after deformation.
     */
    if (need_handle_recalc) {
      for (int i = 0; i < spline.tot_point; i++) {
        MaskSplinePoint *point_deform = &spline.runtime->points_deform[i];
        if (ELEM(point_deform->bezt.h1, HD_AUTO, HD_VECT)) {
          BKE_mask_calc_handle_point(&spline, point_deform);
        }
      }
    }
    /* end extra calc handles loop */
  }
}

void BKE_mask_eval_animation(Depsgraph *depsgraph, Mask *mask)
{
  float ctime = DEG_get_ctime(depsgraph);
  DEG_debug_print_eval(depsgraph, __func__, mask->id.name, mask);
  for (MaskLayer &mask_layer : mask->masklayers) {
    BKE_mask_layer_evaluate_animation(&mask_layer, ctime);
  }
  mask->runtime.last_update = DEG_get_update_count(depsgraph);
}

void BKE_mask_eval_update(Depsgraph *depsgraph, Mask *mask)
{
  const bool is_depsgraph_active = DEG_is_active(depsgraph);
  float ctime = DEG_get_ctime(depsgraph);
  DEG_debug_print_eval(depsgraph, __func__, mask->id.name, mask);
  for (MaskLayer &mask_layer : mask->masklayers) {
    BKE_mask_layer_evaluate_deform(&mask_layer, ctime);
  }

  if (is_depsgraph_active) {
    Mask *mask_orig = DEG_get_original(mask);
    for (MaskLayer *masklay_orig = mask_orig->masklayers.first(),
                   *masklay_eval = mask->masklayers.first();
         masklay_orig != nullptr;
         masklay_orig = masklay_orig->next, masklay_eval = masklay_eval->next)
    {
      for (MaskSpline *spline_orig = masklay_orig->splines.first(),
                      *spline_eval = masklay_eval->splines.first();
           spline_orig != nullptr;
           spline_orig = spline_orig->next, spline_eval = spline_eval->next)
      {
        for (int i = 0; i < spline_eval->tot_point; i++) {
          MaskSplinePoint *point_eval = &spline_eval->points[i];
          MaskSplinePoint *point_orig = &spline_orig->points[i];
          point_orig->bezt = point_eval->bezt;
        }
      }
    }
  }
  mask->runtime.last_update = DEG_get_update_count(depsgraph);
}

}  // namespace blender
