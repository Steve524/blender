/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_decimate.blood`. Evaluates the curve, and fits segments with `curve_fit_nd`. */

#include <algorithm>
#include <cstddef>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"

#include "MEM_guardedalloc.h"

#include "BKE_curve.hh"

#include "blender_blood.h"

extern "C" {
#include "curve_fit_nd.h"
}

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodBezt = blender_curve_decimate_BezTriple;

static_assert(sizeof(BezTriple) == sizeof(BloodBezt));
static_assert(offsetof(BezTriple, h1) == offsetof(BloodBezt, h1));
static_assert(offsetof(BezTriple, f2) == offsetof(BloodBezt, f2));
static_assert(offsetof(BezTriple, auto_handle_type) == offsetof(BloodBezt, auto_handle_type));
static_assert(HD_FREE == 0 && HD_AUTO == 1 && HD_VECT == 2 && HD_ALIGN == 3 && HD_AUTO_ANIM == 4);

/* Same as `Fit` in Blood, which is not in the header. */
struct BloodFit {
  BloodVec a;
  BloodVec b;
  float error_sq;
};

/* Called from Blood. */
static void fit_fn(const BloodVec *points,
                   const size_t points_num,
                   const BloodVec *tan_l,
                   const BloodVec *tan_r,
                   BloodFit *r_fit)
{
  uint error_index;
  curve_fit_cubic_to_points_single_fl(&points->x,
                                      uint(points_num),
                                      nullptr,
                                      3,
                                      0.0f,
                                      &tan_l->x,
                                      &tan_r->x,
                                      &r_fit->a.x,
                                      &r_fit->b.x,
                                      &r_fit->error_sq,
                                      &error_index);
}

uint BKE_curve_decimate_bezt_array(BezTriple *bezt_array,
                                   const uint bezt_array_len,
                                   const uint resolu,
                                   const bool is_cyclic,
                                   const eBezTriple_Flag flag_test,
                                   const eBezTriple_Flag flag_set,
                                   const float error_sq_max,
                                   const uint error_target_len)
{
  const uint points_len = BKE_curve_calc_coords_axis_len(bezt_array_len, resolu, is_cyclic, true);
  Array<float3> points(points_len * (is_cyclic ? 2 : 1));
  for (int axis = 0; axis < 3; axis++) {
    BKE_curve_calc_coords_axis(bezt_array,
                               bezt_array_len,
                               resolu,
                               is_cyclic,
                               false,
                               axis,
                               sizeof(float[3]),
                               &points.data()->x + axis);
  }
  if (is_cyclic) {
    std::copy_n(points.data(), points_len, points.data() + points_len);
  }
  const blender_curve_decimate_Settings settings = {resolu,
                                                    is_cyclic,
                                                    uint8_t(flag_test),
                                                    uint8_t(flag_set),
                                                    error_sq_max,
                                                    error_target_len,
                                                    uint64_t(fit_fn)};
  return bld_curve_decimate_bezt_array(&settings,
                                       reinterpret_cast<const BloodVec *>(points.data()),
                                       points.size(),
                                       reinterpret_cast<BloodBezt *>(bezt_array),
                                       bezt_array_len);
}

void BKE_curve_decimate_nurb(Nurb *nu,
                             const uint resolu,
                             const float error_sq_max,
                             const uint error_target_len)
{
  constexpr eBezTriple_Flag flag_test = BEZT_FLAG_TEMP_TAG;

  const uint pntsu_dst = BKE_curve_decimate_bezt_array(nu->bezt,
                                                       uint(nu->pntsu),
                                                       resolu,
                                                       (nu->flagu & CU_NURB_CYCLIC) != 0,
                                                       BEZT_FLAG_SELECT,
                                                       flag_test,
                                                       error_sq_max,
                                                       error_target_len);

  if (pntsu_dst == uint(nu->pntsu)) {
    return;
  }

  BezTriple *bezt_src = nu->bezt;
  BezTriple *bezt_dst = MEM_new_array_uninitialized<BezTriple>(pntsu_dst, __func__);

  int i_src = 0, i_dst = 0;

  while (i_src < nu->pntsu) {
    if ((bezt_src[i_src].f2 & flag_test) == 0) {
      bezt_dst[i_dst] = bezt_src[i_src];
      i_dst++;
    }
    i_src++;
  }

  MEM_delete(bezt_src);

  nu->bezt = bezt_dst;
  nu->pntsu = i_dst;
}

}  // namespace blender
