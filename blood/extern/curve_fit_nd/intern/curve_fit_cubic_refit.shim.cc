/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_fit_cubic_refit.blood`. */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

extern "C" {
#include "curve_fit_nd.h"
}

#include "blender_blood.h"

int curve_fit_cubic_to_points_refit_db(const double *points,
                                       const unsigned int points_len,
                                       const unsigned int dims,
                                       const double error_threshold,
                                       const unsigned int calc_flag,
                                       const unsigned int *corners,
                                       const unsigned int corners_len,
                                       const double corner_angle,
                                       double **r_cubic_array,
                                       unsigned int *r_cubic_array_len,
                                       unsigned int **r_cubic_orig_index,
                                       unsigned int **r_corner_index_array,
                                       unsigned int *r_corner_index_len)
{
  *r_cubic_array = nullptr;
  *r_cubic_array_len = 0;
  *r_corner_index_array = nullptr;
  *r_corner_index_len = 0;
  if (points_len == 0) {
    return 1;
  }

  /* The caller frees all of these. The number of corners may be higher than the number that is
   * filled in, when some of the given ones are the same. */
  const size_t cubics_len = size_t(points_len) * 3 * dims;
  const size_t corners_max = std::max(size_t(points_len), size_t(corners_len)) + 2;
  double *cubics = static_cast<double *>(malloc(sizeof(double) * cubics_len));
  uint32_t *orig_index = r_cubic_orig_index ?
                             static_cast<uint32_t *>(malloc(sizeof(uint32_t) * points_len)) :
                             nullptr;
  uint32_t *corner_index = static_cast<uint32_t *>(calloc(corners_max, sizeof(uint32_t)));
  uint32_t corner_index_len = 0;
  const uint64_t knots_len = bld_curve_fit_refit(points,
                                                 size_t(points_len) * dims,
                                                 dims,
                                                 error_threshold,
                                                 (calc_flag & CURVE_FIT_CALC_CYCLIC) != 0,
                                                 corners != nullptr,
                                                 corners,
                                                 corners ? corners_len : 0,
                                                 corner_angle,
                                                 cubics,
                                                 cubics_len,
                                                 orig_index,
                                                 orig_index ? points_len : 0,
                                                 corner_index,
                                                 corners_max,
                                                 &corner_index_len);
  if (knots_len == 0) {
    free(cubics);
    free(orig_index);
    free(corner_index);
    return 1;
  }
  *r_cubic_array = cubics;
  *r_cubic_array_len = unsigned(knots_len);
  if (r_cubic_orig_index) {
    *r_cubic_orig_index = orig_index;
  }
  if (corner_index_len == 0) {
    free(corner_index);
  }
  else {
    *r_corner_index_array = corner_index;
    *r_corner_index_len = corner_index_len;
  }
  return 0;
}

int curve_fit_cubic_to_points_refit_fl(const float *points,
                                       const unsigned int points_len,
                                       const unsigned int dims,
                                       const float error_threshold,
                                       const unsigned int calc_flag,
                                       const unsigned int *corners,
                                       const unsigned int corners_len,
                                       const float corner_angle,
                                       float **r_cubic_array,
                                       unsigned int *r_cubic_array_len,
                                       unsigned int **r_cubic_orig_index,
                                       unsigned int **r_corner_index_array,
                                       unsigned int *r_corner_index_len)
{
  const std::vector<double> points_db(points, points + size_t(points_len) * dims);
  double *cubics_db = nullptr;
  const int result = curve_fit_cubic_to_points_refit_db(points_db.data(),
                                                        points_len,
                                                        dims,
                                                        error_threshold,
                                                        calc_flag,
                                                        corners,
                                                        corners_len,
                                                        corner_angle,
                                                        &cubics_db,
                                                        r_cubic_array_len,
                                                        r_cubic_orig_index,
                                                        r_corner_index_array,
                                                        r_corner_index_len);
  *r_cubic_array = nullptr;
  if (result == 0) {
    const size_t cubics_len = size_t(*r_cubic_array_len) * 3 * dims;
    *r_cubic_array = static_cast<float *>(malloc(sizeof(float) * cubics_len));
    std::transform(cubics_db, cubics_db + cubics_len, *r_cubic_array, [](const double value) {
      return float(value);
    });
    free(cubics_db);
  }
  return result;
}
