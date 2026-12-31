/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_fit_cubic.blood`. The functions to find split points have no C++ side, only
 * `curve_fit_cubic_refit.blood` uses them. */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

extern "C" {
#include "curve_fit_nd.h"
}

#include "blender_blood.h"

/** The caller frees these. */
template<typename T> static T *allocate(const size_t len)
{
  return static_cast<T *>(malloc(sizeof(T) * std::max<size_t>(len, 1)));
}

int curve_fit_cubic_to_points_db(const double *points,
                                 const unsigned int points_len,
                                 const unsigned int dims,
                                 const double error_threshold,
                                 const unsigned int calc_flag,
                                 const unsigned int *corners,
                                 unsigned int corners_len,
                                 double **r_cubic_array,
                                 unsigned int *r_cubic_array_len,
                                 unsigned int **r_cubic_orig_index,
                                 unsigned int **r_corner_index_array,
                                 unsigned int *r_corner_index_len)
{
  *r_cubic_array = nullptr;
  *r_cubic_array_len = 0;
  if (points_len == 0) {
    return 1;
  }
  const unsigned int ends[2] = {0, points_len - 1};
  const bool use_corners = r_corner_index_array && corners;
  if (corners == nullptr) {
    corners = ends;
    corners_len = 2;
  }

  /* A single point becomes a curve with two. */
  const size_t knots_max = std::max(points_len, 2u);
  const size_t cubics_len = knots_max * 3 * dims;
  double *cubics = allocate<double>(cubics_len);
  uint32_t *orig_index = r_cubic_orig_index ? allocate<uint32_t>(knots_max) : nullptr;
  uint32_t *corner_index = use_corners ? allocate<uint32_t>(corners_len) : nullptr;
  const uint64_t knots_len = bld_curve_fit_cubic(points,
                                                 size_t(points_len) * dims,
                                                 dims,
                                                 error_threshold,
                                                 calc_flag,
                                                 corners,
                                                 corners_len,
                                                 cubics,
                                                 cubics_len,
                                                 orig_index,
                                                 orig_index ? knots_max : 0,
                                                 corner_index,
                                                 corner_index ? corners_len : 0);
  if (knots_len == 0) {
    free(cubics);
    free(orig_index);
    free(corner_index);
    return 1;
  }
  *r_cubic_array = cubics;
  *r_cubic_array_len = unsigned(knots_len);
  if (orig_index) {
    *r_cubic_orig_index = orig_index;
  }
  if (corner_index) {
    *r_corner_index_array = corner_index;
    *r_corner_index_len = corners_len;
  }
  return 0;
}

int curve_fit_cubic_to_points_fl(const float *points,
                                 const unsigned int points_len,
                                 const unsigned int dims,
                                 const float error_threshold,
                                 const unsigned int calc_flag,
                                 const unsigned int *corners,
                                 const unsigned int corners_len,
                                 float **r_cubic_array,
                                 unsigned int *r_cubic_array_len,
                                 unsigned int **r_cubic_orig_index,
                                 unsigned int **r_corner_index_array,
                                 unsigned int *r_corner_index_len)
{
  const std::vector<double> points_db(points, points + size_t(points_len) * dims);
  double *cubics_db = nullptr;
  const int result = curve_fit_cubic_to_points_db(points_db.data(),
                                                  points_len,
                                                  dims,
                                                  error_threshold,
                                                  calc_flag,
                                                  corners,
                                                  corners_len,
                                                  &cubics_db,
                                                  r_cubic_array_len,
                                                  r_cubic_orig_index,
                                                  r_corner_index_array,
                                                  r_corner_index_len);
  *r_cubic_array = nullptr;
  if (result == 0) {
    const size_t cubics_len = size_t(*r_cubic_array_len) * 3 * dims;
    *r_cubic_array = allocate<float>(cubics_len);
    std::transform(cubics_db, cubics_db + cubics_len, *r_cubic_array, [](const double value) {
      return float(value);
    });
    free(cubics_db);
  }
  return result;
}

int curve_fit_cubic_to_points_single_db(const double *points,
                                        const unsigned int points_len,
                                        const double *points_length_cache,
                                        const unsigned int dims,
                                        const double error_threshold,
                                        const double tan_l[],
                                        const double tan_r[],
                                        double r_handle_l[],
                                        double r_handle_r[],
                                        double *r_error_sq,
                                        unsigned int *r_error_index)
{
  double error_sq = 0.0;
  const uint32_t error_index = bld_curve_fit_cubic_single(points,
                                                          size_t(points_len) * dims,
                                                          dims,
                                                          points_length_cache,
                                                          points_length_cache ? points_len : 0,
                                                          error_threshold,
                                                          tan_l,
                                                          dims,
                                                          tan_r,
                                                          dims,
                                                          r_handle_l,
                                                          dims,
                                                          r_handle_r,
                                                          dims,
                                                          &error_sq);
  *r_error_sq = error_sq;
  *r_error_index = error_index;
  return 0;
}

int curve_fit_cubic_to_points_single_fl(const float *points,
                                        const unsigned int points_len,
                                        const float *points_length_cache,
                                        const unsigned int dims,
                                        const float error_threshold,
                                        const float tan_l[],
                                        const float tan_r[],
                                        float r_handle_l[],
                                        float r_handle_r[],
                                        float *r_error_sq,
                                        unsigned int *r_error_index)
{
  const std::vector<double> points_db(points, points + size_t(points_len) * dims);
  std::vector<double> lengths_db;
  if (points_length_cache) {
    lengths_db.assign(points_length_cache, points_length_cache + points_len);
  }
  const std::vector<double> tan_l_db(tan_l, tan_l + dims);
  const std::vector<double> tan_r_db(tan_r, tan_r + dims);
  std::vector<double> handle_l_db(dims);
  std::vector<double> handle_r_db(dims);
  double error_sq_db = 0.0;
  const int result = curve_fit_cubic_to_points_single_db(points_db.data(),
                                                         points_len,
                                                         points_length_cache ? lengths_db.data() :
                                                                               nullptr,
                                                         dims,
                                                         error_threshold,
                                                         tan_l_db.data(),
                                                         tan_r_db.data(),
                                                         handle_l_db.data(),
                                                         handle_r_db.data(),
                                                         &error_sq_db,
                                                         r_error_index);
  for (unsigned int i = 0; i < dims; i++) {
    r_handle_l[i] = float(handle_l_db[i]);
    r_handle_r[i] = float(handle_r_db[i]);
  }
  *r_error_sq = float(error_sq_db);
  return result;
}
