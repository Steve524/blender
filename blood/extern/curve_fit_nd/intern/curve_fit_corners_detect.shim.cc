/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_fit_corners_detect.blood`. */

#include <cstdint>
#include <cstdlib>
#include <vector>

extern "C" {
#include "curve_fit_nd.h"
}

#include "blender_blood.h"

int curve_fit_corners_detect_db(const double *points,
                                const unsigned int points_len,
                                const unsigned int dims,
                                const double radius_min,
                                const double radius_max,
                                const unsigned int samples_max,
                                const double angle_threshold,
                                unsigned int **r_corners,
                                unsigned int *r_corners_len)
{
  *r_corners = nullptr;
  *r_corners_len = 0;
  if (points_len == 0) {
    return 0;
  }
  /* The caller frees this. */
  uint32_t *corners = static_cast<uint32_t *>(malloc(sizeof(uint32_t) * points_len));
  const uint64_t len = bld_curve_fit_corners_detect(points,
                                                    size_t(points_len) * dims,
                                                    dims,
                                                    radius_min,
                                                    radius_max,
                                                    samples_max,
                                                    angle_threshold,
                                                    corners,
                                                    points_len);
  if (len == 0) {
    free(corners);
    return 0;
  }
  *r_corners = corners;
  *r_corners_len = unsigned(len);
  return 0;
}

int curve_fit_corners_detect_fl(const float *points,
                                const unsigned int points_len,
                                const unsigned int dims,
                                const float radius_min,
                                const float radius_max,
                                const unsigned int samples_max,
                                const float angle_threshold,
                                unsigned int **r_corners,
                                unsigned int *r_corners_len)
{
  const std::vector<double> points_db(points, points + size_t(points_len) * dims);
  return curve_fit_corners_detect_db(points_db.data(),
                                     points_len,
                                     dims,
                                     radius_min,
                                     radius_max,
                                     samples_max,
                                     angle_threshold,
                                     r_corners,
                                     r_corners_len);
}
