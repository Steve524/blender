/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `sky_multiple_scattering.blood`. */

#include <algorithm>
#include <memory>

#include "sky_math.h"
#include "sky_nishita.h"

#include "blender_blood.h"

/* Size of the transmittance table, must match `sky_multiple_scattering.blood`. */
static const int TABLE_ROW_LEN = 256 * 4;
static const int TABLE_ROWS = 64;
static const int TABLE_LEN = TABLE_ROW_LEN * TABLE_ROWS;

void SKY_multiple_scattering_precompute_texture(float *pixels,
                                                int stride,
                                                int width,
                                                int height,
                                                float sun_elevation,
                                                float altitude,
                                                float air_density,
                                                float aerosol_density,
                                                float ozone_density)
{
  const blender_sky_multiple_Density amount = {air_density, aerosol_density, ozone_density};

  const std::unique_ptr<float[]> table_buffer(new float[TABLE_LEN]);
  float *table = table_buffer.get();
  SKY_parallel_for(0, TABLE_ROWS, 4, [&](const size_t begin, const size_t end) {
    for (size_t y = begin; y < end; y++) {
      bld_sky_multiple_scattering_table_row(
          table + y * TABLE_ROW_LEN, TABLE_ROW_LEN, int(y), &amount);
    }
  });

  const size_t row_len = size_t(width) * size_t(stride);
  const int rows_per_task = std::max(1024 / width, 1);
  SKY_parallel_for(0, height, rows_per_task, [&](const size_t begin, const size_t end) {
    for (size_t y = begin; y < end; y++) {
      bld_sky_multiple_scattering_sky_row(pixels + y * row_len,
                                          row_len,
                                          table,
                                          TABLE_LEN,
                                          stride,
                                          width,
                                          height,
                                          int(y),
                                          sun_elevation,
                                          altitude,
                                          &amount);
    }
  });
}

void SKY_multiple_scattering_precompute_sun(float sun_elevation,
                                            float angular_diameter,
                                            float altitude,
                                            float air_density,
                                            float aerosol_density,
                                            float ozone_density,
                                            float r_pixel_bottom[3],
                                            float r_pixel_top[3])
{
  const blender_sky_multiple_Density amount = {air_density, aerosol_density, ozone_density};
  const float half_angular = angular_diameter / 2.0f;
  bld_sky_multiple_scattering_sun(
      sun_elevation - half_angular, angular_diameter, altitude, &amount, r_pixel_bottom, 3);
  bld_sky_multiple_scattering_sun(
      sun_elevation + half_angular, angular_diameter, altitude, &amount, r_pixel_top, 3);
}

float SKY_earth_intersection_angle(float altitude)
{
  return bld_sky_multiple_scattering_earth_intersection_angle(altitude);
}
