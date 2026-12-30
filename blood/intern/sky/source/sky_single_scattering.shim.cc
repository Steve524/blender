/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `sky_single_scattering.blood`. */

#include <algorithm>

#include "sky_math.h"
#include "sky_nishita.h"

#include "blender_blood.h"

void SKY_single_scattering_precompute_texture(float *pixels,
                                              int stride,
                                              int width,
                                              int height,
                                              float sun_elevation,
                                              float altitude,
                                              float air_density,
                                              float aerosol_density,
                                              float ozone_density)
{
  const blender_sky_single_Density amount = {air_density, aerosol_density, ozone_density};
  const int half_height = height / 2;
  const size_t row_len = size_t(width) * size_t(stride);
  const int rows_per_task = std::max(1024 / width, 1);

  SKY_parallel_for(half_height, height, rows_per_task, [=](const size_t begin, const size_t end) {
    for (size_t y = begin; y < end; y++) {
      bld_sky_single_scattering_sky_row(pixels + y * row_len,
                                        row_len,
                                        stride,
                                        width,
                                        half_height,
                                        int(y),
                                        sun_elevation,
                                        altitude,
                                        &amount);
    }
  });

  bld_sky_single_scattering_fade_horizon(pixels, row_len * size_t(height), stride, width, height);
}

void SKY_single_scattering_precompute_sun(float sun_elevation,
                                          float angular_diameter,
                                          float altitude,
                                          float air_density,
                                          float aerosol_density,
                                          float r_pixel_bottom[3],
                                          float r_pixel_top[3])
{
  bld_sky_single_scattering_sun(sun_elevation,
                                angular_diameter,
                                altitude,
                                air_density,
                                aerosol_density,
                                r_pixel_bottom,
                                3,
                                r_pixel_top,
                                3);
}
