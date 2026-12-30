/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `sky_hosek.blood`. */

#include "sky_hosek.h"
#include "sky_hosek_data.h"

#include <cstdlib>
#include <iterator>

#include "blender_blood.h"

/* The sun as seen from Earth: half of 0.51 degrees. */
static const double TERRESTRIAL_SOLAR_RADIUS = (0.51 * (3.141592653589793 / 180.0)) / 2.0;

void SKY_arhosekskymodelstate_free(SKY_ArHosekSkyModelState *state)
{
  free(state);
}

double SKY_arhosekskymodel_radiance(SKY_ArHosekSkyModelState *state,
                                    double theta,
                                    double gamma,
                                    double wavelength)
{
  return bld_sky_hosek_radiance(state->configs[0],
                                sizeof(state->configs) / sizeof(double),
                                state->radiances,
                                std::size(state->radiances),
                                state->emission_correction_factor_sky,
                                std::size(state->emission_correction_factor_sky),
                                theta,
                                gamma,
                                wavelength);
}

SKY_ArHosekSkyModelState *SKY_arhosek_xyz_skymodelstate_alloc_init(const double turbidity,
                                                                   const double albedo,
                                                                   const double elevation)
{
  SKY_ArHosekSkyModelState *state = static_cast<SKY_ArHosekSkyModelState *>(
      malloc(sizeof(SKY_ArHosekSkyModelState)));

  state->solar_radius = TERRESTRIAL_SOLAR_RADIUS;
  state->turbidity = turbidity;
  state->albedo = albedo;
  state->elevation = elevation;

  static_assert(std::size(datasetXYZ1) == std::size(datasetXYZ2));
  static_assert(std::size(datasetXYZ1) == std::size(datasetXYZ3));
  static_assert(std::size(datasetXYZRad1) == std::size(datasetXYZRad2));
  static_assert(std::size(datasetXYZRad1) == std::size(datasetXYZRad3));
  for (int channel = 0; channel < 3; channel++) {
    bld_sky_hosek_cook(datasetsXYZ[channel],
                       std::size(datasetXYZ1),
                       datasetsXYZRad[channel],
                       std::size(datasetXYZRad1),
                       turbidity,
                       albedo,
                       elevation,
                       state->configs[channel],
                       std::size(state->configs[channel]),
                       &state->radiances[channel],
                       1);
  }

  return state;
}
