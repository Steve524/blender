/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ocean_spectrum.blood`. */

#include "BKE_ocean.h"

#include "ocean_sea.hh"

namespace blender {

#ifdef WITH_OCEANSIM

float BLI_ocean_spectrum_piersonmoskowitz(const Ocean *oc, const float kx, const float kz)
{
  const blender_ocean_spectrum_Sea sea = ocean_sea(oc);
  return bld_ocean_spectrum_pierson_moskowitz(&sea, kx, kz);
}

float BLI_ocean_spectrum_texelmarsenarsloe(const Ocean *oc, const float kx, const float kz)
{
  const blender_ocean_spectrum_Sea sea = ocean_sea(oc);
  return bld_ocean_spectrum_texel_marsen_arsloe(&sea, kx, kz);
}

float BLI_ocean_spectrum_jonswap(const Ocean *oc, const float kx, const float kz)
{
  const blender_ocean_spectrum_Sea sea = ocean_sea(oc);
  return bld_ocean_spectrum_jonswap(&sea, kx, kz);
}

#endif /* WITH_OCEANSIM */

}  // namespace blender
