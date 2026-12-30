/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "ocean_intern.h"

#include "blender_blood.h"

namespace blender {

#ifdef WITH_OCEANSIM

/* The settings that the waves depend on. */
inline blender_ocean_spectrum_Sea ocean_sea(const Ocean *oc)
{
  blender_ocean_spectrum_Sea sea = {};
  sea.wind_speed = oc->_V;
  sea.wind_x = oc->_wx;
  sea.wind_z = oc->_wz;
  sea.wind_alignment = oc->_wind_alignment;
  sea.damp_reflections = oc->_damp_reflections;
  sea.depth = oc->_depth;
  sea.fetch_jonswap = oc->_fetch_jonswap;
  sea.sharpen_peak_jonswap = oc->_sharpen_peak_jonswap;
  sea.strength = oc->_A;
  sea.largest_wave = oc->_L;
  sea.smallest_wave = oc->_l;
  return sea;
}

#endif

}  // namespace blender
