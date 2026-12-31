/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* What the shims of the mesh modifiers share. */

#include "BLI_array.hh"
#include "BLI_index_range.hh"

#include "DNA_meshdata_types.h"

#include "BKE_colortools.hh"
#include "BKE_deform.hh"

#include "mod_math.hh"

namespace blender {

/** The upper part of a matrix, without the last column. */
inline blender_mod_math_M4 blood_m4(const float mat[4][4])
{
  blender_mod_math_M4 r = {};
  r.x = {mat[0][0], mat[0][1], mat[0][2]};
  r.y = {mat[1][0], mat[1][1], mat[1][2]};
  r.z = {mat[2][0], mat[2][1], mat[2][2]};
  r.loc = {mat[3][0], mat[3][1], mat[3][2]};
  return r;
}

inline blender_mod_math_M3 blood_m3(const float mat[3][3])
{
  blender_mod_math_M3 r = {};
  r.x = {mat[0][0], mat[0][1], mat[0][2]};
  r.y = {mat[1][0], mat[1][1], mat[1][2]};
  r.z = {mat[2][0], mat[2][1], mat[2][2]};
  return r;
}

inline blender_mod_math_V3 blood_vec(const float v[3])
{
  return {v[0], v[1], v[2]};
}

/** The weights of some vertices in one group, or nothing without `dvert`. */
inline Array<float> vgroup_weights(const MDeformVert *dvert,
                                   const int defgrp_index,
                                   const IndexRange range)
{
  Array<float> weights(dvert ? range.size() : 0);
  for (const int64_t i : weights.index_range()) {
    weights[i] = BKE_defvert_find_weight(&dvert[range[i]], defgrp_index);
  }
  return weights;
}

/** For `blender.mod_math.Curve`. */
inline float evaluate_falloff_curve(const uint64_t curve, const float fac)
{
  return BKE_curvemapping_evaluateF(reinterpret_cast<const CurveMapping *>(curve), 0, fac);
}

}  // namespace blender

/* Positions as they are in older code. */
#define BLOOD_COORDS(coords, num) \
  reinterpret_cast<blender_mod_math_V3 *>(coords), size_t(num)
