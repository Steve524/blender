/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_poly.blood`. */

#include <cmath>

#include "BKE_curves.hh"

#include "blender_blood.h"

namespace blender::bke::curves::poly {

using Float3 = float (*)[3];
using ConstFloat3 = const float (*)[3];

static float hook_sin(const float x)
{
  return sinf(x);
}

static float hook_cos(const float x)
{
  return cosf(x);
}

static float hook_asin(const float x)
{
  return asinf(x);
}

void calculate_tangents(const Span<float3> positions,
                        const bool is_cyclic,
                        MutableSpan<float3> tangents)
{
  BLI_assert(positions.size() == tangents.size());
  bld_curve_poly_tangents(ConstFloat3(positions.data()),
                          positions.size(),
                          is_cyclic,
                          Float3(tangents.data()),
                          tangents.size());
}

void calculate_normals_z_up(const Span<float3> tangents, MutableSpan<float3> normals)
{
  BLI_assert(normals.size() == tangents.size());
  bld_curve_poly_normals_z_up(
      ConstFloat3(tangents.data()), tangents.size(), Float3(normals.data()), normals.size());
}

void calculate_normals_minimum(const Span<float3> tangents,
                               const bool cyclic,
                               MutableSpan<float3> normals)
{
  BLI_assert(normals.size() == tangents.size());
  const blender_curve_poly_Trig trig = {
      uint64_t(hook_sin), uint64_t(hook_cos), uint64_t(hook_asin)};
  bld_curve_poly_normals_minimum(ConstFloat3(tangents.data()),
                                 tangents.size(),
                                 cyclic,
                                 Float3(normals.data()),
                                 normals.size(),
                                 &trig);
}

}  // namespace blender::bke::curves::poly
