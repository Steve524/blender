/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Shared by the C++ sides of the Blood files in this folder. */

#include <cstdint>

#include "BLI_task.hh"

#include "SIM_mass_spring.h"
#include "implicit.h"

#include "blender_blood.h"

namespace blender {

using Vec3 = blender_implicit_Vec3;
using Mat3 = blender_implicit_Mat3;

static_assert(sizeof(Vec3) == sizeof(float[3]));
static_assert(sizeof(Mat3) == sizeof(float[3][3]));

inline uint64_t solver_handle(const Implicit_Data *data)
{
  return uint64_t(uintptr_t(data));
}

inline const Vec3 *vec3_ptr(const float *v)
{
  return reinterpret_cast<const Vec3 *>(v);
}

inline const Mat3 *mat3_ptr(const float (*m)[3])
{
  return reinterpret_cast<const Mat3 *>(m);
}

/** `SolverCallbacks.mul_parallel` in `implicit_blender.blood`. */
inline void solver_mul_parallel(Vec3 *lower,
                                const size_t lower_num,
                                Vec3 *upper,
                                const size_t upper_num,
                                const Mat3 *matrix,
                                const size_t matrix_num,
                                const blender_implicit_Block *blocks,
                                const size_t blocks_num,
                                const Vec3 *v,
                                const size_t v_num)
{
  threading::parallel_invoke(
      [&]() {
        bld_implicit_mul_lower(lower, lower_num, matrix, matrix_num, blocks, blocks_num, v, v_num);
      },
      [&]() {
        bld_implicit_mul_upper(upper, upper_num, matrix, matrix_num, blocks, blocks_num, v, v_num);
      });
}

}  // namespace blender
