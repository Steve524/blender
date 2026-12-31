/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Shared by the C++ sides of the Blood files in this folder. */

#include <algorithm>
#include <cstdint>

#include "BLI_task.hh"
#include "BLI_task_c.hh"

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

/** `SolverCallbacks` in `implicit_blender.blood`, which split the vertices over threads. */
namespace solver_parallel {

using Entry = blender_implicit_Entry;
constexpr int64_t grain_size = 512;

inline void multiply(Vec3 *out,
                     const size_t num,
                     float *dots,
                     const size_t /*dots_num*/,
                     const uint32_t *starts,
                     const size_t starts_num,
                     const Entry *entries,
                     const size_t entries_num,
                     const Mat3 *matrix,
                     const size_t matrix_num,
                     const Vec3 *v,
                     const size_t v_num,
                     const Mat3 *filter,
                     const size_t filter_num)
{
  threading::parallel_for(IndexRange(num), grain_size, [&](const IndexRange range) {
    bld_implicit_multiply(range.start(),
                          out + range.start(),
                          range.size(),
                          dots + range.start(),
                          range.size(),
                          starts,
                          starts_num,
                          entries,
                          entries_num,
                          matrix,
                          matrix_num,
                          v,
                          v_num,
                          filter,
                          filter_num);
  });
}

inline void advance(Vec3 *dv,
                    const size_t num,
                    Vec3 *r,
                    const size_t /*r_num*/,
                    float *dots,
                    const size_t /*dots_num*/,
                    const Vec3 *c,
                    const size_t /*c_num*/,
                    const Vec3 *q,
                    const size_t /*q_num*/,
                    const float alpha)
{
  threading::parallel_for(IndexRange(num), grain_size, [&](const IndexRange range) {
    const int64_t i = range.start();
    const size_t n = range.size();
    bld_implicit_advance(dv + i, n, r + i, n, dots + i, n, c + i, n, q + i, n, alpha);
  });
}

inline void next_direction(Vec3 *c,
                           const size_t num,
                           const Vec3 *r,
                           const size_t /*r_num*/,
                           const Mat3 *filter,
                           const size_t /*filter_num*/,
                           const float beta)
{
  threading::parallel_for(IndexRange(num), grain_size, [&](const IndexRange range) {
    const int64_t i = range.start();
    const size_t n = range.size();
    bld_implicit_next_direction(c + i, n, r + i, n, filter + i, n, beta);
  });
}

inline void fill_matrix(Mat3 *a,
                        const size_t num,
                        const Mat3 *dfdx,
                        const size_t /*dfdx_num*/,
                        const Mat3 *dfdv,
                        const size_t /*dfdv_num*/,
                        const float *mass,
                        const size_t mass_num,
                        const float dt)
{
  threading::parallel_for(IndexRange(num), grain_size * 4, [&](const IndexRange range) {
    const size_t i = range.start();
    const size_t n = range.size();
    const size_t mass_start = std::min(i, mass_num);
    bld_implicit_fill_matrix(a + i,
                             n,
                             dfdx + i,
                             n,
                             dfdv + i,
                             n,
                             mass + mass_start,
                             std::min(n, mass_num - mass_start),
                             dt);
  });
}

}  // namespace solver_parallel

inline blender_implicit_ParallelFns solver_parallel_fns()
{
  blender_implicit_ParallelFns fns = {};
  fns.multiply = uint64_t(&solver_parallel::multiply);
  fns.advance = uint64_t(&solver_parallel::advance);
  fns.next_direction = uint64_t(&solver_parallel::next_direction);
  fns.fill_matrix = uint64_t(&solver_parallel::fill_matrix);
  fns.use_threads = BLI_task_scheduler_num_threads() > 1;
  return fns;
}

}  // namespace blender
