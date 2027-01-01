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
                     const uint32_t *ends,
                     const size_t ends_num,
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
                          ends,
                          ends_num,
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

/** What #calculate_springs passes on. */
struct SpringContext {
  const blender_mass_spring_Settings *settings;
  float (*atan2_fn)(float, float);
};

/* `SpringCallbacks` in `SIM_mass_spring.blood`. The matrices of springs come after those of the
 * vertices. */

inline void calculate_springs(const uint64_t context_ptr,
                              blender_implicit_SpringForces *forces,
                              const size_t springs_num,
                              Mat3 *dfdx,
                              const size_t /*dfdx_num*/,
                              Mat3 *dfdv,
                              const size_t /*dfdv_num*/,
                              const uint64_t *springs,
                              const size_t /*springs_num*/,
                              const Vec3 *x,
                              const size_t verts_num,
                              const Vec3 *v,
                              const size_t /*v_num*/)
{
  const SpringContext &context = *reinterpret_cast<const SpringContext *>(uintptr_t(context_ptr));
  threading::parallel_for(IndexRange(int64_t(springs_num)), 512, [&](const IndexRange range) {
    const size_t i = size_t(range.start());
    const size_t n = size_t(range.size());
    bld_mass_spring_calculate_springs(context.settings,
                                      uint64_t(context.atan2_fn),
                                      forces + i,
                                      n,
                                      dfdx + verts_num + i,
                                      n,
                                      dfdv + verts_num + i,
                                      n,
                                      springs + i,
                                      n,
                                      x,
                                      verts_num,
                                      v,
                                      verts_num);
  });
}

inline void add_springs(Vec3 *f,
                        const size_t verts_num,
                        Mat3 *dfdx,
                        const size_t matrices_num,
                        Mat3 *dfdv,
                        const size_t /*dfdv_num*/,
                        uint32_t *entry_ends,
                        const size_t /*entry_ends_num*/,
                        Entry *entries,
                        const size_t /*entries_num*/,
                        const uint32_t *entry_starts,
                        const size_t entry_starts_num,
                        const uint32_t *starts,
                        const size_t starts_num,
                        const uint32_t *parts,
                        const size_t parts_num,
                        const blender_implicit_SpringForces *forces,
                        const size_t springs_num,
                        const blender_implicit_Block *ends,
                        const size_t ends_num)
{
  const size_t blocks_num = matrices_num - verts_num;
  threading::parallel_for(IndexRange(int64_t(verts_num)), 256, [&](const IndexRange range) {
    const size_t i = size_t(range.start());
    const size_t n = size_t(range.size());
    const uint32_t first_entry = entry_starts[i * 2];
    bld_mass_spring_add_springs(i,
                                f + i,
                                n,
                                dfdx + i,
                                n,
                                dfdv + i,
                                n,
                                entry_ends + i * 2,
                                n * 2,
                                entries + first_entry,
                                entry_starts[(i + n) * 2] - first_entry,
                                entry_starts,
                                entry_starts_num,
                                starts,
                                starts_num,
                                parts,
                                parts_num,
                                forces,
                                springs_num,
                                ends,
                                ends_num,
                                dfdx + verts_num,
                                blocks_num,
                                dfdv + verts_num,
                                blocks_num);
  });
}

inline blender_mass_spring_SpringFns spring_fns(const SpringContext &context)
{
  blender_mass_spring_SpringFns fns = {};
  fns.calculate = uint64_t(&calculate_springs);
  fns.add = uint64_t(&add_springs);
  fns.context = uint64_t(&context);
  return fns;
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
