/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `math_solvers.blood`. */

#include <cstdio>

#include "BLI_math_solvers.hh"

#include "eigen_capi.h"

#include "blender_blood.h"

namespace blender {

/* Eigen is a C++ library, these two only pass on to it. */

bool BLI_eigen_solve_selfadjoint_m3(const float m3[3][3],
                                    float r_eigen_values[3],
                                    float r_eigen_vectors[3][3])
{
  return EIG_self_adjoint_eigen_solve(3,
                                      reinterpret_cast<const float *>(m3),
                                      r_eigen_values,
                                      reinterpret_cast<float *>(r_eigen_vectors));
}

void BLI_svd_m3(const float m3[3][3], float r_U[3][3], float r_S[3], float r_V[3][3])
{
  EIG_svd_square_matrix(3,
                        reinterpret_cast<const float *>(m3),
                        reinterpret_cast<float *>(r_U),
                        r_S,
                        reinterpret_cast<float *>(r_V));
}

static bool tridiagonal(const float *a,
                        const float *b,
                        const float *c,
                        const float *d,
                        float *r_x,
                        const int count,
                        const bool cyclic)
{
  if (count < 1) {
    return false;
  }
  const size_t len = size_t(count);
  return bld_math_solvers_tridiagonal(a, len, b, len, c, len, d, len, r_x, cyclic);
}

bool BLI_tridiagonal_solve(
    const float *a, const float *b, const float *c, const float *d, float *r_x, const int count)
{
  return tridiagonal(a, b, c, d, r_x, count, false);
}

bool BLI_tridiagonal_solve_cyclic(
    const float *a, const float *b, const float *c, const float *d, float *r_x, const int count)
{
  return tridiagonal(a, b, c, d, r_x, count, true);
}

using V3 = blender_math_solvers_V3;
static_assert(sizeof(V3) == sizeof(float[3]));

/* Prints one line of the search. `kind` is a `TRACE_*` constant in `math_solvers.blood`. */
static void newton3d_trace(
    int32_t kind, int32_t iteration, const V3 *x, float error, float epsilon)
{
  switch (kind) {
    case 0:
      printf("START (%g, %g, %g) %g %g\n", x->x, x->y, x->z, error, epsilon);
      break;
    case 1:
      printf("%3d * (%g, %g, %g)\n", iteration, x->x, x->y, x->z);
      break;
    case 2:
      printf("%3d ? (%g, %g, %g) %g\n", iteration, x->x, x->y, x->z, error);
      break;
    case 3:
      printf("%3d . (%g, %g, %g) %g\n", iteration, x->x, x->y, x->z, error);
      break;
    default:
      printf("%s  (%g, %g, %g) %g\n", kind == 4 ? "OK  " : "FAIL", x->x, x->y, x->z, error);
      break;
  }
}

bool BLI_newton3d_solve(Newton3D_DeltaFunc func_delta,
                        Newton3D_JacobianFunc func_jacobian,
                        Newton3D_CorrectionFunc func_correction,
                        void *userdata,
                        float epsilon,
                        int max_iterations,
                        bool trace,
                        const float x_init[3],
                        float result[3])
{
  blender_math_solvers_Callbacks callbacks = {};
  callbacks.delta = uint64_t(func_delta);
  callbacks.jacobian = uint64_t(func_jacobian);
  callbacks.correction = uint64_t(func_correction);
  callbacks.trace = trace ? uint64_t(newton3d_trace) : 0;
  callbacks.userdata = uint64_t(userdata);
  return bld_math_solvers_newton3d(&callbacks,
                                   epsilon,
                                   max_iterations,
                                   V3{x_init[0], x_init[1], x_init[2]},
                                   reinterpret_cast<V3 *>(result));
}

}  // namespace blender
