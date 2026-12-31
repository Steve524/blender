/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `math_solvers.blood`. */

#include <cmath>
#include <cstdio>

#include "MEM_guardedalloc.h"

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

/* Not in Blood, where this is up to 10% slower. */
bool BLI_tridiagonal_solve(
    const float *a, const float *b, const float *c, const float *d, float *r_x, const int count)
{
  if (count < 1) {
    return false;
  }

  double *c1 = MEM_new_array_uninitialized<double>(size_t(count) * 2, "tridiagonal_c1d1");
  if (!c1) {
    return false;
  }
  double *d1 = c1 + count;

  int i;
  double c_prev, d_prev, x_prev;

  /* forward pass */

  c1[0] = c_prev = double(c[0]) / b[0];
  d1[0] = d_prev = double(d[0]) / b[0];

  for (i = 1; i < count; i++) {
    double denum = b[i] - a[i] * c_prev;

    c1[i] = c_prev = c[i] / denum;
    d1[i] = d_prev = (d[i] - a[i] * d_prev) / denum;
  }

  /* back pass */

  x_prev = d_prev;
  r_x[--i] = float(x_prev);

  while (--i >= 0) {
    x_prev = d1[i] - c1[i] * x_prev;
    r_x[i] = float(x_prev);
  }

  MEM_delete(c1);

  return std::isfinite(x_prev);
}

bool BLI_tridiagonal_solve_cyclic(
    const float *a, const float *b, const float *c, const float *d, float *r_x, const int count)
{
  if (count < 1) {
    return false;
  }
  /* If not really cyclic, use the simple solver. */
  if (count > 2 && a[0] == 0.0f && c[count - 1] == 0.0f) {
    return BLI_tridiagonal_solve(a, b, c, d, r_x, count);
  }
  const size_t len = size_t(count);
  return bld_math_solvers_tridiagonal_cyclic(a, len, b, len, c, len, d, len, r_x);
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
