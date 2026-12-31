/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `matrix_util.blood`. */

#include "intern/geometry/matrix_util.h"

#include "blender_blood.h"

namespace Freestyle::OGF::MatrixUtil {

void semi_definite_symmetric_eigen(const double *mat, int n, double *eigen_vec, double *eigen_val)
{
  bld_matrix_util_eigen(n, mat, (n * (n + 1)) / 2, eigen_vec, n * n, eigen_val, n);
}

}  // namespace Freestyle::OGF::MatrixUtil
