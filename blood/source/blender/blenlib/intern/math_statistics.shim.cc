/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `math_statistics.blood`. */

#include <algorithm>

#include "BLI_math_statistics.hh"

#include "blender_blood.h"

namespace blender {

void BLI_covariance_m_vn_ex(const int n,
                            const float *cos_vn,
                            const int cos_vn_num,
                            const float *center,
                            const bool use_sample_correction,
                            float *r_covmat)
{
  const size_t len = size_t(n);
  bld_math_statistics_covariance(len,
                                 cos_vn,
                                 size_t(std::max(cos_vn_num, 0)) * len,
                                 cos_vn_num,
                                 center,
                                 center ? len : 0,
                                 use_sample_correction,
                                 r_covmat,
                                 len * len);
}

void BLI_covariance_m3_v3n(const float (*cos_v3)[3],
                           const int cos_v3_num,
                           const bool use_sample_correction,
                           float r_covmat[3][3],
                           float r_center[3])
{
  bld_math_statistics_covariance_v3(reinterpret_cast<const float *>(cos_v3),
                                    size_t(std::max(cos_v3_num, 0)) * 3,
                                    cos_v3_num,
                                    use_sample_correction,
                                    reinterpret_cast<float *>(r_covmat),
                                    9,
                                    r_center,
                                    r_center ? 3 : 0);
}

}  // namespace blender
