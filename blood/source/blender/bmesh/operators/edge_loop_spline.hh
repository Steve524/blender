/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* C++ side of `edge_loop_spline.blood`. */

#include "BLI_length_parameterize.hh"

namespace blender::blood {

/** For `Sampling` in Blood. */
inline void sample_at_lengths(const float *ends,
                              const size_t ends_num,
                              const float *distances,
                              const size_t samples_num,
                              int32_t *r_segments,
                              size_t /*segments_num*/,
                              float *r_factors,
                              size_t /*factors_num*/)
{
  length_parameterize::sample_at_lengths({ends, int64_t(ends_num)},
                                         {distances, int64_t(samples_num)},
                                         {r_segments, int64_t(samples_num)},
                                         {r_factors, int64_t(samples_num)});
}

}  // namespace blender::blood
