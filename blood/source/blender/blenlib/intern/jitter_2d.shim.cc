/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `jitter_2d.blood`. */

#include <algorithm>

#include "BLI_jitter_2d.hh"

#include "blender_blood.h"

namespace blender {

static size_t floats_num(const int num)
{
  return size_t(std::max(num, 0)) * 2;
}

void BLI_jitterate1(float (*jit1)[2], float (*jit2)[2], int num, float radius1)
{
  bld_jitter_2d_iterate1(reinterpret_cast<float *>(jit1),
                         floats_num(num),
                         reinterpret_cast<float *>(jit2),
                         floats_num(num),
                         radius1);
}

void BLI_jitterate2(float (*jit1)[2], float (*jit2)[2], int num, float radius2)
{
  bld_jitter_2d_iterate2(reinterpret_cast<float *>(jit1),
                         floats_num(num),
                         reinterpret_cast<float *>(jit2),
                         floats_num(num),
                         radius2);
}

void BLI_jitter_init(float (*jitarr)[2], int num)
{
  bld_jitter_2d_init(reinterpret_cast<float *>(jitarr), floats_num(num));
}

}  // namespace blender
