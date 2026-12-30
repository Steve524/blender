/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* RGBA pixels for the Blood effects in this folder. See `pixels.blood`. */

#include "BLI_math_vector_types.hh"

#include "blender_blood.h"

namespace blender::seq {

using BloodB4 = blender_seq_B4;
using BloodF4 = blender_seq_F4;
static_assert(sizeof(BloodB4) == sizeof(uchar[4]));
static_assert(sizeof(BloodF4) == sizeof(float4));

inline const BloodB4 *blood_pixels(const uchar *p)
{
  return reinterpret_cast<const BloodB4 *>(p);
}
inline BloodB4 *blood_pixels(uchar *p)
{
  return reinterpret_cast<BloodB4 *>(p);
}
inline const BloodF4 *blood_pixels(const float *p)
{
  return reinterpret_cast<const BloodF4 *>(p);
}
inline BloodF4 *blood_pixels(float *p)
{
  return reinterpret_cast<BloodF4 *>(p);
}

/* Calls a Blood function that takes a factor, two source images and a destination. */
template<typename FnT, typename T>
inline void blood_blend(FnT fn, float fac, const T *src1, const T *src2, T *dst, int64_t size)
{
  const size_t len = size_t(size);
  fn(fac, blood_pixels(src1), len, blood_pixels(src2), len, blood_pixels(dst), len);
}

}  // namespace blender::seq
