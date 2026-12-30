/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `math_time.blood`. */

#include "BLI_math_time.hh"

#include "blender_blood.h"

namespace blender {

void BLI_math_time_seconds_decompose(double seconds,
                                     double *r_days,
                                     double *r_hours,
                                     double *r_minutes,
                                     double *r_seconds,
                                     double *r_milliseconds)
{
  bld_math_time_seconds_decompose(seconds, r_days, r_hours, r_minutes, r_seconds, r_milliseconds);
}

}  // namespace blender
