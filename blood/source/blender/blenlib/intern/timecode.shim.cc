/* SPDX-FileCopyrightText: 2008 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `timecode.blood`. */

#include "BLI_string.hh"

#include "BLI_timecode.hh"

#include "DNA_userdef_types.h" /* For #eTimecodeStyles only. */

#include "blender_blood.h"

namespace blender {

/* The values used in `timecode.blood`. */
static_assert(USER_TIMECODE_MINIMAL == 0 && USER_TIMECODE_SMPTE_MSF == 1 &&
              USER_TIMECODE_MILLISECONDS == 3 && USER_TIMECODE_SECONDS_ONLY == 4 &&
              USER_TIMECODE_SUBRIP == 100);

size_t BLI_timecode_string_from_time(MutableCStr str,
                                     const int brevity_level,
                                     const float time_seconds,
                                     const double fps,
                                     const short timecode_style)
{
  BLI_string_debug_size(str);
  return bld_timecode_from_time(reinterpret_cast<uint8_t *>(str.data()),
                                size_t(str.size()),
                                brevity_level,
                                time_seconds,
                                fps,
                                timecode_style);
}

size_t BLI_timecode_string_from_time_simple(MutableCStr str, const double time_seconds)
{
  BLI_string_debug_size(str);
  return bld_timecode_from_time_simple(
      reinterpret_cast<uint8_t *>(str.data()), size_t(str.size()), time_seconds);
}

size_t BLI_timecode_string_from_time_seconds(MutableCStr str,
                                             const int brevity_level,
                                             const float time_seconds)
{
  BLI_string_debug_size(str);
  return bld_timecode_from_time_seconds(
      reinterpret_cast<uint8_t *>(str.data()), size_t(str.size()), brevity_level, time_seconds);
}

}  // namespace blender
