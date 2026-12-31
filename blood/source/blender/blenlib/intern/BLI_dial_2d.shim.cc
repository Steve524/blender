/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `BLI_dial_2d.blood`. */

#include "BLI_dial_2d.hh"

#include "MEM_guardedalloc.h"

#include "BLI_math_vector_c.hh"

#include "blender_blood.h"

namespace blender {

struct Dial : blender_dial_2d_Dial {};

Dial *BLI_dial_init(const float start_position[2], float threshold)
{
  Dial *dial = MEM_new_zeroed<Dial>("dial");

  copy_v2_v2(dial->center, start_position);
  dial->threshold_squared = threshold * threshold;

  return dial;
}

void BLI_dial_free(Dial *dial)
{
  MEM_delete(dial);
}

float BLI_dial_angle(Dial *dial, const float current_position[2])
{
  return bld_dial_2d_angle(dial, current_position[0], current_position[1]);
}

}  // namespace blender
