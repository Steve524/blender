/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `hash_mm3.blood`. */

#include "BLI_hash_mm3.hh"

#include "blender_blood.h"

namespace blender {

uint32_t BLI_hash_mm3(const uchar *data, size_t len, uint32_t seed)
{
  return bld_hash_mm3(data, len, seed);
}

}  // namespace blender
