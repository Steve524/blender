/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `hash_mm2a.blood`. */

#include "BLI_hash_mm2a.hh"

#include "blender_blood.h"

namespace blender {

using State = blender_hash_mm2a_Murmur2A;
static_assert(sizeof(State) == sizeof(BLI_HashMurmur2A));

void BLI_hash_mm2a_init(BLI_HashMurmur2A *mm2, uint32_t seed)
{
  bld_hash_mm2a_init(reinterpret_cast<State *>(mm2), seed);
}

void BLI_hash_mm2a_add(BLI_HashMurmur2A *mm2, const uchar *data, size_t len)
{
  bld_hash_mm2a_add(reinterpret_cast<State *>(mm2), data, len);
}

void BLI_hash_mm2a_add_int(BLI_HashMurmur2A *mm2, int data)
{
  bld_hash_mm2a_add_int(reinterpret_cast<State *>(mm2), uint32_t(data));
}

uint32_t BLI_hash_mm2a_end(BLI_HashMurmur2A *mm2)
{
  return bld_hash_mm2a_end(reinterpret_cast<State *>(mm2));
}

uint32_t BLI_hash_mm2(const uchar *data, size_t len, uint32_t seed)
{
  return bld_hash_mm2a_mm2(data, len, seed);
}

}  // namespace blender
