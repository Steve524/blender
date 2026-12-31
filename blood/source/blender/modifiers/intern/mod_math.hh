/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Passes spans to Blood, see `mod_math.blood`. Each macro gives the pointer and the size. */

#include "BLI_math_vector_types.hh"

#include "blender_blood.h"

namespace blender {

static_assert(sizeof(blender_mod_math_V3) == sizeof(float3));
static_assert(sizeof(blender_mod_math_Edge) == sizeof(int2));

inline const blender_mod_math_V3 *blood_v3(const float3 *v)
{
  return reinterpret_cast<const blender_mod_math_V3 *>(v);
}
inline blender_mod_math_V3 *blood_v3(float3 *v)
{
  return reinterpret_cast<blender_mod_math_V3 *>(v);
}
inline const blender_mod_math_Edge *blood_edges(const int2 *v)
{
  return reinterpret_cast<const blender_mod_math_Edge *>(v);
}
inline blender_mod_math_Edge *blood_edges(int2 *v)
{
  return reinterpret_cast<blender_mod_math_Edge *>(v);
}

}  // namespace blender

#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_V3(span) blood_v3((span).data()), size_t((span).size())
#define BLOOD_EDGES(span) blood_edges((span).data()), size_t((span).size())
