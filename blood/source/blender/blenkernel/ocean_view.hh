/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* What Blood code needs to sample an ocean itself, without one call per vertex. */

#pragma once

#include "BLI_function_ref.hh"

#include "BKE_ocean.h"

#include "blender_blood.h"

namespace blender {

struct Ocean;

static_assert(sizeof(blender_ocean_Sample) == sizeof(OceanResult));
static_assert(offsetof(blender_ocean_Sample, foam) == offsetof(OceanResult, foam));
static_assert(offsetof(blender_ocean_Sample, e_minus) == offsetof(OceanResult, Eminus));
static_assert(offsetof(blender_ocean_Sample, e_plus) == offsetof(OceanResult, Eplus));

/* Call `fn` with the grids. Nobody can change them in the meantime. */
void ocean_read_grids(Ocean *oc, FunctionRef<void(const blender_ocean_Grids &grids)> fn);

/* The images of frame `f`, counted from the first one of the cache. */
blender_ocean_Frame ocean_cache_frame(const OceanCache *och, int f);

}  // namespace blender
