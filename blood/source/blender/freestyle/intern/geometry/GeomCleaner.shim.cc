/* SPDX-FileCopyrightText: 2012-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `GeomCleaner.blood`: the arrays, which the caller owns. The functions that sort and
 * compress vertices are not here, because nothing uses them. */

#include "BLI_array.hh"

#include "GeomCleaner.h"

#include "blender_blood.h"

namespace Freestyle {

using BloodVec3 = blender_vec3_V3;
static_assert(sizeof(BloodVec3) == sizeof(float[3]));

void GeomCleaner::CleanIndexedVertexArray(const float *iVertices,
                                          uint iVSize,
                                          const uint *iIndices,
                                          uint iISize,
                                          float **oVertices,
                                          uint *oVSize,
                                          uint **oIndices)
{
  const BloodVec3 *vertices = reinterpret_cast<const BloodVec3 *>(iVertices);
  const size_t vertices_num = iVSize / 3;
  blender::Array<uint> new_indices(vertices_num, 0);
  const size_t unique_num = bld_GeomCleaner_unique(
      vertices, vertices_num, new_indices.data(), vertices_num);

  *oVSize = uint(3 * unique_num);
  *oVertices = new float[*oVSize];
  bld_GeomCleaner_copy_unique(vertices,
                              vertices_num,
                              new_indices.data(),
                              vertices_num,
                              reinterpret_cast<BloodVec3 *>(*oVertices),
                              unique_num);

  *oIndices = new uint[iISize];
  bld_GeomCleaner_remap(iIndices, iISize, new_indices.data(), vertices_num, *oIndices, iISize);
}

} /* namespace Freestyle */
