/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `annotations_geom.blood`: the stroke data. */

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_annotations.h"
#include "BKE_annotations_geom.h"

#include "DNA_gpencil_legacy_types.h"

#include "blender_blood.h"

namespace blender {

static Array<float3> stroke_positions(const bGPDstroke &gps)
{
  Array<float3> positions(gps.totpoints);
  for (const int i : positions.index_range()) {
    positions[i] = float3(&gps.points[i].x);
  }
  return positions;
}

static void stroke_fill_triangulate(bGPDstroke *gps, const Span<float3> positions)
{
  BLI_assert(gps->totpoints >= 3);
  gps->tot_triangles = gps->totpoints - 2;
  MEM_SAFE_DELETE(gps->triangles);
  gps->triangles = MEM_new_array<bGPDtriangle>(gps->tot_triangles, "GP Stroke triangulation");
  static_assert(sizeof(bGPDtriangle) == sizeof(blender_polyfill_2d_FillTri));

  blender_annotations_geom_Texture texture = {};
  texture.rotation = gps->uv_rotation;
  texture.scale = gps->uv_scale;
  texture.offset.x = gps->uv_translation[0];
  texture.offset.y = gps->uv_translation[1];
  Array<float2> uvs(gps->totpoints);
  bld_annotations_geom_fill(reinterpret_cast<const blender_vec3_V3 *>(positions.data()),
                            size_t(positions.size()),
                            &texture,
                            reinterpret_cast<blender_polyfill_2d_FillTri *>(gps->triangles),
                            size_t(gps->tot_triangles),
                            reinterpret_cast<blender_geom_V2 *>(uvs.data()),
                            size_t(uvs.size()));
  for (const int i : uvs.index_range()) {
    gps->points[i].uv_fill[0] = uvs[i].x;
    gps->points[i].uv_fill[1] = uvs[i].y;
  }
}

void BKE_annotation_stroke_geometry_update(bGPdata * /*gpd*/, bGPDstroke *gps)
{
  if (gps == nullptr) {
    return;
  }
  const Array<float3> positions = stroke_positions(*gps);
  if (gps->totpoints > 2) {
    stroke_fill_triangulate(gps, positions);
  }
  else {
    gps->tot_triangles = 0;
    MEM_SAFE_DELETE(gps->triangles);
  }

  /* Calculate the length of the stroke at each point. */
  Array<float> lengths(gps->totpoints);
  bld_annotations_geom_lengths(reinterpret_cast<const blender_vec3_V3 *>(positions.data()),
                               size_t(positions.size()),
                               lengths.data(),
                               size_t(lengths.size()));
  for (const int i : lengths.index_range()) {
    gps->points[i].uv_fac = lengths[i];
  }
}

}  // namespace blender
