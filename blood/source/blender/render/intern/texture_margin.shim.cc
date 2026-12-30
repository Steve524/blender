/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `texture_margin.blood`: reading the mesh, and the image filters between the steps. */

#include "BLI_array.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "RE_texture_margin.h"

#include "blender_blood.h"

namespace blender {

static void generate_margin(ImBuf *ibuf,
                            const char *mask,
                            const int margin,
                            const Span<float3> vert_positions,
                            const int edges_num,
                            const OffsetIndices<int> faces,
                            const Span<int> corner_edges,
                            const Span<int> corner_verts,
                            const Span<float2> uv_map,
                            const float uv_offset[2],
                            const bool conservative)
{
  const int64_t pixels_num = int64_t(ibuf->x) * int64_t(ibuf->y);
  if (pixels_num == 0) {
    return;
  }

  Array<int3> corner_tris(poly_to_tri_count(faces.size(), corner_edges.size()));
  bke::mesh::corner_tris_calc(vert_positions, faces, corner_verts, corner_tris);

  Array<int> tri_faces(corner_tris.size());
  bke::mesh::corner_tris_calc_face_indices(faces, tri_faces);

  Array<float2> tri_corners(corner_tris.size() * 3);
  for (const int64_t i : corner_tris.index_range()) {
    for (int a = 0; a < 3; a++) {
      const float2 &uv = uv_map[corner_tris[i][a]];
      tri_corners[i * 3 + a] = {(uv[0] - uv_offset[0]) * float(ibuf->x),
                                (uv[1] - uv_offset[1]) * float(ibuf->y)};
    }
  }

  /* A copy, since the filters and the lookup change it. */
  Array<uint8_t> new_mask(pixels_num, 0);
  if (mask) {
    new_mask.as_mutable_span().copy_from({reinterpret_cast<const uint8_t *>(mask), pixels_num});
  }

  Array<uint32_t> map(pixels_num, 0xFFFFFFFF);
  bld_texture_margin_rasterize(reinterpret_cast<const float (*)[2]>(tri_corners.data()),
                               tri_corners.size(),
                               tri_faces.data(),
                               tri_faces.size(),
                               ibuf->x,
                               ibuf->y,
                               conservative,
                               mask == nullptr,
                               map.data(),
                               map.size(),
                               new_mask.data(),
                               new_mask.size());

  {
    /* Extend (with averaging) by 2 pixels. Those will be overwritten, but it
     * helps linear interpolations on the edges of polygons. */
    Array<uint8_t> filter_mask = new_mask;
    IMB_filter_extend(ibuf, reinterpret_cast<char *>(filter_mask.data()), 2);
  }

  bld_texture_margin_grow(margin, ibuf->x, ibuf->y, map.data(), map.size());

  Array<int> other_corners(corner_edges.size());
  bld_texture_margin_link_corners(corner_edges.data(),
                                  corner_edges.size(),
                                  edges_num,
                                  other_corners.data(),
                                  other_corners.size());
  Array<int> corner_faces(corner_edges.size());
  for (const int64_t i : faces.index_range()) {
    corner_faces.as_mutable_span().slice(faces[i]).fill(int(i));
  }

  blender_render_texture_margin_Placement placement = {};
  placement.width = ibuf->x;
  placement.height = ibuf->y;
  placement.uv_offset[0] = uv_offset[0];
  placement.uv_offset[1] = uv_offset[1];
  float *float_data = ibuf->float_data_for_write();
  uint8_t *byte_data = ibuf->byte_data_for_write();
  bld_texture_margin_fill(map.data(),
                          map.size(),
                          &placement,
                          faces.data().data(),
                          faces.data().size(),
                          reinterpret_cast<const float (*)[2]>(uv_map.data()),
                          uv_map.size(),
                          other_corners.data(),
                          other_corners.size(),
                          corner_faces.data(),
                          corner_faces.size(),
                          float_data,
                          float_data ? pixels_num * 4 : 0,
                          byte_data,
                          byte_data ? pixels_num * 4 : 0,
                          new_mask.data(),
                          new_mask.size());

  /* Use the extend filter to fill in the missing pixels at the corners, not strictly correct, but
   * the visual difference seems very minimal. This also catches pixels we missed because of very
   * narrow polygons. */
  IMB_filter_extend(ibuf, reinterpret_cast<char *>(new_mask.data()), margin);
}

void RE_generate_texturemargin_adjacentfaces(ImBuf *ibuf,
                                             char *mask,
                                             const int margin,
                                             const Mesh *mesh,
                                             StringRef uv_layer,
                                             const float uv_offset[2],
                                             const bool conservative)
{
  const StringRef name = uv_layer.is_empty() ? mesh->active_uv_map_name() : uv_layer;
  const bke::AttributeAccessor attributes = mesh->attributes();
  const VArraySpan<float2> uv_map = *attributes.lookup<float2>(name, bke::AttrDomain::Corner);

  if (uv_map.size() == 0) {
    return;
  }

  generate_margin(ibuf,
                  mask,
                  margin,
                  mesh->vert_positions(),
                  mesh->edges_num,
                  mesh->faces(),
                  mesh->corner_edges(),
                  mesh->corner_verts(),
                  uv_map,
                  uv_offset,
                  conservative);
}

}  // namespace blender
