/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_tessellate.blood`. Splits the faces over threads. */

#include "BLI_array_utils.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_task.hh"

#include "BKE_mesh.hh"

#include "blender_blood.h"

namespace blender::bke::mesh {

using BloodVec = blender_vec3_V3;

static const BloodVec *ptr(const Span<float3> v)
{
  return reinterpret_cast<const BloodVec *>(v.data());
}

/* The triangles of a range of faces. */
static IndexRange tris_range(const OffsetIndices<int> faces, const IndexRange range)
{
  const int64_t last = range.one_after_last();
  return IndexRange::from_begin_end(
      poly_to_tri_count(int(range.start()), faces.data()[range.start()]),
      poly_to_tri_count(int(last), faces.data()[last]));
}

static void corner_tris_calc_impl(const Span<float3> positions,
                                  const OffsetIndices<int> faces,
                                  const Span<int> corner_verts,
                                  const Span<float3> face_normals,
                                  MutableSpan<int3> corner_tris)
{
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    MutableSpan<int3> tris = corner_tris.slice(tris_range(faces, range));
    bld_mesh_tessellate_faces(ptr(positions),
                              positions.size(),
                              faces.data().data(),
                              faces.data().size(),
                              corner_verts.data(),
                              corner_verts.size(),
                              ptr(face_normals),
                              face_normals.size(),
                              range.start(),
                              range.one_after_last(),
                              reinterpret_cast<int32_t (*)[3]>(tris.data()),
                              tris.size());
  });
}

void corner_tris_calc(const Span<float3> vert_positions,
                      const OffsetIndices<int> faces,
                      const Span<int> corner_verts,
                      MutableSpan<int3> corner_tris)
{
  corner_tris_calc_impl(vert_positions, faces, corner_verts, {}, corner_tris);
}

void corner_tris_calc_face_indices(const OffsetIndices<int> faces, MutableSpan<int> tri_faces)
{
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    MutableSpan<int> indices = tri_faces.slice(tris_range(faces, range));
    bld_mesh_tessellate_face_indices(faces.data().data(),
                                     faces.data().size(),
                                     range.start(),
                                     range.one_after_last(),
                                     indices.data(),
                                     indices.size());
  });
}

void corner_tris_calc_with_normals(const Span<float3> vert_positions,
                                   const OffsetIndices<int> faces,
                                   const Span<int> corner_verts,
                                   const Span<float3> face_normals,
                                   MutableSpan<int3> corner_tris)
{
  BLI_assert(!face_normals.is_empty() || faces.is_empty());
  corner_tris_calc_impl(vert_positions, faces, corner_verts, face_normals, corner_tris);
}

void vert_tris_from_corner_tris(const Span<int> corner_verts,
                                const Span<int3> corner_tris,
                                MutableSpan<int3> vert_tris)
{
  array_utils::gather(corner_verts, corner_tris.cast<int>(), vert_tris.cast<int>());
}

int3 corner_tri_get_real_edges(const Span<int2> edges,
                               const Span<int> corner_verts,
                               const Span<int> corner_edges,
                               const int3 &corner_tri)
{
  int3 real_edges;
  bld_mesh_tessellate_real_edges(reinterpret_cast<const int32_t (*)[2]>(edges.data()),
                                 edges.size(),
                                 corner_verts.data(),
                                 corner_verts.size(),
                                 corner_edges.data(),
                                 corner_edges.size(),
                                 &corner_tri.x,
                                 3,
                                 &real_edges.x,
                                 3);
  return real_edges;
}

}  // namespace blender::bke::mesh
