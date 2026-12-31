/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `subdiv_mesh_layout.blood`: the meshes, the threads and a small
 * function. */

#include "BLI_index_mask.hh"
#include "BLI_task.hh"

#include "BKE_subdiv_mesh_layout.hh"

#include "DNA_mesh_types.h"

#include "blender_blood.h"

namespace blender::bke::subdiv {

using BloodCoord = blender_subdiv_layout_PatchCoord;
using BloodEdge = blender_subdiv_layout_Edge;

static_assert(sizeof(BloodCoord) == sizeof(PtexCoord));
static_assert(offsetof(BloodCoord, uv) == offsetof(PtexCoord, uv));
static_assert(sizeof(BloodEdge) == sizeof(int2));

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_EDGES(span) reinterpret_cast<const BloodEdge *>((span).data()), size_t((span).size())
#define BLOOD_COORDS(span) reinterpret_cast<BloodCoord *>((span).data()), size_t((span).size())

/** Without faces, #Mesh::face_offsets gives no pointer but a size of 1, which Blood doesn't allow.
 */
static Span<int> face_offsets(const Mesh &mesh)
{
  return mesh.faces_num == 0 ? Span<int>() : mesh.face_offsets();
}

static blender_subdiv_layout_Layout to_blood(const MeshLayout &layout)
{
  blender_subdiv_layout_Layout result = {};
  result.resolution = layout.resolution;
  result.edge_verts = layout.edge_verts_start;
  result.inner_verts = layout.inner_verts_start;
  result.inner_edges = layout.inner_edges_start;
  return result;
}

MeshLayout build_mesh_layout(const Mesh &coarse_mesh, const int resolution)
{
  MeshLayout layout;
  layout.resolution = resolution;
  layout.edge_verts_start = coarse_mesh.verts_num;
  layout.inner_verts_start = layout.edge_verts_start + coarse_mesh.edges_num * (resolution - 2);
  layout.inner_edges_start = coarse_mesh.edges_num * (resolution - 1);
  layout.inner_vert_offsets.reinitialize(coarse_mesh.faces_num + 1);
  layout.inner_edge_offsets.reinitialize(coarse_mesh.faces_num + 1);
  layout.face_offsets.reinitialize(coarse_mesh.faces_num + 1);

  blender_subdiv_layout_Totals totals = {};
  bld_subdiv_mesh_layout_build(BLOOD_SPAN(face_offsets(coarse_mesh)),
                               resolution,
                               BLOOD_SPAN(layout.inner_vert_offsets),
                               BLOOD_SPAN(layout.inner_edge_offsets),
                               BLOOD_SPAN(layout.face_offsets),
                               &totals);

  layout.verts_num = layout.inner_verts_start + totals.verts;
  layout.edges_num = layout.inner_edges_start + totals.edges;
  layout.faces_num = totals.faces;
  layout.corners_num = totals.faces * 4;
  return layout;
}

PtexCoord face_corner_ptex_coord(const IndexRange face,
                                 const int face_ptex_offset,
                                 const int corner)
{
  if (face.size() == 4) {
    static constexpr float2 quad_uvs[4] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    return {face_ptex_offset, quad_uvs[corner]};
  }
  return {face_ptex_offset + corner, float2(0.0f)};
}

/* This stays in C++ since it is called for each base edge, where a call to Blood takes longer than
 * the work. */
void fill_face_corner_edge_ptex_coords(const MeshLayout &layout,
                                       const IndexRange face,
                                       const int face_ptex_offset,
                                       const int corner,
                                       const bool flip,
                                       MutableSpan<PtexCoord> ptex_coords)
{
  const int resolution = layout.resolution;
  const int num_subdiv_vertices_per_coarse_edge = resolution - 2;
  BLI_assert(ptex_coords.size() == num_subdiv_vertices_per_coarse_edge);
  if (num_subdiv_vertices_per_coarse_edge <= 0) {
    return;
  }
  if (face.size() == 4) {
    const int resolution_1 = resolution - 1;
    const float inv_resolution_1 = 1.0f / float(resolution_1);
    for (int vert_index = 0; vert_index < num_subdiv_vertices_per_coarse_edge; vert_index++) {
      float fac = (vert_index + 1) * inv_resolution_1;
      if (flip) {
        fac = 1.0f - fac;
      }
      if (corner >= 2) {
        fac = 1.0f - fac;
      }
      float u, v;
      if ((corner & 1) == 0) {
        u = fac;
        v = (corner == 2) ? 1.0f : 0.0f;
      }
      else {
        u = (corner == 1) ? 1.0f : 0.0f;
        v = fac;
      }
      ptex_coords[vert_index] = {face_ptex_offset, float2(u, v)};
    }
    return;
  }
  /* The first half of the edge is in the ptex face of the corner, the second half is in the ptex
   * face of the next corner. */
  const int num_vertices_per_ptex_edge = ((resolution >> 1) + 1);
  const float inv_ptex_resolution_1 = 1.0f / float(num_vertices_per_ptex_edge - 1);
  const int ptex_face_index = face_ptex_offset + corner;
  const int next_corner = (corner + 1) % face.size();
  const int next_ptex_face_index = face_ptex_offset + next_corner;
  int subdiv_vert_index = 0;
  int vert_delta = 1;
  if (flip) {
    subdiv_vert_index += num_subdiv_vertices_per_coarse_edge - 1;
    vert_delta = -1;
  }
  for (int vert_index = 1; vert_index < num_vertices_per_ptex_edge;
       vert_index++, subdiv_vert_index += vert_delta)
  {
    const float u = vert_index * inv_ptex_resolution_1;
    ptex_coords[subdiv_vert_index] = {ptex_face_index, float2(u, 0.0f)};
  }
  for (int vert_index = 1; vert_index < num_vertices_per_ptex_edge - 1;
       vert_index++, subdiv_vert_index += vert_delta)
  {
    const float v = 1.0f - vert_index * inv_ptex_resolution_1;
    ptex_coords[subdiv_vert_index] = {next_ptex_face_index, float2(0.0f, v)};
  }
}

void fill_inner_vert_ptex_coords(const MeshLayout &layout,
                                 const Mesh &base_mesh,
                                 const Span<int> face_ptex_offset,
                                 const IndexRange base_faces,
                                 MutableSpan<PtexCoord> vert_ptex_coords)
{
  BLI_assert(vert_ptex_coords.size() == layout.inner_verts_by_face()[base_faces].size());
  threading::parallel_for(base_faces, layout.base_face_grain_size(), [&](const IndexRange range) {
    bld_subdiv_mesh_layout_inner_vert_coords(size_t(range.start()),
                                             size_t(range.one_after_last()),
                                             size_t(base_faces.start()),
                                             layout.resolution,
                                             BLOOD_SPAN(face_offsets(base_mesh)),
                                             BLOOD_SPAN(face_ptex_offset),
                                             BLOOD_SPAN(layout.inner_vert_offsets),
                                             BLOOD_COORDS(vert_ptex_coords));
  });
}

void fill_base_edge_edges(const MeshLayout &layout,
                          const Span<int2> base_edges,
                          const IndexMask &selection,
                          MutableSpan<int2> edges)
{
  const int edges_num = layout.resolution - 1;
  BLI_assert(edges.size() == selection.size() * edges_num);
  const std::optional<IndexRange> range = selection.to_range();
  Array<int> indices;
  if (!range) {
    indices.reinitialize(selection.size());
    selection.to_indices<int>(indices);
  }
  const blender_subdiv_layout_Layout blood_layout = to_blood(layout);
  threading::parallel_for(selection.index_range(), 1024, [&](const IndexRange chunk) {
    MutableSpan<int2> chunk_edges = edges.slice(chunk.start() * edges_num,
                                                chunk.size() * edges_num);
    const Span<int> chunk_indices = range ? Span<int>() : indices.as_span().slice(chunk);
    bld_subdiv_mesh_layout_split_edges(&blood_layout,
                                       BLOOD_EDGES(base_edges),
                                       range ? size_t(range->start() + chunk.start()) : 0,
                                       BLOOD_SPAN(chunk_indices),
                                       reinterpret_cast<BloodEdge *>(chunk_edges.data()),
                                       size_t(chunk_edges.size()));
  });
}

void fill_inner_edges(const MeshLayout &layout, const Mesh &base_mesh, MutableSpan<int2> edges)
{
  BLI_assert(edges.size() == layout.inner_edges_by_face().total_size());
  const blender_subdiv_layout_Layout blood_layout = to_blood(layout);
  threading::parallel_for(
      IndexRange(base_mesh.faces_num), layout.base_face_grain_size(), [&](const IndexRange range) {
        bld_subdiv_mesh_layout_inner_edges(size_t(range.start()),
                                           size_t(range.one_after_last()),
                                           &blood_layout,
                                           BLOOD_EDGES(base_mesh.edges()),
                                           BLOOD_SPAN(face_offsets(base_mesh)),
                                           BLOOD_SPAN(base_mesh.corner_verts()),
                                           BLOOD_SPAN(base_mesh.corner_edges()),
                                           BLOOD_SPAN(layout.inner_vert_offsets),
                                           BLOOD_SPAN(layout.inner_edge_offsets),
                                           reinterpret_cast<BloodEdge *>(edges.data()),
                                           size_t(edges.size()));
      });
}

/** All outputs can be empty. */
static void fill_corners(const MeshLayout &layout,
                         const Mesh &base_mesh,
                         const Span<int> face_ptex_offset,
                         const IndexRange base_faces,
                         MutableSpan<int> corner_verts,
                         MutableSpan<int> corner_edges,
                         MutableSpan<PtexCoord> corner_ptex_coords,
                         MutableSpan<int> face_base_corners)
{
  const blender_subdiv_layout_Layout blood_layout = to_blood(layout);
  threading::parallel_for(base_faces, layout.base_face_grain_size(), [&](const IndexRange range) {
    bld_subdiv_mesh_layout_corners(size_t(range.start()),
                                   size_t(range.one_after_last()),
                                   size_t(base_faces.start()),
                                   &blood_layout,
                                   BLOOD_EDGES(base_mesh.edges()),
                                   BLOOD_SPAN(face_offsets(base_mesh)),
                                   BLOOD_SPAN(base_mesh.corner_verts()),
                                   BLOOD_SPAN(base_mesh.corner_edges()),
                                   BLOOD_SPAN(layout.inner_vert_offsets),
                                   BLOOD_SPAN(layout.inner_edge_offsets),
                                   BLOOD_SPAN(layout.face_offsets),
                                   BLOOD_SPAN(face_ptex_offset),
                                   BLOOD_SPAN(corner_verts),
                                   BLOOD_SPAN(corner_edges),
                                   BLOOD_COORDS(corner_ptex_coords),
                                   BLOOD_SPAN(face_base_corners));
  });
}

void fill_corner_verts_and_edges(const MeshLayout &layout,
                                 const Mesh &base_mesh,
                                 const IndexRange base_faces,
                                 MutableSpan<int> corner_verts,
                                 MutableSpan<int> corner_edges)
{
  fill_corners(layout, base_mesh, {}, base_faces, corner_verts, corner_edges, {}, {});
}

void fill_corner_ptex_coords(const MeshLayout &layout,
                             const Mesh &base_mesh,
                             const Span<int> face_ptex_offset,
                             const IndexRange base_faces,
                             MutableSpan<PtexCoord> corner_ptex_coords,
                             MutableSpan<int> face_base_corners)
{
  fill_corners(layout,
               base_mesh,
               face_ptex_offset,
               base_faces,
               {},
               {},
               corner_ptex_coords,
               face_base_corners);
}

}  // namespace blender::bke::subdiv
