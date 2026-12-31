/* SPDX-FileCopyrightText: 2018 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `subdiv_mesh_layout.blood`. Splits the faces over threads. */

#include "BLI_index_mask.hh"
#include "BLI_task.hh"

#include "BKE_subdiv_mesh_layout.hh"

#include "DNA_mesh_types.h"

#include "blender_blood.h"

namespace blender::bke::subdiv {

using BloodCoord = blender_subdiv_mesh_layout_Coord;
using BloodLayout = blender_subdiv_mesh_layout_Layout;

static_assert(sizeof(PtexCoord) == sizeof(BloodCoord));
static_assert(offsetof(PtexCoord, uv) == offsetof(BloodCoord, u));

static BloodCoord *ptr(MutableSpan<PtexCoord> coords)
{
  return reinterpret_cast<BloodCoord *>(coords.data());
}

static const int32_t (*ptr(const Span<int2> edges))[2]
{
  return reinterpret_cast<const int32_t (*)[2]>(edges.data());
}

static int32_t (*ptr(MutableSpan<int2> edges))[2]
{
  return reinterpret_cast<int32_t (*)[2]>(edges.data());
}

static BloodLayout get_layout(const MeshLayout &layout)
{
  return {layout.resolution,
          layout.edge_verts_start,
          layout.inner_verts_start,
          layout.inner_edges_start};
}

MeshLayout build_mesh_layout(const Mesh &coarse_mesh, const int resolution)
{
  MeshLayout layout;
  layout.resolution = resolution;
  /* Constant offsets in arrays. */
  layout.edge_verts_start = coarse_mesh.verts_num;
  layout.inner_verts_start = layout.edge_verts_start + coarse_mesh.edges_num * (resolution - 2);
  layout.inner_edges_start = coarse_mesh.edges_num * (resolution - 1);
  /* "Indexed" offsets. */
  layout.inner_vert_offsets.reinitialize(coarse_mesh.faces_num + 1);
  layout.inner_edge_offsets.reinitialize(coarse_mesh.faces_num + 1);
  layout.face_offsets.reinitialize(coarse_mesh.faces_num + 1);
  const Span<int> offsets = coarse_mesh.face_offsets();
  bld_subdiv_mesh_layout_offsets(resolution,
                                 offsets.data(),
                                 offsets.size(),
                                 layout.inner_vert_offsets.data(),
                                 layout.inner_vert_offsets.size(),
                                 layout.inner_edge_offsets.data(),
                                 layout.inner_edge_offsets.size(),
                                 layout.face_offsets.data(),
                                 layout.face_offsets.size());
  layout.verts_num = layout.inner_verts_start + layout.inner_vert_offsets.last();
  layout.edges_num = layout.inner_edges_start + layout.inner_edge_offsets.last();
  layout.faces_num = layout.face_offsets.last();
  layout.corners_num = layout.faces_num * 4;
  return layout;
}

PtexCoord face_corner_ptex_coord(const IndexRange face,
                                 const int face_ptex_offset,
                                 const int corner)
{
  /* Called for one corner at a time, that is faster without Blood. */
  if (face.size() == 4) {
    static constexpr float2 quad_uvs[4] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    return {face_ptex_offset, quad_uvs[corner]};
  }
  return {face_ptex_offset + corner, float2(0.0f)};
}

/* Called for one edge at a time, that is faster without Blood. */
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

/* The vertices inside of a face are too few for Blood to be faster. */

static void fill_inner_verts_quad(const int resolution,
                                  const int ptex_face,
                                  MutableSpan<PtexCoord> ptex_coords)
{
  const float step = 1.0f / float(resolution - 1);
  int i = 0;
  for (int y = 1; y < resolution - 1; y++) {
    const float v = y * step;
    for (int x = 1; x < resolution - 1; x++, i++) {
      ptex_coords[i] = {ptex_face, float2(x * step, v)};
    }
  }
}

static void fill_inner_verts_ngon(const int resolution,
                                  const int size,
                                  const int ptex_face,
                                  MutableSpan<PtexCoord> ptex_coords)
{
  const int ptex_resolution = (resolution >> 1) + 1;
  const float step = 1.0f / float(ptex_resolution - 1);
  ptex_coords[0] = {ptex_face, float2(1.0f, 1.0f)};
  int i = 1;
  for (int corner = 0; corner < size; corner++) {
    for (int y = 1; y < ptex_resolution - 1; y++) {
      const float v = y * step;
      for (int x = 1; x < ptex_resolution; x++, i++) {
        ptex_coords[i] = {ptex_face + corner, float2(x * step, v)};
      }
    }
  }
}

void fill_inner_vert_ptex_coords(const MeshLayout &layout,
                                 const Mesh &base_mesh,
                                 const Span<int> face_ptex_offset,
                                 const IndexRange base_faces,
                                 MutableSpan<PtexCoord> vert_ptex_coords)
{
  const OffsetIndices<int> faces = base_mesh.faces();
  const OffsetIndices<int> inner_verts_by_face = layout.inner_verts_by_face();
  const IndexRange chunk_verts = inner_verts_by_face[base_faces];
  BLI_assert(vert_ptex_coords.size() == chunk_verts.size());
  threading::parallel_for(base_faces, layout.base_face_grain_size(), [&](const IndexRange range) {
    for (const int face : range) {
      MutableSpan<PtexCoord> coords = vert_ptex_coords.slice(
          inner_verts_by_face[face].shift(-chunk_verts.start()));
      const int size = faces[face].size();
      if (size == 4) {
        fill_inner_verts_quad(layout.resolution, face_ptex_offset[face], coords);
      }
      else {
        fill_inner_verts_ngon(layout.resolution, size, face_ptex_offset[face], coords);
      }
    }
  });
}

void fill_base_edge_edges(const MeshLayout &layout,
                          const Span<int2> base_edges,
                          const IndexMask &selection,
                          MutableSpan<int2> edges)
{
  const int edges_num = layout.resolution - 1;
  BLI_assert(edges.size() == selection.size() * edges_num);
  const BloodLayout blood_layout = get_layout(layout);
  /* Avoid the indices if the selection is a range. */
  const std::optional<IndexRange> selection_range = selection.to_range();
  Array<int> indices(selection_range ? 0 : selection.size());
  if (!selection_range) {
    selection.to_indices<int>(indices);
  }
  threading::parallel_for(selection.index_range(), 1024, [&](const IndexRange range) {
    const Span<int> part = selection_range ? Span<int>() : indices.as_span().slice(range);
    MutableSpan<int2> dst = edges.slice(range.start() * edges_num, range.size() * edges_num);
    bld_subdiv_mesh_layout_base_edges(&blood_layout,
                                      ptr(base_edges),
                                      base_edges.size(),
                                      part.data(),
                                      part.size(),
                                      selection_range ? selection_range->start() + range.start() :
                                                        0,
                                      ptr(dst),
                                      dst.size());
  });
}

void fill_inner_edges(const MeshLayout &layout, const Mesh &base_mesh, MutableSpan<int2> edges)
{
  const Span<int2> base_edges = base_mesh.edges();
  const Span<int> offsets = base_mesh.face_offsets();
  const Span<int> corner_verts = base_mesh.corner_verts();
  const Span<int> corner_edges = base_mesh.corner_edges();
  const OffsetIndices<int> inner_edges_by_face = layout.inner_edges_by_face();
  BLI_assert(edges.size() == inner_edges_by_face.total_size());
  const BloodLayout blood_layout = get_layout(layout);
  threading::parallel_for(
      IndexRange(base_mesh.faces_num), layout.base_face_grain_size(), [&](const IndexRange range) {
        MutableSpan<int2> dst = edges.slice(inner_edges_by_face[range]);
        bld_subdiv_mesh_layout_inner_edges(&blood_layout,
                                           ptr(base_edges),
                                           base_edges.size(),
                                           offsets.data(),
                                           offsets.size(),
                                           corner_verts.data(),
                                           corner_verts.size(),
                                           corner_edges.data(),
                                           corner_edges.size(),
                                           layout.inner_vert_offsets.data(),
                                           layout.inner_vert_offsets.size(),
                                           range.start(),
                                           range.one_after_last(),
                                           ptr(dst),
                                           dst.size());
      });
}

/* The results are aligned with the corners or faces of `base_faces`, or empty. */
static void fill_corners(const MeshLayout &layout,
                         const Mesh &base_mesh,
                         const Span<int> face_ptex_offset,
                         const IndexRange base_faces,
                         MutableSpan<int> corner_verts,
                         MutableSpan<int> corner_edges,
                         MutableSpan<PtexCoord> corner_ptex_coords,
                         MutableSpan<int> face_base_corners)
{
  const Span<int2> base_edges = base_mesh.edges();
  const Span<int> offsets = base_mesh.face_offsets();
  const Span<int> base_corner_verts = base_mesh.corner_verts();
  const Span<int> base_corner_edges = base_mesh.corner_edges();
  const IndexRange chunk_faces = layout.faces_by_base_face()[base_faces];
  const IndexRange chunk_corners = layout.base_face_corners(base_faces);
  const BloodLayout blood_layout = get_layout(layout);
  threading::parallel_for(base_faces, layout.base_face_grain_size(), [&](const IndexRange range) {
    const IndexRange faces = layout.faces_by_base_face()[range].shift(-chunk_faces.start());
    const IndexRange corners = layout.base_face_corners(range).shift(-chunk_corners.start());
    const auto slice = [](auto span, const IndexRange part) {
      return span.is_empty() ? span : span.slice(part);
    };
    MutableSpan<int> verts = slice(corner_verts, corners);
    MutableSpan<int> edges = slice(corner_edges, corners);
    MutableSpan<PtexCoord> coords = slice(corner_ptex_coords, corners);
    MutableSpan<int> base_corners = slice(face_base_corners, faces);
    bld_subdiv_mesh_layout_corners(&blood_layout,
                                   ptr(base_edges),
                                   base_edges.size(),
                                   offsets.data(),
                                   offsets.size(),
                                   base_corner_verts.data(),
                                   base_corner_verts.size(),
                                   base_corner_edges.data(),
                                   base_corner_edges.size(),
                                   layout.inner_vert_offsets.data(),
                                   layout.inner_vert_offsets.size(),
                                   layout.inner_edge_offsets.data(),
                                   layout.inner_edge_offsets.size(),
                                   face_ptex_offset.data(),
                                   face_ptex_offset.size(),
                                   range.start(),
                                   range.one_after_last(),
                                   verts.data(),
                                   verts.size(),
                                   edges.data(),
                                   edges.size(),
                                   ptr(coords),
                                   coords.size(),
                                   base_corners.data(),
                                   base_corners.size());
  });
}

void fill_corner_verts_and_edges(const MeshLayout &layout,
                                 const Mesh &base_mesh,
                                 const IndexRange base_faces,
                                 MutableSpan<int> corner_verts,
                                 MutableSpan<int> corner_edges)
{
  /* The ptex face index is only used for the ptex coordinates. */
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
