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

void fill_face_corner_edge_ptex_coords(const MeshLayout &layout,
                                       const IndexRange face,
                                       const int face_ptex_offset,
                                       const int corner,
                                       const bool flip,
                                       MutableSpan<PtexCoord> ptex_coords)
{
  BLI_assert(ptex_coords.size() == layout.resolution - 2);
  bld_subdiv_mesh_layout_edge_coords(layout.resolution,
                                     int(face.size()),
                                     face_ptex_offset,
                                     corner,
                                     flip,
                                     ptr(ptex_coords),
                                     ptex_coords.size());
}

void fill_inner_vert_ptex_coords(const MeshLayout &layout,
                                 const Mesh &base_mesh,
                                 const Span<int> face_ptex_offset,
                                 const IndexRange base_faces,
                                 MutableSpan<PtexCoord> vert_ptex_coords)
{
  const Span<int> offsets = base_mesh.face_offsets();
  const OffsetIndices<int> inner_verts_by_face = layout.inner_verts_by_face();
  const IndexRange chunk_verts = inner_verts_by_face[base_faces];
  BLI_assert(vert_ptex_coords.size() == chunk_verts.size());
  threading::parallel_for(base_faces, layout.base_face_grain_size(), [&](const IndexRange range) {
    MutableSpan<PtexCoord> coords = vert_ptex_coords.slice(
        inner_verts_by_face[range].shift(-chunk_verts.start()));
    bld_subdiv_mesh_layout_inner_coords(layout.resolution,
                                        offsets.data(),
                                        offsets.size(),
                                        face_ptex_offset.data(),
                                        face_ptex_offset.size(),
                                        range.start(),
                                        range.one_after_last(),
                                        ptr(coords),
                                        coords.size());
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
