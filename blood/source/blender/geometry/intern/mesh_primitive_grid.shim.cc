/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_primitive_grid.blood`. */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_mesh_primitive_grid.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodFloat3 = blender_mesh_primitive_grid_Float3;
using BloodEdge = blender_mesh_primitive_grid_Edge;
using BloodQuad = blender_mesh_primitive_grid_Quad;
using BloodQuadUVs = blender_mesh_primitive_grid_QuadUVs;

static_assert(sizeof(float3) == sizeof(BloodFloat3));
static_assert(sizeof(int2) == sizeof(BloodEdge));
static_assert(sizeof(int[4]) == sizeof(BloodQuad));
static_assert(sizeof(float2[4]) == sizeof(BloodQuadUVs));

static constexpr int64_t grain_size = 4096;

/** Call `fn(start, offset, size)` for groups of lines (rows or columns) with \a line_size items.
 */
template<typename Fn>
static void foreach_line_group(const int lines_num, const int line_size, const Fn &fn)
{
  if (lines_num < 1 || line_size < 1) {
    return;
  }
  const int64_t grain = std::max<int64_t>(1, grain_size / line_size);
  threading::parallel_for(IndexRange(lines_num), grain, [&](const IndexRange range) {
    fn(int(range.start()), range.start() * line_size, size_t(range.size() * line_size));
  });
}

Mesh *create_grid_mesh(const int verts_x,
                       const int verts_y,
                       const float size_x,
                       const float size_y,
                       const std::optional<StringRef> uv_map_id)
{
  BLI_assert(verts_x > 0 && verts_y > 0);
  const int edges_x = verts_x - 1;
  const int edges_y = verts_y - 1;
  const int verts_num = verts_x * verts_y;
  const int edges_num = edges_x * verts_y + edges_y * verts_x;
  const int faces_num = edges_x * edges_y;
  const int corners_num = faces_num * 4;

  Mesh *mesh = BKE_mesh_new_nomain(verts_num, edges_num, faces_num, corners_num);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  MutableSpan<int2> edges = mesh->edges_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh->corner_edges_for_write();
  bke::mesh_smooth_set(*mesh, false);

  bke::SpanAttributeWriter<float2> uv_attribute;
  if (uv_map_id && faces_num != 0) {
    uv_attribute = mesh->attributes_for_write().lookup_or_add_for_write_only_span<float2>(
        *uv_map_id, bke::AttrDomain::Corner);
  }

  const bool use_threading = verts_num > grain_size;
  const int64_t bytes_touched = positions.size_in_bytes() + edges.size_in_bytes() +
                                corner_verts.size_in_bytes() + corner_edges.size_in_bytes() +
                                (uv_attribute ? uv_attribute.span.size_in_bytes() : 0);

  BloodEdge *edges_ptr = reinterpret_cast<BloodEdge *>(edges.data());

  threading::memory_bandwidth_bound_task(bytes_touched, [&]() {
    threading::parallel_invoke(
        use_threading,
        [&]() { offset_indices::fill_constant_group_size(4, 0, mesh->face_offsets_for_write()); },
        [&]() {
          foreach_line_group(verts_x, verts_y, [&](int start, int64_t offset, size_t size) {
            bld_mesh_primitive_grid_positions(verts_x,
                                              verts_y,
                                              size_x,
                                              size_y,
                                              start,
                                              reinterpret_cast<BloodFloat3 *>(positions.data()) +
                                                  offset,
                                              size);
          });
        },
        [&]() {
          foreach_line_group(verts_x, edges_y, [&](int start, int64_t offset, size_t size) {
            bld_mesh_primitive_grid_y_edges(verts_y, start, edges_ptr + offset, size);
          });
        },
        [&]() {
          BloodEdge *x_edges_ptr = edges_ptr + int64_t(verts_x) * edges_y;
          foreach_line_group(verts_y, edges_x, [&](int start, int64_t offset, size_t size) {
            bld_mesh_primitive_grid_x_edges(verts_x, verts_y, start, x_edges_ptr + offset, size);
          });
        },
        [&]() {
          foreach_line_group(edges_x, edges_y, [&](int start, int64_t offset, size_t size) {
            bld_mesh_primitive_grid_corners(
                verts_x,
                verts_y,
                start,
                reinterpret_cast<BloodQuad *>(corner_verts.data()) + offset,
                size,
                reinterpret_cast<BloodQuad *>(corner_edges.data()) + offset,
                size);
          });
        },
        [&]() {
          if (!uv_attribute) {
            return;
          }
          foreach_line_group(edges_x, edges_y, [&](int start, int64_t offset, size_t size) {
            bld_mesh_primitive_grid_uvs(
                verts_x,
                verts_y,
                size_x,
                size_y,
                start,
                reinterpret_cast<BloodQuadUVs *>(uv_attribute.span.data()) + offset,
                size);
          });
        });
  });

  if (uv_attribute) {
    uv_attribute.finish();
  }

  if (verts_x > 1 || verts_y > 1) {
    mesh->tag_loose_verts_none();
  }
  if (verts_x > 1 && verts_y > 1) {
    mesh->tag_loose_edges_none();
  }
  mesh->tag_overlapping_none();

  const float3 bounds = float3(size_x * 0.5f, size_y * 0.5f, 0.0f);
  mesh->bounds_set_eager({-bounds, bounds});

  return mesh;
}

}  // namespace blender::geometry
