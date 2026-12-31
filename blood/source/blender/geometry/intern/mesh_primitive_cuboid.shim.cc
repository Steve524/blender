/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_primitive_cuboid.blood`. */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"

#include "GEO_mesh_primitive_cuboid.hh"

#include "blender_blood.h"

namespace blender::geometry {

static_assert(sizeof(float3) == sizeof(blender_mesh_primitive_cuboid_Float3));
static_assert(sizeof(int[4]) == sizeof(blender_mesh_primitive_cuboid_Quad));
static_assert(sizeof(float2[4]) == sizeof(blender_mesh_primitive_cuboid_QuadUVs));

Mesh *create_cuboid_mesh(const float3 &size,
                         const int verts_x,
                         const int verts_y,
                         const int verts_z,
                         const std::optional<StringRef> uv_id)
{
  BLI_assert(verts_x > 1 && verts_y > 1 && verts_z > 1);
  const blender_mesh_primitive_cuboid_Counts counts = {verts_x, verts_y, verts_z};
  const int verts_num = bld_mesh_primitive_cuboid_verts_num(&counts);
  const int faces_num = bld_mesh_primitive_cuboid_faces_num(&counts);

  Mesh *mesh = BKE_mesh_new_nomain(verts_num, 0, faces_num, faces_num * 4);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  bke::mesh_smooth_set(*mesh, false);

  bld_mesh_primitive_cuboid_positions(
      reinterpret_cast<const blender_mesh_primitive_cuboid_Float3 *>(&size),
      &counts,
      reinterpret_cast<blender_mesh_primitive_cuboid_Float3 *>(positions.data()),
      size_t(positions.size()));
  offset_indices::fill_constant_group_size(4, 0, mesh->face_offsets_for_write());
  bld_mesh_primitive_cuboid_corner_verts(
      &counts,
      reinterpret_cast<blender_mesh_primitive_cuboid_Quad *>(corner_verts.data()),
      size_t(faces_num));
  bke::mesh_calc_edges(*mesh, false, false);

  if (uv_id) {
    bke::MutableAttributeAccessor attributes = mesh->attributes_for_write();
    bke::SpanAttributeWriter uv_attribute = attributes.ensure_for_write_only_span<float2>(
        *uv_id, bke::AttrDomain::Corner);
    bld_mesh_primitive_cuboid_uvs(
        &counts,
        reinterpret_cast<blender_mesh_primitive_cuboid_QuadUVs *>(uv_attribute.span.data()),
        size_t(uv_attribute.span.size() / 4));
    uv_attribute.finish();
  }

  const float3 bounds = size * 0.5f;
  mesh->bounds_set_eager({-bounds, bounds});
  mesh->tag_loose_verts_none();
  mesh->tag_overlapping_none();

  return mesh;
}

Mesh *create_cuboid_mesh(const float3 &size,
                         const int verts_x,
                         const int verts_y,
                         const int verts_z)
{
  return create_cuboid_mesh(size, verts_x, verts_y, verts_z, {});
}

}  // namespace blender::geometry
