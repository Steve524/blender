/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_primitive_uv_sphere.blood`. */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_mesh_primitive_uv_sphere.hh"

#include "blender_blood.h"

namespace blender::geometry {

static_assert(sizeof(float2) == sizeof(blender_mesh_primitive_uv_sphere_Float2));
static_assert(sizeof(float3) == sizeof(blender_mesh_primitive_uv_sphere_Float3));
static_assert(sizeof(int2) == sizeof(blender_mesh_primitive_uv_sphere_Edge));

static blender_mesh_primitive_uv_sphere_Float3 *ptr(MutableSpan<float3> data)
{
  return reinterpret_cast<blender_mesh_primitive_uv_sphere_Float3 *>(data.data());
}

static Bounds<float3> to_bounds(const blender_mesh_primitive_uv_sphere_Bounds &bounds)
{
  return {float3(bounds.min.x, bounds.min.y, bounds.min.z),
          float3(bounds.max.x, bounds.max.y, bounds.max.z)};
}

Bounds<float3> calculate_bounds_radial_primitive(const float radius_top,
                                                 const float radius_bottom,
                                                 const int segments,
                                                 const float height)
{
  return to_bounds(
      bld_mesh_primitive_uv_sphere_bounds_radial(radius_top, radius_bottom, segments, height));
}

Mesh *create_uv_sphere_mesh(const float radius,
                            const int segments,
                            const int rings,
                            const std::optional<StringRef> uv_map_id)
{
  const blender_mesh_primitive_uv_sphere_Counts counts = bld_mesh_primitive_uv_sphere_counts(
      segments, rings);
  Mesh *mesh = BKE_mesh_new_nomain(counts.verts, counts.edges, counts.faces, counts.corners);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  MutableSpan<int2> edges = mesh->edges_for_write();
  MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh->corner_edges_for_write();
  bke::mesh_smooth_set(*mesh, false);

  Vector<float3> vert_normals(mesh->verts_num);
  threading::parallel_invoke(
      1024 < segments * rings,
      [&]() {
        Array<float, 64> cosines(segments);
        Array<float, 64> sines(segments);
        bld_mesh_primitive_uv_sphere_verts(radius,
                                           rings,
                                           cosines.data(),
                                           size_t(segments),
                                           sines.data(),
                                           size_t(segments),
                                           ptr(positions),
                                           size_t(positions.size()),
                                           ptr(vert_normals),
                                           size_t(vert_normals.size()));
      },
      [&]() {
        bld_mesh_primitive_uv_sphere_edges(
            segments,
            rings,
            reinterpret_cast<blender_mesh_primitive_uv_sphere_Edge *>(edges.data()),
            size_t(edges.size()));
      },
      [&]() {
        bld_mesh_primitive_uv_sphere_face_sizes(
            segments, face_offsets.data(), size_t(counts.faces));
        offset_indices::accumulate_counts_to_offsets(face_offsets);
      },
      [&]() {
        bld_mesh_primitive_uv_sphere_corners(segments,
                                             rings,
                                             corner_verts.data(),
                                             size_t(corner_verts.size()),
                                             corner_edges.data(),
                                             size_t(corner_edges.size()));
      },
      [&]() {
        if (!uv_map_id) {
          return;
        }
        bke::MutableAttributeAccessor attributes = mesh->attributes_for_write();
        bke::SpanAttributeWriter<float2> uv_attribute =
            attributes.lookup_or_add_for_write_only_span<float2>(*uv_map_id,
                                                                 bke::AttrDomain::Corner);
        if (!uv_attribute) {
          return;
        }
        bld_mesh_primitive_uv_sphere_uvs(
            segments,
            rings,
            reinterpret_cast<blender_mesh_primitive_uv_sphere_Float2 *>(uv_attribute.span.data()),
            size_t(uv_attribute.span.size()));
        uv_attribute.finish();
      });

  bke::mesh_vert_normals_assign(*mesh, std::move(vert_normals));
  mesh->tag_loose_verts_none();
  mesh->tag_loose_edges_none();
  mesh->tag_overlapping_none();
  mesh->bounds_set_eager(to_bounds(bld_mesh_primitive_uv_sphere_bounds(radius, segments, rings)));

  return mesh;
}

}  // namespace blender::geometry
