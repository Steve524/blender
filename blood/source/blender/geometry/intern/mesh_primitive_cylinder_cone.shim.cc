/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_primitive_cylinder_cone.blood`. */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_mesh_primitive_cylinder_cone.hh"
#include "GEO_mesh_primitive_line.hh"
#include "GEO_mesh_primitive_uv_sphere.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodConfig = blender_mesh_primitive_cylinder_cone_Config;
using BloodFloat2 = blender_mesh_primitive_cylinder_cone_Float2;

static_assert(sizeof(float2) == sizeof(BloodFloat2));
static_assert(sizeof(float3) == sizeof(blender_mesh_primitive_cylinder_cone_Float3));
static_assert(sizeof(int2) == sizeof(blender_mesh_primitive_cylinder_cone_Edge));

static void calculate_selection_outputs(const BloodConfig &config,
                                        const ConeAttributeOutputs &attribute_outputs,
                                        bke::MutableAttributeAccessor attributes)
{
  /* Populate "Top" selection output. */
  if (attribute_outputs.top_id) {
    const bool face = !config.top_is_point && ConeFillType(config.fill_type) != ConeFillType::None;
    if (bke::SpanAttributeWriter<bool> selection = attributes.lookup_or_add_for_write_span<bool>(
            *attribute_outputs.top_id, face ? bke::AttrDomain::Face : bke::AttrDomain::Point))
    {

      if (config.top_is_point) {
        selection.span.first() = true;
      }
      else {
        selection.span.slice(0, face ? config.top_faces_len : config.circle_segments).fill(true);
      }
      selection.finish();
    }
  }

  /* Populate "Bottom" selection output. */
  if (attribute_outputs.bottom_id) {
    const bool face = !config.bottom_is_point &&
                      ConeFillType(config.fill_type) != ConeFillType::None;
    if (bke::SpanAttributeWriter<bool> selection = attributes.lookup_or_add_for_write_span<bool>(
            *attribute_outputs.bottom_id, face ? bke::AttrDomain::Face : bke::AttrDomain::Point))
    {

      if (config.bottom_is_point) {
        selection.span[config.last_vert] = true;
      }
      else if (face) {
        selection.span.slice(config.bottom_faces_start, config.bottom_faces_len).fill(true);
      }
      else {
        selection.span.slice(config.last_ring_verts_start + 1, config.circle_segments).fill(true);
      }
      selection.finish();
    }
  }

  /* Populate "Side" selection output. */
  if (attribute_outputs.side_id) {
    if (bke::SpanAttributeWriter<bool> selection = attributes.lookup_or_add_for_write_span<bool>(
            *attribute_outputs.side_id, bke::AttrDomain::Face))
    {

      selection.span.slice(config.side_faces_start, config.side_faces_len).fill(true);
      selection.finish();
    }
  }
}

static void calculate_cone_uvs(const BloodConfig &config,
                               MutableSpan<BloodFloat2> circle,
                               Mesh *mesh,
                               const StringRef uv_map_id)
{
  bke::MutableAttributeAccessor attributes = mesh->attributes_for_write();
  bke::SpanAttributeWriter<float2> uv_attribute =
      attributes.lookup_or_add_for_write_only_span<float2>(uv_map_id, bke::AttrDomain::Corner);
  if (!uv_attribute) {
    return;
  }
  bld_mesh_primitive_cylinder_cone_uvs(&config,
                                       circle.data(),
                                       size_t(circle.size()),
                                       reinterpret_cast<BloodFloat2 *>(uv_attribute.span.data()),
                                       size_t(uv_attribute.span.size()));
  uv_attribute.finish();
}

static Mesh *create_vertex_mesh()
{
  /* Returns a mesh with a single vertex at the origin. */
  Mesh *mesh = BKE_mesh_new_nomain(1, 0, 0, 0);
  mesh->vert_positions_for_write().first() = float3(0);
  return mesh;
}

static Bounds<float3> calculate_bounds_cylinder(const BloodConfig &config)
{
  return geometry::calculate_bounds_radial_primitive(
      config.radius_top, config.radius_bottom, config.circle_segments, config.height);
}

Mesh *create_cylinder_or_cone_mesh(const float radius_top,
                                   const float radius_bottom,
                                   const float depth,
                                   const int circle_segments,
                                   const int side_segments,
                                   const int fill_segments,
                                   const ConeFillType fill_type,
                                   ConeAttributeOutputs &attribute_outputs)
{
  const BloodConfig config = bld_mesh_primitive_cylinder_cone_config(radius_top,
                                                                     radius_bottom,
                                                                     depth,
                                                                     circle_segments,
                                                                     side_segments,
                                                                     fill_segments,
                                                                     int(fill_type));

  /* Handle the case of a line / single point before everything else to avoid
   * the need to check for it later. */
  if (config.top_is_point && config.bottom_is_point) {
    Mesh *mesh;
    if (config.height == 0.0f) {
      mesh = create_vertex_mesh();
    }
    else {
      const float z_delta = -2.0f * config.height / float(config.side_segments);
      const float3 start(0.0f, 0.0f, config.height);
      const float3 delta(0.0f, 0.0f, z_delta);
      mesh = create_line_mesh(start, delta, config.tot_verts);
    }
    if (attribute_outputs.uv_map_id) {
      /* There are no corners to map, add the (empty) attribute so callers can rely on it. */
      mesh->attributes_for_write().add<float2>(
          *attribute_outputs.uv_map_id, bke::AttrDomain::Corner, bke::AttributeInitConstruct());
    }
    return mesh;
  }

  Mesh *mesh = BKE_mesh_new_nomain(
      config.tot_verts, config.tot_edges, config.tot_faces, config.tot_corners);

  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  MutableSpan<int2> edges = mesh->edges_for_write();
  MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh->corner_edges_for_write();
  bke::mesh_smooth_set(*mesh, false);

  Array<BloodFloat2> circle(circle_segments);
  bld_mesh_primitive_cylinder_cone_verts(
      &config,
      circle.data(),
      size_t(circle.size()),
      reinterpret_cast<blender_mesh_primitive_cylinder_cone_Float3 *>(positions.data()),
      size_t(positions.size()));
  bld_mesh_primitive_cylinder_cone_edges(
      &config,
      reinterpret_cast<blender_mesh_primitive_cylinder_cone_Edge *>(edges.data()),
      size_t(edges.size()));
  bld_mesh_primitive_cylinder_cone_faces(&config,
                                         corner_verts.data(),
                                         size_t(corner_verts.size()),
                                         corner_edges.data(),
                                         size_t(corner_edges.size()),
                                         face_offsets.data(),
                                         size_t(config.tot_faces));
  offset_indices::accumulate_counts_to_offsets(face_offsets);
  if (attribute_outputs.uv_map_id) {
    calculate_cone_uvs(config, circle, mesh, *attribute_outputs.uv_map_id);
  }
  calculate_selection_outputs(config, attribute_outputs, mesh->attributes_for_write());

  mesh->tag_loose_verts_none();
  mesh->tag_loose_edges_none();
  mesh->tag_overlapping_none();
  mesh->bounds_set_eager(calculate_bounds_cylinder(config));

  return mesh;
}

}  // namespace blender::geometry
