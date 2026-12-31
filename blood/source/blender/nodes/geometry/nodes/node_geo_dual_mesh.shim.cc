/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_dual_mesh.blood`: sockets, fields, attributes, threads and registration.
 */

#include <algorithm>

#include "BLI_array_utils.hh"
#include "BLI_task.hh"

#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_randomize.hh"

#include "node_geometry_util.hh"

#include "mesh_util.hh"

namespace blender::nodes::node_geo_dual_mesh_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh to compute the dual of");
  b.add_output<decl::Geometry>("Dual Mesh"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Keep Boundaries"_ustr)
      .default_value(false)
      .description(
          "Keep non-manifold boundaries of the input mesh in place by avoiding the dual "
          "transformation there");
}

enum class VertexType : int8_t {
  Loose = 0,       /* Either no edges connected or only loose edges connected. */
  Normal = 1,      /* A normal vertex. */
  Boundary = 2,    /* A vertex on a boundary edge. */
  NonManifold = 3, /* A vertex on a non-manifold edge. */
};

/**
 * Transfers the attributes from the original mesh to the new mesh using the following logic:
 * - If the attribute was on the face domain it is now on the point domain, and this is true
 *   for all faces, so we can just copy these.
 * - If the attribute was on the vertex domain there are three cases:
 *   - It was a 'bad' vertex so it is not in the dual mesh, and we can just ignore it
 *   - It was a normal vertex so it has a corresponding face in the dual mesh to which we can
 *     transfer.
 *   - It was a boundary vertex so it has a corresponding face, if keep_boundaries is true.
 *     Otherwise we can just ignore it.
 * - If the attribute was on the edge domain we lookup for the new edges which edge it originated
 *   from using `new_to_old_edges_map`. We have to do it in this reverse order, because there can
 *   be more edges in the new mesh if keep boundaries is on.
 * - We do the same thing for face corners as we do for edges.
 *
 * Some of the vertices (on the boundary) in the dual mesh don't come from faces, but from edges or
 * vertices. For these the `boundary_vertex_to_relevant_face_map` is used, which maps them to the
 * closest face.
 */
static void transfer_attributes(
    const Span<VertexType> vertex_types,
    const bool keep_boundaries,
    const Span<int> new_to_old_edges_map,
    const Span<int> new_to_old_face_corners_map,
    const Span<std::pair<int, int>> boundary_vertex_to_relevant_face_map,
    const AttributeFilter &attribute_filter,
    const AttributeAccessor src_attributes,
    MutableAttributeAccessor dst_attributes)
{
  /* Retrieve all attributes except for position which is handled manually.
   * Remove anonymous attributes that don't need to be propagated. */
  Set<StringRefNull> names = src_attributes.all_names();
  names.remove("position");
  names.remove(".edge_verts");
  names.remove(".corner_vert");
  names.remove(".corner_edge");
  names.remove("sharp_face");
  names.remove_if([&](const StringRef name) { return attribute_filter.allow_skip(name); });

  Array<int> new_face_to_old_vert;
  const auto ensure_vert_map = [&]() {
    if (!new_face_to_old_vert.is_empty()) {
      return;
    }
    const int src_size = src_attributes.domain_size(bke::AttrDomain::Point);
    const int dst_size = dst_attributes.domain_size(bke::AttrDomain::Face);
    new_face_to_old_vert.reinitialize(dst_size);
    if (keep_boundaries) {
      int out_i = 0;
      for (const int i : IndexRange(src_size)) {
        if (ELEM(vertex_types[i], VertexType::Normal, VertexType::Boundary)) {
          new_face_to_old_vert[out_i] = i;
          out_i++;
        }
      }
    }
    else {
      int out_i = 0;
      for (const int i : IndexRange(src_size)) {
        if (vertex_types[i] == VertexType::Normal) {
          new_face_to_old_vert[out_i] = i;
          out_i++;
        }
      }
    }
  };

  IndexMaskMemory memory;
  IndexMask boundary_vert_mask;
  Array<int> boundary_vert_src_face;
  const auto ensure_face_map = [&]() {
    if (!boundary_vert_src_face.is_empty()) {
      return;
    }
    Array<int> boundary_verts(boundary_vertex_to_relevant_face_map.size());
    for (const int i : boundary_vertex_to_relevant_face_map.index_range()) {
      boundary_verts[i] = boundary_vertex_to_relevant_face_map[i].first;
    }
    boundary_vert_mask = IndexMask::from_indices(boundary_verts.as_span(), memory);
    boundary_vert_src_face.reinitialize(boundary_vert_mask.min_array_size());
    boundary_vert_mask.foreach_index(
        [&](const int i, const int pos) {
          boundary_vert_src_face[i] = boundary_vertex_to_relevant_face_map[pos].second;
        },
        exec_mode::grain_size(8196));
  };

  for (const StringRef name : names) {
    GAttributeReader src = src_attributes.lookup(name);

    AttrDomain out_domain;
    if (src.domain == AttrDomain::Face) {
      out_domain = AttrDomain::Point;
    }
    else if (src.domain == AttrDomain::Point) {
      out_domain = AttrDomain::Face;
    }
    else {
      /* Edges and Face Corners. */
      out_domain = src.domain;
    }

    const bke::AttrType data_type = bke::cpp_type_to_attribute_type(src.varray.type());
    const CommonVArrayInfo info = src.varray.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const GPointer value(src.varray.type(), info.data);
      if (dst_attributes.add(name, out_domain, data_type, bke::AttributeInitValue(value))) {
        continue;
      }
    }

    GSpanAttributeWriter dst = dst_attributes.lookup_or_add_for_write_only_span(
        name, out_domain, data_type);
    if (!dst) {
      continue;
    }

    switch (src.domain) {
      case AttrDomain::Point:
        ensure_vert_map();
        array_utils::gather(*src, new_face_to_old_vert, dst.span);
        break;
      case AttrDomain::Edge:
        array_utils::gather(*src, new_to_old_edges_map, dst.span);
        break;
      case AttrDomain::Face: {
        const GVArraySpan src_span(*src);
        dst.span.take_front(src_span.size()).copy_from(src_span);
        if (keep_boundaries) {
          ensure_face_map();
          array_utils::gather(src.varray,
                              boundary_vert_src_face,
                              boundary_vert_mask,
                              dst.span.take_front(boundary_vert_src_face.size()));
        }
        break;
      }
      case AttrDomain::Corner:
        array_utils::gather(*src, new_to_old_face_corners_map, dst.span);
        break;
      default:
        BLI_assert_unreachable();
    }
    dst.finish();
  }
}

/**
 * Calculate the barycentric dual of a mesh. The dual is only "dual" in terms of connectivity,
 * i.e. applying the function twice will give the same vertices, edges, and faces, but not the
 * same positions. When the option "Keep Boundaries" is selected the connectivity is no
 * longer dual.
 *
 * For the dual mesh of a manifold input mesh:
 * - The vertices are at the centers of the faces of the input mesh.
 * - The edges connect the two vertices created from the two faces next to the edge in the input
 *   mesh.
 * - The faces are at the vertices of the input mesh.
 *
 * Some special cases are needed for boundaries and non-manifold geometry.
 */
static Mesh *calc_dual_mesh(const Mesh &src_mesh,
                            const bool keep_boundaries,
                            const AttributeFilter &attribute_filter)
{
  const Span<float3> src_positions = src_mesh.vert_positions();
  const Span<int2> src_edges = src_mesh.edges();
  const Span<int> src_corner_verts = src_mesh.corner_verts();
  const Span<int> src_corner_edges = src_mesh.corner_edges();

  const int verts_num = src_mesh.verts_num;
  const int edges_num = src_mesh.edges_num;
  const int corners_num = src_mesh.corners_num;
  const Span<int> face_offsets = blood_face_offsets(src_mesh);

  Array<VertexType> vertex_types(verts_num);
  Array<uint8_t> edge_types(edges_num);
  uint8_t *vertex_types_ptr = reinterpret_cast<uint8_t *>(vertex_types.data());
  bld_node_dual_mesh_find_boundaries(BLOOD_EDGES(src_edges),
                                     BLOOD_SPAN(src_corner_edges),
                                     vertex_types_ptr,
                                     verts_num,
                                     BLOOD_SPAN(edge_types));

  /* Stores the indices of the faces connected to the vertex. Because the faces are looped
   * over in order of their indices, the face's indices will be sorted in ascending order.
   * (This can change once they are sorted below). */
  Array<int> vert_to_face_indices = src_mesh.vert_to_face_map().data;
  const Span<int> vert_to_face_offsets = src_mesh.vert_to_face_map().offsets.data();

  /* Both have a value for each face of each vertex. */
  Array<int> shared_edges(vert_to_face_indices.size());
  Array<int> sorted_corners(vert_to_face_indices.size());
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    bld_node_dual_mesh_sort_all(BLOOD_EDGES(src_edges),
                                BLOOD_SPAN(face_offsets),
                                BLOOD_SPAN(src_corner_verts),
                                BLOOD_SPAN(src_corner_edges),
                                BLOOD_SPAN(edge_types),
                                BLOOD_SPAN(vert_to_face_offsets),
                                keep_boundaries,
                                range.start(),
                                range.size(),
                                vertex_types_ptr,
                                verts_num,
                                BLOOD_SPAN(vert_to_face_indices),
                                BLOOD_SPAN(shared_edges),
                                BLOOD_SPAN(sorted_corners));
  });

  /* The largest possible sizes, see `node_geo_dual_mesh.blood`. */
  Array<float3> vert_positions(int64_t(src_mesh.faces_num) + edges_num + verts_num);
  Array<int2> new_edges(int64_t(edges_num) + int64_t(verts_num) * 5);
  Array<int> new_to_old_edges_map(new_edges.size());
  Array<int> corner_verts(int64_t(corners_num) + int64_t(verts_num) * 3);
  Array<int> corner_edges(corner_verts.size());
  Array<int> new_to_old_face_corners_map(corner_verts.size());
  Array<int> face_sizes(verts_num);
  /* Stores the index of the vertex in the dual and the face it should get the attribute from. */
  Array<std::pair<int, int>> boundary_vertex_to_relevant_face_map(int64_t(verts_num) * 3);
  static_assert(sizeof(std::pair<int, int>) == sizeof(blender_nodes_geo_dual_mesh_BoundaryVert));

  blender_nodes_geo_dual_mesh_Counts counts = {};
  bld_node_dual_mesh_build(BLOOD_VECTORS(src_positions),
                           BLOOD_EDGES(src_edges),
                           BLOOD_SPAN(face_offsets),
                           BLOOD_SPAN(src_corner_verts),
                           BLOOD_SPAN(src_corner_edges),
                           BLOOD_SPAN(edge_types),
                           BLOOD_SPAN(vert_to_face_offsets),
                           BLOOD_SPAN(vert_to_face_indices.as_span()),
                           BLOOD_SPAN(shared_edges.as_span()),
                           BLOOD_SPAN(sorted_corners.as_span()),
                           keep_boundaries,
                           vertex_types_ptr,
                           verts_num,
                           BLOOD_VECTORS(vert_positions.as_mutable_span()),
                           BLOOD_EDGES(new_edges.as_mutable_span()),
                           BLOOD_SPAN(new_to_old_edges_map),
                           BLOOD_SPAN(corner_verts),
                           BLOOD_SPAN(corner_edges),
                           BLOOD_SPAN(new_to_old_face_corners_map),
                           BLOOD_SPAN(face_sizes),
                           reinterpret_cast<blender_nodes_geo_dual_mesh_BoundaryVert *>(
                               boundary_vertex_to_relevant_face_map.data()),
                           boundary_vertex_to_relevant_face_map.size(),
                           &counts);
  MutableSpan<std::pair<int, int>> boundary_verts =
      boundary_vertex_to_relevant_face_map.as_mutable_span().take_front(counts.boundary_verts);

  Mesh *mesh_out = BKE_mesh_new_nomain(counts.verts, counts.edges, counts.faces, counts.corners);
  bke::mesh_smooth_set(*mesh_out, false);

  std::ranges::sort(boundary_verts,
                    [](const auto &a, const auto &b) { return a.first < b.first; });

  transfer_attributes(vertex_types,
                      keep_boundaries,
                      new_to_old_edges_map.as_span().take_front(counts.edges),
                      new_to_old_face_corners_map.as_span().take_front(counts.corners),
                      boundary_verts,
                      attribute_filter,
                      src_mesh.attributes(),
                      mesh_out->attributes_for_write());

  mesh_out->vert_positions_for_write().copy_from(
      vert_positions.as_span().take_front(counts.verts));
  mesh_out->edges_for_write().copy_from(new_edges.as_span().take_front(counts.edges));

  if (mesh_out->faces_num > 0) {
    MutableSpan<int> dst_face_offsets = mesh_out->face_offsets_for_write();
    dst_face_offsets.drop_back(1).copy_from(face_sizes.as_span().take_front(counts.faces));
    offset_indices::accumulate_counts_to_offsets(dst_face_offsets);
  }
  mesh_out->corner_verts_for_write().copy_from(corner_verts.as_span().take_front(counts.corners));
  mesh_out->corner_edges_for_write().copy_from(corner_edges.as_span().take_front(counts.corners));

  return mesh_out;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const bool keep_boundaries = params.extract_input<bool>("Keep Boundaries"_ustr);
  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (const Mesh *mesh = geometry_set.get_mesh()) {
      Mesh *new_mesh = calc_dual_mesh(
          *mesh, keep_boundaries, params.get_attribute_filter("Dual Mesh"_ustr));
      geometry::debug_randomize_mesh_order(new_mesh);
      geometry_set.replace_mesh(new_mesh);
    }
  });
  params.set_output("Dual Mesh"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeDualMesh"_ustr, GEO_NODE_DUAL_MESH);
  ntype.ui_name = "Dual Mesh";
  ntype.ui_description = "Convert Faces into vertices and vertices into faces";
  ntype.enum_name_legacy = "DUAL_MESH";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_dual_mesh_cc
