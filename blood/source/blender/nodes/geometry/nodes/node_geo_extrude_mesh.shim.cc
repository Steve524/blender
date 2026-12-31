/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_extrude_mesh.blood`: sockets, fields, attributes, threads and
 * registration. */

#include "BLI_array_utils.hh"
#include "BLI_generic_array.hh"
#include "BLI_listbase.hh"
#include "BLI_ranked_bit_span.hh"
#include "BLI_task.hh"
#include "BLI_vector_set.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"

#include "BKE_attribute_math.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_runtime.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_mesh_selection.hh"
#include "GEO_randomize.hh"

#include "NOD_rna_define.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "FN_multi_function_registry.hh"

#include "node_geometry_util.hh"

#include "mesh_util.hh"

namespace blender::nodes::node_geo_extrude_mesh_cc {

NODE_STORAGE_FUNCS(NodeGeometryExtrudeMesh)

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh to extrude elements of");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .evaluated_geometry_field()
      .hide_value();
  b.add_input<decl::Vector>("Offset"_ustr)
      .subtype(PROP_TRANSLATION)
      .default_input_type(NODE_DEFAULT_INPUT_NORMAL_FIELD)
      .evaluated_geometry_field();
  b.add_input<decl::Float>("Offset Scale"_ustr).default_value(1.0f).evaluated_geometry_field();
  auto &individual = b.add_input<decl::Bool>("Individual"_ustr)
                         .default_value(true)
                         .make_available([](bNode &node) {
                           node_storage(node).mode = GEO_NODE_EXTRUDE_MESH_FACES;
                         });
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry();
  b.add_output<decl::Bool>("Top"_ustr)
      .anonymous_attribute_output()
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE);
  b.add_output<decl::Bool>("Side"_ustr).anonymous_attribute_output();

  const bNode *node = b.node_or_null();
  if (node != nullptr) {
    const NodeGeometryExtrudeMesh &storage = node_storage(*node);
    const GeometryNodeExtrudeMeshMode mode = GeometryNodeExtrudeMeshMode(storage.mode);
    individual.available(mode == GEO_NODE_EXTRUDE_MESH_FACES);
  }
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "mode", UI_ITEM_NONE, "", ICON_NONE);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeGeometryExtrudeMesh *data = MEM_new<NodeGeometryExtrudeMesh>(__func__);
  data->mode = GEO_NODE_EXTRUDE_MESH_FACES;
  node->storage = data;
}

struct AttributeOutputs {
  std::optional<std::string> top_id;
  std::optional<std::string> side_id;
};

static void save_selection_as_attribute(MutableAttributeAccessor attributes,
                                        const StringRef name,
                                        const AttrDomain domain,
                                        const IndexMask &selection)
{
  BLI_assert(!attributes.contains(name));

  if (SpanAttributeWriter<bool> attribute = attributes.lookup_or_add_for_write_span<bool>(name,
                                                                                          domain))
  {
    selection.to_bools(attribute.span);
    attribute.finish();
  }
}

static void remove_non_propagated_attributes(MutableAttributeAccessor attributes,
                                             const AttributeFilter &attribute_filter)
{
  Vector<std::string> names_to_remove;
  for (const StringRefNull name : attributes.all_names()) {
    if (attribute_filter.allow_skip(name)) {
      names_to_remove.append(name);
    }
  }
  for (const StringRef name : names_to_remove) {
    attributes.remove(name);
  }
}

static void remove_unsupported_vert_data(Mesh &mesh)
{
  CustomData_free_layers(&mesh.vert_data, CD_ORCO);
  CustomData_free_layers(&mesh.vert_data, CD_SHAPEKEY);
  CustomData_free_layers(&mesh.vert_data, CD_CLOTH_ORCO);
}

static void remove_unsupported_corner_data(Mesh &mesh)
{
  CustomData_free_layers(&mesh.corner_data, CD_MDISPS);
  CustomData_free_layers(&mesh.corner_data, CD_MLOOPTANGENT);
  CustomData_free_layers(&mesh.corner_data, CD_GRID_PAINT_MASK);
}

static void expand_mesh(Mesh &mesh,
                        const int vert_expand,
                        const int edge_expand,
                        const int face_expand,
                        const int loop_expand)
{
  /* Remove types that aren't supported for interpolation in this node. */
  if (vert_expand != 0) {
    const int old_verts_num = mesh.verts_num;
    mesh.verts_num += vert_expand;
    CustomData_realloc(&mesh.vert_data, old_verts_num, mesh.verts_num);
    mesh.attribute_storage.wrap().resize(AttrDomain::Point, mesh.verts_num);
  }
  if (edge_expand != 0) {
    if (mesh.edges_num == 0) {
      mesh.attributes_for_write().add(
          ".edge_verts", AttrDomain::Edge, bke::AttrType::Int32_2D, bke::AttributeInitConstruct());
    }
    const int old_edges_num = mesh.edges_num;
    mesh.edges_num += edge_expand;
    CustomData_realloc(&mesh.edge_data, old_edges_num, mesh.edges_num);
    mesh.attribute_storage.wrap().resize(AttrDomain::Edge, mesh.edges_num);
  }
  if (face_expand != 0) {
    const int old_faces_num = mesh.faces_num;
    mesh.faces_num += face_expand;
    CustomData_realloc(&mesh.face_data, old_faces_num, mesh.faces_num);
    mesh.attribute_storage.wrap().resize(AttrDomain::Face, mesh.faces_num);
    implicit_sharing::resize_trivial_array(&mesh.face_offset_indices,
                                           &mesh.runtime->face_offsets_sharing_info,
                                           old_faces_num == 0 ? 0 : (old_faces_num + 1),
                                           mesh.faces_num + 1);
    /* Set common values for convenience. */
    mesh.face_offset_indices[0] = 0;
    mesh.face_offset_indices[mesh.faces_num] = mesh.corners_num + loop_expand;
  }
  if (loop_expand != 0) {
    if (mesh.corners_num == 0) {
      mesh.attributes_for_write().add(
          ".corner_vert", AttrDomain::Corner, bke::AttrType::Int32, bke::AttributeInitConstruct());
      mesh.attributes_for_write().add(
          ".corner_edge", AttrDomain::Corner, bke::AttrType::Int32, bke::AttributeInitConstruct());
    }
    const int old_loops_num = mesh.corners_num;
    mesh.corners_num += loop_expand;
    CustomData_realloc(&mesh.corner_data, old_loops_num, mesh.corners_num);
    mesh.attribute_storage.wrap().resize(AttrDomain::Corner, mesh.corners_num);
  }
}

static CustomData &mesh_custom_data_for_domain(Mesh &mesh, const AttrDomain domain)
{
  switch (domain) {
    case AttrDomain::Point:
      return mesh.vert_data;
    case AttrDomain::Edge:
      return mesh.edge_data;
    case AttrDomain::Face:
      return mesh.face_data;
    case AttrDomain::Corner:
      return mesh.corner_data;
    default:
      BLI_assert_unreachable();
      return mesh.vert_data;
  }
}

static std::optional<MutableSpan<int>> get_orig_index_layer(Mesh &mesh, const AttrDomain domain)
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  CustomData &custom_data = mesh_custom_data_for_domain(mesh, domain);
  if (int *orig_indices = static_cast<int *>(CustomData_get_layer_for_write(
          &custom_data, CD_ORIGINDEX, attributes.domain_size(domain))))
  {
    return MutableSpan<int>(orig_indices, attributes.domain_size(domain));
  }
  return std::nullopt;
}

template<typename SelectionT>
static GroupedSpan<int> gather_groups(const GroupedSpan<int> src_groups,
                                      const SelectionT &selection,
                                      Array<int> &r_offsets,
                                      Array<int> &r_indices)
{
  r_offsets.reinitialize(selection.size() + 1);
  const OffsetIndices<int> offsets = offset_indices::gather_selected_offsets(
      src_groups.offsets, selection, r_offsets);
  r_indices.reinitialize(offsets.total_size());
  array_utils::gather_group_to_group(
      src_groups.offsets, offsets, selection, src_groups.data, r_indices.as_mutable_span());
  return {offsets, r_indices};
}

/** Required to maintain behavior from DefaultPropagationMixer. */
static GPointer mixing_default_value(const CPPType &type)
{
  if (type.is<ColorGeometry4f>()) {
    static const ColorGeometry4f color(0.0f, 0.0f, 0.0f, 1.0f);
    return GPointer(type, &color);
  }
  if (type.is<ColorGeometry4b>()) {
    static const ColorGeometry4b color(0, 0, 0, 255);
    return GPointer(type, &color);
  }
  if (type.is<float4x4>()) {
    static const float4x4 matrix = float4x4::identity();
    return GPointer(type, &matrix);
  }
  return GPointer(type, type.default_value());
}

/** Mix the source values of each group. Groups without any source values get the default value. */
static void mix_groups_or_default(const GSpan src,
                                  const GroupedSpan<int> groups,
                                  const GPointer default_value,
                                  GMutableSpan dst)
{
  bke::attribute_math::mix_groups(src, groups, dst);
  IndexMaskMemory memory;
  const IndexMask empty_groups = IndexMask::from_predicate(
      groups.offsets.index_range(),
      memory,
      [&](const int64_t i) { return groups.offsets[i].is_empty(); },
      exec_mode::grain_size(4096));
  dst.type().fill_assign_indices(default_value.get(), dst.data(), empty_groups);
}

static void mix_groups_or_default(const GSpan src, const GroupedSpan<int> groups, GMutableSpan dst)
{
  mix_groups_or_default(src, groups, mixing_default_value(src.type()), dst);
}

using IDsByDomain = std::array<Vector<StringRef>, ATTR_DOMAIN_NUM>;

static IDsByDomain get_transfer_attribute_names(const AttributeAccessor attributes,
                                                const Set<StringRef> &skip)
{
  IDsByDomain names_by_domain;
  attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.storage_type == bke::GList::StorageType::Single) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (skip.contains(iter.name)) {
      return;
    }
    names_by_domain[int(iter.domain)].append(iter.name);
  });
  return names_by_domain;
}

static bool is_empty_domain(const AttributeAccessor attributes,
                            const Set<StringRef> &skip,
                            const AttrDomain domain)
{
  bool is_empty = true;
  attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (iter.domain != domain) {
      return;
    }
    if (skip.contains(iter.name)) {
      return;
    }
    is_empty = false;
    iter.stop();
  });
  return is_empty;
}

static void gather_attributes(MutableAttributeAccessor attributes,
                              const Span<StringRef> names,
                              const Span<int> indices,
                              const IndexRange new_range)
{
  for (const StringRef name : names) {
    GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
    array_utils::gather(attribute.span, indices, attribute.span.slice(new_range));
    attribute.finish();
  }
}

static void gather_attributes(MutableAttributeAccessor attributes,
                              const Span<StringRef> names,
                              const IndexMask &indices,
                              const IndexRange new_range)
{
  for (const StringRef name : names) {
    GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
    array_utils::gather(attribute.span, indices, attribute.span.slice(new_range));
    attribute.finish();
  }
}

static void gather_vert_attributes(Mesh &mesh,
                                   const Span<StringRef> names,
                                   const Span<int> indices,
                                   const IndexRange new_range)
{
  Set<StringRef> vertex_group_names;
  for (bDeformGroup &group : mesh.vertex_group_names) {
    vertex_group_names.add(group.name);
  }

  if (!vertex_group_names.is_empty() && !mesh.deform_verts().is_empty()) {
    MutableSpan<MDeformVert> dverts = mesh.deform_verts_for_write();
    bke::gather_deform_verts(dverts, indices, dverts.slice(new_range));
  }

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  for (const StringRef name : names) {
    if (!vertex_group_names.contains(name)) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      array_utils::gather(attribute.span, indices, attribute.span.slice(new_range));
      attribute.finish();
    }
  }
}

static void gather_vert_attributes(Mesh &mesh,
                                   const Span<StringRef> names,
                                   const IndexMask &indices,
                                   const IndexRange new_range)
{
  Set<StringRef> vertex_group_names;
  for (bDeformGroup &group : mesh.vertex_group_names) {
    vertex_group_names.add(group.name);
  }

  if (!vertex_group_names.is_empty() && !mesh.deform_verts().is_empty()) {
    MutableSpan<MDeformVert> dverts = mesh.deform_verts_for_write();
    bke::gather_deform_verts(dverts, indices, dverts.slice(new_range));
  }

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  for (const StringRef name : names) {
    if (!vertex_group_names.contains(name)) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      array_utils::gather(attribute.span, indices, attribute.span.slice(new_range));
      attribute.finish();
    }
  }
}

static Array<int> mask_to_indices(const IndexMask &mask)
{
  Array<int> indices(mask.size());
  mask.to_indices<int>(indices);
  return indices;
}

static void extrude_mesh_vertices(Mesh &mesh,
                                  const Field<bool> &selection_field,
                                  const Field<float3> &offset_field,
                                  const AttributeOutputs &attribute_outputs,
                                  const AttributeFilter &attribute_filter)
{
  const int orig_vert_size = mesh.verts_num;
  const int orig_edge_size = mesh.edges_num;

  /* Use an array for the result of the evaluation because the mesh is reallocated before
   * the vertices are moved, and the evaluated result might reference an attribute. */
  Array<float3> offsets(orig_vert_size);
  const bke::MeshFieldContext context{mesh, AttrDomain::Point};
  FieldEvaluator evaluator{context, mesh.verts_num};
  evaluator.add_with_destination(offset_field, offsets.as_mutable_span());
  evaluator.set_selection(selection_field);
  evaluator.evaluate();
  const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
  if (selection.is_empty()) {
    return;
  }

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  remove_non_propagated_attributes(attributes, attribute_filter);

  const IDsByDomain names_by_domain = get_transfer_attribute_names(attributes,
                                                                   {"position", ".edge_verts"});

  Array<int> vert_to_edge_offsets;
  Array<int> vert_to_edge_indices;
  GroupedSpan<int> vert_to_edge_map;
  if (!names_by_domain[int(AttrDomain::Edge)].is_empty()) {
    vert_to_edge_map = bke::mesh::build_vert_to_edge_map(
        mesh.edges(), orig_vert_size, vert_to_edge_offsets, vert_to_edge_indices);
  }

  remove_unsupported_vert_data(mesh);
  expand_mesh(mesh, selection.size(), selection.size(), 0, 0);

  const IndexRange new_vert_range{orig_vert_size, selection.size()};
  const IndexRange new_edge_range{orig_edge_size, selection.size()};

  MutableSpan<int2> new_edges = mesh.edges_for_write().slice(new_edge_range);
  const Array<int> selected_verts = mask_to_indices(selection);
  threading::parallel_for(selected_verts.index_range(), 4096, [&](const IndexRange range) {
    const Span<int> verts = selected_verts.as_span().slice(range);
    bld_node_extrude_mesh_connect_verts(
        BLOOD_SPAN(verts), new_vert_range[range.start()], BLOOD_EDGES(new_edges.slice(range)));
  });

  /* New vertices copy the attribute values from their source vertex. */
  gather_vert_attributes(mesh, names_by_domain[int(AttrDomain::Point)], selection, new_vert_range);

  /* New edge values are mixed from of all the edges connected to the source vertex. */
  if (!names_by_domain[int(AttrDomain::Edge)].is_empty()) {
    Array<int> new_edge_offsets;
    Array<int> new_edge_indices;
    const GroupedSpan<int> new_edge_groups = gather_groups(
        vert_to_edge_map, selection, new_edge_offsets, new_edge_indices);
    for (const StringRef name : names_by_domain[int(AttrDomain::Edge)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      mix_groups_or_default(attribute.span, new_edge_groups, attribute.span.slice(new_edge_range));
      attribute.finish();
    }
  }

  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  threading::parallel_for(selected_verts.index_range(), 4096, [&](const IndexRange range) {
    const Span<int> verts = selected_verts.as_span().slice(range);
    bld_node_extrude_mesh_move_new_verts(BLOOD_SPAN(verts),
                                         BLOOD_VECTORS(offsets.as_span()),
                                         new_vert_range[range.start()],
                                         false,
                                         BLOOD_VECTORS(positions));
  });

  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Point)) {
    array_utils::gather(indices->as_span(), selection, indices->slice(new_vert_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Edge)) {
    indices->slice(new_edge_range).fill(ORIGINDEX_NONE);
  }

  if (attribute_outputs.top_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.top_id, AttrDomain::Point, new_vert_range);
  }
  if (attribute_outputs.side_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.side_id, AttrDomain::Edge, new_edge_range);
  }

  const bool no_loose_vert_hint = mesh.runtime->loose_verts_cache.is_cached() &&
                                  mesh.runtime->loose_verts_cache.data().mask.is_empty();
  const bool no_overlapping_hint = mesh.no_overlapping_topology();
  BKE_mesh_runtime_clear_cache(&mesh);
  if (no_loose_vert_hint) {
    mesh.tag_loose_verts_none();
  }
  if (no_overlapping_hint) {
    mesh.tag_overlapping_none();
  }
}

static GroupedSpan<int> build_vert_to_edge_map(const Span<int2> edges,
                                               const IndexMask &edge_mask,
                                               const int verts_num,
                                               Array<int> &r_offsets,
                                               Array<int> &r_indices)
{
  if (edge_mask.size() == edges.size()) {
    return bke::mesh::build_vert_to_edge_map(edges, verts_num, r_offsets, r_indices);
  }
  Array<int2> masked_edges(edge_mask.size());
  array_utils::gather(edges, edge_mask, masked_edges.as_mutable_span());

  bke::mesh::build_vert_to_edge_map(masked_edges, verts_num, r_offsets, r_indices);

  Array<int> masked_edge_to_edge(edge_mask.size());
  edge_mask.to_indices<int>(masked_edge_to_edge);
  array_utils::gather(
      masked_edge_to_edge.as_span(), r_indices.as_span(), r_indices.as_mutable_span());

  return {r_offsets.as_span(), r_indices.as_span()};
}
static void tag_mesh_added_faces(Mesh &mesh)
{
  const bool no_loose_vert_hint = mesh.runtime->loose_verts_cache.is_cached() &&
                                  mesh.runtime->loose_verts_cache.data().mask.is_empty();
  const bool no_loose_edge_hint = mesh.runtime->loose_edges_cache.is_cached() &&
                                  mesh.runtime->loose_edges_cache.data().mask.is_empty();
  const bool no_overlapping_hint = mesh.no_overlapping_topology();
  BKE_mesh_runtime_clear_cache(&mesh);
  if (no_loose_vert_hint) {
    mesh.tag_loose_verts_none();
  }
  if (no_loose_edge_hint) {
    mesh.tag_loose_edges_none();
  }
  if (no_overlapping_hint) {
    mesh.tag_overlapping_none();
  }
}

static void extrude_mesh_edges(Mesh &mesh,
                               const Field<bool> &selection_field,
                               const Field<float3> &offset_field,
                               const AttributeOutputs &attribute_outputs,
                               const AttributeFilter &attribute_filter)
{
  const int orig_vert_size = mesh.verts_num;
  const Span<int2> orig_edges = mesh.edges();
  const OffsetIndices orig_faces = mesh.faces();
  const int orig_loop_size = mesh.corners_num;

  const bke::MeshFieldContext edge_context{mesh, AttrDomain::Edge};
  FieldEvaluator edge_evaluator{edge_context, mesh.edges_num};
  edge_evaluator.set_selection(selection_field);
  edge_evaluator.add(offset_field);
  edge_evaluator.evaluate();
  const IndexMask edge_selection = edge_evaluator.get_evaluated_selection_as_mask();
  const VArray<float3> edge_offsets = edge_evaluator.get_evaluated<float3>(0);
  if (edge_selection.is_empty()) {
    return;
  }

  /* Find the offsets on the vertex domain for translation. This must be done before the mesh's
   * custom data layers are reallocated, in case the virtual array references one of them. */
  Array<float3> vert_offsets;
  if (!edge_offsets.is_single()) {
    vert_offsets.reinitialize(orig_vert_size);
    bke::attribute_math::DefaultPropagationMixer<float3> mixer(vert_offsets);
    edge_selection.foreach_index([&](const int i_edge) {
      const int2 edge = orig_edges[i_edge];
      const float3 offset = edge_offsets[i_edge];
      mixer.mix_in(edge[0], offset);
      mixer.mix_in(edge[1], offset);
    });
    mixer.finalize();
  }

  IndexMaskMemory memory;
  const IndexMask new_verts = geometry::vert_selection_from_edge(
      orig_edges, edge_selection, orig_vert_size, memory);

  const IndexRange new_vert_range{orig_vert_size, new_verts.size()};
  /* The extruded edges connect the original and duplicate edges. */
  const IndexRange connect_edge_range{orig_edges.size(), new_vert_range.size()};
  /* The duplicate edges are extruded copies of the selected edges. */
  const IndexRange duplicate_edge_range = connect_edge_range.after(edge_selection.size());
  /* There is a new face for every selected edge. */
  const IndexRange new_face_range{orig_faces.size(), edge_selection.size()};
  /* Every new face is a quad with four corners. */
  const IndexRange new_loop_range{orig_loop_size, new_face_range.size() * 4};

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  remove_non_propagated_attributes(attributes, attribute_filter);

  Array<int> edge_to_face_offsets;
  Array<int> edge_to_face_indices;
  const GroupedSpan<int> edge_to_face_map = bke::mesh::build_edge_to_face_map(
      orig_faces, mesh.corner_edges(), mesh.edges_num, edge_to_face_offsets, edge_to_face_indices);

  Array<int> vert_to_edge_offsets;
  Array<int> vert_to_edge_indices;
  GroupedSpan<int> vert_to_selected_edge_map;
  if (!is_empty_domain(attributes, {".edge_verts"}, AttrDomain::Edge)) {
    vert_to_selected_edge_map = build_vert_to_edge_map(
        orig_edges, edge_selection, orig_vert_size, vert_to_edge_offsets, vert_to_edge_indices);
  }

  remove_unsupported_vert_data(mesh);
  remove_unsupported_corner_data(mesh);
  expand_mesh(mesh,
              new_vert_range.size(),
              connect_edge_range.size() + duplicate_edge_range.size(),
              new_face_range.size(),
              new_loop_range.size());

  const IDsByDomain names_by_domain = get_transfer_attribute_names(
      attributes, {"position", ".edge_verts", ".corner_vert", ".corner_edge"});

  MutableSpan<int2> edges = mesh.edges_for_write();
  MutableSpan<int> face_offsets = mesh.face_offsets_for_write();
  MutableSpan<int> new_face_offsets = face_offsets.slice(new_face_range);
  MutableSpan<int> corner_verts = mesh.corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh.corner_edges_for_write();

  offset_indices::fill_constant_group_size(4, orig_loop_size, new_face_offsets);

  const Array<int> selected_edges = mask_to_indices(edge_selection);
  const Array<int> new_vert_sources = mask_to_indices(new_verts);
  const Span<int> all_face_offsets = blood_face_offsets(mesh);
  const blender_nodes_geo_extrude_mesh_Starts starts = {int(new_vert_range.start()),
                                                        int(connect_edge_range.start()),
                                                        int(duplicate_edge_range.start()),
                                                        int(new_loop_range.start())};
  bld_node_extrude_mesh_edges(BLOOD_SPAN(selected_edges),
                              BLOOD_SPAN(new_vert_sources),
                              BLOOD_SPAN(edge_to_face_offsets.as_span()),
                              BLOOD_SPAN(edge_to_face_indices.as_span()),
                              BLOOD_SPAN(all_face_offsets),
                              &starts,
                              BLOOD_EDGES(edges),
                              BLOOD_SPAN(corner_verts),
                              BLOOD_SPAN(corner_edges));

  /* New vertices copy the attribute values from their source vertex. */
  gather_vert_attributes(mesh, names_by_domain[int(AttrDomain::Point)], new_verts, new_vert_range);

  /* Edges parallel to original edges copy the edge attributes from the original edges. */
  gather_attributes(
      attributes, names_by_domain[int(AttrDomain::Edge)], edge_selection, duplicate_edge_range);

  /* Edges connected to original vertices mix values of selected connected edges. */
  if (!names_by_domain[int(AttrDomain::Edge)].is_empty()) {
    Array<int> connect_edge_offsets;
    Array<int> connect_edge_indices;
    const GroupedSpan<int> connect_edge_groups = gather_groups(
        vert_to_selected_edge_map, new_verts, connect_edge_offsets, connect_edge_indices);
    for (const StringRef name : names_by_domain[int(AttrDomain::Edge)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      mix_groups_or_default(
          attribute.span, connect_edge_groups, attribute.span.slice(connect_edge_range));
      attribute.finish();
    }
  }

  /* Attribute values for new faces are a mix of values connected to its original edge. */
  if (!names_by_domain[int(AttrDomain::Face)].is_empty()) {
    Array<int> new_face_offsets;
    Array<int> new_face_indices;
    const GroupedSpan<int> new_face_groups = gather_groups(
        edge_to_face_map, edge_selection, new_face_offsets, new_face_indices);
    for (const StringRef name : names_by_domain[int(AttrDomain::Face)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      mix_groups_or_default(attribute.span, new_face_groups, attribute.span.slice(new_face_range));
      attribute.finish();
    }
  }

  /* New corners get the average value of all adjacent corners on original faces connected
   * to the original edge of their face. */
  if (!names_by_domain[int(AttrDomain::Corner)].is_empty()) {
    /* Both corners on each vertical edge of the side face get the same value, so there are only
     * two values to mix for each extruded edge, one for each of its vertices. Each value mixes one
     * corner from every connected face. */
    Array<int> vert_group_offsets(edge_selection.size() * 2 + 1);
    threading::parallel_for(selected_edges.index_range(), 4096, [&](const IndexRange range) {
      const Span<int> selection = selected_edges.as_span().slice(range);
      bld_node_extrude_mesh_count_corner_groups(BLOOD_SPAN(selection),
                                                BLOOD_SPAN(edge_to_face_offsets.as_span()),
                                                vert_group_offsets.data() + range.start() * 2,
                                                range.size() * 2);
    });
    const OffsetIndices<int> vert_groups = offset_indices::accumulate_counts_to_offsets(
        vert_group_offsets);
    Array<int> vert_group_corners(vert_groups.total_size());
    /* The index of the mixed value used by every new corner. */
    Array<int> new_corner_values(new_loop_range.size());
    threading::parallel_for(selected_edges.index_range(), 256, [&](const IndexRange range) {
      const Span<int> selection = selected_edges.as_span().slice(range);
      bld_node_extrude_mesh_find_corner_groups(BLOOD_SPAN(selection),
                                               range.start(),
                                               BLOOD_EDGES(edges.as_span()),
                                               BLOOD_SPAN(edge_to_face_offsets.as_span()),
                                               BLOOD_SPAN(edge_to_face_indices.as_span()),
                                               BLOOD_SPAN(all_face_offsets),
                                               BLOOD_SPAN(corner_verts.as_span()),
                                               &starts,
                                               BLOOD_SPAN(vert_group_offsets.as_span()),
                                               BLOOD_SPAN(vert_group_corners),
                                               BLOOD_SPAN(new_corner_values));
    });

    const GroupedSpan<int> vert_group_corners_map(vert_groups, vert_group_corners);
    for (const StringRef name : names_by_domain[int(AttrDomain::Corner)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      GArray<> values(attribute.span.type(), vert_groups.size());
      const CPPType &type = attribute.span.type();
      mix_groups_or_default(
          attribute.span, vert_group_corners_map, GPointer(type, type.default_value()), values);
      array_utils::gather(
          values.as_span(), new_corner_values, attribute.span.slice(new_loop_range));
      attribute.finish();
    }
  }

  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  const float3 single_offset = edge_offsets.is_single() ? edge_offsets.get_internal_single() :
                                                          float3(0.0f);
  const Span<float3> offsets = edge_offsets.is_single() ? Span<float3>(&single_offset, 1) :
                                                          vert_offsets.as_span();
  threading::parallel_for(new_vert_sources.index_range(), 4096, [&](const IndexRange range) {
    const Span<int> verts = new_vert_sources.as_span().slice(range);
    bld_node_extrude_mesh_move_new_verts(BLOOD_SPAN(verts),
                                         BLOOD_VECTORS(offsets),
                                         new_vert_range[range.start()],
                                         edge_offsets.is_single(),
                                         BLOOD_VECTORS(positions));
  });

  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Point)) {
    array_utils::gather(indices->as_span(), new_verts, indices->slice(new_vert_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Edge)) {
    indices->slice(connect_edge_range).fill(ORIGINDEX_NONE);
    array_utils::gather(indices->as_span(), edge_selection, indices->slice(duplicate_edge_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Face)) {
    indices->slice(new_face_range).fill(ORIGINDEX_NONE);
  }

  if (attribute_outputs.top_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.top_id, AttrDomain::Edge, duplicate_edge_range);
  }
  if (attribute_outputs.side_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.side_id, AttrDomain::Face, new_face_range);
  }

  tag_mesh_added_faces(mesh);
}

/**
 * Edges connected to one selected face are on the boundary of a region and will be duplicated into
 * a "side face". Edges inside a region will be duplicated to leave any original faces unchanged.
 */
static void extrude_mesh_face_regions(Mesh &mesh,
                                      const Field<bool> &selection_field,
                                      const Field<float3> &offset_field,
                                      const AttributeOutputs &attribute_outputs,
                                      const AttributeFilter &attribute_filter)
{
  const int orig_vert_size = mesh.verts_num;
  const Span<int2> orig_edges = mesh.edges();
  const OffsetIndices orig_faces = mesh.faces();
  const Span<int> orig_corner_verts = mesh.corner_verts();
  const int orig_loop_size = orig_corner_verts.size();

  const bke::MeshFieldContext face_context{mesh, AttrDomain::Face};
  FieldEvaluator face_evaluator{face_context, mesh.faces_num};
  face_evaluator.set_selection(selection_field);
  face_evaluator.add(offset_field);
  face_evaluator.evaluate();
  const IndexMask face_selection = face_evaluator.get_evaluated_selection_as_mask();
  const VArray<float3> face_position_offsets = face_evaluator.get_evaluated<float3>(0);
  if (face_selection.is_empty()) {
    return;
  }

  Array<bool> face_selection_array(orig_faces.size());
  face_selection.to_bools(face_selection_array);

  /* Mix the offsets from the face domain to the vertex domain. Evaluate on the face domain above
   * in order to be consistent with the selection, and to use the face normals rather than vertex
   * normals as an offset, for example. */
  Array<float3> vert_offsets;
  if (!face_position_offsets.is_single()) {
    vert_offsets.reinitialize(orig_vert_size);
    bke::attribute_math::DefaultPropagationMixer<float3> mixer(vert_offsets);
    face_selection.foreach_index([&](const int i_face) {
      const float3 offset = face_position_offsets[i_face];
      for (const int vert : orig_corner_verts.slice(orig_faces[i_face])) {
        mixer.mix_in(vert, offset);
      }
    });
    mixer.finalize();
  }

  /* All of the faces (selected and deselected) connected to each edge. */
  Array<int> edge_to_face_offsets;
  Array<int> edge_to_face_indices;
  const GroupedSpan<int> edge_to_face_map = bke::mesh::build_edge_to_face_map(
      orig_faces, mesh.corner_edges(), mesh.edges_num, edge_to_face_offsets, edge_to_face_indices);

  /* All vertices that are connected to the selected faces. */
  IndexMaskMemory memory;
  const IndexMask all_selected_verts = geometry::vert_selection_from_face(
      orig_faces, face_selection, orig_corner_verts, orig_vert_size, memory);

  /* See `find_region_edges` in `node_geo_extrude_mesh.blood`. */
  Array<int> boundary_edge_data(orig_edges.size());
  Array<int> boundary_face_data(orig_edges.size());
  Array<int> new_inner_edge_data(orig_edges.size());
  Array<int> inner_edge_data(orig_edges.size());
  Array<int> new_vert_data(orig_vert_size);
  Array<int> new_vert_index(orig_vert_size);
  blender_nodes_geo_extrude_mesh_RegionCounts counts = {};
  bld_node_extrude_mesh_find_region_edges(
      BLOOD_EDGES(orig_edges),
      reinterpret_cast<const uint8_t *>(face_selection_array.data()),
      face_selection_array.size(),
      BLOOD_SPAN(edge_to_face_offsets.as_span()),
      BLOOD_SPAN(edge_to_face_indices.as_span()),
      BLOOD_SPAN(boundary_edge_data),
      BLOOD_SPAN(boundary_face_data),
      BLOOD_SPAN(new_inner_edge_data),
      BLOOD_SPAN(inner_edge_data),
      BLOOD_SPAN(new_vert_data),
      BLOOD_SPAN(new_vert_index),
      &counts);
  const Span<int> boundary_edge_indices = boundary_edge_data.as_span().take_front(
      counts.boundary_edges);
  const Span<int> edge_extruded_face_indices = boundary_face_data.as_span().take_front(
      counts.boundary_edges);
  const Span<int> new_inner_edge_indices = new_inner_edge_data.as_span().take_front(
      counts.new_inner_edges);
  const Span<int> inner_edge_indices = inner_edge_data.as_span().take_front(counts.inner_edges);
  const Span<int> new_vert_indices = new_vert_data.as_span().take_front(counts.new_verts);

  /* New vertices forming the duplicated boundary edges and the ends of the new inner edges. */
  const IndexRange new_vert_range{orig_vert_size, new_vert_indices.size()};
  /* One edge connects each selected vertex to a new vertex on the extruded faces. */
  const IndexRange connect_edge_range{orig_edges.size(), counts.boundary_verts};
  /* Each selected edge is duplicated to form a single edge on the extrusion. */
  const IndexRange boundary_edge_range = connect_edge_range.after(boundary_edge_indices.size());
  /* Duplicated edges inside regions that were connected to deselected faces. */
  const IndexRange new_inner_edge_range = boundary_edge_range.after(new_inner_edge_indices.size());
  /* Each edge selected for extrusion is extruded into a single face. */
  const IndexRange side_face_range{orig_faces.size(), boundary_edge_indices.size()};
  /* The loops that form the new side faces. */
  const IndexRange side_loop_range{orig_corner_verts.size(), side_face_range.size() * 4};

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  remove_non_propagated_attributes(attributes, attribute_filter);

  remove_unsupported_vert_data(mesh);
  remove_unsupported_corner_data(mesh);
  expand_mesh(mesh,
              new_vert_range.size(),
              connect_edge_range.size() + boundary_edge_range.size() + new_inner_edge_range.size(),
              side_face_range.size(),
              side_loop_range.size());

  const IDsByDomain names_by_domain = get_transfer_attribute_names(
      attributes, {".corner_vert", ".corner_edge", ".edge_verts"});

  MutableSpan<int2> edges = mesh.edges_for_write();
  MutableSpan<int> face_offsets = mesh.face_offsets_for_write();
  MutableSpan<int> new_face_offsets = face_offsets.slice(side_face_range);
  MutableSpan<int> corner_verts = mesh.corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh.corner_edges_for_write();

  /* Initialize the new side faces. */
  if (!new_face_offsets.is_empty()) {
    offset_indices::fill_constant_group_size(4, orig_loop_size, new_face_offsets);
  }

  const Array<int> selected_faces = mask_to_indices(face_selection);
  const Span<int> all_face_offsets = blood_face_offsets(mesh);
  const Span<int> connected_verts = new_vert_indices.take_front(connect_edge_range.size());
  const blender_nodes_geo_extrude_mesh_Starts starts = {int(new_vert_range.start()),
                                                        int(connect_edge_range.start()),
                                                        int(boundary_edge_range.start()),
                                                        int(side_loop_range.start())};
  bld_node_extrude_mesh_regions(BLOOD_SPAN(selected_faces),
                                BLOOD_SPAN(boundary_edge_indices),
                                BLOOD_SPAN(edge_extruded_face_indices),
                                BLOOD_SPAN(new_inner_edge_indices),
                                BLOOD_SPAN(inner_edge_indices),
                                BLOOD_SPAN(connected_verts),
                                BLOOD_SPAN(new_vert_index.as_span()),
                                BLOOD_SPAN(all_face_offsets),
                                &starts,
                                BLOOD_EDGES(edges),
                                BLOOD_SPAN(corner_verts),
                                BLOOD_SPAN(corner_edges));

  /* New vertices copy the attributes from their original vertices. */
  gather_vert_attributes(
      mesh, names_by_domain[int(AttrDomain::Point)], new_vert_indices, new_vert_range);

  /* New faces on the side of extrusions get the values from the corresponding selected face. */
  gather_attributes(attributes,
                    names_by_domain[int(AttrDomain::Face)],
                    edge_extruded_face_indices,
                    side_face_range);

  if (!names_by_domain[int(AttrDomain::Edge)].is_empty()) {
    IndexMaskMemory memory;
    const IndexMask boundary_edge_mask = IndexMask::from_indices<int>(boundary_edge_indices,
                                                                      memory);

    Array<int> vert_to_edge_offsets;
    Array<int> vert_to_edge_indices;
    const GroupedSpan<int> vert_to_boundary_edge_map = build_vert_to_edge_map(
        edges, boundary_edge_mask, mesh.verts_num, vert_to_edge_offsets, vert_to_edge_indices);
    Array<int> connect_edge_offsets;
    Array<int> connect_edge_indices;
    const GroupedSpan<int> connect_edge_groups = gather_groups(
        vert_to_boundary_edge_map, connected_verts, connect_edge_offsets, connect_edge_indices);

    for (const StringRef name : names_by_domain[int(AttrDomain::Edge)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);

      /* Edges parallel to original edges copy the edge attributes from the original edges. */
      GMutableSpan boundary_data = attribute.span.slice(boundary_edge_range);
      array_utils::gather(attribute.span, boundary_edge_mask, boundary_data);

      /* Edges inside of face regions also just duplicate their source data. */
      GMutableSpan new_inner_data = attribute.span.slice(new_inner_edge_range);
      array_utils::gather(attribute.span, new_inner_edge_indices, new_inner_data);

      /* Edges connected to original vertices mix values of selected connected edges. */
      mix_groups_or_default(
          attribute.span, connect_edge_groups, attribute.span.slice(connect_edge_range));
      attribute.finish();
    }
  }

  /* New corners get the values from the corresponding corner on the extruded face. */
  if (!names_by_domain[int(AttrDomain::Corner)].is_empty()) {
    Array<int> orig_corners(side_loop_range.size());
    threading::parallel_for(boundary_edge_indices.index_range(), 256, [&](const IndexRange range) {
      const Span<int> extruded_faces = edge_extruded_face_indices.slice(range);
      bld_node_extrude_mesh_find_region_corners(BLOOD_SPAN(extruded_faces),
                                                range.start(),
                                                BLOOD_EDGES(edges.as_span()),
                                                BLOOD_SPAN(connected_verts),
                                                BLOOD_SPAN(all_face_offsets),
                                                BLOOD_SPAN(corner_verts.as_span()),
                                                &starts,
                                                orig_corners.data() + range.start() * 4,
                                                range.size() * 4);
    });
    gather_attributes(
        attributes, names_by_domain[int(AttrDomain::Corner)], orig_corners, side_loop_range);
  }

  /* Translate vertices based on the offset. If the vertex is used by a selected edge, it will
   * have been duplicated and only the new vertex should use the offset. Otherwise the vertex might
   * still need an offset, but it was reused on the inside of a region of extruded faces. */
  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  const float3 single_offset = face_position_offsets.is_single() ?
                                   face_position_offsets.get_internal_single() :
                                   float3(0.0f);
  const Span<float3> offsets = face_position_offsets.is_single() ?
                                   Span<float3>(&single_offset, 1) :
                                   vert_offsets.as_span();
  const Array<int> verts_to_move = mask_to_indices(all_selected_verts);
  threading::parallel_for(verts_to_move.index_range(), 1024, [&](const IndexRange range) {
    const Span<int> verts = verts_to_move.as_span().slice(range);
    bld_node_extrude_mesh_move_region_verts(BLOOD_SPAN(verts),
                                            BLOOD_SPAN(new_vert_index.as_span()),
                                            BLOOD_VECTORS(offsets),
                                            face_position_offsets.is_single(),
                                            orig_vert_size,
                                            BLOOD_VECTORS(positions));
  });

  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Point)) {
    array_utils::gather(indices->as_span(), new_vert_indices, indices->slice(new_vert_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Edge)) {
    indices->slice(connect_edge_range).fill(ORIGINDEX_NONE);
    array_utils::gather(
        indices->as_span(), new_inner_edge_indices, indices->slice(new_inner_edge_range));
    array_utils::gather(
        indices->as_span(), boundary_edge_indices, indices->slice(boundary_edge_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Face)) {
    array_utils::gather(
        indices->as_span(), edge_extruded_face_indices, indices->slice(side_face_range));
  }

  if (attribute_outputs.top_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.top_id, AttrDomain::Face, face_selection);
  }
  if (attribute_outputs.side_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.side_id, AttrDomain::Face, side_face_range);
  }

  tag_mesh_added_faces(mesh);
}

static void extrude_individual_mesh_faces(Mesh &mesh,
                                          const Field<bool> &selection_field,
                                          const Field<float3> &offset_field,
                                          const AttributeOutputs &attribute_outputs,
                                          const AttributeFilter &attribute_filter)
{
  const int orig_vert_size = mesh.verts_num;
  const int orig_edge_size = mesh.edges_num;
  const OffsetIndices orig_faces = mesh.faces();
  const Span<int> orig_corner_verts = mesh.corner_verts();
  const int orig_loop_size = orig_corner_verts.size();

  /* Use an array for the result of the evaluation because the mesh is reallocated before
   * the vertices are moved, and the evaluated result might reference an attribute. */
  Array<float3> face_offset(orig_faces.size());
  const bke::MeshFieldContext face_context{mesh, AttrDomain::Face};
  FieldEvaluator face_evaluator{face_context, mesh.faces_num};
  face_evaluator.set_selection(selection_field);
  face_evaluator.add_with_destination(offset_field, face_offset.as_mutable_span());
  face_evaluator.evaluate();
  const IndexMask face_selection = face_evaluator.get_evaluated_selection_as_mask();
  if (face_selection.is_empty()) {
    return;
  }

  /* Build an array of offsets into the new data for each face. This is used to facilitate
   * parallelism later on by avoiding the need to keep track of an offset when iterating through
   * all faces. */
  Array<int> group_per_face_data(face_selection.size() + 1);
  const OffsetIndices<int> group_per_face = offset_indices::gather_selected_offsets(
      orig_faces, face_selection, group_per_face_data);
  const int extrude_corner_size = group_per_face.total_size();

  const IndexRange new_vert_range{orig_vert_size, extrude_corner_size};
  /* One edge connects each selected vertex to a new vertex on the extruded faces. */
  const IndexRange connect_edge_range{orig_edge_size, extrude_corner_size};
  /* Each selected edge is duplicated to form a single edge on the extrusion. */
  const IndexRange duplicate_edge_range = connect_edge_range.after(extrude_corner_size);
  /* Each edge selected for extrusion is extruded into a single face. */
  const IndexRange side_face_range{orig_faces.size(), duplicate_edge_range.size()};
  const IndexRange side_loop_range{orig_loop_size, side_face_range.size() * 4};

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  remove_non_propagated_attributes(attributes, attribute_filter);

  remove_unsupported_vert_data(mesh);
  remove_unsupported_corner_data(mesh);
  expand_mesh(mesh,
              new_vert_range.size(),
              connect_edge_range.size() + duplicate_edge_range.size(),
              side_face_range.size(),
              side_loop_range.size());

  const IDsByDomain names_by_domain = get_transfer_attribute_names(
      attributes, {"position", ".edge_verts", ".corner_vert", ".corner_edge"});

  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  MutableSpan<int2> edges = mesh.edges_for_write();
  MutableSpan<int> face_offsets = mesh.face_offsets_for_write();
  MutableSpan<int> new_face_offsets = face_offsets.slice(side_face_range);
  MutableSpan<int> corner_verts = mesh.corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh.corner_edges_for_write();

  offset_indices::fill_constant_group_size(4, orig_loop_size, new_face_offsets);
  const Array<int> selected_faces = mask_to_indices(face_selection);
  const Span<int> all_face_offsets = blood_face_offsets(mesh);
  const Span<int> group_offsets = group_per_face.data();
  const blender_nodes_geo_extrude_mesh_Starts starts = {int(new_vert_range.start()),
                                                        int(connect_edge_range.start()),
                                                        int(duplicate_edge_range.start()),
                                                        int(side_loop_range.start())};

  /* For every selected face, change it to use the new extruded vertices and the duplicate
   * edges, and build the faces that form the sides of the extrusion. Build "original index"
   * arrays for the new vertices and edges so they can be accessed later.
   *
   * Filling some of this data like the new edges or faces could be easily split into
   * separate loops, which may or may not be faster, but would involve more duplication. */
  Array<int> new_vert_indices(extrude_corner_size);
  Array<int> duplicate_edge_indices(extrude_corner_size);
  threading::parallel_for(selected_faces.index_range(), 256, [&](const IndexRange range) {
    const Span<int> selection = selected_faces.as_span().slice(range);
    bld_node_extrude_mesh_faces(BLOOD_SPAN(selection),
                                group_offsets.data() + range.start(),
                                range.size() + 1,
                                BLOOD_SPAN(all_face_offsets),
                                &starts,
                                BLOOD_EDGES(edges),
                                BLOOD_SPAN(corner_verts),
                                BLOOD_SPAN(corner_edges),
                                BLOOD_SPAN(new_vert_indices),
                                BLOOD_SPAN(duplicate_edge_indices));
  });

  /* New vertices copy the attributes from their original vertices. */
  gather_vert_attributes(
      mesh, names_by_domain[int(AttrDomain::Point)], new_vert_indices, new_vert_range);

  /* The data for the duplicate edge is simply a copy of the original edge's data. */
  gather_attributes(attributes,
                    names_by_domain[int(AttrDomain::Edge)],
                    duplicate_edge_indices,
                    duplicate_edge_range);

  /* For extruded edges, mix the data from the two neighboring original edges of the face. */
  if (!names_by_domain[int(AttrDomain::Edge)].is_empty()) {
    Array<int2> neighbor_edges(connect_edge_range.size());
    threading::parallel_for(selected_faces.index_range(), 1024, [&](const IndexRange range) {
      bld_node_extrude_mesh_find_side_edges(group_offsets.data() + range.start(),
                                            range.size() + 1,
                                            BLOOD_SPAN(duplicate_edge_indices.as_span()),
                                            BLOOD_EDGES(neighbor_edges.as_mutable_span()));
    });

    Array<int> neighbor_edge_offsets(connect_edge_range.size() + 1);
    offset_indices::fill_constant_group_size(2, 0, neighbor_edge_offsets);
    const GroupedSpan<int> neighbor_edge_groups(neighbor_edge_offsets.as_span(),
                                                neighbor_edges.as_span().cast<int>());
    for (const StringRef name : names_by_domain[int(AttrDomain::Edge)]) {
      GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
      bke::attribute_math::mix_groups(
          attribute.span, neighbor_edge_groups, attribute.span.slice(connect_edge_range));
      attribute.finish();
    }
  }

  /* Each side face gets the values from the corresponding new face. */
  for (const StringRef name : names_by_domain[int(AttrDomain::Face)]) {
    GSpanAttributeWriter attribute = attributes.lookup_for_write_span(name);
    array_utils::gather_to_groups(
        group_per_face, face_selection, attribute.span, attribute.span.slice(side_face_range));
    attribute.finish();
  }

  /* Each corner on a side face gets its value from the matching corner on an extruded face. */
  if (!names_by_domain[int(AttrDomain::Corner)].is_empty()) {
    Array<int> orig_corners(side_loop_range.size());
    threading::parallel_for(selected_faces.index_range(), 256, [&](const IndexRange range) {
      const Span<int> selection = selected_faces.as_span().slice(range);
      bld_node_extrude_mesh_find_side_corners(BLOOD_SPAN(selection),
                                              group_offsets.data() + range.start(),
                                              range.size() + 1,
                                              BLOOD_SPAN(all_face_offsets),
                                              BLOOD_SPAN(orig_corners));
    });
    gather_attributes(
        attributes, names_by_domain[int(AttrDomain::Corner)], orig_corners, side_loop_range);
  }

  /* Offset the new vertices. */
  threading::parallel_for(selected_faces.index_range(), 1025, [&](const IndexRange range) {
    const Span<int> selection = selected_faces.as_span().slice(range);
    bld_node_extrude_mesh_move_faces(BLOOD_SPAN(selection),
                                     group_offsets.data() + range.start(),
                                     range.size() + 1,
                                     BLOOD_SPAN(new_vert_indices.as_span()),
                                     BLOOD_VECTORS(face_offset.as_span()),
                                     new_vert_range.start(),
                                     BLOOD_VECTORS(positions));
  });

  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Point)) {
    array_utils::gather(
        indices->as_span(), new_vert_indices.as_span(), indices->slice(new_vert_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Edge)) {
    indices->slice(connect_edge_range).fill(ORIGINDEX_NONE);
    array_utils::gather(indices->as_span(),
                        duplicate_edge_indices.as_span(),
                        indices->slice(duplicate_edge_range));
  }
  if (std::optional<MutableSpan<int>> indices = get_orig_index_layer(mesh, AttrDomain::Face)) {
    array_utils::gather_to_groups(
        group_per_face, face_selection, indices->as_span(), indices->slice(side_face_range));
  }

  if (attribute_outputs.top_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.top_id, AttrDomain::Face, face_selection);
  }
  if (attribute_outputs.side_id) {
    save_selection_as_attribute(
        attributes, *attribute_outputs.side_id, AttrDomain::Face, side_face_range);
  }

  tag_mesh_added_faces(mesh);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  Field<bool> selection = params.extract_input<Field<bool>>("Selection"_ustr);
  Field<float3> offset_field = params.extract_input<Field<float3>>("Offset"_ustr);
  Field<float> scale_field = params.extract_input<Field<float>>("Offset Scale"_ustr);
  const NodeGeometryExtrudeMesh &storage = node_storage(params.node());
  GeometryNodeExtrudeMeshMode mode = GeometryNodeExtrudeMeshMode(storage.mode);

  /* Create a combined field from the offset and the scale so the field evaluator
   * can take care of the multiplication and to simplify each extrude function. */
  const Field<float3> final_offset{
      FieldOperation::from(fn::multi_function::registry::lookup("float3 * float"_ustr),
                           {std::move(offset_field), std::move(scale_field)})};

  AttributeOutputs attribute_outputs;
  attribute_outputs.top_id = params.get_output_anonymous_attribute_id_if_needed("Top"_ustr);
  attribute_outputs.side_id = params.get_output_anonymous_attribute_id_if_needed("Side"_ustr);

  const bool extrude_individual = mode == GEO_NODE_EXTRUDE_MESH_FACES &&
                                  params.extract_input<bool>("Individual"_ustr);

  const NodeAttributeFilter &attribute_filter = params.get_attribute_filter("Mesh"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (Mesh *mesh = geometry_set.get_mesh_for_write()) {

      switch (mode) {
        case GEO_NODE_EXTRUDE_MESH_VERTICES:
          extrude_mesh_vertices(
              *mesh, selection, final_offset, attribute_outputs, attribute_filter);
          break;
        case GEO_NODE_EXTRUDE_MESH_EDGES:
          extrude_mesh_edges(*mesh, selection, final_offset, attribute_outputs, attribute_filter);
          break;
        case GEO_NODE_EXTRUDE_MESH_FACES: {
          if (extrude_individual) {
            extrude_individual_mesh_faces(
                *mesh, selection, final_offset, attribute_outputs, attribute_filter);
          }
          else {
            extrude_mesh_face_regions(
                *mesh, selection, final_offset, attribute_outputs, attribute_filter);
          }
          break;
        }
      }

      geometry::debug_randomize_mesh_order(mesh);
    }
  });

  params.set_output("Mesh"_ustr, std::move(geometry_set));
}

static void node_rna(StructRNA *srna)
{
  static const EnumPropertyItem mode_items[] = {
      {GEO_NODE_EXTRUDE_MESH_VERTICES, "VERTICES", 0, "Vertices", ""},
      {GEO_NODE_EXTRUDE_MESH_EDGES, "EDGES", 0, "Edges", ""},
      {GEO_NODE_EXTRUDE_MESH_FACES, "FACES", 0, "Faces", ""},
  };

  RNA_def_node_enum(srna,
                    "mode",
                    "Mode",
                    "",
                    mode_items,
                    NOD_storage_enum_accessors(mode),
                    GEO_NODE_EXTRUDE_MESH_FACES);
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeExtrudeMesh"_ustr, GEO_NODE_EXTRUDE_MESH);
  ntype.ui_name = "Extrude Mesh";
  ntype.ui_description =
      "Generate new vertices, edges, or faces from selected elements and move them based on an "
      "offset while keeping them connected by their boundary";
  ntype.enum_name_legacy = "EXTRUDE_MESH";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_type_storage(ntype,
                         "NodeGeometryExtrudeMesh",
                         node_free_standard_storage<NodeGeometryExtrudeMesh>,
                         node_copy_standard_storage<NodeGeometryExtrudeMesh>);
  ntype.draw_buttons = node_layout;
  bke::node_register_type(ntype);

  node_rna(ntype.rna_ext.srna);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_extrude_mesh_cc
