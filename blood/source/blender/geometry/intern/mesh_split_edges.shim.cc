/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_split_edges.blood`. */

#include "BLI_array_utils.hh"
#include "BLI_bit_vector.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase_iterator.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_types.hh"

#include "DNA_object_types.h"

#include "GEO_mesh_selection.hh"
#include "GEO_mesh_split_edges.hh"
#include "GEO_randomize.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodEdge = blender_mesh_split_edges_Edge;
static_assert(sizeof(int2) == sizeof(BloodEdge));

/* Every slice is a pointer and a size. */
#define SLICE(span) (span).data(), size_t((span).size())
#define EDGES(span) reinterpret_cast<const BloodEdge *>((span).data()), size_t((span).size())
#define EDGES_MUT(span) reinterpret_cast<BloodEdge *>((span).data()), size_t((span).size())
#define MASK(segment) (segment).offset(), SLICE((segment).base_span())

static Span<uint64_t> bit_ints(const BitVector<> &bits)
{
  return {bits.data(), bits::required_ints_for_bits(bits.size())};
}

static void propagate_vert_attributes(Mesh &mesh, const Span<int> new_to_old_verts_map)
{
  /* These types aren't supported for interpolation below. */
  CustomData_free_layers(&mesh.vert_data, CD_SHAPEKEY);
  CustomData_free_layers(&mesh.vert_data, CD_CLOTH_ORCO);
  CustomData_realloc(
      &mesh.vert_data, mesh.verts_num, mesh.verts_num + new_to_old_verts_map.size());
  mesh.verts_num += new_to_old_verts_map.size();
  mesh.attribute_storage.wrap().resize(bke::AttrDomain::Point, mesh.verts_num);

  Set<StringRef> vertex_group_names;
  for (bDeformGroup &group : mesh.vertex_group_names) {
    vertex_group_names.add(group.name);
  }
  if (!vertex_group_names.is_empty() && !mesh.deform_verts().is_empty()) {
    MutableSpan<MDeformVert> dverts = mesh.deform_verts_for_write();
    bke::gather_deform_verts(
        dverts, new_to_old_verts_map, dverts.take_back(new_to_old_verts_map.size()));
  }

  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.storage_type == bke::GList::StorageType::Single) {
      return;
    }
    if (iter.domain != bke::AttrDomain::Point) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (vertex_group_names.contains(iter.name)) {
      return;
    }
    bke::GSpanAttributeWriter attribute = attributes.lookup_for_write_span(iter.name);
    if (!attribute) {
      return;
    }
    array_utils::gather(attribute.span,
                        new_to_old_verts_map,
                        attribute.span.take_back(new_to_old_verts_map.size()));
    attribute.finish();
  });
  if (float3 *orco = static_cast<float3 *>(
          CustomData_get_layer_for_write(&mesh.vert_data, CD_ORCO, mesh.verts_num)))
  {
    array_utils::gather(Span(orco, mesh.verts_num),
                        new_to_old_verts_map,
                        MutableSpan(orco, mesh.verts_num).take_back(new_to_old_verts_map.size()));
  }
  if (int *orig_indices = static_cast<int *>(
          CustomData_get_layer_for_write(&mesh.vert_data, CD_ORIGINDEX, mesh.verts_num)))
  {
    array_utils::gather(
        Span(orig_indices, mesh.verts_num),
        new_to_old_verts_map,
        MutableSpan(orig_indices, mesh.verts_num).take_back(new_to_old_verts_map.size()));
  }
}

static void propagate_edge_attributes(Mesh &mesh, const Span<int> new_to_old_edge_map)
{
  CustomData_realloc(&mesh.edge_data, mesh.edges_num, mesh.edges_num + new_to_old_edge_map.size());
  mesh.edges_num += new_to_old_edge_map.size();
  mesh.attribute_storage.wrap().resize(bke::AttrDomain::Edge, mesh.edges_num);

  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.storage_type == bke::GList::StorageType::Single) {
      return;
    }
    if (iter.domain != bke::AttrDomain::Edge) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (iter.name == ".edge_verts") {
      /* Edge vertices are updated and combined with new edges separately. */
      return;
    }
    bke::GSpanAttributeWriter attribute = attributes.lookup_for_write_span(iter.name);
    if (!attribute) {
      return;
    }
    array_utils::gather(
        attribute.span, new_to_old_edge_map, attribute.span.take_back(new_to_old_edge_map.size()));
    attribute.finish();
  });

  if (int *orig_indices = static_cast<int *>(
          CustomData_get_layer_for_write(&mesh.edge_data, CD_ORIGINDEX, mesh.edges_num)))
  {
    array_utils::gather(
        Span(orig_indices, mesh.edges_num),
        new_to_old_edge_map,
        MutableSpan(orig_indices, mesh.edges_num).take_back(new_to_old_edge_map.size()));
  }
}

/** Turn the sizes of groups of new elements into a map with the source index of each element. */
static Array<int> offsets_to_map(const IndexMask &mask, const OffsetIndices<int> offsets)
{
  Array<int> map(offsets.total_size());
  mask.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        bld_mesh_split_edges_offsets_to_map(
            MASK(segment), SLICE(offsets.data().slice(pos, segment.size() + 1)), SLICE(map));
      },
      exec_mode::grain_size(1024));
  return map;
}

void split_edges(Mesh &mesh,
                 const IndexMask &selected_edges,
                 const bke::AttributeFilter & /*attribute_filter*/)
{
  const int orig_verts_num = mesh.verts_num;
  const int orig_edges_num = mesh.edges_num;
  const Span<int2> orig_edges = mesh.edges();
  const Span<int> face_offsets = mesh.face_offsets();

  IndexMaskMemory memory;
  const IndexMask affected_verts = vert_selection_from_edge(
      orig_edges, selected_edges, orig_verts_num, memory);
  BitVector<> selection_bit_vector(orig_edges.size());
  selected_edges.to_bits(selection_bit_vector);
  const Span<uint64_t> selection_bits = bit_ints(selection_bit_vector);
  const IndexMask &loose_edges = mesh.loose_edges();
  BitVector<> loose_edge_bit_vector;
  if (!loose_edges.is_empty()) {
    loose_edge_bit_vector.resize(orig_edges.size());
    loose_edges.to_bits(loose_edge_bit_vector);
  }
  const Span<uint64_t> loose_edge_bits = bit_ints(loose_edge_bit_vector);

  const GroupedSpan<int> vert_to_corner_map = mesh.vert_to_corner_map();
  const Span<int> vert_corner_offsets = vert_to_corner_map.offsets.data();
  const Span<int> vert_corners = vert_to_corner_map.data;

  Array<int> vert_edge_offsets;
  Array<int> vert_edges;
  if (!loose_edges.is_empty()) {
    bke::mesh::build_vert_to_edge_map(orig_edges, orig_verts_num, vert_edge_offsets, vert_edges);
  }

  /* Fills in the cache that is read below. */
  mesh.corner_to_face_map();
  const bke::CornerToFaceMapCache &face_map = mesh.runtime->corner_to_face_map_cache.data();
  const Span<uint64_t> face_bits(face_map.face_ends.data(),
                                 bits::required_ints_for_bits(face_map.face_ends.size()));
  const Span<int> face_ranks = face_map.int_offsets;

  Array<int> corner_groups(vert_corners.size());
  Array<int> corner_groups_num(affected_verts.size());
  affected_verts.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        MutableSpan<int> groups_num = corner_groups_num.as_mutable_span().slice(pos,
                                                                                segment.size());
        bld_mesh_split_edges_corner_groups(MASK(segment),
                                           SLICE(face_offsets),
                                           SLICE(face_bits),
                                           SLICE(face_ranks),
                                           SLICE(mesh.corner_edges()),
                                           SLICE(vert_corner_offsets),
                                           SLICE(vert_corners),
                                           SLICE(selection_bits),
                                           SLICE(corner_groups),
                                           SLICE(groups_num));
      },
      exec_mode::grain_size(512));

  Array<int> new_vert_offset_data(affected_verts.size() + 1);
  affected_verts.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        const IndexRange range(pos, segment.size());
        bld_mesh_split_edges_count_new_verts(
            MASK(segment),
            SLICE(corner_groups_num.as_span().slice(range)),
            SLICE(vert_edge_offsets),
            SLICE(vert_edges),
            SLICE(loose_edge_bits),
            SLICE(selection_bits),
            SLICE(new_vert_offset_data.as_mutable_span().slice(range)));
      },
      exec_mode::grain_size(512));
  const OffsetIndices new_verts_by_affected_vert = offset_indices::accumulate_counts_to_offsets(
      new_vert_offset_data);

  MutableSpan<int> corner_verts = mesh.corner_verts_for_write();
  affected_verts.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        bld_mesh_split_edges_update_corner_verts(
            orig_verts_num,
            MASK(segment),
            SLICE(vert_corner_offsets),
            SLICE(vert_corners),
            SLICE(corner_groups),
            SLICE(corner_groups_num.as_span().slice(pos, segment.size())),
            SLICE(new_vert_offset_data.as_span().slice(pos, segment.size() + 1)),
            SLICE(corner_verts));
      },
      exec_mode::grain_size(512));

  const Span<int> orig_corner_edges = mesh.corner_edges();
  Array<int> new_edge_offset_data(selected_edges.size() + 1);
  selected_edges.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        MutableSpan<int> new_edges_num = new_edge_offset_data.as_mutable_span().slice(
            pos, segment.size());
        bld_mesh_split_edges_count_new_edges(MASK(segment),
                                             SLICE(face_offsets),
                                             SLICE(face_bits),
                                             SLICE(face_ranks),
                                             EDGES(orig_edges),
                                             SLICE(corner_verts),
                                             SLICE(orig_corner_edges),
                                             SLICE(vert_corner_offsets),
                                             SLICE(vert_corners),
                                             SLICE(new_edges_num));
      },
      exec_mode::grain_size(1024));
  const OffsetIndices new_edges_by_selected_edge = offset_indices::accumulate_counts_to_offsets(
      new_edge_offset_data);

  /* Resize the edge domain before writing the new edges directly to the end of the edge array. */
  const Array<int> edge_map = offsets_to_map(selected_edges, new_edges_by_selected_edge);
  propagate_edge_attributes(mesh, edge_map);

  MutableSpan<int2> edges = mesh.edges_for_write();
  selected_edges.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        bld_mesh_split_edges_update_selected(
            MASK(segment),
            SLICE(face_offsets),
            SLICE(face_bits),
            SLICE(face_ranks),
            SLICE(corner_verts),
            SLICE(orig_corner_edges),
            SLICE(vert_corner_offsets),
            SLICE(vert_corners),
            SLICE(new_edge_offset_data.as_span().slice(pos, segment.size() + 1)),
            orig_edges_num,
            EDGES_MUT(edges));
      },
      exec_mode::grain_size(1024));
  const IndexMask unselected_edges = selected_edges.complement(IndexRange(orig_edges_num), memory);
  unselected_edges.foreach_segment(
      [&](const IndexMaskSegment segment) {
        bld_mesh_split_edges_update_unselected(MASK(segment),
                                               SLICE(face_offsets),
                                               SLICE(face_bits),
                                               SLICE(face_ranks),
                                               SLICE(corner_verts),
                                               SLICE(orig_corner_edges),
                                               SLICE(vert_corner_offsets),
                                               SLICE(vert_corners),
                                               EDGES_MUT(edges));
      },
      exec_mode::grain_size(1024));

  /* Corner edges are updated last, edge updates above use them to find corners of each edge. */
  Array<int> selection_ranks(selection_bits.size());
  bld_mesh_split_edges_bit_ranks(SLICE(selection_bits), SLICE(selection_ranks));
  MutableSpan<int> corner_edges = mesh.corner_edges_for_write();
  affected_verts.foreach_segment(
      [&](const IndexMaskSegment segment) {
        bld_mesh_split_edges_update_corner_edges(MASK(segment),
                                                 SLICE(face_offsets),
                                                 SLICE(face_bits),
                                                 SLICE(face_ranks),
                                                 SLICE(corner_verts),
                                                 SLICE(vert_corner_offsets),
                                                 SLICE(vert_corners),
                                                 SLICE(selection_bits),
                                                 SLICE(selection_ranks),
                                                 SLICE(new_edge_offset_data),
                                                 orig_edges_num,
                                                 EDGES(edges),
                                                 SLICE(corner_edges));
      },
      exec_mode::grain_size(512));

  if (!loose_edges.is_empty()) {
    affected_verts.foreach_segment(
        [&](const IndexMaskSegment segment, const int64_t pos) {
          bld_mesh_split_edges_reassign_loose(
              orig_verts_num,
              MASK(segment),
              SLICE(vert_edge_offsets),
              SLICE(vert_edges),
              SLICE(loose_edge_bits),
              SLICE(selection_bits),
              SLICE(corner_groups_num.as_span().slice(pos, segment.size())),
              SLICE(new_vert_offset_data.as_span().slice(pos, segment.size() + 1)),
              EDGES_MUT(edges));
        },
        exec_mode::grain_size(1024));
  }

  const Array<int> vert_map = offsets_to_map(affected_verts, new_verts_by_affected_vert);
  propagate_vert_attributes(mesh, vert_map);

  mesh.tag_edges_split();

  debug_randomize_vert_order(&mesh);
  debug_randomize_edge_order(&mesh);
}

}  // namespace blender::geometry
