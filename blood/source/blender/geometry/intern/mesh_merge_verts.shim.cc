/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_merge_verts.blood`. */

#include "BKE_attribute_math.hh"
#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_group_values.hh"
#include "BLI_index_mask.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_listbase.hh"
#include "BLI_offset_indices.hh"
#include "BLI_ordered_edge.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_mesh.hh"
#include "DNA_meshdata_types.h"

#include "DNA_object_types.h"
#include "GEO_mesh_merge_verts.hh"
#include "GEO_randomize.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodEdge = blender_mesh_merge_verts_Edge;
using WeldFace = blender_mesh_merge_verts_WeldFace;

static_assert(sizeof(int2) == sizeof(BloodEdge));
static_assert(sizeof(float3) == sizeof(blender_mesh_merge_verts_Float3));

/* Every slice is a pointer and a size. */
#define SLICE(span) (span).data(), size_t((span).size())
#define BOOLS(span) reinterpret_cast<const uint8_t *>((span).data()), size_t((span).size())
#define BOOLS_MUT(span) reinterpret_cast<uint8_t *>((span).data()), size_t((span).size())
#define EDGES(span) reinterpret_cast<const BloodEdge *>((span).data()), size_t((span).size())
#define EDGES_MUT(span) reinterpret_cast<BloodEdge *>((span).data()), size_t((span).size())
#define MASK(segment) (segment).offset(), SLICE((segment).base_span())

/* These are the same as in the port. */
/* Indicates when the element was not computed. */
#define OUT_OF_CONTEXT int(-1)
/* Indicates if the edge or face will be collapsed. */
#define ELEM_COLLAPSED int(-2)
/* Indicates that a face is a duplicate of another face after merging. */
#define ELEM_DUPLICATE int(-3)

struct WeldMesh {
  /* The edge that each edge merges into. */
  Array<int> edge_src_to_target;
  Span<int> vert_src_to_target;
  /* Vertices that merge into another vertex, and the vertices they merge into. */
  Span<bool> vert_affected;

  /* References all faces that will be affected. */
  Vector<WeldFace> weld_faces;
  int new_faces_num;

  /* The next corner of each corner of affected faces. */
  Array<int> corner_next;

  Array<int> face_to_weld_face;

  int removed_verts_num;
  int removed_edges_num;
  int removed_corners_num;
  int removed_faces_num; /* Including the new faces. */
};

static Array<bool> find_affected_verts(const Span<int> vert_src_to_target)
{
  Array<bool> affected(vert_src_to_target.size(), false);
  threading::parallel_for(vert_src_to_target.index_range(), 4096, [&](const IndexRange range) {
    bld_mesh_merge_verts_find_affected(
        SLICE(vert_src_to_target), range.start(), range.one_after_last(), BOOLS_MUT(affected));
  });
  return affected;
}

/** Returns the weld edges: affected edges that don't collapse. */
static IndexMask find_collapsed_and_weld_edges(const Span<int2> edges,
                                               const Span<int> vert_src_to_target,
                                               const Span<bool> vert_affected,
                                               IndexMaskMemory &memory,
                                               MutableSpan<int> r_edge_src_to_target,
                                               int *r_collapsed_edges_num)
{
  Array<bool> is_weld(edges.size(), NoInitialization());
  *r_collapsed_edges_num = threading::parallel_reduce(
      edges.index_range(),
      4096,
      0,
      [&](const IndexRange range, const int collapsed_num) {
        return collapsed_num + bld_mesh_merge_verts_classify_edges(
                                   int(range.start()),
                                   EDGES(edges.slice(range)),
                                   SLICE(vert_src_to_target),
                                   BOOLS(vert_affected),
                                   SLICE(r_edge_src_to_target.slice(range)),
                                   BOOLS_MUT(is_weld.as_mutable_span().slice(range)));
      },
      std::plus<>());
  return IndexMask::from_bools(is_weld, memory);
}

/**
 * Find weld edges that connect the same two vertices after merging. The edge with the lowest index
 * in each group of duplicates is kept, and the others are mapped to it in \a r_edge_src_to_target.
 *
 * \return The number of duplicate edges.
 */
static int find_duplicate_edges(const Span<int2> edges,
                                const Span<int> vert_src_to_target,
                                const IndexMask &weld_edges,
                                MutableSpan<int> r_edge_src_to_target)
{
  if (weld_edges.is_empty()) {
    return 0;
  }

  /* Only the values of weld edges are written and read. */
  Array<OrderedEdge> merged_edges(edges.size(), NoInitialization());
  static_assert(sizeof(OrderedEdge) == sizeof(BloodEdge));
  weld_edges.foreach_segment(
      [&](const IndexMaskSegment segment) {
        bld_mesh_merge_verts_merged_edges(
            MASK(segment), EDGES(edges), SLICE(vert_src_to_target), EDGES_MUT(merged_edges));
      },
      exec_mode::grain_size(4096));

  Array<int> unique_edges(weld_edges.size());
  Vector<int> first_edges;
  const int unique_edges_num = array_utils::group_values_to_indices(
      merged_edges.as_span(), weld_edges, unique_edges, &first_edges);
  if (unique_edges_num == weld_edges.size()) {
    return 0;
  }

  weld_edges.foreach_index(
      [&](const int edge, const int pos) {
        const int first_edge = first_edges[unique_edges[pos]];
        if (first_edge != edge) {
          r_edge_src_to_target[edge] = first_edge;
        }
      },
      exec_mode::grain_size(4096));
  return weld_edges.size() - unique_edges_num;
}

static void weld_face_corner_ctx_alloc(const Span<int> face_offsets,
                                       const Span<int> corner_verts,
                                       WeldMesh *r_weld_mesh)
{
  /* There are no offsets if there are no faces. */
  const IndexRange faces_range(std::max<int64_t>(face_offsets.size() - 1, 0));
  Array<bool> is_affected(faces_range.size(), NoInitialization());
  /* An upper limit for the number of faces that splitting can add. */
  const int maybe_new_faces_num = threading::parallel_reduce(
      faces_range,
      1024,
      0,
      [&](const IndexRange range, const int num) {
        if (range.is_empty()) {
          /* Called once like this if there are no faces. */
          return num;
        }
        return num + bld_mesh_merge_verts_classify_faces(
                         SLICE(face_offsets.slice(range.start(), range.size() + 1)),
                         SLICE(corner_verts),
                         BOOLS(r_weld_mesh->vert_affected),
                         BOOLS_MUT(is_affected.as_mutable_span().slice(range)));
      },
      std::plus<>());
  IndexMaskMemory memory;
  const IndexMask affected_faces = IndexMask::from_bools(is_affected, memory);

  Array<int> corner_next(corner_verts.size());
  Array<int> face_to_weld_face(faces_range.size(), OUT_OF_CONTEXT);
  Vector<WeldFace> weld_faces;
  weld_faces.reserve(affected_faces.size() + maybe_new_faces_num);
  weld_faces.resize(affected_faces.size());
  affected_faces.foreach_segment(
      [&](const IndexMaskSegment segment, const int64_t pos) {
        bld_mesh_merge_verts_init_weld_faces(
            MASK(segment),
            int(pos),
            SLICE(face_offsets),
            SLICE(weld_faces.as_mutable_span().slice(pos, segment.size())),
            SLICE(corner_next),
            SLICE(face_to_weld_face));
      },
      exec_mode::grain_size(1024));

  r_weld_mesh->weld_faces = std::move(weld_faces);
  r_weld_mesh->new_faces_num = 0;
  r_weld_mesh->corner_next = std::move(corner_next);
  r_weld_mesh->face_to_weld_face = std::move(face_to_weld_face);
}

/**
 * Remove corners for collapsed edges from the weld faces, and split faces that contain the same
 * vertex multiple times.
 *
 * \param remaining_edge_ctx_num: Context weld edges that won't be destroyed by merging.
 */
static void weld_face_corner_ctx_setup_collapsed_and_split(const Span<int> corner_verts,
                                                           const Span<int> corner_edges,
                                                           const int remaining_edge_ctx_num,
                                                           WeldMesh *r_weld_mesh)
{
  Vector<WeldFace> &weld_faces = r_weld_mesh->weld_faces;
  if (remaining_edge_ctx_num == 0) {
    int removed_corners_num = 0;
    for (WeldFace &weld_face : weld_faces) {
      removed_corners_num += weld_face.corners_num;
      weld_face.face_dst = ELEM_COLLAPSED;
    }
    r_weld_mesh->removed_faces_num = weld_faces.size();
    r_weld_mesh->removed_corners_num = removed_corners_num;
    return;
  }

  using Removed = blender_mesh_merge_verts_Removed;
  Removed removed = threading::parallel_reduce(
      weld_faces.index_range(),
      1024,
      Removed{},
      [&](const IndexRange range, const Removed init) {
        const Removed part = bld_mesh_merge_verts_collapse_faces(
            SLICE(corner_verts),
            SLICE(corner_edges),
            SLICE(r_weld_mesh->edge_src_to_target),
            SLICE(r_weld_mesh->vert_src_to_target),
            BOOLS(r_weld_mesh->vert_affected),
            SLICE(weld_faces.as_mutable_span().slice(range)),
            SLICE(r_weld_mesh->corner_next));
        return Removed{init.faces + part.faces, init.corners + part.corners};
      },
      [](const Removed &a, const Removed &b) {
        return Removed{a.faces + b.faces, a.corners + b.corners};
      });

  /* New faces go into the memory that is reserved after the existing ones. */
  const int new_faces_num = bld_mesh_merge_verts_split_faces(
      SLICE(corner_verts),
      SLICE(r_weld_mesh->vert_src_to_target),
      BOOLS(r_weld_mesh->vert_affected),
      uint64_t(weld_faces.size()),
      weld_faces.data(),
      size_t(weld_faces.capacity()),
      SLICE(r_weld_mesh->corner_next),
      &removed);
  weld_faces.increase_size_by_unchecked(new_faces_num);

  r_weld_mesh->new_faces_num = new_faces_num;
  r_weld_mesh->removed_faces_num = removed.faces;
  r_weld_mesh->removed_corners_num = removed.corners;
}

static void weld_face_find_doubles(const Span<int> corner_verts, WeldMesh *r_weld_mesh)
{
  if (r_weld_mesh->removed_faces_num == r_weld_mesh->weld_faces.size()) {
    return;
  }

  MutableSpan<WeldFace> weld_faces = r_weld_mesh->weld_faces;
  const Span<int> vert_src_to_target = r_weld_mesh->vert_src_to_target;
  const Span<int> corner_next = r_weld_mesh->corner_next;

  IndexMaskMemory memory;
  const IndexMask remaining_faces = IndexMask::from_predicate(
      weld_faces.index_range(),
      memory,
      [&](const int i) { return weld_faces[i].face_dst == OUT_OF_CONTEXT; },
      exec_mode::grain_size(4096));

  /* Gather the vertices of the remaining faces after merging. */
  Array<int> face_offset_data(weld_faces.size() + 1, 0);
  remaining_faces.foreach_index(
      [&](const int i) { face_offset_data[i] = weld_faces[i].corners_num; },
      exec_mode::grain_size(4096));
  const OffsetIndices face_offsets = offset_indices::accumulate_counts_to_offsets(
      face_offset_data);
  Array<int> face_verts(face_offsets.total_size());
  remaining_faces.foreach_segment(
      [&](const IndexMaskSegment segment) {
        bld_mesh_merge_verts_weld_face_verts(MASK(segment),
                                             SLICE(weld_faces),
                                             SLICE(corner_next),
                                             SLICE(corner_verts),
                                             SLICE(vert_src_to_target),
                                             SLICE(face_offset_data),
                                             SLICE(face_verts));
      },
      exec_mode::grain_size(1024));

  const IndexMask duplicate_faces = bke::find_duplicate_faces(
      face_offsets, face_verts, remaining_faces, memory);
  duplicate_faces.foreach_index([&](const int i) { weld_faces[i].face_dst = ELEM_DUPLICATE; },
                                exec_mode::grain_size(4096));

  r_weld_mesh->removed_faces_num += duplicate_faces.size();
  r_weld_mesh->removed_corners_num += offset_indices::sum_group_sizes(face_offsets,
                                                                      duplicate_faces);
}

/**
 * \param vert_affected: The vertices that are part of the merge (see #find_affected_verts).
 */
static void weld_mesh_context_create(const Mesh &mesh,
                                     const Span<int> vert_src_to_target,
                                     const Span<bool> vert_affected,
                                     const int removed_verts_num,
                                     WeldMesh *r_weld_mesh)
{
  PRF_scope(ProfileCategory::Default);
  const Span<int2> edges = mesh.edges();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();

  r_weld_mesh->removed_verts_num = removed_verts_num;

  r_weld_mesh->edge_src_to_target.reinitialize(edges.size());
  r_weld_mesh->vert_src_to_target = vert_src_to_target;
  r_weld_mesh->vert_affected = vert_affected;

  IndexMaskMemory memory;
  int collapsed_edges_num;
  const IndexMask weld_edges = find_collapsed_and_weld_edges(edges,
                                                             vert_src_to_target,
                                                             vert_affected,
                                                             memory,
                                                             r_weld_mesh->edge_src_to_target,
                                                             &collapsed_edges_num);
  const int removed_double_edges_num = find_duplicate_edges(
      edges, vert_src_to_target, weld_edges, r_weld_mesh->edge_src_to_target);

  r_weld_mesh->removed_edges_num = collapsed_edges_num + removed_double_edges_num;

  weld_face_corner_ctx_alloc(mesh.face_offsets(), corner_verts, r_weld_mesh);

  weld_face_corner_ctx_setup_collapsed_and_split(
      corner_verts, corner_edges, weld_edges.size() - removed_double_edges_num, r_weld_mesh);

  weld_face_find_doubles(corner_verts, r_weld_mesh);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Merging
 * \{ */

/**
 * The elements that are kept in the result. In other words, the merge targets and also the "out of
 * context" elements.
 */
static IndexMask merge_survivors(const Span<int> src_to_target, IndexMaskMemory &memory)
{
  return IndexMask::from_predicate(
      src_to_target.index_range(), memory, [&](const int i) { return src_to_target[i] == i; });
}

struct MergePropagationMap {
  /** A source element for every result element, used to copy values. */
  Array<int> dst_to_src;
  /** Result elements created from more than one source element. */
  IndexMask mixed;
  /** The source elements for each element in #mixed, starting with the element in #dst_to_src. */
  Array<int> mixed_offsets;
  Array<int> mixed_indices;

  GroupedSpan<int> mixed_groups() const
  {
    return {OffsetIndices<int>(mixed_offsets), mixed_indices};
  }
};

/**
 * \param src_to_target: The target element each element merges into. Elements that are removed
 * entirely (collapsed edges) have negative values.
 * \param survivors: The elements kept in the result (see #merge_survivors).
 * \param do_mix_data: Build groups for mixing attribute values from all of an element's source
 * elements. Otherwise just the value of the target element is used.
 */
static MergePropagationMap merge_propagation_map(const Span<int> src_to_target,
                                                 const IndexMask &survivors,
                                                 const Span<int> src_to_dst,
                                                 const bool do_mix_data,
                                                 IndexMaskMemory &memory)
{
  PRF_scope(ProfileCategory::Default);
  MergePropagationMap map;
  map.dst_to_src.reinitialize(survivors.size());
  survivors.to_indices(map.dst_to_src.as_mutable_span());
  if (!do_mix_data) {
    return map;
  }

  /* Elements that merge into another element. */
  const IndexMask merged = IndexMask::from_predicate(
      src_to_target.index_range(), memory, [&](const int i) {
        return src_to_target[i] != i && src_to_target[i] >= 0;
      });
  if (merged.is_empty()) {
    return map;
  }

  /* Only the merged elements are grouped by their result element here, since grouping the
   * targets as well is significantly slower than inserting them afterwards. */
  Array<int> merged_dst(merged.size());
  array_utils::gather(GSpan(src_to_dst), merged, GMutableSpan(merged_dst.as_mutable_span()));
  Array<int> merged_offset_data;
  Array<int> merged_index_data;
  const GroupedSpan<int> merged_by_dst = offset_indices::build_groups_from_indices(
      merged_dst, survivors.size(), merged_offset_data, merged_index_data, merged);

  map.mixed = IndexMask::from_predicate(IndexRange(survivors.size()), memory, [&](const int dst) {
    return !merged_by_dst[dst].is_empty();
  });
  map.mixed_offsets.reinitialize(map.mixed.size() + 1);
  map.mixed.foreach_index_optimized<int>(
      [&](const int dst, const int pos) {
        /* The target is part of the group too. */
        map.mixed_offsets[pos] = merged_by_dst[dst].size() + 1;
      },
      exec_mode::grain_size(4096));
  const OffsetIndices mixed_offsets = offset_indices::accumulate_counts_to_offsets(
      map.mixed_offsets);

  /* Each group starts with the target, followed by the elements that merge into it. */
  map.mixed_indices.reinitialize(mixed_offsets.total_size());
  map.mixed.foreach_index(
      [&](const int dst, const int pos) {
        MutableSpan<int> group = map.mixed_indices.as_mutable_span().slice(mixed_offsets[pos]);
        group.first() = map.dst_to_src[dst];
        group.drop_front(1).copy_from(merged_by_dst[dst]);
      },
      exec_mode::grain_size(1024));
  return map;
}

/**
 * Build a map from each source element to the element it becomes in the result. Values for
 * elements removed entirely (collapsed edges) are left uninitialized.
 */
static Array<int> merge_src_to_dst_map(const Span<int> src_to_target, const IndexMask &survivors)
{
  PRF_scope(ProfileCategory::Default);
  Array<int> src_to_dst(src_to_target.size());
  index_mask::build_reverse_map<int>(survivors, src_to_dst);

  threading::parallel_for(src_to_target.index_range(), 4096, [&](const IndexRange range) {
    bld_mesh_merge_verts_follow_targets(
        SLICE(src_to_target), range.start(), range.one_after_last(), SLICE(src_to_dst));
  });
  return src_to_dst;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mesh Vertex Merging
 * \{ */

/**
 * Copy attributes from a source element for every result element, and mix the values for
 * result elements created from multiple source elements. When nothing is mixed and the result
 * domain is unchanged, attribute arrays are shared with the source.
 */
static void copy_and_mix_attributes(const bke::AttributeAccessor src_attributes,
                                    const bke::AttrDomain domain,
                                    const bke::AttributeFilter &attribute_filter,
                                    const MergePropagationMap &map,
                                    bke::MutableAttributeAccessor dst_attributes)
{
  if (map.mixed.is_empty()) {
    bke::gather_attributes(
        src_attributes, domain, domain, attribute_filter, map.dst_to_src, dst_attributes);
    return;
  }
  src_attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.domain != domain) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (attribute_filter.allow_skip(iter.name)) {
      return;
    }
    const GVArray src_attr = *iter.get();
    const CommonVArrayInfo info = src_attr.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const bke::AttributeInitValue init(GPointer(src_attr.type(), info.data));
      if (dst_attributes.add(iter.name, iter.domain, iter.data_type, init)) {
        return;
      }
    }
    if (bke::GSpanAttributeWriter dst_attr = dst_attributes.lookup_or_add_for_write_only_span(
            iter.name, iter.domain, iter.data_type))
    {
      const GVArraySpan src_span(src_attr);
      array_utils::gather(src_span, map.dst_to_src.as_span(), dst_attr.span);
      const GroupedSpan<int> mixed_groups = map.mixed_groups();
      bke::attribute_math::mix_groups(src_span,
                                      mixed_groups.offsets,
                                      mixed_groups.data,
                                      std::nullopt,
                                      map.mixed,
                                      dst_attr.span);
      dst_attr.finish();
    }
  });
}

static void mix_vertex_groups(const Mesh &mesh_src, const MergePropagationMap &map, Mesh &mesh_dst)
{
  const Span<MDeformVert> src_dverts = mesh_src.deform_verts();
  if (src_dverts.is_empty()) {
    return;
  }
  MutableSpan<MDeformVert> dst_dverts = mesh_dst.deform_verts_for_write();
  const GroupedSpan<int> mixed_groups = map.mixed_groups();
  IndexMaskMemory memory;
  const IndexMask copied = map.mixed.complement(dst_dverts.index_range(), memory);
  bke::gather_deform_verts(src_dverts, map.dst_to_src, copied, dst_dverts);
  threading::parallel_for(map.mixed.index_range(), 256, [&](const IndexRange range) {
    bke::MDeformWeightSet weights;
    map.mixed.slice(range).foreach_index([&](const int dst_vert, const int pos) {
      dst_dverts[dst_vert] = mix_deform_verts(src_dverts, mixed_groups[range[pos]], {}, weights);
    });
  });
}

static Set<StringRef> get_vertex_group_names(const Mesh &mesh)
{
  Set<StringRef> names;
  for (bDeformGroup &group : mesh.vertex_group_names) {
    names.add(group.name);
  }
  return names;
}

static Mesh *create_merged_mesh(const Mesh &mesh,
                                const Span<int> vert_src_to_target,
                                const int removed_vertex_count,
                                const bool do_mix_data,
                                const bke::AttributeFilter &attribute_filter)
{
  PRF_scope(ProfileCategory::Default);
  const Span<int2> src_edges = mesh.edges();
  const OffsetIndices src_faces = mesh.faces();
  const Span<int> src_corner_verts = mesh.corner_verts();
  const Span<int> src_corner_edges = mesh.corner_edges();
  const bke::AttributeAccessor src_attributes = mesh.attributes();
  const int src_verts_num = mesh.verts_num;
  const int src_edges_num = mesh.edges_num;

  const Array<bool> vert_affected = find_affected_verts(vert_src_to_target);

  WeldMesh weld_mesh;
  weld_mesh_context_create(
      mesh, vert_src_to_target, vert_affected, removed_vertex_count, &weld_mesh);

  const int dst_verts_num = src_verts_num - weld_mesh.removed_verts_num;
  const int dst_edges_num = src_edges_num - weld_mesh.removed_edges_num;
  const int dst_corners_num = src_corner_verts.size() - weld_mesh.removed_corners_num;
  const int dst_faces_num = src_faces.size() - weld_mesh.removed_faces_num +
                            weld_mesh.new_faces_num;

  Mesh *result = BKE_mesh_new_nomain(dst_verts_num, dst_edges_num, dst_faces_num, dst_corners_num);
  BKE_mesh_copy_parameters_for_eval(result, &mesh);
  MutableSpan<int2> dst_edges = result->edges_for_write();
  MutableSpan<int> dst_face_offsets = result->face_offsets_for_write();
  MutableSpan<int> dst_corner_verts = result->corner_verts_for_write();
  MutableSpan<int> dst_corner_edges = result->corner_edges_for_write();
  bke::MutableAttributeAccessor dst_attributes = result->attributes_for_write();

  /* Vertices. */

  IndexMaskMemory mask_memory;
  const IndexMask vert_survivors = merge_survivors(vert_src_to_target, mask_memory);
  BLI_assert(vert_survivors.size() == dst_verts_num);

  const Array<int> vert_src_to_dst = merge_src_to_dst_map(vert_src_to_target, vert_survivors);
  const MergePropagationMap vert_map = merge_propagation_map(
      vert_src_to_target, vert_survivors, vert_src_to_dst, do_mix_data, mask_memory);

  const Set<StringRef> vertex_group_names = get_vertex_group_names(mesh);
  copy_and_mix_attributes(
      src_attributes,
      bke::AttrDomain::Point,
      bke::attribute_filter_with_skip_ref(attribute_filter, vertex_group_names),
      vert_map,
      dst_attributes);
  mix_vertex_groups(mesh, vert_map, *result);
  if (CustomData_has_layer(&mesh.vert_data, CD_ORIGINDEX)) {
    const Span src(static_cast<const int *>(CustomData_get_layer(&mesh.vert_data, CD_ORIGINDEX)),
                   mesh.verts_num);
    MutableSpan dst(static_cast<int *>(CustomData_add_layer(
                        &result->vert_data, CD_ORIGINDEX, CD_CONSTRUCT, result->verts_num)),
                    result->verts_num);
    array_utils::gather(src, vert_map.dst_to_src.as_span(), dst);
  }

  /* Edges. */

  const IndexMask edge_survivors = merge_survivors(weld_mesh.edge_src_to_target, mask_memory);
  BLI_assert(edge_survivors.size() == dst_edges_num);

  const Array<int> edge_src_to_dst = merge_src_to_dst_map(weld_mesh.edge_src_to_target,
                                                          edge_survivors);
  const MergePropagationMap edge_map = merge_propagation_map(
      weld_mesh.edge_src_to_target, edge_survivors, edge_src_to_dst, do_mix_data, mask_memory);

  copy_and_mix_attributes(src_attributes,
                          bke::AttrDomain::Edge,
                          bke::attribute_filter_with_skip_ref(attribute_filter, {".edge_verts"}),
                          edge_map,
                          dst_attributes);
  if (CustomData_has_layer(&mesh.edge_data, CD_ORIGINDEX)) {
    const Span src(static_cast<const int *>(CustomData_get_layer(&mesh.edge_data, CD_ORIGINDEX)),
                   mesh.edges_num);
    MutableSpan dst(static_cast<int *>(CustomData_add_layer(
                        &result->edge_data, CD_ORIGINDEX, CD_CONSTRUCT, result->edges_num)),
                    result->edges_num);
    array_utils::gather(src, edge_map.dst_to_src.as_span(), dst);
  }

  threading::parallel_for(dst_edges.index_range(), 2048, [&](const IndexRange range) {
    bld_mesh_merge_verts_result_edges(SLICE(edge_map.dst_to_src.as_span().slice(range)),
                                      EDGES(src_edges),
                                      SLICE(vert_src_to_dst),
                                      EDGES_MUT(dst_edges.slice(range)));
  });

  /* Faces and corners. */

  const Span<WeldFace> weld_faces = weld_mesh.weld_faces;
  const Span<int> corner_next = weld_mesh.corner_next;

  /* The source faces that remain keep their order, followed by the new faces created by splitting
   * source faces. */
  const IndexMask kept_src_faces = IndexMask::from_predicate(
      src_faces.index_range(),
      mask_memory,
      [&](const int face) {
        const int face_ctx = weld_mesh.face_to_weld_face[face];
        return face_ctx == OUT_OF_CONTEXT || weld_faces[face_ctx].face_dst == OUT_OF_CONTEXT;
      },
      exec_mode::grain_size(4096));
  const IndexMask kept_new_faces = IndexMask::from_predicate(
      weld_faces.index_range().take_back(weld_mesh.new_faces_num),
      mask_memory,
      [&](const int weld_face) { return weld_faces[weld_face].face_dst == OUT_OF_CONTEXT; },
      exec_mode::grain_size(4096));
  BLI_assert(kept_src_faces.size() + kept_new_faces.size() == dst_faces_num);
  const IndexRange dst_new_faces(kept_src_faces.size(), kept_new_faces.size());

  kept_src_faces.foreach_index(
      [&](const int src_face, const int dst_face) {
        const int face_ctx = weld_mesh.face_to_weld_face[src_face];
        dst_face_offsets[dst_face] = face_ctx == OUT_OF_CONTEXT ? src_faces[src_face].size() :
                                                                  weld_faces[face_ctx].corners_num;
      },
      exec_mode::grain_size(4096));
  kept_new_faces.foreach_index(
      [&](const int weld_face, const int pos) {
        dst_face_offsets[dst_new_faces[pos]] = weld_faces[weld_face].corners_num;
      },
      exec_mode::grain_size(4096));
  if (!dst_face_offsets.is_empty()) {
    offset_indices::accumulate_counts_to_offsets(dst_face_offsets);
  }
  const OffsetIndices dst_faces = result->faces();
  BLI_assert(dst_faces.total_size() == dst_corners_num);

  /* Count the result corners of every weld face that are created from multiple source corners,
   * and their source corners, so that only those need groups for mixing attribute values. */
  Array<int> mixed_corner_offset_data(weld_faces.size() + 1, 0);
  Array<int> mixed_source_offset_data(weld_faces.size() + 1, 0);
  threading::parallel_for(weld_faces.index_range(), 1024, [&](const IndexRange range) {
    bld_mesh_merge_verts_count_mixed_corners(
        SLICE(weld_faces.slice(range)),
        SLICE(corner_next),
        SLICE(src_faces.data()),
        SLICE(src_corner_verts),
        SLICE(vert_src_to_target),
        BOOLS(vert_affected),
        SLICE(mixed_corner_offset_data.as_mutable_span().slice(range)),
        SLICE(mixed_source_offset_data.as_mutable_span().slice(range)));
  });
  const OffsetIndices mixed_corners_by_weld_face = offset_indices::accumulate_counts_to_offsets(
      mixed_corner_offset_data);
  const OffsetIndices mixed_sources_by_weld_face = offset_indices::accumulate_counts_to_offsets(
      mixed_source_offset_data);

  MergePropagationMap corner_map;
  corner_map.dst_to_src.reinitialize(dst_corners_num);
  Array<int> mixed_dst_corners(mixed_corners_by_weld_face.total_size());
  corner_map.mixed_offsets.reinitialize(mixed_corners_by_weld_face.total_size() + 1);
  corner_map.mixed_indices.reinitialize(mixed_sources_by_weld_face.total_size());
  corner_map.mixed_offsets.last() = corner_map.mixed_indices.size();

  const auto fill_corners = [&](const IndexMask &faces, const bool is_new, const int dst_start) {
    faces.foreach_segment(
        [&](const IndexMaskSegment segment, const int64_t pos) {
          bld_mesh_merge_verts_fill_corners(
              MASK(segment),
              is_new,
              SLICE(dst_faces.data().slice(dst_start + pos, segment.size())),
              SLICE(src_faces.data()),
              SLICE(src_corner_verts),
              SLICE(src_corner_edges),
              SLICE(weld_mesh.face_to_weld_face),
              SLICE(weld_faces),
              SLICE(corner_next),
              SLICE(vert_src_to_target),
              BOOLS(vert_affected),
              SLICE(weld_mesh.edge_src_to_target),
              SLICE(vert_src_to_dst),
              SLICE(edge_src_to_dst),
              SLICE(mixed_corner_offset_data),
              SLICE(mixed_source_offset_data),
              SLICE(dst_corner_verts),
              SLICE(dst_corner_edges),
              SLICE(corner_map.dst_to_src),
              SLICE(mixed_dst_corners),
              SLICE(corner_map.mixed_offsets),
              SLICE(corner_map.mixed_indices));
        },
        exec_mode::grain_size(512));
  };
  fill_corners(kept_src_faces, false, 0);
  fill_corners(kept_new_faces, true, dst_new_faces.start());
  corner_map.mixed = IndexMask::from_indices(mixed_dst_corners.as_span(), mask_memory);

  /* Face attributes. New faces get default values. */
  src_attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.domain != bke::AttrDomain::Face) {
      return;
    }
    if (attribute_filter.allow_skip(iter.name)) {
      return;
    }
    const bke::GAttributeReader src_attr = iter.get();
    const CommonVArrayInfo info = src_attr.varray.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const bke::AttributeInitValue init(GPointer(src_attr.varray.type(), info.data));
      if (dst_attributes.add(iter.name, iter.domain, iter.data_type, init)) {
        return;
      }
    }
    if (kept_src_faces.size() == src_faces.size() && dst_new_faces.is_empty() &&
        src_attr.sharing_info && src_attr.varray.is_span())
    {
      const bke::AttributeInitShared init(src_attr.varray.get_internal_span().data(),
                                          *src_attr.sharing_info);
      if (dst_attributes.add(iter.name, iter.domain, iter.data_type, init)) {
        return;
      }
    }
    if (bke::GSpanAttributeWriter dst_attr = dst_attributes.lookup_or_add_for_write_only_span(
            iter.name, iter.domain, iter.data_type))
    {
      const CPPType &type = src_attr.varray.type();
      array_utils::gather(
          src_attr.varray, kept_src_faces, dst_attr.span.take_front(kept_src_faces.size()));
      GMutableSpan default_data = dst_attr.span.slice(dst_new_faces);
      type.fill_assign_n(type.default_value(), default_data.data(), default_data.size());
      dst_attr.finish();
    }
  });

  if (CustomData_has_layer(&mesh.face_data, CD_ORIGINDEX)) {
    const Span src(static_cast<const int *>(CustomData_get_layer(&mesh.face_data, CD_ORIGINDEX)),
                   mesh.faces_num);
    MutableSpan dst(static_cast<int *>(CustomData_add_layer(
                        &result->face_data, CD_ORIGINDEX, CD_CONSTRUCT, result->faces_num)),
                    result->faces_num);
    array_utils::gather(
        GSpan(src), kept_src_faces, GMutableSpan(dst.take_front(kept_src_faces.size())));
    dst.slice(dst_new_faces).fill(ORIGINDEX_NONE);
  }

  copy_and_mix_attributes(
      src_attributes,
      bke::AttrDomain::Corner,
      bke::attribute_filter_with_skip_ref(attribute_filter, {".corner_vert", ".corner_edge"}),
      corner_map,
      dst_attributes);
  if (const auto *src = static_cast<const float2 *>(
          CustomData_get_layer(&mesh.corner_data, CD_ORIGSPACE_MLOOP)))
  {
    float2 *dst = static_cast<float2 *>(CustomData_add_layer(
        &result->corner_data, CD_ORIGSPACE_MLOOP, CD_CONSTRUCT, result->corners_num));
    const Span src_span(src, mesh.corners_num);
    const MutableSpan dst_span(dst, result->corners_num);
    array_utils::gather(src_span, corner_map.dst_to_src.as_span(), dst_span);
    const GroupedSpan<int> mixed_groups = corner_map.mixed_groups();
    bke::attribute_math::mix_groups(GSpan(src_span),
                                    mixed_groups.offsets,
                                    mixed_groups.data,
                                    std::nullopt,
                                    corner_map.mixed,
                                    GMutableSpan(dst_span));
  }

  for (const eCustomDataType type : {CD_MDISPS, CD_GRID_PAINT_MASK}) {
    if (!CustomData_has_layer(&mesh.corner_data, type)) {
      continue;
    }
    CustomData_add_layer(&result->corner_data, type, CD_CONSTRUCT, result->corners_num);
    for (const int dst_corner : IndexRange(result->corners_num)) {
      CustomData_copy_layer_type_data(&mesh.corner_data,
                                      &result->corner_data,
                                      type,
                                      corner_map.dst_to_src[dst_corner],
                                      dst_corner,
                                      1);
    }
  }

  debug_randomize_mesh_order(result);

  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Merge Map Creation
 * \{ */

std::optional<Mesh *> mesh_merge_by_distance_all(const Mesh &mesh,
                                                 const IndexMask &selection,
                                                 const float merge_distance,
                                                 const bke::AttributeFilter &attribute_filter)
{
  Array<int> vert_src_to_target(mesh.verts_num, OUT_OF_CONTEXT);
  KDTree<float3> tree(mesh.vert_positions(), selection);
  const int removed_verts_num = kdtree::calc_duplicates(
      tree, merge_distance, selection, vert_src_to_target);
  if (removed_verts_num == 0) {
    return std::nullopt;
  }

  /* The KD-tree leaves vertices that aren't merged at -1. */
  bld_mesh_merge_verts_keep_unmerged(SLICE(vert_src_to_target));

  return create_merged_mesh(mesh, vert_src_to_target, removed_verts_num, true, attribute_filter);
}

std::optional<Mesh *> mesh_merge_by_distance_connected(
    const Mesh &mesh,
    Span<bool> selection,
    const float merge_distance,
    const bool only_loose_edges,
    const bke::AttributeFilter &attribute_filter)
{
  /* The distance is squared below, so a negative distance would otherwise still merge. */
  if (merge_distance < 0.0f) {
    return std::nullopt;
  }

  const Span<float3> positions = mesh.vert_positions();
  const Span<int2> edges = mesh.edges();

  /* The vertex that each vertex merges into. */
  Array<int> vert_src_to_target(mesh.verts_num);
  Array<blender_mesh_merge_verts_Cluster> clusters(mesh.verts_num);
  bld_mesh_merge_verts_init_clusters(
      reinterpret_cast<const blender_mesh_merge_verts_Float3 *>(positions.data()),
      size_t(positions.size()),
      SLICE(clusters),
      SLICE(vert_src_to_target));

  const IndexMask mask = only_loose_edges ? mesh.loose_edges() : IndexMask(edges.size());
  int removed_verts_num = 0;
  mask.foreach_segment([&](const IndexMaskSegment segment) {
    removed_verts_num += bld_mesh_merge_verts_merge_short_edges(MASK(segment),
                                                                EDGES(edges),
                                                                BOOLS(selection),
                                                                merge_distance,
                                                                SLICE(clusters),
                                                                SLICE(vert_src_to_target));
  });

  if (removed_verts_num == 0) {
    return std::nullopt;
  }

  /* Chained mappings aren't supported. */
  bld_mesh_merge_verts_collapse_chains(SLICE(vert_src_to_target));

  return create_merged_mesh(mesh, vert_src_to_target, removed_verts_num, true, attribute_filter);
}

Mesh *mesh_merge_verts(const Mesh &mesh,
                       const Span<int> vert_src_to_target,
                       const int removed_verts_num,
                       const bool do_mix_data)
{
  BLI_assert(vert_src_to_target.size() == mesh.verts_num);
  return create_merged_mesh(mesh,
                            vert_src_to_target,
                            removed_verts_num,
                            do_mix_data,
                            bke::AttributeFilter::default_filter());
}

/** \} */

std::optional<Mesh *> mesh_merge_verts(const Mesh &mesh,
                                       const IndexMask &selection,
                                       const Span<int> merge_ids,
                                       const bke::AttributeFilter &attribute_filter)
{
  Array<int> group_indices(selection.size());
  Vector<int> first_verts;
  const int groups_num = array_utils::group_ids_to_indices(
      merge_ids, selection, group_indices, &first_verts);
  const int removed_verts_num = selection.size() - groups_num;
  if (removed_verts_num == 0) {
    return std::nullopt;
  }

  /* Every vertex merges into the first vertex with the same ID. */
  Array<int> vert_src_to_target(mesh.verts_num);
  array_utils::fill_index_range(vert_src_to_target.as_mutable_span());
  selection.foreach_index_optimized<int>(
      [&](const int i, const int pos) { vert_src_to_target[i] = first_verts[group_indices[pos]]; },
      exec_mode::grain_size(8192));

  return create_merged_mesh(mesh, vert_src_to_target, removed_verts_num, true, attribute_filter);
}

}  // namespace blender::geometry
