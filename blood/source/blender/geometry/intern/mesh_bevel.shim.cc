/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_bevel.blood`. */

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_matrix.hh"
#include "BLI_offset_indices.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_math.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_types.hh"

#include "GEO_mesh_bevel.hh"

#include "blender_blood.h"

namespace blender::geometry {

using BloodV2 = blender_mesh_bevel_V2;
using BloodV3 = blender_mesh_bevel_V3;
using BloodEdge = blender_mesh_bevel_Edge;

static_assert(sizeof(float2) == sizeof(BloodV2));
static_assert(sizeof(float3) == sizeof(BloodV3));
static_assert(sizeof(int2) == sizeof(BloodEdge));
static_assert(sizeof(float4x4) == sizeof(float[16]));

/* Every slice is a pointer and a size. */
#define SLICE(span) (span).data(), size_t((span).size())
#define SLICE_AS(T, span) reinterpret_cast<T *>((span).data()), size_t((span).size())

/* These are the same as in the port. */
enum class NewFaceKind : uint8_t { Other = 0, VertexFace = 1, EdgeFace = 2 };
enum class NewEdgeKind : uint8_t { Other = 0, OuterEdge = 1, MidEdge = 2 };

/**
 * The inverse from Eigen, which the port can't copy because of its rounding.
 * Blood calls this with `M4`, which is 16 floats.
 */
static bool invert_matrix(const float4x4 *m, float4x4 *r_inverse)
{
  bool success;
  *r_inverse = math::invert(*m, success);
  return success;
}

/** Owns the result in Blood. */
struct BevelHandle {
  uint64_t value;
  ~BevelHandle()
  {
    if (value != 0) {
      bld_mesh_bevel_free(value);
    }
  }
};

static uint64_t run_bevel(const Mesh &mesh,
                          const IndexMask &selection,
                          const BevelParameters &params)
{
  const bool only_verts = params.affect_type == BevelAffect::Vertices;
  const bke::AttributeAccessor attributes = mesh.attributes();
  const Span<int> face_offsets = mesh.face_offsets();
  const Span<int> corner_edges = mesh.corner_edges();

  Array<int> vert_edge_offsets;
  Array<int> vert_edges;
  bke::mesh::build_vert_to_edge_map(mesh.edges(), mesh.verts_num, vert_edge_offsets, vert_edges);
  Array<int> edge_face_offsets;
  Array<int> edge_faces;
  bke::mesh::build_edge_to_face_map(
      mesh.faces(), corner_edges, mesh.edges_num, edge_face_offsets, edge_faces);
  const GroupedSpan<int> vert_corners = mesh.vert_to_corner_map();
  /* Fills in the cache that is read below. */
  mesh.corner_to_face_map();
  const bke::CornerToFaceMapCache &face_map = mesh.runtime->corner_to_face_map_cache.data();
  const Span<uint64_t> face_bits(face_map.face_ends.data(),
                                 bits::required_ints_for_bits(face_map.face_ends.size()));

  const VArraySpan<bool> seams = *attributes.lookup<bool>("uv_seam", bke::AttrDomain::Edge);
  const VArraySpan<bool> sharps = *attributes.lookup<bool>("sharp_edge", bke::AttrDomain::Edge);
  const VArraySpan<int> materials = *attributes.lookup<int>("material_index",
                                                            bke::AttrDomain::Face);
  Vector<float2> uvs;
  for (const StringRef name : mesh.uv_map_names()) {
    uvs.extend(VArraySpan<float2>(*attributes.lookup<float2>(name, bke::AttrDomain::Corner)));
  }

  Array<bool> selected(only_verts ? mesh.verts_num : mesh.edges_num);
  selection.to_bools(selected);

  return bld_mesh_bevel_new(SLICE_AS(const BloodV3, mesh.vert_positions()),
                            SLICE_AS(const BloodEdge, mesh.edges()),
                            SLICE(face_offsets),
                            SLICE(mesh.corner_verts()),
                            SLICE(corner_edges),
                            SLICE_AS(const BloodV3, mesh.vert_normals()),
                            SLICE_AS(const BloodV3, mesh.face_normals()),
                            SLICE(vert_edge_offsets),
                            SLICE(vert_edges),
                            SLICE(edge_face_offsets),
                            SLICE(edge_faces),
                            SLICE(vert_corners.offsets.data()),
                            SLICE(vert_corners.data),
                            SLICE(face_bits),
                            SLICE(face_map.int_offsets),
                            SLICE_AS(const uint8_t, seams),
                            SLICE_AS(const uint8_t, sharps),
                            SLICE(materials),
                            SLICE_AS(const BloodV2, uvs),
                            SLICE_AS(const uint8_t, selected),
                            SLICE(params.offsets[0]),
                            SLICE(params.offsets[1]),
                            SLICE(params.offsets[2]),
                            SLICE(params.offsets[3]),
                            SLICE_AS(const uint8_t, params.miter),
                            SLICE(params.spread),
                            SLICE_AS(const BloodV2, params.custom_profile_samples),
                            params.segments,
                            params.shape,
                            only_verts,
                            uint64_t(invert_matrix));
}

static bool try_propagate_single_value(const bke::AttributeIter &iter,
                                       const GVArray &src,
                                       const IndexMask &edges_new_no_src,
                                       bke::MutableAttributeAccessor &dst_attrs)
{
  const CommonVArrayInfo src_info = src.common_info();
  if (src_info.type != CommonVArrayInfo::Type::Single) {
    return false;
  }

  if (iter.domain == bke::AttrDomain::Edge && !edges_new_no_src.is_empty()) {
    /* A non-default single edge value cannot be kept when source-less new edges must get the
     * type default value. */
    const CPPType &type = src.type();
    if (!type.is_equal_or_false(src_info.data, type.default_value())) {
      return false;
    }
  }

  const GPointer value(src.type(), src_info.data);
  dst_attrs.add(iter.name, iter.domain, iter.data_type, bke::AttributeInitValue(value));
  return true;
}

std::optional<Mesh *> mesh_bevel(const Mesh &src_mesh,
                                 const IndexMask &selection,
                                 const BevelParameters &params,
                                 const bke::AttributeFilter &attribute_filter)
{
  const BevelHandle bevel{run_bevel(src_mesh, selection, params)};
  const uint64_t handle = bevel.value;
  if (handle == 0) {
    return std::nullopt;
  }
  const blender_mesh_bevel_Sizes sizes = bld_mesh_bevel_sizes(handle);
  const int n_new_verts = sizes.verts;
  const int n_new_edges = sizes.edges;
  const int n_new_faces = sizes.faces;
  const int n_new_corners = sizes.corners;

  Array<bool> verts_survive(src_mesh.verts_num);
  Array<bool> edges_survive(src_mesh.edges_num);
  Array<bool> faces_survive(src_mesh.faces_num);
  bld_mesh_bevel_survivors(handle,
                           SLICE_AS(uint8_t, verts_survive),
                           SLICE_AS(uint8_t, edges_survive),
                           SLICE_AS(uint8_t, faces_survive));
  IndexMaskMemory memory;
  const IndexMask src_survive_verts = IndexMask::from_bools(verts_survive, memory);
  const IndexMask src_survive_edges = IndexMask::from_bools(edges_survive, memory);
  const IndexMask src_survive_faces = IndexMask::from_bools(faces_survive, memory);
  const OffsetIndices<int> src_faces = src_mesh.faces();
  const int n_surv_verts = src_survive_verts.size();
  const int n_surv_edges = src_survive_edges.size();
  const int n_surv_faces = src_survive_faces.size();
  const int n_surv_corners = offset_indices::sum_group_sizes(src_faces, src_survive_faces);

  Mesh *dst = BKE_mesh_new_nomain(n_surv_verts + n_new_verts,
                                  n_surv_edges + n_new_edges,
                                  n_surv_faces + n_new_faces,
                                  n_surv_corners + n_new_corners);
  BKE_mesh_copy_parameters_for_eval(dst, &src_mesh);
  bld_mesh_bevel_mesh(handle,
                      SLICE_AS(const BloodV3, src_mesh.vert_positions()),
                      SLICE_AS(const BloodEdge, src_mesh.edges()),
                      SLICE(src_mesh.face_offsets()),
                      SLICE(src_mesh.corner_verts()),
                      SLICE(src_mesh.corner_edges()),
                      SLICE_AS(BloodV3, dst->vert_positions_for_write()),
                      SLICE_AS(BloodEdge, dst->edges_for_write()),
                      SLICE(dst->face_offsets_for_write()),
                      SLICE(dst->corner_verts_for_write()),
                      SLICE(dst->corner_edges_for_write()));
  const OffsetIndices<int> dst_faces = dst->faces();

  Array<int> vert_examples(n_new_verts);
  Array<int> edge_examples(n_new_edges);
  Array<int> face_examples(n_new_faces);
  Array<int8_t> edge_seams(n_new_edges);
  Array<int8_t> edge_sharps(n_new_edges);
  Array<NewEdgeKind> edge_kinds(n_new_edges);
  Array<NewFaceKind> face_kinds(n_new_faces);
  bld_mesh_bevel_examples(handle,
                          SLICE(vert_examples),
                          SLICE(edge_examples),
                          SLICE(face_examples),
                          SLICE(edge_seams),
                          SLICE(edge_sharps),
                          SLICE_AS(uint8_t, edge_kinds),
                          SLICE_AS(uint8_t, face_kinds));

  Array<int> weight_offsets(n_new_corners + 1);
  Array<int> weight_corners(sizes.weights);
  Array<float> weights(sizes.weights);
  bld_mesh_bevel_weights(handle, SLICE(weight_offsets), SLICE(weight_corners), SLICE(weights));
  const OffsetIndices<int> weight_groups(weight_offsets);
  const IndexMask corners_no_src = IndexMask::from_predicate(
      weight_groups.index_range(),
      memory,
      [&](const int64_t corner) { return weight_groups[corner].is_empty(); },
      exec_mode::grain_size(4096));

  const bke::AttributeAccessor src_attrs = src_mesh.attributes();
  bke::MutableAttributeAccessor dst_attrs = dst->attributes_for_write();
  const VectorSet<StringRefNull> uv_names = src_mesh.uv_map_names();

  const Span<int> vert_src_by_dst = vert_examples.as_span();
  const IndexMask verts_new_with_src = array_utils::indices_non_negative(
      vert_src_by_dst.index_range(), vert_src_by_dst, memory);
  const IndexMask verts_new_no_src = verts_new_with_src.complement(vert_src_by_dst.index_range(),
                                                                   memory);

  const Span<int> edge_src_by_dst = edge_examples.as_span();
  const IndexMask edges_new_with_src = array_utils::indices_non_negative(
      edge_src_by_dst.index_range(), edge_src_by_dst, memory);
  const IndexMask edges_new_no_src = edges_new_with_src.complement(edge_src_by_dst.index_range(),
                                                                   memory);

  const Span<int> face_src_by_dst = face_examples.as_span();
  const IndexMask faces_new_with_src = array_utils::indices_non_negative(
      face_src_by_dst.index_range(), face_src_by_dst, memory);
  const IndexMask face_new_no_src = faces_new_with_src.complement(face_src_by_dst.index_range(),
                                                                  memory);

  src_attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (ELEM(iter.name, "position", ".edge_verts", ".corner_vert", ".corner_edge")) {
      return;
    }
    if (uv_names.contains(iter.name)) {
      return;
    }
    if (attribute_filter.allow_skip(iter.name)) {
      return;
    }
    const GVArray src = *iter.get();
    const CPPType &type = src.type();
    if (try_propagate_single_value(iter, src, edges_new_no_src, dst_attrs)) {
      return;
    }
    bke::GSpanAttributeWriter dst = dst_attrs.lookup_or_add_for_write_only_span(
        iter.name, iter.domain, iter.data_type);
    if (!dst) {
      return;
    }
    switch (iter.domain) {
      case bke::AttrDomain::Point: {
        GMutableSpan surv_values = dst.span.take_front(n_surv_verts);
        GMutableSpan new_values = dst.span.take_back(n_new_verts);
        array_utils::gather(src, src_survive_verts, surv_values);
        array_utils::gather(src, vert_src_by_dst, verts_new_with_src, new_values);
        type.fill_assign_indices(type.default_value(), new_values.data(), verts_new_no_src);
        break;
      }
      case bke::AttrDomain::Edge: {
        GMutableSpan surv_values = dst.span.take_front(n_surv_edges);
        GMutableSpan new_values = dst.span.take_back(n_new_edges);
        array_utils::gather(src, src_survive_edges, surv_values);
        array_utils::gather(src, edge_src_by_dst, edges_new_with_src, new_values);
        type.fill_assign_indices(type.default_value(), new_values.data(), edges_new_no_src);
        break;
      }
      case bke::AttrDomain::Face: {
        GMutableSpan surv_values = dst.span.take_front(n_surv_faces);
        GMutableSpan new_values = dst.span.take_back(n_new_faces);
        array_utils::gather(src, src_survive_faces, surv_values);
        array_utils::gather(src, face_src_by_dst, faces_new_with_src, new_values);
        type.fill_assign_indices(type.default_value(), new_values.data(), face_new_no_src);
        break;
      }
      case bke::AttrDomain::Corner: {
        const GVArraySpan src_span(src);
        GMutableSpan surv_values = dst.span.take_front(n_surv_corners);
        GMutableSpan new_values = dst.span.take_back(n_new_corners);

        array_utils::gather_group_to_group(
            src_faces, dst_faces, src_survive_faces, src_span, surv_values);

        bke::attribute_math::mix_groups(
            src_span, weight_groups, weight_corners, weights.as_span(), new_values);
        type.fill_assign_indices(type.default_value(), new_values.data(), corners_no_src);

        break;
      }
      default:
        BLI_assert_unreachable();
        break;
    }

    dst.finish();
  });

  /* Apply per-edge seam/sharp overrides, matching BMesh's post-copy fixup
   * that undoes seam/smooth on corner segments where those flags are not contiguous.
   * Only apply if the attribute already exists (created by gather_attributes above). */

  if (bke::SpanAttributeWriter<bool> seam_writer = dst_attrs.lookup_for_write_span<bool>(
          "uv_seam"))
  {
    MutableSpan<bool> seam_span = seam_writer.span;
    for (const int ni : IndexRange(n_new_edges)) {
      const int8_t ov = edge_seams[ni];
      if (ov >= 0) {
        seam_span[n_surv_edges + ni] = (ov == 1);
      }
    }
    seam_writer.finish();
  }

  if (bke::SpanAttributeWriter<bool> sharp_writer = dst_attrs.lookup_for_write_span<bool>(
          "sharp_edge"))
  {
    MutableSpan<bool> sharp_span = sharp_writer.span;
    for (const int ni : IndexRange(n_new_edges)) {
      const int8_t ov = edge_sharps[ni];
      if (ov >= 0) {
        sharp_span[n_surv_edges + ni] = (ov == 1);
      }
    }
    sharp_writer.finish();
  }

  /* Write precomputed UV values for new corners into the output mesh. */
  for (const int i : uv_names.index_range()) {
    const StringRef name = uv_names[i];
    const VArraySpan src_uvs = *src_attrs.lookup<float2>(name, bke::AttrDomain::Corner);
    bke::SpanAttributeWriter dst_uvs = dst_attrs.lookup_or_add_for_write_only_span<float2>(
        name, bke::AttrDomain::Corner);
    if (!dst_uvs) {
      continue;
    }
    array_utils::gather_group_to_group(src_faces,
                                       dst_faces,
                                       src_survive_faces,
                                       GSpan(src_uvs),
                                       GMutableSpan(dst_uvs.span.take_front(n_surv_corners)));
    bld_mesh_bevel_uvs(
        handle, uint64_t(i), SLICE_AS(BloodV2, dst_uvs.span.take_back(n_new_corners)));
    dst_uvs.finish();
  }

  /* Write #BevelAttributeOutputs fields into the output mesh.
   *
   * Each output is guarded by the optional attribute ID: if the GN output socket is not
   * connected, `get_output_anonymous_attribute_id_if_needed` returns `std::nullopt` and no
   * memory is allocated or written here.
   *
   * - vertex_face_id : Face domain - true for every new face tagged VERTEX_FACE.
   * - edge_face_id   : Face domain - true for every new face tagged EDGE_FACE.
   * - outer_edge_id  : Edge domain - true for the two outermost edges of each bevel strip.
   * - mid_edge_id    : Edge domain - true for the mid-ring edge of each strip (nseg >= 2 only). */
  const BevelAttributeOutputs &ao = params.attribute_outputs;

  if (ao.vertex_face_id || ao.edge_face_id) {
    if (ao.vertex_face_id) {
      if (bke::SpanAttributeWriter<bool> writer = dst_attrs.lookup_or_add_for_write_span<bool>(
              *ao.vertex_face_id, bke::AttrDomain::Face))
      {
        for (const int nf : IndexRange(n_new_faces)) {
          writer.span[n_surv_faces + nf] = (face_kinds[nf] == NewFaceKind::VertexFace);
        }
        writer.finish();
      }
    }
    if (ao.edge_face_id) {
      if (bke::SpanAttributeWriter<bool> writer = dst_attrs.lookup_or_add_for_write_span<bool>(
              *ao.edge_face_id, bke::AttrDomain::Face))
      {
        for (const int nf : IndexRange(n_new_faces)) {
          writer.span[n_surv_faces + nf] = (face_kinds[nf] == NewFaceKind::EdgeFace);
        }
        writer.finish();
      }
    }
  }

  if (ao.outer_edge_id) {
    if (bke::SpanAttributeWriter<bool> writer = dst_attrs.lookup_or_add_for_write_span<bool>(
            *ao.outer_edge_id, bke::AttrDomain::Edge))
    {
      /* C++ also marks source edges here, but the ones it finds are never in the result. */
      for (const int ne : IndexRange(n_new_edges)) {
        if (edge_kinds[ne] == NewEdgeKind::OuterEdge) {
          writer.span[n_surv_edges + ne] = true;
        }
      }
      writer.finish();
    }
  }

  if (ao.mid_edge_id) {
    if (bke::SpanAttributeWriter<bool> writer = dst_attrs.lookup_or_add_for_write_span<bool>(
            *ao.mid_edge_id, bke::AttrDomain::Edge))
    {
      for (const int ne : IndexRange(n_new_edges)) {
        if (edge_kinds[ne] == NewEdgeKind::MidEdge) {
          writer.span[n_surv_edges + ne] = true;
        }
      }
      writer.finish();
    }
  }

  BLI_assert(bke::mesh_is_valid(*dst));
  return dst;
}

}  // namespace blender::geometry
