/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_evaluate.blood`. The functions for a single face are the original ones. */

#include "MEM_guardedalloc.h"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"

#include "BLI_array_utils.hh"
#include "BLI_index_range.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_span.hh"
#include "BLI_utildefines.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"

#include "blender_blood.h"

namespace blender {

using BloodV3 = blender_geom_V3;
static_assert(sizeof(BloodV3) == sizeof(float3));

static const BloodV3 *blood_v3(const Span<float3> values)
{
  return reinterpret_cast<const BloodV3 *>(values.data());
}

static const BloodV3 *blood_v3(const float (*values)[3])
{
  return reinterpret_cast<const BloodV3 *>(values);
}

/* Pass the geometry of a mesh to one of the functions that work on all of its faces. */
template<typename Function>
static auto blood_call_with_mesh(const Mesh &mesh, const Function &function, float r_center[3])
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> face_offsets = mesh.face_offsets();
  const Span<int> corner_verts = mesh.corner_verts();
  BloodV3 center = {};
  const auto result = function(blood_v3(positions),
                               size_t(positions.size()),
                               face_offsets.data(),
                               size_t(face_offsets.size()),
                               corner_verts.data(),
                               size_t(corner_verts.size()),
                               &center);
  copy_v3_v3(r_center, &center.x);
  return result;
}

/* -------------------------------------------------------------------- */
/** \name Polygon Calculations
 * \{ */

namespace bke::mesh {

static float3 face_center_calc_ngon(const Span<float3> vert_positions, const Span<int> face_verts)
{
  const float w = 1.0f / float(face_verts.size());

  float3 center(0);
  for (const int i : face_verts.index_range()) {
    center += vert_positions[face_verts[i]] * w;
  }
  return center;
}

float3 face_center_calc(const Span<float3> vert_positions, const Span<int> face_verts)
{
  if (face_verts.size() == 3) {
    float3 center;
    mid_v3_v3v3v3(center,
                  vert_positions[face_verts[0]],
                  vert_positions[face_verts[1]],
                  vert_positions[face_verts[2]]);
    return center;
  }
  if (face_verts.size() == 4) {
    float3 center;
    mid_v3_v3v3v3v3(center,
                    vert_positions[face_verts[0]],
                    vert_positions[face_verts[1]],
                    vert_positions[face_verts[2]],
                    vert_positions[face_verts[3]]);
    return center;
  }
  return face_center_calc_ngon(vert_positions, face_verts);
}

float face_area_calc(const Span<float3> vert_positions, const Span<int> face_verts)
{
  if (face_verts.size() == 3) {
    return area_tri_v3(vert_positions[face_verts[0]],
                       vert_positions[face_verts[1]],
                       vert_positions[face_verts[2]]);
  }
  Array<float3, 32> coords(face_verts.size());
  for (const int i : face_verts.index_range()) {
    coords[i] = vert_positions[face_verts[i]];
  }
  return area_poly_v3(reinterpret_cast<const float (*)[3]>(coords.data()), face_verts.size());
}

}  // namespace bke::mesh

float BKE_mesh_calc_area(const Mesh *mesh)
{
  const Span<float3> positions = mesh->vert_positions();
  const Span<int> face_offsets = mesh->face_offsets();
  const Span<int> corner_verts = mesh->corner_verts();
  return bld_mesh_evaluate_area(blood_v3(positions),
                                size_t(positions.size()),
                                face_offsets.data(),
                                size_t(face_offsets.size()),
                                corner_verts.data(),
                                size_t(corner_verts.size()));
}

namespace bke::mesh {

void face_angles_calc(const Span<float3> vert_positions,
                      const Span<int> face_verts,
                      MutableSpan<float> angles)
{
  float nor_prev[3];
  float nor_next[3];

  int i_this = face_verts.size() - 1;
  int i_next = 0;

  sub_v3_v3v3(
      nor_prev, vert_positions[face_verts[i_this - 1]], vert_positions[face_verts[i_this]]);
  normalize_v3(nor_prev);

  while (i_next < face_verts.size()) {
    sub_v3_v3v3(nor_next, vert_positions[face_verts[i_this]], vert_positions[face_verts[i_next]]);
    normalize_v3(nor_next);
    angles[i_this] = angle_normalized_v3v3(nor_prev, nor_next);

    /* step */
    copy_v3_v3(nor_prev, nor_next);
    i_this = i_next;
    i_next++;
  }
}

}  // namespace bke::mesh

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mesh Center Calculation
 * \{ */

bool BKE_mesh_center_median(const Mesh *mesh, float r_cent[3])
{
  float3 center = array_utils::compute_sum<float3>(mesh->vert_positions());

  /* otherwise we get NAN for 0 verts */
  if (mesh->verts_num) {
    mul_v3_fl(center, 1.0 / float(mesh->verts_num));
  }

  copy_v3_v3(r_cent, center);

  return (mesh->verts_num != 0);
}

bool BKE_mesh_center_median_from_faces(const Mesh *mesh, float r_cent[3])
{
  return blood_call_with_mesh(*mesh, bld_mesh_evaluate_center_median_from_faces, r_cent);
}

bool BKE_mesh_center_of_surface(const Mesh *mesh, float r_cent[3])
{
  const bool result = blood_call_with_mesh(*mesh, bld_mesh_evaluate_center_of_surface, r_cent);

  /* zero area faces cause this, fallback to median */
  if (!is_finite_v3(r_cent)) [[unlikely]] {
    return BKE_mesh_center_median(mesh, r_cent);
  }

  return result;
}

bool BKE_mesh_center_of_volume(const Mesh *mesh, float r_cent[3])
{
  return blood_call_with_mesh(*mesh, bld_mesh_evaluate_center_of_volume, r_cent);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mesh Volume Calculation
 * \{ */

/* The function below does not get the number of corners. Triangles use all of them. */
static int corner_verts_num(const int3 *corner_tris, const int corner_tris_num)
{
  const int *corners = reinterpret_cast<const int *>(corner_tris);
  int max = -1;
  for (int64_t i = 0; i < int64_t(corner_tris_num) * 3; i++) {
    max = corners[i] > max ? corners[i] : max;
  }
  return max + 1;
}

void BKE_mesh_calc_volume(const float (*vert_positions)[3],
                          const int mverts_num,
                          const int3 *corner_tris,
                          const int corner_tris_num,
                          const int *corner_verts,
                          float *r_volume,
                          float r_center[3])
{
  using Tri = blender_mesh_evaluate_Tri;
  static_assert(sizeof(Tri) == sizeof(int3));
  BloodV3 center = {};
  const float volume = bld_mesh_evaluate_volume(
      blood_v3(vert_positions),
      size_t(mverts_num),
      reinterpret_cast<const Tri *>(corner_tris),
      size_t(corner_tris_num),
      corner_verts,
      size_t(corner_verts_num(corner_tris, corner_tris_num)),
      r_volume != nullptr,
      &center);
  if (r_volume) {
    *r_volume = volume;
  }
  if (r_center) {
    copy_v3_v3(r_center, &center.x);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mesh Displacement Data Flip
 * \{ */

void BKE_mesh_mdisp_flip(MDisps *md, const bool use_loop_mdisp_flip)
{
  if (!md->totdisp || !md->disps) [[unlikely]] {
    return;
  }

  const int sides = int(sqrt(md->totdisp));
  bld_mesh_evaluate_flip_displacements(reinterpret_cast<BloodV3 *>(md->disps),
                                       size_t(md->totdisp),
                                       size_t(sides),
                                       use_loop_mdisp_flip);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Visibility Interpolation
 * \{ */

namespace bke {

void mesh_edge_hide_from_vert(const Span<int2> edges,
                              const Span<bool> hide_vert,
                              MutableSpan<bool> hide_edge)
{
  using Edge = blender_mesh_evaluate_Edge;
  static_assert(sizeof(Edge) == sizeof(int2));
  threading::parallel_for(edges.index_range(), 4096, [&](const IndexRange range) {
    bld_mesh_evaluate_hide_edges(reinterpret_cast<const Edge *>(edges.data()) + range.start(),
                                 size_t(range.size()),
                                 reinterpret_cast<const uint8_t *>(hide_vert.data()),
                                 size_t(hide_vert.size()),
                                 reinterpret_cast<uint8_t *>(hide_edge.data()) + range.start(),
                                 size_t(range.size()));
  });
}

void mesh_face_hide_from_vert(const OffsetIndices<int> faces,
                              const Span<int> corner_verts,
                              const Span<bool> hide_vert,
                              MutableSpan<bool> hide_poly)
{
  threading::parallel_for(faces.index_range(), 4096, [&](const IndexRange range) {
    bld_mesh_evaluate_hide_faces(faces.data().data() + range.start(),
                                 size_t(range.size() + 1),
                                 corner_verts.data(),
                                 size_t(corner_verts.size()),
                                 reinterpret_cast<const uint8_t *>(hide_vert.data()),
                                 size_t(hide_vert.size()),
                                 reinterpret_cast<uint8_t *>(hide_poly.data()) + range.start(),
                                 size_t(range.size()));
  });
}

void mesh_hide_vert_flush(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();

  const VArray<bool> hide_vert = *attributes.lookup_or_default<bool>(
      ".hide_vert", AttrDomain::Point, false);
  if (hide_vert.is_single() && !hide_vert.get_internal_single()) {
    attributes.remove(".hide_edge");
    attributes.remove(".hide_poly");
    return;
  }
  const VArraySpan<bool> hide_vert_span{hide_vert};

  SpanAttributeWriter<bool> hide_edge = attributes.ensure_for_write_only_span<bool>(
      ".hide_edge", AttrDomain::Edge);
  SpanAttributeWriter<bool> hide_poly = attributes.ensure_for_write_only_span<bool>(
      ".hide_poly", AttrDomain::Face);

  mesh_edge_hide_from_vert(mesh.edges(), hide_vert_span, hide_edge.span);
  mesh_face_hide_from_vert(mesh.faces(), mesh.corner_verts(), hide_vert_span, hide_poly.span);

  hide_edge.finish();
  hide_poly.finish();
}

void mesh_hide_face_flush(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();

  const VArray<bool> hide_poly = *attributes.lookup_or_default<bool>(
      ".hide_poly", AttrDomain::Face, false);
  if (hide_poly.is_single() && !hide_poly.get_internal_single()) {
    attributes.remove(".hide_vert");
    attributes.remove(".hide_edge");
    return;
  }
  const VArraySpan<bool> hide_poly_span{hide_poly};
  const OffsetIndices faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();

  const bool vert_attr_existed = attributes.contains(".hide_vert");
  const bool edge_attr_existed = attributes.contains(".hide_edge");

  SpanAttributeWriter<bool> hide_vert = attributes.ensure_for_write_only_span<bool>(
      ".hide_vert", AttrDomain::Point);
  SpanAttributeWriter<bool> hide_edge = attributes.ensure_for_write_only_span<bool>(
      ".hide_edge", AttrDomain::Edge);

  /* If the attribute is newly created, ensure the loose edges and vertices are properly
   * initialized, as the face-based fill below will not guarantee this. */
  if (!vert_attr_existed) {
    index_mask::masked_fill(hide_vert.span, false, mesh.loose_verts());
    index_mask::masked_fill(hide_vert.span, false, mesh.verts_no_face());
  }

  if (!edge_attr_existed) {
    index_mask::masked_fill(hide_edge.span, false, mesh.loose_edges());
  }

  /* Hide all edges or vertices connected to hidden polygons. */
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      if (hide_poly_span[i]) {
        hide_vert.span.fill_indices(corner_verts.slice(faces[i]), true);
        hide_edge.span.fill_indices(corner_edges.slice(faces[i]), true);
      }
    }
  });
  /* Unhide vertices and edges connected to visible polygons. */
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      if (!hide_poly_span[i]) {
        hide_vert.span.fill_indices(corner_verts.slice(faces[i]), false);
        hide_edge.span.fill_indices(corner_edges.slice(faces[i]), false);
      }
    }
  });

  hide_vert.finish();
  hide_edge.finish();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Selection Interpolation
 * \{ */

void mesh_select_face_flush(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const VArray<bool> select_poly = *attributes.lookup_or_default<bool>(
      ".select_poly", AttrDomain::Face, false);
  if (select_poly.is_single() && !select_poly.get_internal_single()) {
    attributes.remove(".select_vert");
    attributes.remove(".select_edge");
    return;
  }
  SpanAttributeWriter<bool> select_vert = attributes.ensure_for_write_only_span<bool>(
      ".select_vert", AttrDomain::Point);
  SpanAttributeWriter<bool> select_edge = attributes.ensure_for_write_only_span<bool>(
      ".select_edge", AttrDomain::Edge);

  /* Use generic domain interpolation to read the face attribute on the other domains.
   * Assume selected faces are not hidden and none of their vertices/edges are hidden. */
  array_utils::copy(*attributes.lookup_or_default<bool>(".select_poly", AttrDomain::Point, false),
                    select_vert.span);
  array_utils::copy(*attributes.lookup_or_default<bool>(".select_poly", AttrDomain::Edge, false),
                    select_edge.span);

  select_vert.finish();
  select_edge.finish();
}

void mesh_select_vert_flush(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const VArray<bool> select_vert = *attributes.lookup_or_default<bool>(
      ".select_vert", AttrDomain::Point, false);
  if (select_vert.is_single() && !select_vert.get_internal_single()) {
    attributes.remove(".select_edge");
    attributes.remove(".select_poly");
    return;
  }
  SpanAttributeWriter<bool> select_edge = attributes.ensure_for_write_only_span<bool>(
      ".select_edge", AttrDomain::Edge);
  SpanAttributeWriter<bool> select_poly = attributes.ensure_for_write_only_span<bool>(
      ".select_poly", AttrDomain::Face);
  {
    IndexMaskMemory memory;
    const VArray<bool> hide_edge = *attributes.lookup_or_default<bool>(
        ".hide_edge", AttrDomain::Edge, false);
    array_utils::copy(
        *attributes.lookup_or_default<bool>(".select_vert", AttrDomain::Edge, false),
        IndexMask::from_bools(hide_edge, memory).complement(hide_edge.index_range(), memory),
        select_edge.span);
  }
  {
    IndexMaskMemory memory;
    const VArray<bool> hide_poly = *attributes.lookup_or_default<bool>(
        ".hide_poly", AttrDomain::Face, false);
    array_utils::copy(
        *attributes.lookup_or_default<bool>(".select_vert", AttrDomain::Face, false),
        IndexMask::from_bools(hide_poly, memory).complement(hide_poly.index_range(), memory),
        select_poly.span);
  }
  select_edge.finish();
  select_poly.finish();
}

void mesh_select_edge_flush(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const VArray<bool> select_edge = *attributes.lookup_or_default<bool>(
      ".select_edge", AttrDomain::Edge, false);
  if (select_edge.is_single() && !select_edge.get_internal_single()) {
    attributes.remove(".select_vert");
    attributes.remove(".select_poly");
    return;
  }
  SpanAttributeWriter<bool> select_vert = attributes.ensure_for_write_only_span<bool>(
      ".select_vert", AttrDomain::Point);
  SpanAttributeWriter<bool> select_poly = attributes.ensure_for_write_only_span<bool>(
      ".select_poly", AttrDomain::Face);
  {
    IndexMaskMemory memory;
    const VArray<bool> hide_vert = *attributes.lookup_or_default<bool>(
        ".hide_vert", AttrDomain::Point, false);
    array_utils::copy(
        *attributes.lookup_or_default<bool>(".select_edge", AttrDomain::Point, false),
        IndexMask::from_bools(hide_vert, memory).complement(hide_vert.index_range(), memory),
        select_vert.span);
  }
  {
    IndexMaskMemory memory;
    const VArray<bool> hide_poly = *attributes.lookup_or_default<bool>(
        ".hide_poly", AttrDomain::Face, false);
    array_utils::copy(
        *attributes.lookup_or_default<bool>(".select_edge", AttrDomain::Face, false),
        IndexMask::from_bools(hide_poly, memory).complement(hide_poly.index_range(), memory),
        select_poly.span);
  }
  select_vert.finish();
  select_poly.finish();
}

StringRef mesh_select_attr_name(const AttrDomain domain)
{
  switch (domain) {
    case AttrDomain::Point:
      return ".select_vert";
    case AttrDomain::Edge:
      return ".select_edge";
    case AttrDomain::Face:
      return ".select_poly";
    default:
      BLI_assert_unreachable();
      return "";
  }
}

StringRef mesh_hide_attr_name(const AttrDomain domain)
{
  switch (domain) {
    case AttrDomain::Point:
      return ".hide_vert";
    case AttrDomain::Edge:
      return ".hide_edge";
    case AttrDomain::Face:
      return ".hide_poly";
    default:
      BLI_assert_unreachable();
      return "";
  }
}

bool mesh_select_all(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  bool changed = false;
  for (const AttrDomain domain : {AttrDomain::Point, AttrDomain::Edge, AttrDomain::Face}) {
    const int domain_size = attributes.domain_size(domain);
    if (domain_size == 0) {
      continue;
    }
    const StringRef hide_name = mesh_hide_attr_name(domain);
    const StringRef select_name = mesh_select_attr_name(domain);

    const VArray<bool> hide = *attributes.lookup_or_default<bool>(hide_name, domain, false);
    IndexMaskMemory memory;
    const IndexMask hidden = IndexMask::from_bools(hide, memory);
    const IndexMask visible = hidden.complement(hide.index_range(), memory);

    changed |= array_utils::contains(
        *attributes.lookup_or_default<bool>(select_name, domain, false), visible, false);

    if (hidden.is_empty()) {
      attributes.add_override(select_name, domain, AttrType::Bool, AttributeInitValue(true));
    }
    else {
      SpanAttributeWriter<bool> select = attributes.ensure_for_write_only_span<bool>(select_name,
                                                                                     domain);
      index_mask::masked_fill(select.span, true, visible);
      index_mask::masked_fill(select.span, false, hidden);
      select.finish();
    }
  }
  return changed;
}

bool mesh_deselect_all(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  bool changed = false;
  for (const AttrDomain domain : {AttrDomain::Point, AttrDomain::Edge, AttrDomain::Face}) {
    const StringRef select_name = mesh_select_attr_name(domain);
    if (const VArray<bool> select = *attributes.lookup<bool>(select_name, domain)) {
      changed |= array_utils::contains(select, select.index_range(), true);
      attributes.remove(select_name);
    }
  }
  if (changed) {
    BKE_mesh_mselect_clear(&mesh);
  }
  return changed;
}

bool mesh_select_invert(Mesh &mesh, const AttrDomain domain)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const int domain_size = attributes.domain_size(domain);
  if (domain_size == 0) {
    return false;
  }
  const StringRef hide_name = mesh_hide_attr_name(domain);
  const StringRef select_name = mesh_select_attr_name(domain);

  const VArray<bool> hide = *attributes.lookup_or_default<bool>(hide_name, domain, false);
  IndexMaskMemory memory;
  const IndexMask visible = IndexMask::from_bools_inverse(hide, memory);
  if (visible.size() == domain_size) {
    /* Keep complete and empty selections as a single value. */
    const std::optional<bool> value =
        attributes.lookup_or_default<bool>(select_name, domain, false).varray.get_if_single();
    if (value) {
      if (*value) {
        attributes.remove(select_name);
      }
      else {
        attributes.add_override(select_name, domain, AttrType::Bool, AttributeInitValue(true));
      }
      return true;
    }
  }
  SpanAttributeWriter<bool> select = attributes.ensure_for_write_span<bool>(select_name, domain);
  array_utils::invert_booleans(select.span, visible);
  select.finish();
  return !visible.is_empty();
}

std::optional<int> mesh_active_face_get(const Mesh &mesh,
                                        const bool is_sloppy,
                                        const bool is_selected)
{
  const AttributeAccessor attributes = mesh.attributes();
  const VArray<bool> select_poly = *attributes.lookup_or_default<bool>(
      ".select_poly", AttrDomain::Face, false);
  const int act_face = mesh.act_face;
  if (act_face >= 0 && act_face < mesh.faces_num && (!is_selected || select_poly[act_face])) {
    return act_face;
  }
  if (!is_sloppy) {
    return std::nullopt;
  }

  /* Find the latest non-hidden face from the selection history. */
  const VArray<bool> hide_poly = *attributes.lookup_or_default<bool>(
      ".hide_poly", AttrDomain::Face, false);
  const Span<MSelect> selection_history(mesh.mselect, mesh.totselect);
  for (int i = selection_history.size() - 1; i >= 0; i--) {
    const MSelect &elem = selection_history[i];
    if (elem.type != ME_FSEL || elem.index < 0 || elem.index >= mesh.faces_num) {
      continue;
    }
    if (hide_poly[elem.index] || (is_selected && !select_poly[elem.index])) {
      continue;
    }
    return elem.index;
  }

  /* Last attempt: try to find any selected face. */
  for (const int face : IndexRange(mesh.faces_num)) {
    if (select_poly[face]) {
      return face;
    }
  }
  return std::nullopt;
}

}  // namespace bke

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mesh Spatial Calculation
 * \{ */

void BKE_mesh_calc_relative_deform(const int *face_offsets,
                                   const int faces_num,
                                   const int *corner_verts,
                                   const int totvert,

                                   const float (*vert_cos_src)[3],
                                   const float (*vert_cos_dst)[3],

                                   const float (*vert_cos_org)[3],
                                   float (*vert_cos_new)[3])
{
  bld_mesh_evaluate_relative_deform(face_offsets,
                                    size_t(faces_num + 1),
                                    corner_verts,
                                    size_t(face_offsets[faces_num]),
                                    blood_v3(vert_cos_src),
                                    size_t(totvert),
                                    blood_v3(vert_cos_dst),
                                    size_t(totvert),
                                    blood_v3(vert_cos_org),
                                    size_t(totvert),
                                    reinterpret_cast<BloodV3 *>(vert_cos_new),
                                    size_t(totvert));
}

/** \} */

}  // namespace blender
