/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_solidify_nonmanifold.blood`. */

#include <cstdlib>

#include "BLI_array.hh"
#include "BLI_utildefines.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_mesh.hh"

#include "MOD_solidify_util.hh" /* Own include. */
#include "MOD_util.hh"

#include "mod_math.hh"

namespace blender {

/* Blood does not export the types that only callbacks use. Keep these the same as over there. */

struct SideAngle {
  float angle;
  uint32_t side;
};

struct Counts {
  uint32_t edges;
  uint32_t faces;
  uint32_t loops;
  uint32_t made_edges;
  uint32_t made_faces;
  uint32_t made_loops;
};

static_assert(MOD_SOLIDIFY_NONMANIFOLD_OFFSET_MODE_EVEN == 1);
static_assert(MOD_SOLIDIFY_NONMANIFOLD_OFFSET_MODE_CONSTRAINTS == 2);
static_assert(MOD_SOLIDIFY_NONMANIFOLD_BOUNDARY_MODE_NONE == 0);
static_assert(MOD_SOLIDIFY_NONMANIFOLD_BOUNDARY_MODE_FLAT == 2);
static_assert(ORIGINDEX_NONE == -1);

static int compare_sides(const void *a, const void *b)
{
  const SideAngle *x = static_cast<const SideAngle *>(a);
  const SideAngle *y = static_cast<const SideAngle *>(b);
  return int(x->angle > y->angle) - int(x->angle < y->angle);
}

static void sort_sides(SideAngle *sides, const size_t sides_num)
{
  qsort(sides, sides_num, sizeof(*sides), compare_sides);
}

struct ResultData {
  ModifierData *md;
  const ModifierEvalContext *ctx;
  const Mesh *mesh;
  Mesh *result;
  bool do_rim;
  bool has_edge_bweight;
  bool has_edge_crease;
  int shell_defgrp_index;
  int rim_defgrp_index;
};

static void copy_elements(const Mesh &src,
                          Mesh &dst,
                          const bke::AttrDomain domain,
                          const Span<int> sources)
{
  const bke::LegacyMeshInterpolator interp(src, dst, domain);
  for (const int i : sources.index_range()) {
    if (sources[i] != -1) {
      interp.copy(sources[i], i, 1);
    }
  }
}

static void write_edge_attribute(Mesh &mesh, const StringRef name, const Span<float> values)
{
  bke::SpanAttributeWriter<float> attribute =
      mesh.attributes_for_write().ensure_for_write_span<float>(name, bke::AttrDomain::Edge);
  attribute.span.copy_from(values);
  attribute.finish();
}

static void mark_not_original(CustomData &data, const Span<uint8_t> is_original)
{
  int *origindex = static_cast<int *>(
      CustomData_get_layer_for_write(&data, CD_ORIGINDEX, int(is_original.size())));
  if (!origindex) {
    return;
  }
  for (const int i : is_original.index_range()) {
    if (!is_original[i]) {
      origindex[i] = ORIGINDEX_NONE;
    }
  }
}

static void create_result(const uint64_t userdata,
                          const Counts *counts,
                          const blender_mod_math_V3 *positions,
                          const size_t verts_num,
                          const int32_t *vert_src,
                          size_t /*vert_src_num*/,
                          const uint8_t *vert_marks,
                          size_t /*vert_marks_num*/,
                          const blender_mod_math_Edge *edges,
                          const size_t edges_num,
                          const int32_t *edge_src,
                          size_t /*edge_src_num*/,
                          const uint8_t *edge_original,
                          size_t /*edge_original_num*/,
                          const float *bweights,
                          const size_t bweights_num,
                          const float *creases,
                          const size_t creases_num,
                          const int32_t *face_offsets,
                          const size_t faces_num,
                          const int32_t *face_src,
                          size_t /*face_src_num*/,
                          const uint8_t *face_original,
                          size_t /*face_original_num*/,
                          const int32_t *materials,
                          size_t /*materials_num*/,
                          const int32_t *corner_verts,
                          const size_t corners_num,
                          const int32_t *corner_edges,
                          size_t /*corner_edges_num*/,
                          const int32_t *corner_src,
                          size_t /*corner_src_num*/)
{
  ResultData &data = *reinterpret_cast<ResultData *>(userdata);
  const Mesh &mesh = *data.mesh;
  Mesh *result = BKE_mesh_new_nomain_from_template(
      &mesh, int(verts_num), int(edges_num), int(faces_num), int(corners_num));
  data.result = result;

  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  bke::SpanAttributeWriter material_index = attributes.ensure_for_write_span<int>(
      "material_index", bke::AttrDomain::Face);
  material_index.finish();
  if (data.has_edge_bweight) {
    attributes.ensure_for_write_span<float>("bevel_weight_edge", bke::AttrDomain::Edge).finish();
  }

  /* Checks that result has dvert data. */
  if (data.shell_defgrp_index != -1 || data.rim_defgrp_index != -1) {
    result->deform_verts_for_write();
  }

  if (data.has_edge_crease) {
    attributes.ensure_for_write_span<float>("crease_edge", bke::AttrDomain::Edge).finish();
    /* delete all vertex creases in the result if a rim is used. */
    if (data.do_rim) {
      attributes.remove("crease_vert");
    }
  }

  copy_elements(mesh, *result, bke::AttrDomain::Point, Span(vert_src, verts_num));
  copy_elements(mesh, *result, bke::AttrDomain::Edge, Span(edge_src, edges_num));
  copy_elements(mesh, *result, bke::AttrDomain::Face, Span(face_src, faces_num));
  copy_elements(mesh, *result, bke::AttrDomain::Corner, Span(corner_src, corners_num));

  result->vert_positions_for_write().copy_from(
      Span(reinterpret_cast<const float3 *>(positions), verts_num));
  result->edges_for_write().copy_from(Span(reinterpret_cast<const int2 *>(edges), edges_num));
  result->corner_verts_for_write().copy_from(Span(corner_verts, corners_num));
  result->corner_edges_for_write().copy_from(Span(corner_edges, corners_num));
  if (faces_num) {
    result->face_offsets_for_write().drop_back(1).copy_from(Span(face_offsets, faces_num));
  }
  material_index = attributes.ensure_for_write_span<int>("material_index", bke::AttrDomain::Face);
  material_index.span.copy_from(Span(materials, faces_num));
  material_index.finish();
  if (data.has_edge_bweight) {
    write_edge_attribute(*result, "bevel_weight_edge", Span(bweights, bweights_num));
  }
  if (data.has_edge_crease) {
    write_edge_attribute(*result, "crease_edge", Span(creases, creases_num));
  }
  mark_not_original(result->edge_data, Span(edge_original, edges_num));
  mark_not_original(result->face_data, Span(face_original, faces_num));

  /* The weights of a vertex are in the order they were added. */
  const std::pair<int, uint8_t> groups[2] = {{data.rim_defgrp_index, 1},
                                             {data.shell_defgrp_index, 2}};
  for (const auto &[defgrp_index, mark] : groups) {
    if (defgrp_index == -1) {
      continue;
    }
    MutableSpan<MDeformVert> dverts = result->deform_verts_for_write();
    for (const int i : dverts.index_range()) {
      if (vert_marks[i] & mark) {
        BKE_defvert_ensure_index(&dverts[i], defgrp_index)->weight = 1.0f;
      }
    }
  }

  if (counts->made_edges != counts->edges) {
    BKE_modifier_set_error(data.ctx->object,
                           data.md,
                           "Internal Error: edges array wrong size: %u instead of %u",
                           counts->edges,
                           counts->made_edges);
  }
  if (counts->made_faces != counts->faces) {
    BKE_modifier_set_error(data.ctx->object,
                           data.md,
                           "Internal Error: faces array wrong size: %u instead of %u",
                           counts->faces,
                           counts->made_faces);
  }
  if (counts->made_loops != counts->loops) {
    BKE_modifier_set_error(data.ctx->object,
                           data.md,
                           "Internal Error: loops array wrong size: %u instead of %u",
                           counts->loops,
                           counts->made_loops);
  }
}

Mesh *MOD_solidify_nonmanifold_modifyMesh(ModifierData *md,
                                          const ModifierEvalContext *ctx,
                                          Mesh *mesh)
{
  const SolidifyModifierData *smd = reinterpret_cast<SolidifyModifierData *>(md);

  if (mesh->faces_num == 0 && mesh->verts_num != 0) {
    return mesh;
  }

  /* Only use material offsets if we have 2 or more materials. */
  const short mat_nrs = ctx->object->totcol > 1 ? ctx->object->totcol : 1;

  const MDeformVert *dvert;
  int defgrp_index;
  MOD_get_vgroup(ctx->object, mesh, smd->defgrp_name, &dvert, &defgrp_index);
  Array<float> weights(dvert ? mesh->verts_num : 0);
  for (const int i : weights.index_range()) {
    weights[i] = BKE_defvert_find_weight(&dvert[i], defgrp_index);
  }

  /* These might be empty. */
  const bke::AttributeAccessor attributes = mesh->attributes();
  const VArraySpan vert_bweight = *attributes.lookup<float>("bevel_weight_vert",
                                                            bke::AttrDomain::Point);
  const VArraySpan edge_bweight = *attributes.lookup<float>("bevel_weight_edge",
                                                            bke::AttrDomain::Edge);
  const VArraySpan vert_crease = *attributes.lookup<float>("crease_vert", bke::AttrDomain::Point);
  const VArraySpan edge_crease = *attributes.lookup<float>("crease_edge", bke::AttrDomain::Edge);
  const VArraySpan materials = *attributes.lookup<int>("material_index", bke::AttrDomain::Face);

  blender_solidify_nonmanifold_Settings settings = {};
  settings.offset = smd->offset;
  settings.offset_fac = smd->offset_fac;
  settings.offset_fac_vg = smd->offset_fac_vg;
  settings.offset_clamp = smd->offset_clamp;
  settings.merge_tolerance = smd->merge_tolerance;
  settings.bevel_convex = smd->bevel_convex;
  settings.offset_mode = smd->nonmanifold_offset_mode;
  settings.boundary_mode = smd->nonmanifold_boundary_mode;
  settings.mat_nrs = mat_nrs;
  settings.mat_ofs = mat_nrs > 1 ? smd->mat_ofs : 0;
  settings.mat_ofs_rim = mat_nrs > 1 ? smd->mat_ofs_rim : 0;
  settings.do_angle_clamp = (smd->flag & MOD_SOLIDIFY_OFFSET_ANGLE_CLAMP) != 0;
  /* Flips the normals of the result. This is inverted if negative thickness
   * is used, since simple solidify with negative thickness keeps the faces facing outside. */
  settings.do_flip = ((smd->flag & MOD_SOLIDIFY_FLIP) != 0) == (smd->offset > 0);
  settings.do_rim = (smd->flag & MOD_SOLIDIFY_RIM) != 0;
  settings.do_shell = !(settings.do_rim && (smd->flag & MOD_SOLIDIFY_NOSHELL));
  settings.do_flat_faces = dvert && (smd->flag & MOD_SOLIDIFY_NONMANIFOLD_FLAT_FACES);
  settings.defgrp_invert = (smd->flag & MOD_SOLIDIFY_VGROUP_INV) != 0;
  settings.has_edge_bweight = attributes.contains("bevel_weight_edge") ||
                              smd->bevel_convex != 0.0f || !vert_bweight.is_empty();
  /* Vertex creases introduce edge creases too. */
  settings.has_edge_crease = !vert_crease.is_empty() || !edge_crease.is_empty();

  ResultData data = {};
  data.md = md;
  data.ctx = ctx;
  data.mesh = mesh;
  data.do_rim = settings.do_rim;
  data.has_edge_bweight = settings.has_edge_bweight;
  data.has_edge_crease = settings.has_edge_crease;
  data.shell_defgrp_index = BKE_id_defgroup_name_index(&mesh->id, smd->shell_defgrp_name);
  data.rim_defgrp_index = BKE_id_defgroup_name_index(&mesh->id, smd->rim_defgrp_name);

  bld_solidify_nonmanifold_run(&settings,
                               BLOOD_V3(mesh->vert_positions()),
                               BLOOD_EDGES(mesh->edges()),
                               BLOOD_SPAN(mesh->face_offsets()),
                               BLOOD_SPAN(mesh->corner_verts()),
                               BLOOD_SPAN(mesh->corner_edges()),
                               BLOOD_V3(mesh->face_normals_true()),
                               BLOOD_SPAN(weights),
                               BLOOD_SPAN(vert_bweight),
                               BLOOD_SPAN(edge_bweight),
                               BLOOD_SPAN(vert_crease),
                               BLOOD_SPAN(edge_crease),
                               BLOOD_SPAN(materials),
                               uint64_t(sort_sides),
                               uint64_t(create_result),
                               uint64_t(&data));
  if (data.result == nullptr) {
    /* The topology is broken in a way that C++ would crash on. */
    BKE_modifier_set_error(ctx->object, md, "Internal Error: invalid topology");
    return mesh;
  }
  return data.result;
}

}  // namespace blender
