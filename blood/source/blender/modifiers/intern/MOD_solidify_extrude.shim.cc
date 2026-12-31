/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_solidify_extrude.blood`. */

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

#include "MOD_solidify_util.hh" /* own include */
#include "MOD_util.hh"

#include "mod_math.hh"

namespace blender {

Mesh *MOD_solidify_extrude_modifyMesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  const SolidifyModifierData *smd = reinterpret_cast<SolidifyModifierData *>(md);

  const int verts_num = mesh->verts_num;
  const int edges_num = mesh->edges_num;
  const int faces_num = mesh->faces_num;
  const int loops_num = mesh->corners_num;

  /* Only use material offsets if we have 2 or more materials. */
  const short mat_nr_max = ctx->object->totcol > 1 ? ctx->object->totcol - 1 : 0;
  const short mat_ofs = mat_nr_max ? smd->mat_ofs : 0;
  const short mat_ofs_rim = mat_nr_max ? smd->mat_ofs_rim : 0;

  const bool do_rim = (smd->flag & MOD_SOLIDIFY_RIM) != 0;
  const bool do_shell = !(do_rim && (smd->flag & MOD_SOLIDIFY_NOSHELL) != 0);
  const bool do_bevel_convex = smd->bevel_convex != 0.0f;
  const bool normal_calc = (smd->flag & MOD_SOLIDIFY_NORMAL_CALC) != 0;

  blender_solidify_extrude_Settings settings = {};
  settings.ofs_orig = -(((-smd->offset_fac + 1.0f) * 0.5f) * smd->offset);
  settings.ofs_new = smd->offset + settings.ofs_orig;
  settings.offset = smd->offset;
  settings.offset_fac = smd->offset_fac;
  settings.offset_clamp = smd->offset_clamp;
  settings.offset_fac_vg = smd->offset_fac_vg;
  settings.bevel_convex = smd->bevel_convex;
  settings.do_shell = do_shell;
  settings.do_rim = do_rim;
  settings.do_flip = (smd->flag & MOD_SOLIDIFY_FLIP) != 0;
  settings.do_clamp = smd->offset_clamp != 0.0f;
  settings.do_angle_clamp = settings.do_clamp &&
                            (smd->flag & MOD_SOLIDIFY_OFFSET_ANGLE_CLAMP) != 0;
  settings.defgrp_invert = (smd->flag & MOD_SOLIDIFY_VGROUP_INV) != 0;
  settings.normal_calc = normal_calc;
  settings.even = (smd->flag & MOD_SOLIDIFY_EVEN) != 0;

  const bool need_face_normals = normal_calc || settings.even ||
                                 (smd->flag & MOD_SOLIDIFY_OFFSET_ANGLE_CLAMP) || do_bevel_convex;

  /* array size is doubled in case of using a shell */
  const int stride = do_shell ? 2 : 1;

  const int shell_defgrp_index = BKE_id_defgroup_name_index(&mesh->id, smd->shell_defgrp_name);
  const int rim_defgrp_index = BKE_id_defgroup_name_index(&mesh->id, smd->rim_defgrp_name);
  const MDeformVert *dvert;
  int defgrp_index;
  MOD_get_vgroup(ctx->object, mesh, smd->defgrp_name, &dvert, &defgrp_index);
  Array<float> weights(dvert ? verts_num : 0);
  for (const int i : weights.index_range()) {
    weights[i] = BKE_defvert_find_weight(&dvert[i], defgrp_index);
  }

  const Span<float3> orig_positions = mesh->vert_positions();
  const Span<int2> orig_edges = mesh->edges();
  const Span<int> orig_face_offsets = mesh->face_offsets();
  const Span<int> orig_corner_verts = mesh->corner_verts();
  const Span<int> orig_corner_edges = mesh->corner_edges();
  const bke::AttributeAccessor orig_attributes = mesh->attributes();

  Span<float3> normals = mesh->vert_normals_true();
  Span<float3> face_normals;
  if (need_face_normals) {
    face_normals = mesh->face_normals_true();
  }

  /* The rim. */
  blender_solidify_extrude_Rim rim = {};
  Array<uint> old_verts(do_rim ? verts_num : 0);
  Array<uint> new_verts_buffer(do_rim ? verts_num : 0);
  Array<uint> new_edges_buffer(do_rim ? edges_num : 0);
  Array<uint> edge_users(do_rim ? edges_num : 0);
  Array<int> edge_order(do_rim ? edges_num : 0);
  if (do_rim) {
    rim = bld_solidify_extrude_find_rim(BLOOD_EDGES(orig_edges),
                                        BLOOD_SPAN(orig_face_offsets),
                                        BLOOD_SPAN(orig_corner_verts),
                                        BLOOD_SPAN(orig_corner_edges),
                                        BLOOD_SPAN(edge_users),
                                        BLOOD_SPAN(edge_order),
                                        BLOOD_SPAN(new_edges_buffer),
                                        BLOOD_SPAN(new_verts_buffer),
                                        BLOOD_SPAN(old_verts));
  }
  const Span<uint> new_verts = new_verts_buffer.as_span().take_front(rim.verts);
  const Span<uint> new_edges = new_edges_buffer.as_span().take_front(rim.faces);
  const int rim_verts = int(rim.verts);
  const int rim_faces = int(rim.faces);

  Array<float3> hq_normals(normal_calc ? verts_num : 0, float3(0.0f));
  Array<uint8_t> non_manifold(normal_calc ? edges_num : 0, 0);
  if (normal_calc) {
    bld_solidify_extrude_normals(BLOOD_EDGES(orig_edges),
                                 BLOOD_SPAN(orig_face_offsets),
                                 BLOOD_SPAN(orig_corner_edges),
                                 BLOOD_V3(face_normals),
                                 BLOOD_V3(normals),
                                 BLOOD_V3(hq_normals),
                                 BLOOD_SPAN(non_manifold));
    normals = hq_normals;
  }

  /* Without a shell, only the rim gets new vertices, and each rim face an opposite edge. */
  const int extra_verts = do_shell ? 0 : rim_verts;
  const int extra_edges = do_shell ? 0 : rim_faces;
  Mesh *result = BKE_mesh_new_nomain_from_template(mesh,
                                                   verts_num * stride + extra_verts,
                                                   edges_num * stride + extra_edges + rim_verts,
                                                   faces_num * stride + rim_faces,
                                                   loops_num * stride + rim_faces * 4);

  MutableSpan<float3> positions = result->vert_positions_for_write();
  MutableSpan<int2> edges = result->edges_for_write();
  MutableSpan<int> face_offsets = result->face_offsets_for_write();
  MutableSpan<int> corner_verts = result->corner_verts_for_write();
  MutableSpan<int> corner_edges = result->corner_edges_for_write();
  bke::MutableAttributeAccessor result_attributes = result->attributes_for_write();

  bke::LegacyMeshInterpolator vert_interp(*mesh, *result, bke::AttrDomain::Point);
  bke::LegacyMeshInterpolator edge_interp(*mesh, *result, bke::AttrDomain::Edge);
  bke::LegacyMeshInterpolator face_interp(*mesh, *result, bke::AttrDomain::Face);
  bke::LegacyMeshInterpolator corner_interp(*mesh, *result, bke::AttrDomain::Corner);

  vert_interp.copy(0, 0, verts_num);
  edge_interp.copy(0, 0, edges_num);
  corner_interp.copy(0, 0, loops_num);
  face_interp.copy(0, 0, faces_num);
  if (faces_num) {
    face_offsets.take_front(faces_num).copy_from(orig_face_offsets.drop_back(1));
  }

  if (do_shell) {
    vert_interp.copy(0, verts_num, verts_num);
    edge_interp.copy(0, edges_num, edges_num);
    face_interp.copy(0, faces_num, faces_num);
  }
  else {
    for (const int i : new_verts.index_range()) {
      vert_interp.copy(int(new_verts[i]), verts_num + i, 1);
    }
    for (const int i : new_edges.index_range()) {
      edge_interp.copy(int(new_edges[i]), edges_num + i, 1);
    }
    bld_solidify_extrude_opposite_edges(BLOOD_SPAN(new_edges),
                                        BLOOD_SPAN(old_verts),
                                        verts_num,
                                        BLOOD_EDGES(edges),
                                        size_t(edges_num));
  }

  const VArraySpan orig_vert_bweight = *orig_attributes.lookup<float>("bevel_weight_vert",
                                                                      bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> result_edge_bweight;
  if (orig_attributes.contains("bevel_weight_edge") ||
      (do_bevel_convex || !orig_vert_bweight.is_empty()))
  {
    result_edge_bweight = result_attributes.ensure_for_write_span<float>("bevel_weight_edge",
                                                                         bke::AttrDomain::Edge);
  }

  bke::SpanAttributeWriter dst_material_index = result_attributes.ensure_for_write_span<int>(
      "material_index", bke::AttrDomain::Face);

  if (do_shell) {
    Array<int> sources(loops_num);
    bld_solidify_extrude_flip_sources(BLOOD_SPAN(orig_face_offsets), BLOOD_SPAN(sources));
    for (const int i : sources.index_range()) {
      corner_interp.copy(sources[i], loops_num + i, 1);
    }
    const MutableSpan<int> shell_face_offsets = face_offsets.slice(
        faces_num ? IndexRange(faces_num, faces_num) : IndexRange());
    const MutableSpan<int> shell_corner_verts = corner_verts.slice(loops_num, loops_num);
    const MutableSpan<int> shell_corner_edges = corner_edges.slice(loops_num, loops_num);
    const MutableSpan<int2> shell_edges = edges.slice(edges_num, edges_num);
    const MutableSpan<int> shell_materials = dst_material_index.span.slice(faces_num, faces_num);
    bld_solidify_extrude_finish_shell(BLOOD_SPAN(orig_face_offsets),
                                      verts_num,
                                      edges_num,
                                      mat_ofs,
                                      mat_nr_max,
                                      BLOOD_SPAN(shell_face_offsets),
                                      BLOOD_SPAN(shell_corner_verts),
                                      BLOOD_SPAN(shell_corner_edges),
                                      BLOOD_EDGES(shell_edges),
                                      BLOOD_SPAN(shell_materials));
  }

  /* NOTE: copied vertex layers don't have flipped normals yet. do this after applying offset. */
  bld_solidify_extrude_offset(&settings,
                              BLOOD_V3(orig_positions),
                              BLOOD_EDGES(orig_edges),
                              BLOOD_SPAN(orig_face_offsets),
                              BLOOD_SPAN(orig_corner_verts),
                              BLOOD_SPAN(orig_corner_edges),
                              BLOOD_V3(normals),
                              BLOOD_V3(face_normals),
                              BLOOD_SPAN(non_manifold),
                              BLOOD_SPAN(weights),
                              BLOOD_SPAN(edge_users),
                              BLOOD_SPAN(new_verts),
                              BLOOD_V3(positions),
                              BLOOD_SPAN(result_edge_bweight.span));

  /* Add vertex weights for rim and shell vgroups. */
  if (shell_defgrp_index != -1 || rim_defgrp_index != -1) {
    MDeformVert *dst_dvert = result->deform_verts_for_write().data();

    /* Ultimate security check. */
    if (dst_dvert != nullptr) {
      if (rim_defgrp_index != -1) {
        for (const int i : new_verts.index_range()) {
          const int vert = int(new_verts[i]);
          BKE_defvert_ensure_index(&dst_dvert[vert], rim_defgrp_index)->weight = 1.0f;
          BKE_defvert_ensure_index(&dst_dvert[(do_shell ? vert : i) + verts_num], rim_defgrp_index)
              ->weight = 1.0f;
        }
      }

      if (shell_defgrp_index != -1) {
        for (int i = verts_num; i < result->verts_num; i++) {
          BKE_defvert_ensure_index(&dst_dvert[i], shell_defgrp_index)->weight = 1.0f;
        }
      }
    }
  }

  if (do_rim) {
    bke::SpanAttributeWriter<float> result_edge_crease;
    if (smd->crease_rim || smd->crease_outer || smd->crease_inner) {
      result_edge_crease = result_attributes.ensure_for_write_span<float>("crease_edge",
                                                                          bke::AttrDomain::Edge);
    }
    int *origindex_edge = static_cast<int *>(
        CustomData_get_layer_for_write(&result->edge_data, CD_ORIGINDEX, result->edges_num));
    const MutableSpan<int> origindex(origindex_edge, origindex_edge ? result->edges_num : 0);

    if (rim_faces) {
      Array<int> face_sources(rim_faces);
      Array<int> corner_sources(rim_faces * 4);
      bld_solidify_extrude_rim_sources(BLOOD_SPAN(new_edges),
                                       BLOOD_SPAN(edge_users),
                                       BLOOD_SPAN(edge_order),
                                       BLOOD_SPAN(orig_face_offsets),
                                       BLOOD_SPAN(face_sources),
                                       BLOOD_SPAN(corner_sources));
      for (const int i : face_sources.index_range()) {
        face_interp.copy(face_sources[i], faces_num * stride + i, 1);
      }
      for (const int i : corner_sources.index_range()) {
        corner_interp.copy(corner_sources[i], loops_num * stride + i, 1);
      }
    }

    blender_solidify_extrude_RimSettings rim_settings = {};
    rim_settings.verts_num = uint(verts_num);
    rim_settings.edges_num = uint(edges_num);
    rim_settings.faces_num = uint(faces_num);
    rim_settings.loops_num = uint(loops_num);
    rim_settings.rim_verts = rim.verts;
    rim_settings.do_shell = do_shell;
    rim_settings.crease_rim = smd->crease_rim;
    rim_settings.crease_outer = smd->crease_outer;
    rim_settings.crease_inner = smd->crease_inner;
    rim_settings.mat_ofs_rim = mat_ofs_rim;
    rim_settings.mat_nr_max = mat_nr_max;
    bld_solidify_extrude_build_rim(&rim_settings,
                                   BLOOD_SPAN(new_edges),
                                   BLOOD_SPAN(new_verts),
                                   BLOOD_SPAN(old_verts),
                                   BLOOD_SPAN(edge_users),
                                   BLOOD_SPAN(orig_vert_bweight),
                                   BLOOD_EDGES(edges),
                                   BLOOD_SPAN(face_offsets),
                                   BLOOD_SPAN(corner_verts),
                                   BLOOD_SPAN(corner_edges),
                                   BLOOD_SPAN(dst_material_index.span),
                                   BLOOD_SPAN(result_edge_crease.span),
                                   BLOOD_SPAN(result_edge_bweight.span),
                                   BLOOD_SPAN(origindex));

    result_edge_crease.finish();
  }

  result_edge_bweight.finish();
  dst_material_index.finish();

  return result;
}

}  // namespace blender
