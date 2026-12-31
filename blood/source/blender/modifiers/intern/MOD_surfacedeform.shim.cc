/* SPDX-FileCopyrightText: 2017 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_surfacedeform.blood`. */

#include <atomic>

#include "BKE_bvh.hh"
#include "BLI_array.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_task.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_bvhutils.hh"
#include "BKE_deform.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLO_read_write.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "DEG_depsgraph.hh"

#include "MEM_guardedalloc.h"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "mod_math.hh"

namespace blender {

/* Blood reads this through a pointer, so it is not in the generated header. */
static_assert(sizeof(SDefBind) == 32 && offsetof(SDefBind, vert_inds) == 0);
static_assert(offsetof(SDefBind, verts_num) == 8 && offsetof(SDefBind, mode) == 12);
static_assert(offsetof(SDefBind, vert_weights) == 16 && offsetof(SDefBind, normal_dist) == 24);
static_assert(offsetof(SDefBind, influence) == 28);
static_assert(sizeof(SDefVert) == sizeof(blender_surface_deform_DnaVert));
static_assert(offsetof(SDefVert, binds_num) == offsetof(blender_surface_deform_DnaVert, binds_num));
static_assert(offsetof(SDefVert, vertex_idx) ==
              offsetof(blender_surface_deform_DnaVert, vertex_idx));
static_assert(MOD_SDEF_MODE_CORNER_TRIS == 0 && MOD_SDEF_MODE_NGONS == 1 &&
              MOD_SDEF_MODE_CENTROID == 2);

/** Blood does not export the types that only callbacks use. Keep this the same as over there. */
struct BloodBind {
  int32_t mode;
  uint32_t verts_num;
  uint32_t weights_num;
  float normal_dist;
  float influence;
};

/* Bind result values */
enum {
  MOD_SDEF_BIND_RESULT_SUCCESS = 1,
  MOD_SDEF_BIND_RESULT_GENERIC_ERR = 0,
  MOD_SDEF_BIND_RESULT_MEM_ERR = -1,
  MOD_SDEF_BIND_RESULT_NONMANY_ERR = -2,
  MOD_SDEF_BIND_RESULT_CONCAVE_ERR = -3,
  MOD_SDEF_BIND_RESULT_OVERLAP_ERR = -4,
};

static ModifierData *new_data()
{
  return &MEM_new<SurfaceDeformModifierData>(__func__)->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);

  /* Ask for vertex groups if we need them. */
  if (smd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

class BindVertsImplicitSharing : public ImplicitSharingInfo {
 public:
  SDefVert *verts;
  int bind_verts_num;

  BindVertsImplicitSharing(SDefVert *data, int bind_verts_num)
      : verts(data), bind_verts_num(bind_verts_num)
  {
  }

 private:
  void delete_self_with_data() override
  {
    for (int i = 0; i < this->bind_verts_num; i++) {
      if (this->verts[i].binds) {
        for (int j = 0; j < this->verts[i].binds_num; j++) {
          MEM_SAFE_DELETE(this->verts[i].binds[j].vert_inds);
          MEM_SAFE_DELETE(this->verts[i].binds[j].vert_weights);
        }
        MEM_delete(this->verts[i].binds);
      }
    }
    MEM_delete(verts);
    MEM_delete(this);
  }
};

static void free_bind_data(ModifierData *md)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);
  implicit_sharing::free_shared_data(&smd->verts, &smd->verts_sharing_info);
}

static void free_data(ModifierData *md)
{
  free_bind_data(md);
  MEM_delete(reinterpret_cast<SurfaceDeformModifierData *>(md));
}

static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  const SurfaceDeformModifierData *smd = reinterpret_cast<const SurfaceDeformModifierData *>(md);
  SurfaceDeformModifierData *tsmd = MEM_new<SurfaceDeformModifierData>(__func__, *smd);

  implicit_sharing::copy_shared_pointer(
      smd->verts, smd->verts_sharing_info, &tsmd->verts, &tsmd->verts_sharing_info);
  return &tsmd->modifier;
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&smd->target), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);
  if (smd->target != nullptr) {
    DEG_add_object_relation(
        ctx->node, smd->target, DEG_OB_COMP_GEOMETRY, "Surface Deform Modifier");
  }
}

/* Remove vertices without bind data from the bind array. */
static void compactSparseBinds(SurfaceDeformModifierData *smd)
{
  smd->bind_verts_num = 0;

  for (uint i = 0; i < smd->mesh_verts_num; i++) {
    if (smd->verts[i].binds_num > 0) {
      smd->bind_verts_num++;
    }
  }

  SDefVert *new_verts = MEM_new_array<SDefVert>(size_t(smd->bind_verts_num), __func__);

  /* Move data to new_verts. */
  BLI_assert(smd->verts_sharing_info->is_mutable());
  int dst_index = 0;
  for (uint i = 0; i < smd->mesh_verts_num; i++) {
    if (smd->verts[i].binds_num > 0) {
      new_verts[dst_index++] = smd->verts[i];
      smd->verts[i] = {};
    }
  }

  smd->verts_sharing_info->remove_user_and_delete_if_last();
  smd->verts = new_verts;
  smd->verts_sharing_info = MEM_new<BindVertsImplicitSharing>(
      __func__, smd->verts, smd->bind_verts_num);
}

/** Stores the binds of a range of vertices, `userdata` is the first one. */
static void store_binds(const uint64_t userdata,
                        const uint32_t *counts,
                        const size_t counts_num,
                        const BloodBind *binds,
                        size_t /*binds_num*/,
                        const uint32_t *verts,
                        size_t /*verts_num*/,
                        const float *weights,
                        size_t /*weights_num*/)
{
  MutableSpan<SDefVert> sdverts(reinterpret_cast<SDefVert *>(userdata), int64_t(counts_num));
  for (const int64_t i : sdverts.index_range()) {
    if (counts[i] == 0) {
      continue;
    }
    sdverts[i].binds_num = counts[i];
    sdverts[i].binds = MEM_new_array<SDefBind>(counts[i], "SDefVertBindData");
    for (SDefBind &sdbind : MutableSpan(sdverts[i].binds, counts[i])) {
      const BloodBind &bind = *binds++;
      sdbind.mode = SurfaceDeformModifierBindMode(bind.mode);
      sdbind.verts_num = bind.verts_num;
      sdbind.normal_dist = bind.normal_dist;
      sdbind.influence = bind.influence;
      sdbind.vert_inds = MEM_new_array_uninitialized<uint>(bind.verts_num, "SDefVertInds");
      std::copy_n(verts, bind.verts_num, sdbind.vert_inds);
      verts += bind.verts_num;
      sdbind.vert_weights = MEM_new_array_uninitialized<float>(bind.weights_num,
                                                               "SDefVertWeights");
      std::copy_n(weights, bind.weights_num, sdbind.vert_weights);
      weights += bind.weights_num;
    }
  }
}

static bool surfacedeformBind(Object *ob,
                              SurfaceDeformModifierData *smd_orig,
                              SurfaceDeformModifierData *smd_eval,
                              float (*vertexCos)[3],
                              uint verts_num,
                              uint target_faces_num,
                              uint target_verts_num,
                              Mesh *target,
                              Mesh *mesh)
{
  if (target->faces_num == 0) {
    BKE_modifier_set_error(ob, reinterpret_cast<ModifierData *>(smd_eval), "Target has no faces");
    return false;
  }

  const Span<int2> edges = target->edges();
  const Span<int> face_offsets = target->face_offsets();
  const Span<int> corner_verts = target->corner_verts();
  const Span<int> corner_edges = target->corner_edges();
  const Span<int> tri_faces = target->corner_tri_faces();

  Array<uint> vert_first(target_verts_num);
  Array<uint> vert_next(edges.size() * 2);
  Array<uint> vert_face_counts(target_verts_num);
  Array<blender_surface_deform_EdgeFaces> edge_faces(edges.size(),
                                                     blender_surface_deform_EdgeFaces{});
  if (bld_surface_deform_adjacency(BLOOD_EDGES(edges),
                                   BLOOD_SPAN(face_offsets),
                                   BLOOD_SPAN(corner_edges),
                                   BLOOD_SPAN(vert_first),
                                   BLOOD_SPAN(vert_next),
                                   BLOOD_SPAN(vert_face_counts),
                                   BLOOD_SPAN(edge_faces)) != MOD_SDEF_BIND_RESULT_SUCCESS)
  {
    BKE_modifier_set_error(ob,
                           reinterpret_cast<ModifierData *>(smd_eval),
                           "Target has edges with more than two polygons");
    return false;
  }

  smd_orig->verts = MEM_new_array<SDefVert>(size_t(verts_num), "SDefBindVerts");
  smd_orig->verts_sharing_info = MEM_new<BindVertsImplicitSharing>(
      __func__, smd_orig->verts, verts_num);
  smd_orig->mesh_verts_num = verts_num;
  smd_orig->target_verts_num = target_verts_num;
  smd_orig->target_polys_num = target_faces_num;

  int defgrp_index;
  const MDeformVert *dvert;
  MOD_get_vgroup(ob, mesh, smd_orig->defgrp_name, &dvert, &defgrp_index);
  const bool invert_vgroup = (smd_orig->flags & MOD_SDEF_INVERT_VGROUP) != 0;
  const bool sparse_bind = (smd_orig->flags & MOD_SDEF_SPARSE_BIND) != 0;

  /* Coordinates to bind to, transformed into local space (compatible with `vertexCos`). */
  float imat[4][4];
  invert_m4_m4(imat, smd_orig->mat);
  const Span<float3> positions = target->vert_positions();
  Array<float3> target_positions(target_verts_num);
  for (const int64_t i : target_positions.index_range()) {
    mul_v3_m4v3(target_positions[i], smd_orig->mat, positions[i]);
  }

  const bke::bvh::Tree &tree = target->bvh_tris();
  MutableSpan<SDefVert> bind_verts(smd_orig->verts, verts_num);
  std::atomic<int> status = MOD_SDEF_BIND_RESULT_SUCCESS;

  auto bind_range = [&](const IndexRange range) {
    if (status != MOD_SDEF_BIND_RESULT_SUCCESS) {
      return;
    }
    /* The nearest target face, or -1 for vertices without influence. */
    Array<int> nearest_faces(range.size(), -1);
    for (const int64_t i : range.index_range()) {
      const int64_t vert = range[i];
      bind_verts[vert].vertex_idx = uint(vert);
      if (sparse_bind) {
        float weight = 0.0f;
        if (dvert && defgrp_index != -1) {
          weight = BKE_defvert_find_weight(&dvert[vert], defgrp_index);
        }
        if (invert_vgroup) {
          weight = 1.0f - weight;
        }
        if (weight <= 0) {
          continue;
        }
      }
      float3 co;
      mul_v3_m4v3(co, imat, vertexCos[vert]);
      const std::optional<bke::bvh::ClosestPointResult> nearest = tree.closest_point(co);
      BLI_assert(nearest.has_value());
      nearest_faces[i] = tri_faces[nearest->index];
    }
    const Span<float3> range_positions = Span(reinterpret_cast<const float3 *>(vertexCos),
                                              verts_num)
                                             .slice(range);
    const int range_status = bld_surface_deform_bind(BLOOD_V3(target_positions.as_span()),
                                                     BLOOD_EDGES(edges),
                                                     BLOOD_SPAN(face_offsets),
                                                     BLOOD_SPAN(corner_verts),
                                                     BLOOD_SPAN(corner_edges),
                                                     BLOOD_SPAN(vert_first),
                                                     BLOOD_SPAN(vert_next),
                                                     BLOOD_SPAN(vert_face_counts),
                                                     BLOOD_SPAN(edge_faces),
                                                     smd_orig->falloff,
                                                     BLOOD_V3(range_positions),
                                                     BLOOD_SPAN(nearest_faces),
                                                     uint64_t(store_binds),
                                                     uint64_t(bind_verts.data() + range.start()));
    if (range_status != MOD_SDEF_BIND_RESULT_SUCCESS) {
      status = range_status;
    }
  };
  if (verts_num > 10000) {
    threading::parallel_for(IndexRange(verts_num), 1024, bind_range);
  }
  else {
    bind_range(IndexRange(verts_num));
  }

  if (sparse_bind) {
    compactSparseBinds(smd_orig);
  }
  else {
    smd_orig->bind_verts_num = verts_num;
  }

  if (status == MOD_SDEF_BIND_RESULT_NONMANY_ERR) {
    BKE_modifier_set_error(ob,
                           reinterpret_cast<ModifierData *>(smd_eval),
                           "Target has edges with more than two polygons");
    free_bind_data(reinterpret_cast<ModifierData *>(smd_orig));
  }
  else if (status == MOD_SDEF_BIND_RESULT_CONCAVE_ERR) {
    BKE_modifier_set_error(
        ob, reinterpret_cast<ModifierData *>(smd_eval), "Target contains concave polygons");
    free_bind_data(reinterpret_cast<ModifierData *>(smd_orig));
  }
  else if (status == MOD_SDEF_BIND_RESULT_OVERLAP_ERR) {
    BKE_modifier_set_error(
        ob, reinterpret_cast<ModifierData *>(smd_eval), "Target contains overlapping vertices");
    free_bind_data(reinterpret_cast<ModifierData *>(smd_orig));
  }
  else if (status == MOD_SDEF_BIND_RESULT_GENERIC_ERR) {
    /* I know this message is vague, but I could not think of a way
     * to explain this with a reasonably sized message.
     * Though it shouldn't really matter all that much,
     * because this is very unlikely to occur */
    BKE_modifier_set_error(
        ob, reinterpret_cast<ModifierData *>(smd_eval), "Target contains invalid polygons");
    free_bind_data(reinterpret_cast<ModifierData *>(smd_orig));
  }
  else if (smd_orig->bind_verts_num == 0 || !smd_orig->verts) {
    status = MOD_SDEF_BIND_RESULT_GENERIC_ERR;
    BKE_modifier_set_error(
        ob, reinterpret_cast<ModifierData *>(smd_eval), "No vertices were bound");
    free_bind_data(reinterpret_cast<ModifierData *>(smd_orig));
  }

  return status == MOD_SDEF_BIND_RESULT_SUCCESS;
}

static void surfacedeformModifier_do(ModifierData *md,
                                     const ModifierEvalContext *ctx,
                                     float (*vertexCos)[3],
                                     uint verts_num,
                                     Object *ob,
                                     Mesh *mesh)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);
  Mesh *target;
  uint target_verts_num, target_faces_num;

  /* Exit function if bind flag is not set (free bind data if any). */
  if (!(smd->flags & MOD_SDEF_BIND)) {
    if (smd->verts != nullptr) {
      if (!DEG_is_active(ctx->depsgraph)) {
        BKE_modifier_set_error(ob, md, "Attempt to bind from inactive dependency graph");
        return;
      }
      ModifierData *md_orig = BKE_modifier_get_original(ob, md);
      free_bind_data(md_orig);
    }
    return;
  }

  Object *ob_target = smd->target;
  target = BKE_modifier_get_evaluated_mesh_from_evaluated_object(ob_target);
  if (!target) {
    BKE_modifier_set_error(ob, md, "No valid target mesh");
    return;
  }

  target_verts_num = BKE_mesh_wrapper_vert_len(target);
  target_faces_num = BKE_mesh_wrapper_face_len(target);

  /* If not bound, execute bind. */
  if (smd->verts == nullptr) {
    if (!DEG_is_active(ctx->depsgraph)) {
      BKE_modifier_set_error(ob, md, "Attempt to unbind from inactive dependency graph");
      return;
    }

    SurfaceDeformModifierData *smd_orig = reinterpret_cast<SurfaceDeformModifierData *>(
        BKE_modifier_get_original(ob, md));
    float tmp_mat[4][4];

    invert_m4_m4(tmp_mat, ob->object_to_world().ptr());
    mul_m4_m4m4(smd_orig->mat, tmp_mat, ob_target->object_to_world().ptr());

    /* Avoid converting edit-mesh data, binding is an exception. */
    BKE_mesh_wrapper_ensure_mdata(target);

    if (!surfacedeformBind(ob,
                           smd_orig,
                           smd,
                           vertexCos,
                           verts_num,
                           target_faces_num,
                           target_verts_num,
                           target,
                           mesh))
    {
      smd->flags &= ~MOD_SDEF_BIND;
    }
    /* Early abort, this is binding 'call', no need to perform whole evaluation. */
    return;
  }

  /* Geometry count on the deforming mesh. */
  if (smd->mesh_verts_num != verts_num) {
    BKE_modifier_set_error(
        ob, md, "Vertices changed from %u to %u", smd->mesh_verts_num, verts_num);
    return;
  }

  /* Geometry count on the target mesh. */
  if (smd->target_polys_num != target_faces_num && smd->target_verts_num == 0) {
    /* Change in the number of polygons does not really imply change in the vertex count, but
     * this is how the modifier worked before the vertex count was known. Follow the legacy
     * logic without requirement to re-bind the mesh. */
    BKE_modifier_set_error(
        ob, md, "Target polygons changed from %u to %u", smd->target_polys_num, target_faces_num);
    return;
  }
  if (!ELEM(smd->target_verts_num, 0, target_verts_num)) {
    if (smd->target_verts_num > target_verts_num) {
      /* Number of vertices on the target did reduce. There is no usable recovery from this. */
      BKE_modifier_set_error(ob,
                             md,
                             "Target vertices changed from %u to %u",
                             smd->target_verts_num,
                             target_verts_num);
      return;
    }

    /* Assume the increase in the vertex count means that the "new" vertices in the target mesh are
     * added after the original ones. This covers typical case when target was at the subdivision
     * level 0 and then subdivision was increased (i.e. for the render purposes). */

    BKE_modifier_set_warning(ob,
                             md,
                             "Target vertices changed from %u to %u, continuing anyway",
                             smd->target_verts_num,
                             target_verts_num);

    /* In theory we only need the `smd->verts_num` vertices in the `targetCos` for evaluation, but
     * it is not currently possible to request a subset of coordinates: the API expects that the
     * caller needs coordinates of all vertices and asserts for it. */
  }

  /* Early out if modifier would not affect input at all - still *after* the sanity checks
   * (and potential binding) above. */
  if (smd->strength == 0.0f) {
    return;
  }

  int defgrp_index;
  const MDeformVert *dvert;
  MOD_get_vgroup(ob, mesh, smd->defgrp_name, &dvert, &defgrp_index);
  const bool invert_vgroup = (smd->flags & MOD_SDEF_INVERT_VGROUP) != 0;

  /* Actual vertex location update starts here */
  Array<float3> target_positions(target_verts_num);
  BKE_mesh_wrapper_vert_coords_copy_with_mat4(
      target,
      reinterpret_cast<float (*)[3]>(target_positions.data()),
      target_verts_num,
      smd->mat);

  const Span<SDefVert> bind_verts(smd->verts, smd->bind_verts_num);
  auto deform_range = [&](const IndexRange range) {
    const Span<SDefVert> range_verts = bind_verts.slice(range);
    /* Retrieve the value of the weight vertex group if specified. */
    Array<float> weights(dvert && defgrp_index != -1 ? range.size() : 0);
    for (const int64_t i : weights.index_range()) {
      weights[i] = BKE_defvert_find_weight(&dvert[range_verts[i].vertex_idx], defgrp_index);
      if (invert_vgroup) {
        weights[i] = 1.0f - weights[i];
      }
    }
    bld_surface_deform_deform(
        reinterpret_cast<const blender_surface_deform_DnaVert *>(range_verts.data()),
        size_t(range_verts.size()),
        BLOOD_V3(target_positions.as_span()),
        BLOOD_SPAN(weights),
        smd->strength,
        reinterpret_cast<blender_mod_math_V3 *>(vertexCos));
  };
  if (smd->bind_verts_num > 10000) {
    threading::parallel_for(bind_verts.index_range(), 1024, deform_range);
  }
  else if (smd->bind_verts_num) {
    deform_range(bind_verts.index_range());
  }
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  surfacedeformModifier_do(md,
                           ctx,
                           reinterpret_cast<float (*)[3]>(positions.data()),
                           positions.size(),
                           ctx->object,
                           mesh);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);

  /* The object type check is only needed here in case we have a placeholder
   * object assigned (because the library containing the mesh is missing).
   *
   * In other cases it should be impossible to have a type mismatch.
   */
  return (smd->target == nullptr || smd->target->type != OB_MESH) &&
         !(smd->verts != nullptr && !(smd->flags & MOD_SDEF_BIND));
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  PointerRNA target_ptr = RNA_pointer_get(ptr, "target");

  bool is_bound = RNA_boolean_get(ptr, "is_bound");

  layout.use_property_split_set(true);

  ui::Layout *col = &layout.column(false);
  col->active_set(!is_bound);
  col->prop(ptr, "target", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col->prop(ptr, "falloff", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "strength", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  col = &layout.column(false);
  col->enabled_set(!is_bound);
  col->active_set(!is_bound && RNA_string_length(ptr, "vertex_group") != 0);
  col->prop(ptr, "use_sparse_bind", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.separator();

  col = &layout.column(false);
  if (is_bound) {
    col->op("OBJECT_OT_surfacedeform_bind", IFACE_("Unbind"), ICON_NONE);
  }
  else {
    col->active_set(target_ptr);
    col->op("OBJECT_OT_surfacedeform_bind", IFACE_("Bind"), ICON_NONE);
  }
  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_SurfaceDeform, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID *id_owner, const ModifierData *md)
{
  const SurfaceDeformModifierData *smd = reinterpret_cast<const SurfaceDeformModifierData *>(md);
  const bool is_undo = writer->is_undo();
  const bool without_bind_data = ID_IS_OVERRIDE_LIBRARY(id_owner) && !is_undo &&
                                 (md->flag & eModifierFlag_OverrideLibrary_Local) == 0;
  if (without_bind_data) {
    /* Modifier coming from linked data cannot be bound from an override, so we can remove all
     * binding data, can save a significant amount of memory. */
    BLI_assert(!ID_IS_LINKED(id_owner));
    writer->write_struct(smd, [](BlendStructWriter<SurfaceDeformModifierData> &struct_writer) {
      struct_writer.shallow_data.bind_verts_num = 0;
      struct_writer.shallow_data.verts = nullptr;
      struct_writer.shallow_data.verts_sharing_info = nullptr;
    });
    return;
  }

  if (smd->verts != nullptr) {
    writer->write_shared(
        smd->verts, sizeof(SDefVert) * smd->bind_verts_num, smd->verts_sharing_info, [&]() {
          const SDefVert *bind_verts = smd->verts;
          writer->write_struct_array(smd->bind_verts_num, bind_verts);

          for (int i = 0; i < smd->bind_verts_num; i++) {
            writer->write_struct_array(bind_verts[i].binds_num, bind_verts[i].binds);

            if (bind_verts[i].binds) {
              for (int j = 0; j < bind_verts[i].binds_num; j++) {
                writer->write_uint32_array(bind_verts[i].binds[j].verts_num,
                                           bind_verts[i].binds[j].vert_inds);

                if (ELEM(bind_verts[i].binds[j].mode,
                         MOD_SDEF_MODE_CENTROID,
                         MOD_SDEF_MODE_CORNER_TRIS))
                {
                  writer->write_float3_array(1, bind_verts[i].binds[j].vert_weights);
                }
                else {
                  writer->write_float_array(bind_verts[i].binds[j].verts_num,
                                            bind_verts[i].binds[j].vert_weights);
                }
              }
            }
          }
        });
  }

  writer->write_struct(smd);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  SurfaceDeformModifierData *smd = reinterpret_cast<SurfaceDeformModifierData *>(md);

  if (smd->verts) {
    smd->verts_sharing_info = BLO_read_shared(reader, &smd->verts, [&]() {
      BLO_read_array_and_validate_size(reader, &smd->verts, &smd->bind_verts_num);
      for (int i = 0; i < smd->bind_verts_num; i++) {
        BLO_read_array_and_validate_size(reader, &smd->verts[i].binds, &smd->verts[i].binds_num);

        if (smd->verts[i].binds) {
          for (int j = 0; j < smd->verts[i].binds_num; j++) {
            SDefBind &bind = smd->verts[i].binds[j];
            bool ok = BLO_read_array(reader, &bind.vert_inds, bind.verts_num);
            if (ELEM(bind.mode, MOD_SDEF_MODE_CENTROID, MOD_SDEF_MODE_CORNER_TRIS)) {
              ok &= BLO_read_array(reader, &bind.vert_weights, 1, 3);
            }
            else {
              ok &= BLO_read_array(reader, &bind.vert_weights, bind.verts_num);
            }
            if (!ok) {
              bind.verts_num = 0;
              bind.vert_inds = nullptr;
              bind.vert_weights = nullptr;
            }
          }
        }
      }
      return MEM_new<BindVertsImplicitSharing>(
          "BindVertsImplicitSharing", smd->verts, smd->bind_verts_num);
    });
  }
}

ModifierTypeInfo modifierType_SurfaceDeform = {
    /*idname*/ "SurfaceDeform",
    /*name*/ N_("SurfaceDeform"),
    /*struct_name*/ "SurfaceDeformModifierData",
    /*struct_size*/ sizeof(SurfaceDeformModifierData),
    /*srna*/ &RNA_SurfaceDeformModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_MESHDEFORM,

    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ deform_verts,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ is_disabled,
    /*update_depsgraph*/ update_depsgraph,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
