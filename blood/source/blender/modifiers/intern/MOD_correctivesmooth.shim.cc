/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_correctivesmooth.blood`. */

#include <algorithm>

#include "BLI_math_base.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_utildefines.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "MEM_guardedalloc.h"

#include "BKE_deform.hh"
#include "BKE_editmesh.hh"
#include "BKE_mesh_wrapper.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "BLO_read_write.hh"

#include "DEG_depsgraph_query.hh"

#include "mod_shim.hh"

// #define DEBUG_TIME

#ifdef DEBUG_TIME
#  include "BLI_time.hh"
#  include "BLI_time_utildefines.hh"
#endif

namespace blender {

static ModifierData *new_data()
{
  CorrectiveSmoothModifierData *csmd = MEM_new<CorrectiveSmoothModifierData>(__func__);

  csmd->delta_cache.deltas = nullptr;
  return &csmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  const CorrectiveSmoothModifierData *csmd =
      reinterpret_cast<const CorrectiveSmoothModifierData *>(md);
  CorrectiveSmoothModifierData *tcsmd = MEM_new<CorrectiveSmoothModifierData>(__func__, *csmd);

  implicit_sharing::copy_shared_pointer(csmd->bind_coords,
                                        csmd->bind_coords_sharing_info,
                                        &tcsmd->bind_coords,
                                        &tcsmd->bind_coords_sharing_info);

  tcsmd->delta_cache.deltas = nullptr;
  tcsmd->delta_cache.deltas_num = 0;
  return &tcsmd->modifier;
}

static void freeBind(CorrectiveSmoothModifierData *csmd)
{
  implicit_sharing::free_shared_data(&csmd->bind_coords, &csmd->bind_coords_sharing_info);
  MEM_SAFE_DELETE(csmd->delta_cache.deltas);

  csmd->bind_coords_num = 0;
}

static void free_data(ModifierData *md)
{
  CorrectiveSmoothModifierData *csmd = reinterpret_cast<CorrectiveSmoothModifierData *>(md);
  freeBind(csmd);
  MEM_delete(csmd);
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  CorrectiveSmoothModifierData *csmd = reinterpret_cast<CorrectiveSmoothModifierData *>(md);

  /* ask for vertex groups if we need them */
  if (csmd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static blender_corrective_smooth_Settings blood_settings(const CorrectiveSmoothModifierData *csmd)
{
  blender_corrective_smooth_Settings settings = {};
  settings.lambda = csmd->lambda;
  settings.iterations = uint(csmd->repeat);
  settings.length_weight = csmd->smooth_type == MOD_CORRECTIVESMOOTH_SMOOTH_LENGTH_WEIGHT;
  settings.pin_boundary = (csmd->flag & MOD_CORRECTIVESMOOTH_PIN_BOUNDARY) != 0;
  return settings;
}

static void store_cache_settings(CorrectiveSmoothModifierData *csmd)
{
  csmd->delta_cache.lambda = csmd->lambda;
  csmd->delta_cache.repeat = csmd->repeat;
  csmd->delta_cache.flag = csmd->flag;
  csmd->delta_cache.smooth_type = csmd->smooth_type;
  csmd->delta_cache.rest_source = csmd->rest_source;
}

static bool cache_settings_equal(CorrectiveSmoothModifierData *csmd)
{
  return (csmd->delta_cache.lambda == csmd->lambda && csmd->delta_cache.repeat == csmd->repeat &&
          csmd->delta_cache.flag == csmd->flag &&
          csmd->delta_cache.smooth_type == csmd->smooth_type &&
          csmd->delta_cache.rest_source == csmd->rest_source);
}

/**
 * This calculates #CorrectiveSmoothModifierData.delta_cache
 * It's not run on every update (during animation for example).
 */
static void calc_deltas(CorrectiveSmoothModifierData *csmd,
                        Mesh *mesh,
                        const Span<float> weights,
                        const Span<float3> rest_coords)
{
  const uint corners_num = uint(mesh->corners_num);

  if (csmd->delta_cache.deltas_num != corners_num) {
    MEM_SAFE_DELETE(csmd->delta_cache.deltas);
  }

  /* allocate deltas if they have not yet been allocated, otherwise we will just write over them */
  if (!csmd->delta_cache.deltas) {
    csmd->delta_cache.deltas_num = corners_num;
    csmd->delta_cache.deltas = MEM_new_array_uninitialized<float[3]>(size_t(corners_num),
                                                                     __func__);
  }

  const blender_corrective_smooth_Settings settings = blood_settings(csmd);
  bld_corrective_smooth_calc_deltas(&settings,
                                    BLOOD_EDGES(mesh->edges()),
                                    BLOOD_SPAN(mesh->face_offsets()),
                                    BLOOD_SPAN(mesh->corner_verts()),
                                    BLOOD_SPAN(mesh->corner_edges()),
                                    BLOOD_SPAN(weights),
                                    BLOOD_V3(rest_coords),
                                    BLOOD_COORDS(csmd->delta_cache.deltas, corners_num));
}

static void correctivesmooth_modifier_do(
    ModifierData *md, Depsgraph *depsgraph, Object *ob, Mesh *mesh, MutableSpan<float3> vertexCos)
{
  CorrectiveSmoothModifierData *csmd = reinterpret_cast<CorrectiveSmoothModifierData *>(md);

  const bool force_delta_cache_update =
      /* XXX, take care! if mesh data itself changes we need to forcefully recalculate deltas */
      !cache_settings_equal(csmd) ||
      ((csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_ORCO) &&
       (ob->data->recalc & ID_RECALC_ALL));

  Span<int> corner_verts = mesh->corner_verts();

  bool use_only_smooth = (csmd->flag & MOD_CORRECTIVESMOOTH_ONLY_SMOOTH) != 0;
  const MDeformVert *dvert = nullptr;
  int defgrp_index;

  MOD_get_vgroup(ob, mesh, csmd->defgrp_name, &dvert, &defgrp_index);

  Array<float> weights = vgroup_weights(dvert, defgrp_index, vertexCos.index_range());
  if (csmd->flag & MOD_CORRECTIVESMOOTH_INVERT_VGROUP) {
    for (float &weight : weights) {
      weight = 1.0f - weight;
    }
  }
  const blender_corrective_smooth_Settings settings = blood_settings(csmd);

  /* if rest bind_coords not are defined, set them (only run during bind) */
  if ((csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) &&
      /* signal to recalculate, whoever sets MUST also free bind coords */
      (csmd->bind_coords_num == uint(-1)))
  {
    if (DEG_is_active(depsgraph)) {
      BLI_assert(csmd->bind_coords == nullptr);
      csmd->bind_coords = MEM_new_array_uninitialized<float[3]>(size_t(vertexCos.size()),
                                                                __func__);
      csmd->bind_coords_sharing_info = implicit_sharing::info_for_mem_free(csmd->bind_coords);
      memcpy(csmd->bind_coords, vertexCos.data(), size_t(vertexCos.size_in_bytes()));
      csmd->bind_coords_num = uint(vertexCos.size());
      BLI_assert(csmd->bind_coords != nullptr);

      /* Copy bound data to the original modifier. */
      CorrectiveSmoothModifierData *csmd_orig = reinterpret_cast<CorrectiveSmoothModifierData *>(
          BKE_modifier_get_original(ob, &csmd->modifier));
      implicit_sharing::copy_shared_pointer(csmd->bind_coords,
                                            csmd->bind_coords_sharing_info,
                                            &csmd_orig->bind_coords,
                                            &csmd_orig->bind_coords_sharing_info);

      csmd_orig->bind_coords_num = csmd->bind_coords_num;
    }
    else {
      BKE_modifier_set_error(ob, md, "Attempt to bind from inactive dependency graph");
    }
  }

  if (use_only_smooth) [[unlikely]] {
    bld_corrective_smooth_smooth(&settings,
                                 BLOOD_EDGES(mesh->edges()),
                                 BLOOD_SPAN(mesh->corner_edges()),
                                 BLOOD_SPAN(weights),
                                 BLOOD_V3(vertexCos));
    return;
  }

  if ((csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) &&
      (csmd->bind_coords == nullptr))
  {
    BKE_modifier_set_error(ob, md, "Bind data required");
    goto error;
  }

  /* If the number of verts has changed, the bind is invalid, so we do nothing */
  if (csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) {
    if (csmd->bind_coords_num != vertexCos.size()) {
      BKE_modifier_set_error(ob,
                             md,
                             "Bind vertex count mismatch: %u to %u",
                             csmd->bind_coords_num,
                             uint(vertexCos.size()));
      goto error;
    }
  }
  else {
    /* MOD_CORRECTIVESMOOTH_RESTSOURCE_ORCO */
    if (ob->type != OB_MESH) {
      BKE_modifier_set_error(ob, md, "Object is not a mesh");
      goto error;
    }
    else {
      const Mesh *orig_mesh = id_cast<const Mesh *>(ob->data);
      const BMesh *orig_bm = BKE_editmesh_bmesh_get(orig_mesh);
      const int orig_verts_num = orig_bm ? orig_bm->totvert : orig_mesh->verts_num;

      if (orig_verts_num != vertexCos.size()) {
        BKE_modifier_set_error(ob,
                               md,
                               "Original vertex count mismatch: %u to %u",
                               uint(orig_verts_num),
                               uint(vertexCos.size()));
        goto error;
      }
    }
  }

  /* check to see if our deltas are still valid */
  if (!csmd->delta_cache.deltas || (csmd->delta_cache.deltas_num != corner_verts.size()) ||
      force_delta_cache_update)
  {
    Array<float3> rest_coords_alloc;
    Span<float3> rest_coords;

    store_cache_settings(csmd);

    if (csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) {
      /* caller needs to do sanity check here */
      csmd->bind_coords_num = uint(vertexCos.size());
      rest_coords = {reinterpret_cast<const float3 *>(csmd->bind_coords), csmd->bind_coords_num};
    }
    else {
      const Mesh *orig_mesh = id_cast<const Mesh *>(ob->data);
      if (const BMesh *bm = BKE_editmesh_bmesh_get(orig_mesh)) {
        rest_coords_alloc = BKE_editmesh_vert_coords_alloc_orco(bm);
        rest_coords = rest_coords_alloc;
      }
      else {
        rest_coords = orig_mesh->vert_positions();
      }
    }

#ifdef DEBUG_TIME
    TIMEIT_START(corrective_smooth_deltas);
#endif

    calc_deltas(csmd, mesh, weights, rest_coords);

#ifdef DEBUG_TIME
    TIMEIT_END(corrective_smooth_deltas);
#endif
  }

  if (csmd->rest_source == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) {
    /* this could be a check, but at this point it _must_ be valid */
    BLI_assert(csmd->bind_coords_num == vertexCos.size() && csmd->delta_cache.deltas);
  }

#ifdef DEBUG_TIME
  TIMEIT_START(corrective_smooth);
#endif

  /* do the actual delta mush */
  bld_corrective_smooth_apply(&settings,
                              BLOOD_EDGES(mesh->edges()),
                              BLOOD_SPAN(mesh->face_offsets()),
                              BLOOD_SPAN(corner_verts),
                              BLOOD_SPAN(mesh->corner_edges()),
                              BLOOD_SPAN(weights),
                              csmd->scale,
                              BLOOD_COORDS(csmd->delta_cache.deltas, corner_verts.size()),
                              BLOOD_V3(vertexCos));

#ifdef DEBUG_TIME
  TIMEIT_END(corrective_smooth);
#endif

  return;

  /* when the modifier fails to execute */
error:
  MEM_SAFE_DELETE(csmd->delta_cache.deltas);
  csmd->delta_cache.deltas_num = 0;
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  correctivesmooth_modifier_do(md, ctx->depsgraph, ctx->object, mesh, positions);
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "factor", UI_ITEM_NONE, IFACE_("Factor"), ICON_NONE);
  layout.prop(ptr, "iterations", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "scale", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "smooth_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  layout.prop(ptr, "use_only_smooth", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "use_pin_boundary", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "rest_source", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (RNA_enum_get(ptr, "rest_source") == MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND) {
    layout.op("OBJECT_OT_correctivesmooth_bind",
              (RNA_boolean_get(ptr, "is_bind") ? IFACE_("Unbind") : IFACE_("Bind")),
              ICON_NONE);
  }

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_CorrectiveSmooth, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID *id_owner, const ModifierData *md)
{
  const CorrectiveSmoothModifierData *csmd =
      reinterpret_cast<const CorrectiveSmoothModifierData *>(md);
  const bool is_undo = writer->is_undo();
  const bool without_bind_data = ID_IS_OVERRIDE_LIBRARY(id_owner) && !is_undo &&
                                 (md->flag & eModifierFlag_OverrideLibrary_Local) == 0;
  if (without_bind_data) {
    /* Modifier coming from linked data cannot be bound from an override, so we can remove all
     * binding data, can save a significant amount of memory. */
    BLI_assert(!ID_IS_LINKED(id_owner));
    writer->write_struct(csmd, [](BlendStructWriter<CorrectiveSmoothModifierData> &struct_writer) {
      struct_writer.shallow_data.bind_coords_num = 0;
      struct_writer.shallow_data.bind_coords = nullptr;
      struct_writer.shallow_data.bind_coords_sharing_info = nullptr;
    });
    return;
  }

  if (csmd->bind_coords != nullptr) {
    writer->write_shared(csmd->bind_coords,
                         sizeof(float[3]) * csmd->bind_coords_num,
                         csmd->bind_coords_sharing_info,
                         [&]() {
                           writer->write_float3_array(
                               csmd->bind_coords_num,
                               reinterpret_cast<const float *>(csmd->bind_coords));
                         });
  }

  writer->write_struct(csmd);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  CorrectiveSmoothModifierData *csmd = reinterpret_cast<CorrectiveSmoothModifierData *>(md);

  if (csmd->bind_coords) {
    csmd->bind_coords_sharing_info = BLO_read_shared(reader, &csmd->bind_coords, [&]() {
      BLO_read_array_and_validate_size(
          reader, reinterpret_cast<float **>(&csmd->bind_coords), &csmd->bind_coords_num, 3);
      return csmd->bind_coords ? implicit_sharing::info_for_mem_free(csmd->bind_coords) : nullptr;
    });
  }

  /* runtime only */
  csmd->delta_cache.deltas = nullptr;
  csmd->delta_cache.deltas_num = 0;
}

ModifierTypeInfo modifierType_CorrectiveSmooth = {
    /*idname*/ "CorrectiveSmooth",
    /*name*/ N_("CorrectiveSmooth"),
    /*struct_name*/ "CorrectiveSmoothModifierData",
    /*struct_size*/ sizeof(CorrectiveSmoothModifierData),
    /*srna*/ &RNA_CorrectiveSmoothModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_SMOOTH,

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
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
