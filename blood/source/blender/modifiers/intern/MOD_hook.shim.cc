/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_hook.blood`. */

#include "BLI_utildefines.hh"

#include "BLI_array_utils.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"

#include "BLT_translation.hh"

#include "DNA_color_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_action.hh"
#include "BKE_colortools.hh"
#include "BKE_deform.hh"
#include "BKE_editmesh.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"
#include "BKE_modifier.hh"
#include "BKE_object_types.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLO_read_write.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MEM_guardedalloc.h"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "mod_shim.hh"

namespace blender {

static ModifierData *new_data()
{
  HookModifierData *hmd = MEM_new<HookModifierData>(__func__);

  hmd->curfalloff = BKE_curvemapping_add(1, 0.0f, 0.0f, 1.0f, 1.0f);
  return &hmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  const HookModifierData *hmd = reinterpret_cast<const HookModifierData *>(md);
  HookModifierData *thmd = MEM_new<HookModifierData>(__func__, *hmd);

  thmd->curfalloff = BKE_curvemapping_copy(hmd->curfalloff);

  thmd->indexar = MEM_dupalloc(hmd->indexar);
  return &thmd->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  /* Ask for vertex-groups if we need them. */
  if (hmd->name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
  if (hmd->indexar != nullptr) {
    /* TODO: check which origindex are actually needed? */
    r_cddata_masks->vmask |= CD_MASK_ORIGINDEX;
    r_cddata_masks->emask |= CD_MASK_ORIGINDEX;
    r_cddata_masks->pmask |= CD_MASK_ORIGINDEX;
  }
}

static void free_data(ModifierData *md)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  BKE_curvemapping_free(hmd->curfalloff);

  MEM_SAFE_DELETE(hmd->indexar);
  MEM_delete(hmd);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  return !hmd->object;
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&hmd->object), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);
  if (hmd->object != nullptr) {
    if (hmd->subtarget[0]) {
      DEG_add_bone_relation(
          ctx->node, hmd->object, hmd->subtarget, DEG_OB_COMP_BONE, "Hook Modifier");
    }
    DEG_add_object_relation(ctx->node, hmd->object, DEG_OB_COMP_TRANSFORM, "Hook Modifier");
  }
  /* We need our own transformation as well. */
  DEG_add_depends_on_transform_relation(ctx->node, "Hook Modifier");
}

static void deformVerts_do(HookModifierData *hmd,
                           const ModifierEvalContext * /*ctx*/,
                           Object *ob,
                           Mesh *mesh,
                           const BMesh *bm,
                           MutableSpan<float3> positions)
{
  Object *ob_target = hmd->object;
  bPoseChannel *pchan = BKE_pose_channel_find_name(ob_target->pose, hmd->subtarget);
  float dmat[4][4];
  const MDeformVert *dvert;
  int defgrp_index;

  if (hmd->curfalloff == nullptr) {
    /* should never happen, but bad lib linking could cause it */
    hmd->curfalloff = BKE_curvemapping_add(1, 0.0f, 0.0f, 1.0f, 1.0f);
  }

  if (hmd->curfalloff) {
    BKE_curvemapping_init(hmd->curfalloff);
  }

  MOD_get_vgroup(ob, mesh, hmd->name, &dvert, &defgrp_index);

  /* The weights in edit-mode are in the edit-mesh. */
  int cd_dvert_offset = -1;
  if (defgrp_index != -1) {
    if (bm != nullptr) {
      cd_dvert_offset = CustomData_get_offset(&bm->vdata, CD_MDEFORMVERT);
      if (cd_dvert_offset == -1) {
        defgrp_index = -1;
      }
    }
    else if (dvert == nullptr) {
      defgrp_index = -1;
    }
  }

  blender_mod_hook_Settings settings = {};
  settings.force = hmd->force;
  settings.radius = (hmd->falloff_type == eHook_Falloff_None) ? 0.0f : hmd->falloff;
  settings.falloff = hmd->falloff_type;
  settings.use_uniform = (hmd->flag & MOD_HOOK_UNIFORM_SPACE) != 0;
  settings.defgrp_invert = (hmd->flag & MOD_HOOK_INVERT_VGROUP) != 0;
  settings.curve_fn = uint64_t(evaluate_falloff_curve);
  settings.curve = uint64_t(hmd->curfalloff);

  if (settings.use_uniform) {
    float mat_uniform[3][3];
    copy_m3_m4(mat_uniform, hmd->parentinv);
    settings.uniform_mat = blood_m3(mat_uniform);
    mul_v3_m3v3(&settings.center.x, mat_uniform, hmd->cent);
  }
  else {
    settings.center = blood_vec(hmd->cent);
  }

  /* get world-space matrix of target, corrected for the space the verts are in */
  if (hmd->subtarget[0] && pchan) {
    /* bone target if there's a matching pose-channel */
    mul_m4_m4m4(dmat, ob_target->object_to_world().ptr(), pchan->pose_mat);
  }
  else {
    /* just object target */
    copy_m4_m4(dmat, ob_target->object_to_world().ptr());
  }
  invert_m4_m4(ob->runtime->world_to_object.ptr(), ob->object_to_world().ptr());
  float mat[4][4];
  mul_m4_series(mat, ob->world_to_object().ptr(), dmat, hmd->parentinv);
  settings.mat = blood_m4(mat);

  if (hmd->force == 0.0f) {
    return;
  }

  Array<float> weights;
  const bool use_bm_weights = bm != nullptr && defgrp_index != -1;
  if (use_bm_weights) {
    BLI_assert(bm->totvert == positions.size());
    weights.reinitialize(positions.size());
    BMIter iter;
    BMVert *v;
    int i;
    BM_ITER_MESH_INDEX (v, &iter, const_cast<BMesh *>(bm), BM_VERTS_OF_MESH, i) {
      weights[i] = BKE_defvert_find_weight(
          static_cast<const MDeformVert *>(BM_ELEM_CD_GET_VOID_P(v, cd_dvert_offset)),
          defgrp_index);
    }
  }
  else {
    weights = vgroup_weights(dvert, defgrp_index, positions.index_range());
  }

  if (hmd->indexar) { /* vertex indices? */
    const Span<int> indices(hmd->indexar, hmd->indexar_num);
    const int *origindex_ar;
    /* if mesh is present and has original index data, use it */
    if (mesh && (origindex_ar = static_cast<const int *>(
                     CustomData_get_layer(&mesh->vert_data, CD_ORIGINDEX))))
    {
      int verts_orig_num = positions.size();
      if (ob->type == OB_MESH) {
        const Mesh *me_orig = id_cast<const Mesh *>(ob->data);
        verts_orig_num = me_orig->verts_num;
      }
      bld_mod_hook_original(&settings,
                            BLOOD_SPAN(indices),
                            verts_orig_num,
                            origindex_ar,
                            size_t(positions.size()),
                            BLOOD_SPAN(weights),
                            BLOOD_V3(positions));
    }
    else if (use_bm_weights) {
      Array<int> vert_indices(positions.size());
      array_utils::fill_index_range(vert_indices.as_mutable_span());
      bld_mod_hook_original(&settings,
                            BLOOD_SPAN(indices),
                            int(positions.size()),
                            BLOOD_SPAN(vert_indices),
                            BLOOD_SPAN(weights),
                            BLOOD_V3(positions));
    }
    else { /* missing mesh or ORIGINDEX */
      bld_mod_hook_some(
          &settings, BLOOD_SPAN(indices), BLOOD_SPAN(weights), BLOOD_V3(positions));
    }
  }
  else if (defgrp_index != -1) { /* vertex group hook */
    bld_mod_hook_all(&settings, BLOOD_SPAN(weights), BLOOD_V3(positions));
  }
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);
  deformVerts_do(hmd, ctx, ctx->object, mesh, nullptr, positions);
}

static void deform_verts_EM(ModifierData *md,
                            const ModifierEvalContext *ctx,
                            Mesh *mesh,
                            MutableSpan<float3> positions)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  deformVerts_do(hmd, ctx, ctx->object, mesh, BKE_editmesh_bmesh_get(mesh), positions);
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  PointerRNA hook_object_ptr = RNA_pointer_get(ptr, "object");

  layout.use_property_split_set(true);

  ui::Layout &col = layout.column(false);
  col.prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (hook_object_ptr && RNA_enum_get(&hook_object_ptr, "type") == OB_ARMATURE) {
    PointerRNA hook_object_data_ptr = RNA_pointer_get(&hook_object_ptr, "data");
    col.prop_search(ptr, "subtarget", &hook_object_data_ptr, "bones", IFACE_("Bone"), ICON_NONE);
  }
  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  layout.prop(ptr, "strength", ui::ITEM_R_SLIDER, std::nullopt, ICON_NONE);

  if (RNA_enum_get(&ob_ptr, "mode") == OB_MODE_EDIT) {
    ui::Layout *row = &layout.row(true);
    row->op("OBJECT_OT_hook_reset", IFACE_("Reset"), ICON_NONE);
    row->op("OBJECT_OT_hook_recenter", IFACE_("Recenter"), ICON_NONE);
    row = &layout.row(true);
    row->op("OBJECT_OT_hook_select", IFACE_("Select"), ICON_NONE);
    row->op("OBJECT_OT_hook_assign", IFACE_("Assign"), ICON_NONE);
  }

  modifier_error_message_draw(layout, ptr);
}

static void falloff_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  bool use_falloff = RNA_enum_get(ptr, "falloff_type") != eWarp_Falloff_None;

  layout.use_property_split_set(true);

  layout.prop(ptr, "falloff_type", UI_ITEM_NONE, IFACE_("Type"), ICON_NONE);

  ui::Layout &row = layout.row(false);
  row.active_set(use_falloff);
  row.prop(ptr, "falloff_radius", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "use_falloff_uniform", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  if (RNA_enum_get(ptr, "falloff_type") == eWarp_Falloff_Curve) {
    template_curve_mapping(&layout,
                           ptr,
                           "falloff_curve",
                           ui::CurveMappingLabels::None,
                           false,
                           false,
                           false,
                           false,
                           false);
  }
}

static void panel_register(ARegionType *region_type)
{
  PanelType *panel_type = modifier_panel_register(region_type, eModifierType_Hook, panel_draw);
  modifier_subpanel_register(
      region_type, "falloff", "Falloff", nullptr, falloff_panel_draw, panel_type);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const HookModifierData *hmd = reinterpret_cast<const HookModifierData *>(md);

  writer->write_struct(hmd);

  if (hmd->curfalloff) {
    BKE_curvemapping_blend_write(writer, hmd->curfalloff);
  }

  writer->write_int32_array(hmd->indexar_num, hmd->indexar);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  HookModifierData *hmd = reinterpret_cast<HookModifierData *>(md);

  BLO_read_struct(reader, CurveMapping, &hmd->curfalloff);
  if (hmd->curfalloff) {
    BKE_curvemapping_blend_read(reader, hmd->curfalloff);
  }

  BLO_read_array_and_validate_size(reader, &hmd->indexar, &hmd->indexar_num);
}

ModifierTypeInfo modifierType_Hook = {
    /*idname*/ "Hook",
    /*name*/ N_("Hook"),
    /*struct_name*/ "HookModifierData",
    /*struct_size*/ sizeof(HookModifierData),
    /*srna*/ &RNA_HookModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsCVs | eModifierTypeFlag_AcceptsVertexCosOnly |
        eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_HOOK,
    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ deform_verts,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ deform_verts_EM,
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
