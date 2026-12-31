/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_laplaciansmooth.blood`. */

#include "BLI_math_geom_c.hh"
#include "BLI_utildefines.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_screen_types.h"

#include "MEM_guardedalloc.h"

#include "BKE_deform.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_prototypes.hh"
#include "RNA_types.hh"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "eigen_capi.h"

#include "mod_shim.hh"

namespace blender {

/** Blood does not export the types that only callbacks use. Keep this the same as over there. */
struct MatrixEntry {
  int32_t row;
  int32_t col;
  float value;
};

static void solver_start(const uint64_t solver,
                         const blender_mod_math_V3 *positions,
                         const size_t verts_num)
{
  LinearSolver *context = reinterpret_cast<LinearSolver *>(solver);
  for (const int i : IndexRange(int(verts_num))) {
    EIG_linear_solver_variable_set(context, 0, i, positions[i].x);
    EIG_linear_solver_variable_set(context, 1, i, positions[i].y);
    EIG_linear_solver_variable_set(context, 2, i, positions[i].z);
  }
}

static void solver_matrix(const uint64_t solver, const MatrixEntry *entries, const size_t num)
{
  LinearSolver *context = reinterpret_cast<LinearSolver *>(solver);
  for (const MatrixEntry &entry : Span(entries, int64_t(num))) {
    EIG_linear_solver_matrix_add(context, entry.row, entry.col, entry.value);
  }
}

static bool solver_solve(const uint64_t solver,
                         blender_mod_math_V3 *positions,
                         const size_t verts_num)
{
  LinearSolver *context = reinterpret_cast<LinearSolver *>(solver);
  for (const int i : IndexRange(int(verts_num))) {
    EIG_linear_solver_right_hand_side_add(context, 0, i, positions[i].x);
    EIG_linear_solver_right_hand_side_add(context, 1, i, positions[i].y);
    EIG_linear_solver_right_hand_side_add(context, 2, i, positions[i].z);
  }
  if (!EIG_linear_solver_solve(context)) {
    return false;
  }
  for (const int i : IndexRange(int(verts_num))) {
    positions[i].x = float(EIG_linear_solver_variable_get(context, 0, i));
    positions[i].y = float(EIG_linear_solver_variable_get(context, 1, i));
    positions[i].z = float(EIG_linear_solver_variable_get(context, 2, i));
  }
  return true;
}

static void laplaciansmoothModifier_do(
    LaplacianSmoothModifierData *smd, Object *ob, Mesh *mesh, float (*vertexCos)[3], int verts_num)
{
  const MDeformVert *dvert = nullptr;
  int defgrp_index;
  MOD_get_vgroup(ob, mesh, smd->defgrp_name, &dvert, &defgrp_index);
  const Array<float> weights = vgroup_weights(dvert, defgrp_index, IndexRange(verts_num));

  blender_laplacian_smooth_Settings settings = {};
  settings.lambda = smd->lambda;
  settings.lambda_border = smd->lambda_border;
  settings.iterations = smd->repeat;
  settings.x = (smd->flag & MOD_LAPLACIANSMOOTH_X) != 0;
  settings.y = (smd->flag & MOD_LAPLACIANSMOOTH_Y) != 0;
  settings.z = (smd->flag & MOD_LAPLACIANSMOOTH_Z) != 0;
  settings.preserve_volume = (smd->flag & MOD_LAPLACIANSMOOTH_PRESERVE_VOLUME) != 0;
  settings.normalized = (smd->flag & MOD_LAPLACIANSMOOTH_NORMALIZED) != 0;
  settings.defgrp_invert = (smd->flag & MOD_LAPLACIANSMOOTH_INVERT_VGROUP) != 0;

  LinearSolver *context = EIG_linear_least_squares_solver_new(verts_num, verts_num, 3);

  blender_laplacian_smooth_Callbacks callbacks = {};
  callbacks.start = uint64_t(solver_start);
  callbacks.matrix = uint64_t(solver_matrix);
  callbacks.solve = uint64_t(solver_solve);
  callbacks.userdata = uint64_t(context);

  bld_laplacian_smooth_smooth(&settings,
                              BLOOD_EDGES(mesh->edges()),
                              BLOOD_SPAN(mesh->face_offsets()),
                              BLOOD_SPAN(mesh->corner_verts()),
                              BLOOD_SPAN(weights),
                              &callbacks,
                              BLOOD_COORDS(vertexCos, verts_num));

  EIG_linear_solver_delete(context);
}

static ModifierData *new_data()
{
  return &MEM_new<LaplacianSmoothModifierData>(__func__)->modifier;
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  LaplacianSmoothModifierData *smd = reinterpret_cast<LaplacianSmoothModifierData *>(md);
  short flag;

  flag = smd->flag & (MOD_LAPLACIANSMOOTH_X | MOD_LAPLACIANSMOOTH_Y | MOD_LAPLACIANSMOOTH_Z);

  /* disable if modifier is off for X, Y and Z or if factor is 0 */
  if (flag == 0) {
    return true;
  }

  return false;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  LaplacianSmoothModifierData *smd = reinterpret_cast<LaplacianSmoothModifierData *>(md);

  /* Ask for vertex-groups if we need them. */
  if (smd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  if (positions.is_empty()) {
    return;
  }

  laplaciansmoothModifier_do(reinterpret_cast<LaplacianSmoothModifierData *>(md),
                             ctx->object,
                             mesh,
                             reinterpret_cast<float (*)[3]>(positions.data()),
                             positions.size());
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  const ui::eUI_Item_Flag toggles_flag = ui::ITEM_R_TOGGLE | ui::ITEM_R_FORCE_BLANK_DECORATE;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "iterations", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout &row = layout.row(true, IFACE_("Axis"));
  row.prop(ptr, "use_x", toggles_flag, std::nullopt, ICON_NONE);
  row.prop(ptr, "use_y", toggles_flag, std::nullopt, ICON_NONE);
  row.prop(ptr, "use_z", toggles_flag, std::nullopt, ICON_NONE);

  layout.prop(ptr, "lambda_factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "lambda_border", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "use_volume_preserve", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "use_normalized", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_LaplacianSmooth, panel_draw);
}

ModifierTypeInfo modifierType_LaplacianSmooth = {
    /*idname*/ "LaplacianSmooth",
    /*name*/ N_("LaplacianSmooth"),
    /*struct_name*/ "LaplacianSmoothModifierData",
    /*struct_size*/ sizeof(LaplacianSmoothModifierData),
    /*srna*/ &RNA_LaplacianSmoothModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_SMOOTH,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<LaplacianSmoothModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<LaplacianSmoothModifierData>,

    /*deform_verts*/ deform_verts,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ is_disabled,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
