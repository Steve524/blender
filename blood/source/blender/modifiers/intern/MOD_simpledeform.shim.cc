/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_simpledeform.blood`. */

#include <algorithm>

#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLT_translation.hh"

#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_deform.hh"
#include "BKE_lib_query.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "mod_shim.hh"

namespace blender {

#define BEND_EPS 0.000001f

/* simple deform modifier */
static void SimpleDeformModifier_do(SimpleDeformModifierData *smd,
                                    const ModifierEvalContext * /*ctx*/,
                                    Object *ob,
                                    Mesh *mesh,
                                    float (*vertexCos)[3],
                                    int verts_num)
{
  SpaceTransform *transf = nullptr, tmp_transf;
  int vgroup;
  const MDeformVert *dvert;

  /* This is historically the lock axis, _not_ the deform axis as the name would imply */
  const int deform_axis = std::clamp(int(smd->deform_axis), 0, 2);
  int lock_axis = smd->axis;
  if (smd->mode == MOD_SIMPLEDEFORM_MODE_BEND) { /* Bend mode shouldn't have any lock axis */
    lock_axis = 0;
  }
  else {
    /* Don't lock axis if it is the chosen deform axis, as this flattens
     * the geometry */
    if (deform_axis == 0) {
      lock_axis &= ~MOD_SIMPLEDEFORM_LOCK_AXIS_X;
    }
    if (deform_axis == 1) {
      lock_axis &= ~MOD_SIMPLEDEFORM_LOCK_AXIS_Y;
    }
    if (deform_axis == 2) {
      lock_axis &= ~MOD_SIMPLEDEFORM_LOCK_AXIS_Z;
    }
  }

  /* Safe-check */
  if (smd->origin == ob) {
    smd->origin = nullptr; /* No self references */
  }

  smd->limit[0] = std::max(smd->limit[0], 0.0f);
  smd->limit[0] = std::min(smd->limit[0], 1.0f);

  smd->limit[0] = min_ff(smd->limit[0], smd->limit[1]); /* Upper limit >= than lower limit */

  /* Calculate matrix to convert between coordinate spaces. */
  if (smd->origin != nullptr) {
    transf = &tmp_transf;
    BLI_SPACE_TRANSFORM_SETUP(transf, ob, smd->origin);
  }

  /* Update limits if needed */
  int limit_axis = deform_axis;
  if (smd->mode == MOD_SIMPLEDEFORM_MODE_BEND) {
    /* Bend is a special case. */
    limit_axis = ELEM(deform_axis, 0, 1) ? 2 : 0;
  }

  blender_simple_deform_Settings settings = {};
  settings.mode = smd->mode;
  settings.deform_axis = deform_axis;
  settings.limit_axis = limit_axis;
  settings.lock_axis = lock_axis;
  if (transf) {
    settings.has_origin = true;
    settings.to_origin = blood_m4(transf->local2target);
    settings.from_origin = blood_m4(transf->target2local);
  }

  const blender_simple_deform_Extent extent = bld_simple_deform_extent(
      &settings, BLOOD_COORDS(vertexCos, verts_num));
  const float size = extent.upper - extent.lower;
  /* SMD values are normalized to the BV, calculate the absolute values */
  settings.limit_max = extent.lower + size * smd->limit[1];
  settings.limit_min = extent.lower + size * smd->limit[0];
  settings.factor = smd->factor / max_ff(FLT_EPSILON, settings.limit_max - settings.limit_min);

  if (smd->mode == MOD_SIMPLEDEFORM_MODE_BEND) {
    if (fabsf(settings.factor) < BEND_EPS) {
      return;
    }
  }

  MOD_get_vgroup(ob, mesh, smd->vgroup_name, &dvert, &vgroup);
  const bool invert_vgroup = (smd->flag & MOD_SIMPLEDEFORM_FLAG_INVERT_VGROUP) != 0;

  threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
    /* Without a valid group, all vertices are used. */
    Array<float> weights(vgroup == -1 ? 0 : range.size());
    for (const int64_t i : weights.index_range()) {
      weights[i] = BKE_defvert_array_find_weight_safe(
          dvert, int(range[i]), vgroup, invert_vgroup);
    }
    bld_simple_deform_deform(&settings,
                             BLOOD_SPAN(weights),
                             BLOOD_COORDS(vertexCos + range.start(), range.size()));
  });
}

/* SimpleDeform */
static ModifierData *new_data()
{
  return &MEM_new<SimpleDeformModifierData>(__func__)->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  SimpleDeformModifierData *smd = reinterpret_cast<SimpleDeformModifierData *>(md);

  /* Ask for vertex-groups if we need them. */
  if (smd->vgroup_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  SimpleDeformModifierData *smd = reinterpret_cast<SimpleDeformModifierData *>(md);
  walk(user_data, ob, reinterpret_cast<ID **>(&smd->origin), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  SimpleDeformModifierData *smd = reinterpret_cast<SimpleDeformModifierData *>(md);
  if (smd->origin != nullptr) {
    DEG_add_object_relation(
        ctx->node, smd->origin, DEG_OB_COMP_TRANSFORM, "SimpleDeform Modifier");
    DEG_add_depends_on_transform_relation(ctx->node, "SimpleDeform Modifier");
  }
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  SimpleDeformModifierData *sdmd = reinterpret_cast<SimpleDeformModifierData *>(md);
  SimpleDeformModifier_do(sdmd,
                          ctx,
                          ctx->object,
                          mesh,
                          reinterpret_cast<float (*)[3]>(positions.data()),
                          positions.size());
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  int deform_method = RNA_enum_get(ptr, "deform_method");

  ui::Layout &row = layout.row(false);
  row.prop(ptr, "deform_method", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  layout.use_property_split_set(true);

  if (ELEM(deform_method, MOD_SIMPLEDEFORM_MODE_TAPER, MOD_SIMPLEDEFORM_MODE_STRETCH)) {
    layout.prop(ptr, "factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  else {
    layout.prop(ptr, "angle", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  layout.prop(ptr, "origin", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "deform_axis", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void restrictions_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  const ui::eUI_Item_Flag toggles_flag = ui::ITEM_R_TOGGLE | ui::ITEM_R_FORCE_BLANK_DECORATE;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  int deform_method = RNA_enum_get(ptr, "deform_method");

  layout.use_property_split_set(true);

  layout.prop(ptr, "limits", ui::ITEM_R_SLIDER, std::nullopt, ICON_NONE);

  if (ELEM(deform_method,
           MOD_SIMPLEDEFORM_MODE_TAPER,
           MOD_SIMPLEDEFORM_MODE_STRETCH,
           MOD_SIMPLEDEFORM_MODE_TWIST))
  {
    int deform_axis = RNA_enum_get(ptr, "deform_axis");

    ui::Layout &row = layout.row(true, IFACE_("Lock"));
    if (deform_axis != 0) {
      row.prop(ptr, "lock_x", toggles_flag, std::nullopt, ICON_NONE);
    }
    if (deform_axis != 1) {
      row.prop(ptr, "lock_y", toggles_flag, std::nullopt, ICON_NONE);
    }
    if (deform_axis != 2) {
      row.prop(ptr, "lock_z", toggles_flag, std::nullopt, ICON_NONE);
    }
  }

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);
}

static void panel_register(ARegionType *region_type)
{
  PanelType *panel_type = modifier_panel_register(
      region_type, eModifierType_SimpleDeform, panel_draw);
  modifier_subpanel_register(
      region_type, "restrictions", "Restrictions", nullptr, restrictions_panel_draw, panel_type);
}

ModifierTypeInfo modifierType_SimpleDeform = {
    /*idname*/ "SimpleDeform",
    /*name*/ N_("SimpleDeform"),
    /*struct_name*/ "SimpleDeformModifierData",
    /*struct_size*/ sizeof(SimpleDeformModifierData),
    /*srna*/ &RNA_SimpleDeformModifier,
    /*type*/ ModifierTypeType::OnlyDeform,

    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_AcceptsCVs |
        eModifierTypeFlag_AcceptsVertexCosOnly | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode,
    /*icon*/ ICON_MOD_SIMPLEDEFORM,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<SimpleDeformModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<SimpleDeformModifierData>,

    /*deform_verts*/ deform_verts,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ update_depsgraph,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
