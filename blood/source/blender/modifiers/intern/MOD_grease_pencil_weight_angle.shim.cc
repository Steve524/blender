/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_weight_angle.blood`. */

#include "BLI_index_mask.hh"

#include "BLT_translation.hh"

#include "BLO_read_write.hh"

#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "RNA_access.hh"

#include "BKE_curves.hh"
#include "BKE_deform.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_grease_pencil_vertex_groups.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "MOD_grease_pencil_util.hh"
#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#include "RNA_prototypes.hh"

#include "mod_grease_pencil.hh"

namespace blender {

static ModifierData *new_data()
{
  GreasePencilWeightAngleModifierData *gpmd = MEM_new<GreasePencilWeightAngleModifierData>(
      __func__);
  modifier::greasepencil::init_influence_data(&gpmd->influence, false);
  return &gpmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const GreasePencilWeightAngleModifierData *gmd =
      reinterpret_cast<const GreasePencilWeightAngleModifierData *>(md);
  GreasePencilWeightAngleModifierData *tgmd = MEM_new<GreasePencilWeightAngleModifierData>(
      __func__, *gmd);
  modifier::greasepencil::copy_influence_data(&gmd->influence, &tgmd->influence, flag);
  return &tgmd->modifier;
}

static void free_data(ModifierData *md)
{
  GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<GreasePencilWeightAngleModifierData *>(md);

  modifier::greasepencil::free_influence_data(&mmd->influence);
  MEM_delete(mmd);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<GreasePencilWeightAngleModifierData *>(md);

  return (mmd->target_vgname[0] == '\0');
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<GreasePencilWeightAngleModifierData *>(md);

  modifier::greasepencil::foreach_influence_ID_link(&mmd->influence, ob, walk, user_data);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<const GreasePencilWeightAngleModifierData *>(md);

  writer->write_struct(mmd);
  modifier::greasepencil::write_influence_data(writer, &mmd->influence);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<GreasePencilWeightAngleModifierData *>(md);
  modifier::greasepencil::read_influence_data(reader, &mmd->influence);
}

static bool target_vertex_group_available(const StringRefNull name,
                                          const ListBaseT<bDeformGroup> &vertex_group_names)
{
  const int def_nr = BKE_defgroup_name_index(&vertex_group_names, name);
  if (def_nr < 0) {
    return false;
  }
  return true;
}

static void write_weights_for_drawing(const ModifierData &md,
                                      const Object &ob,
                                      bke::greasepencil::Drawing &drawing)
{
  const auto &mmd = reinterpret_cast<const GreasePencilWeightAngleModifierData &>(md);
  bke::CurvesGeometry &curves = drawing.strokes_for_write();
  if (curves.is_empty()) {
    return;
  }
  IndexMaskMemory memory;
  const IndexMask strokes = modifier::greasepencil::get_filtered_stroke_mask(
      &ob, curves, mmd.influence, memory);
  if (strokes.is_empty()) {
    return;
  }

  /* Make sure that the target vertex group is added to this drawing so we can write to it. */
  bke::greasepencil::ensure_vertex_group(mmd.target_vgname, curves.vertex_group_names);

  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> dst_weights = attributes.lookup_for_write_span<float>(
      mmd.target_vgname);

  BLI_assert(!dst_weights.span.is_empty());

  const Array<float> influence_weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, mmd.influence));

  float3 axis(0.0f);
  axis[mmd.axis] = 1.0f;

  blender_mod_grease_pencil_weight_angle_Settings settings = {};
  settings.object_mat = blood_m3(float3x3(ob.object_to_world()).ptr());
  settings.axis = blood_vec(axis);
  /* Apply modifier rotation (sub 90 degrees for Y axis due Z-Up vector). */
  settings.angle = mmd.angle - ((mmd.axis == 1) ? M_PI_2 : 0.0f);
  settings.min_weight = mmd.min_weight;
  settings.local_space = mmd.space == MOD_GREASE_PENCIL_WEIGHT_ANGLE_SPACE_LOCAL;
  settings.invert = (mmd.flag & MOD_GREASE_PENCIL_WEIGHT_ANGLE_INVERT_OUTPUT) != 0;
  settings.multiply = (mmd.flag & MOD_GREASE_PENCIL_WEIGHT_ANGLE_MULTIPLY_DATA) != 0;

  const Span<float3> positions = curves.positions();
  blood_foreach_strokes(strokes, 512, [&](const Span<int> indices) {
    bld_gp_weight_angle(&settings,
                        BLOOD_SPAN(curves.offsets()),
                        BLOOD_SPAN(indices),
                        BLOOD_SPAN(influence_weights),
                        BLOOD_V3(positions),
                        BLOOD_SPAN(dst_weights.span));
  });

  dst_weights.finish();
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  const GreasePencilWeightAngleModifierData *mmd =
      reinterpret_cast<GreasePencilWeightAngleModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }

  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();

  if (!target_vertex_group_available(mmd->target_vgname, grease_pencil.vertex_group_names)) {
    return;
  }

  const int current_frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, mmd->influence, mask_memory);
  const Vector<bke::greasepencil::Drawing *> drawings =
      modifier::greasepencil::get_drawings_for_write(grease_pencil, layer_mask, current_frame);

  threading::parallel_for_each(drawings, [&](bke::greasepencil::Drawing *drawing) {
    write_weights_for_drawing(*md, *ctx->object, *drawing);
  });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  ui::Layout &row = layout.row(true);
  row.prop_search(ptr, "target_vertex_group", &ob_ptr, "vertex_groups", std::nullopt, ICON_NONE);

  ui::Layout &sub = row.row(true);
  bool has_output = RNA_string_length(ptr, "target_vertex_group") != 0;
  sub.use_property_decorate_set(false);
  sub.active_set(has_output);
  sub.prop(ptr, "use_invert_output", UI_ITEM_NONE, "", ICON_ARROW_LEFTRIGHT);

  layout.prop(ptr, "angle", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "axis", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "space", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "minimum_weight", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "use_multiply", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_material_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_vertex_group_settings(C, *influence_panel, ptr);
  }

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_GreasePencilWeightAngle, panel_draw);
}

ModifierTypeInfo modifierType_GreasePencilWeightAngle = {
    /*idname*/ "GreasePencilWeightAngleModifier",
    /*name*/ N_("Weight Angle"),
    /*struct_name*/ "GreasePencilWeightAngleModifierData",
    /*struct_size*/ sizeof(GreasePencilWeightAngleModifierData),
    /*srna*/ &RNA_GreasePencilWeightAngleModifier,
    /*type*/ ModifierTypeType::NonGeometrical,
    /*flags*/
    eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_VERTEX_WEIGHT,

    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
    /*modify_geometry_set*/ modify_geometry_set,

    /*required_data_mask*/ nullptr,
    /*is_disabled*/ is_disabled,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
};

}  // namespace blender
