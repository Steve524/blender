/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_color.blood`. */

#include "DNA_material_types.h"
#include "DNA_modifier_types.h"

#include "BLI_math_color_c.hh"

#include "BKE_colortools.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_material.hh"
#include "BKE_modifier.hh"
#include "BKE_screen.hh"

#include "BLO_read_write.hh"

#include "DEG_depsgraph_query.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLT_translation.hh"

#include "WM_types.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"
#include "RNA_prototypes.hh"

#include "MOD_grease_pencil_util.hh"
#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#include "mod_grease_pencil.hh"

namespace blender {

using bke::greasepencil::Drawing;

static ModifierData *new_data()
{
  GreasePencilColorModifierData *cmd = MEM_new<GreasePencilColorModifierData>(__func__);
  modifier::greasepencil::init_influence_data(&cmd->influence, true);
  return &cmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *cmd = reinterpret_cast<const GreasePencilColorModifierData *>(md);
  GreasePencilColorModifierData *tcmd = MEM_new<GreasePencilColorModifierData>(__func__, *cmd);
  modifier::greasepencil::copy_influence_data(&cmd->influence, &tcmd->influence, flag);
  return &tcmd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *cmd = reinterpret_cast<GreasePencilColorModifierData *>(md);
  modifier::greasepencil::free_influence_data(&cmd->influence);
  MEM_delete(cmd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *cmd = reinterpret_cast<GreasePencilColorModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&cmd->influence, ob, walk, user_data);
}

/** The colors of the materials of some strokes. */
static Array<ColorGeometry4f> material_colors(Object &ob,
                                              const VArray<int> &stroke_materials,
                                              const Span<int> strokes,
                                              const bool fill)
{
  Array<ColorGeometry4f> colors(strokes.size(), ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f));
  for (const int i : strokes.index_range()) {
    const Material *ma = BKE_object_material_get(&ob, stroke_materials[strokes[i]] + 1);
    if (const MaterialGPencilStyle *gp_style = ma ? ma->gp_style : nullptr) {
      colors[i] = ColorGeometry4f(fill ? gp_style->fill_rgba : gp_style->stroke_rgba);
    }
  }
  return colors;
}

static blender_mod_grease_pencil_color_Settings blood_settings(
    const GreasePencilColorModifierData &cmd)
{
  blender_mod_grease_pencil_color_Settings settings = {};
  settings.influence = blood_influence(cmd.influence);
  settings.hsv = blood_vec(cmd.hsv);
  return settings;
}

static void modify_stroke_color(Object &ob,
                                const GreasePencilColorModifierData &cmd,
                                bke::CurvesGeometry &curves,
                                const IndexMask &curves_mask,
                                const MutableSpan<ColorGeometry4f> vertex_colors)
{
  const VArray<int> stroke_materials = *curves.attributes().lookup_or_default<int>(
      "material_index", bke::AttrDomain::Curve, 0);
  const blender_mod_grease_pencil_color_Settings settings = blood_settings(cmd);

  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    Array<ColorGeometry4f> materials = material_colors(ob, stroke_materials, strokes, false);
    bld_gp_color_points(&settings,
                        BLOOD_SPAN(curves.offsets()),
                        BLOOD_SPAN(strokes),
                        BLOOD_COLORS(materials),
                        BLOOD_COLORS(vertex_colors));
  });
}

static void modify_fill_color(Object &ob,
                              const GreasePencilColorModifierData &cmd,
                              Drawing &drawing,
                              const IndexMask &curves_mask)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const bke::AttributeAccessor attributes = curves.attributes();
  /* Fill color per stroke. */
  MutableSpan<ColorGeometry4f> fill_colors = drawing.fill_colors_for_write();
  const VArray<int> stroke_materials = *attributes.lookup_or_default<int>(
      "material_index", bke::AttrDomain::Curve, 0);

  const blender_mod_grease_pencil_color_Settings settings = blood_settings(cmd);

  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    Array<ColorGeometry4f> materials = material_colors(ob, stroke_materials, strokes, true);
    bld_gp_color_fills(
        &settings, BLOOD_SPAN(strokes), BLOOD_COLORS(materials), BLOOD_COLORS(fill_colors));
  });
}

static void modify_drawing(ModifierData &md, const ModifierEvalContext &ctx, Drawing &drawing)
{
  auto &cmd = reinterpret_cast<GreasePencilColorModifierData &>(md);

  bke::CurvesGeometry &curves = drawing.strokes_for_write();
  IndexMaskMemory mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, curves, cmd.influence, mask_memory);

  switch (cmd.color_mode) {
    case MOD_GREASE_PENCIL_COLOR_STROKE:
      modify_stroke_color(
          *ctx.object, cmd, curves, curves_mask, drawing.vertex_colors_for_write());
      break;
    case MOD_GREASE_PENCIL_COLOR_FILL:
      modify_fill_color(*ctx.object, cmd, drawing, curves_mask);
      break;
    case MOD_GREASE_PENCIL_COLOR_BOTH:
      modify_stroke_color(
          *ctx.object, cmd, curves, curves_mask, drawing.vertex_colors_for_write());
      modify_fill_color(*ctx.object, cmd, drawing, curves_mask);
      break;
    case MOD_GREASE_PENCIL_COLOR_HARDNESS:
      BLI_assert_unreachable();
      break;
  }
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  auto *cmd = reinterpret_cast<GreasePencilColorModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, cmd->influence, mask_memory);
  const Vector<Drawing *> drawings = modifier::greasepencil::get_drawings_for_write(
      grease_pencil, layer_mask, frame);
  threading::parallel_for_each(drawings,
                               [&](Drawing *drawing) { modify_drawing(*md, *ctx, *drawing); });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "color_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "hue", ui::ITEM_R_SLIDER, std::nullopt, ICON_NONE);
  layout.prop(ptr, "saturation", ui::ITEM_R_SLIDER, std::nullopt, ICON_NONE);
  layout.prop(ptr, "value", ui::ITEM_R_SLIDER, std::nullopt, ICON_NONE);

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_material_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_custom_curve_settings(C, *influence_panel, ptr);
  }

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_GreasePencilColor, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *cmd = reinterpret_cast<const GreasePencilColorModifierData *>(md);

  writer->write_struct<GreasePencilColorModifierData>(cmd);
  modifier::greasepencil::write_influence_data(writer, &cmd->influence);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *cmd = reinterpret_cast<GreasePencilColorModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &cmd->influence);
}

ModifierTypeInfo modifierType_GreasePencilColor = {
    /*idname*/ "GreasePencilColor",
    /*name*/ N_("Color"),
    /*struct_name*/ "GreasePencilColorModifierData",
    /*struct_size*/ sizeof(GreasePencilColorModifierData),
    /*srna*/ &RNA_GreasePencilColorModifier,
    /*type*/ ModifierTypeType::NonGeometrical,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_HUE_SATURATION,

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
    /*is_disabled*/ nullptr,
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
