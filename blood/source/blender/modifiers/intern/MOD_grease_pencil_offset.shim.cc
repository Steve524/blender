/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_offset.blood`. */

#include "BLI_hash_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_rand_c.hh"

#include "DNA_modifier_types.h"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_material.hh"
#include "BKE_modifier.hh"
#include "BKE_screen.hh"

#include "BLO_read_write.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLT_translation.hh"

#include "WM_types.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_grease_pencil_util.hh"
#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#include "mod_grease_pencil.hh"

namespace blender {

static ModifierData *new_data()
{
  GreasePencilOffsetModifierData *omd = MEM_new<GreasePencilOffsetModifierData>(__func__);
  modifier::greasepencil::init_influence_data(&omd->influence, false);
  return &omd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *omd = reinterpret_cast<const GreasePencilOffsetModifierData *>(md);
  GreasePencilOffsetModifierData *tomd = MEM_new<GreasePencilOffsetModifierData>(__func__, *omd);
  modifier::greasepencil::copy_influence_data(&omd->influence, &tomd->influence, flag);
  return &tomd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *omd = reinterpret_cast<GreasePencilOffsetModifierData *>(md);
  modifier::greasepencil::free_influence_data(&omd->influence);
  MEM_delete(omd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *omd = reinterpret_cast<GreasePencilOffsetModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&omd->influence, ob, walk, user_data);
}

static void update_depsgraph(ModifierData * /*md*/, const ModifierUpdateDepsgraphContext *ctx)
{
  DEG_add_object_relation(
      ctx->node, ctx->object, DEG_OB_COMP_TRANSFORM, "Grease Pencil Offset Modifier");
}

static blender_mod_grease_pencil_offset_Settings blood_settings(
    const GreasePencilOffsetModifierData &omd)
{
  blender_mod_grease_pencil_offset_Settings settings = {};
  settings.all.loc = blood_vec(omd.loc);
  settings.all.rot = blood_vec(omd.rot);
  settings.all.scale = blood_vec(omd.scale);
  settings.stroke.loc = blood_vec(omd.stroke_loc);
  settings.stroke.rot = blood_vec(omd.stroke_rot);
  settings.stroke.scale = blood_vec(omd.stroke_scale);
  settings.uniform_scale = (omd.flag & MOD_GREASE_PENCIL_OFFSET_UNIFORM_RANDOM_SCALE) != 0;
  settings.stroke_step = omd.stroke_step;
  settings.start_offset = omd.stroke_start_offset;
  return settings;
}

/** Randomized offset per stroke. */
static void modify_stroke_random(const Object &ob,
                                 const GreasePencilOffsetModifierData &omd,
                                 const IndexMask &curves_mask,
                                 bke::CurvesGeometry &curves)
{
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> radii = attributes.ensure_for_write_span<float>(
      "radius", bke::AttrDomain::Point);
  const MutableSpan<float3> positions = curves.positions_for_write();
  const Array<float> weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, omd.influence));

  /* Make sure different modifiers get different seeds. */
  const int seed = omd.seed + BLI_hash_string(ob.id.name + 2) + BLI_hash_string(omd.modifier.name);
  blender_mod_grease_pencil_offset_Settings settings = blood_settings(omd);
  settings.random_offset = BLI_hash_int_01(seed);

  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_offset_random(&settings,
                         BLOOD_SPAN(curves.offsets()),
                         BLOOD_SPAN(strokes),
                         BLOOD_SPAN(weights),
                         BLOOD_V3(positions),
                         BLOOD_SPAN(radii.span));
  });

  radii.finish();
}

/** Offset proportional to stroke index. */
static void modify_stroke_by_index(const GreasePencilOffsetModifierData &omd,
                                   const IndexMask &curves_mask,
                                   bke::CurvesGeometry &curves)
{
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> radii = attributes.ensure_for_write_span<float>(
      "radius", bke::AttrDomain::Point);
  const MutableSpan<float3> positions = curves.positions_for_write();
  const Array<float> weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, omd.influence));

  const blender_mod_grease_pencil_offset_Settings settings = blood_settings(omd);
  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_offset_by_index(&settings,
                           curves.curves_num(),
                           nullptr,
                           0,
                           BLOOD_SPAN(curves.offsets()),
                           BLOOD_SPAN(strokes),
                           BLOOD_SPAN(weights),
                           BLOOD_V3(positions),
                           BLOOD_SPAN(radii.span));
  });

  radii.finish();
}

/** Offset proportional to material index. */
static void modify_stroke_by_material(const Object &ob,
                                      const GreasePencilOffsetModifierData &omd,
                                      const IndexMask &curves_mask,
                                      bke::CurvesGeometry &curves)
{
  const short *totcolp = BKE_object_material_len_p(const_cast<Object *>(&ob));
  const short totcol = totcolp ? *totcolp : 0;
  if (totcol == 0) {
    /* The offset is relative to the number of materials. */
    return;
  }

  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> radii = attributes.ensure_for_write_span<float>(
      "radius", bke::AttrDomain::Point);
  const MutableSpan<float3> positions = curves.positions_for_write();
  const Array<float> weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, omd.influence));
  const Array<int> stroke_materials = blood_values(
      *attributes.lookup_or_default<int>("material_index", bke::AttrDomain::Curve, 0));

  const blender_mod_grease_pencil_offset_Settings settings = blood_settings(omd);
  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_offset_by_index(&settings,
                           totcol,
                           BLOOD_SPAN(stroke_materials),
                           BLOOD_SPAN(curves.offsets()),
                           BLOOD_SPAN(strokes),
                           BLOOD_SPAN(weights),
                           BLOOD_V3(positions),
                           BLOOD_SPAN(radii.span));
  });

  radii.finish();
}

/** Offset proportional to layer index. */
static void modify_stroke_by_layer(const GreasePencilOffsetModifierData &omd,
                                   const int layer_index,
                                   const int layers_num,
                                   const IndexMask &curves_mask,
                                   bke::CurvesGeometry &curves)
{
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> radii = attributes.ensure_for_write_span<float>(
      "radius", bke::AttrDomain::Point);
  const MutableSpan<float3> positions = curves.positions_for_write();
  const Array<float> weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, omd.influence));

  const blender_mod_grease_pencil_offset_Settings settings = blood_settings(omd);
  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_offset_layer(&settings,
                        layers_num,
                        layer_index,
                        BLOOD_SPAN(curves.offsets()),
                        BLOOD_SPAN(strokes),
                        BLOOD_SPAN(weights),
                        BLOOD_V3(positions),
                        BLOOD_SPAN(radii.span));
  });

  radii.finish();
}

static void modify_drawing(const ModifierData &md,
                           const ModifierEvalContext &ctx,
                           bke::greasepencil::Drawing &drawing)
{
  const auto &omd = reinterpret_cast<const GreasePencilOffsetModifierData &>(md);

  modifier::greasepencil::ensure_no_bezier_curves(drawing);

  bke::CurvesGeometry &curves = drawing.strokes_for_write();
  IndexMaskMemory mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, curves, omd.influence, mask_memory);

  switch (omd.offset_mode) {
    case MOD_GREASE_PENCIL_OFFSET_RANDOM:
      modify_stroke_random(*ctx.object, omd, curves_mask, curves);
      break;
    case MOD_GREASE_PENCIL_OFFSET_MATERIAL:
      modify_stroke_by_material(*ctx.object, omd, curves_mask, curves);
      break;
    case MOD_GREASE_PENCIL_OFFSET_STROKE:
      modify_stroke_by_index(omd, curves_mask, curves);
      break;
    case MOD_GREASE_PENCIL_OFFSET_LAYER:
      BLI_assert_unreachable();
      break;
  }

  drawing.tag_positions_changed();
}

static void modify_drawing_by_layer(const ModifierData &md,
                                    const ModifierEvalContext &ctx,
                                    bke::greasepencil::Drawing &drawing,
                                    int layer_index,
                                    int layers_num)
{
  const auto &omd = reinterpret_cast<const GreasePencilOffsetModifierData &>(md);

  bke::CurvesGeometry &curves = drawing.strokes_for_write();
  IndexMaskMemory mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, curves, omd.influence, mask_memory);

  switch (omd.offset_mode) {
    case MOD_GREASE_PENCIL_OFFSET_LAYER:
      modify_stroke_by_layer(omd, layer_index, layers_num, curves_mask, curves);
      break;
    case MOD_GREASE_PENCIL_OFFSET_RANDOM:
    case MOD_GREASE_PENCIL_OFFSET_MATERIAL:
    case MOD_GREASE_PENCIL_OFFSET_STROKE:
      BLI_assert_unreachable();
      break;
  }
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  using bke::greasepencil::Drawing;
  using modifier::greasepencil::LayerDrawingInfo;

  auto *omd = reinterpret_cast<GreasePencilOffsetModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, omd->influence, mask_memory);

  if (omd->offset_mode == MOD_GREASE_PENCIL_OFFSET_LAYER) {
    const Vector<LayerDrawingInfo> drawings = modifier::greasepencil::get_drawing_infos_by_layer(
        grease_pencil, layer_mask, frame);
    threading::parallel_for_each(drawings, [&](const LayerDrawingInfo &info) {
      modify_drawing_by_layer(
          *md, *ctx, *info.drawing, info.layer_index, grease_pencil.layers().size());
    });
  }
  else {
    const Vector<Drawing *> drawings = modifier::greasepencil::get_drawings_for_write(
        grease_pencil, layer_mask, frame);
    threading::parallel_for_each(drawings,
                                 [&](Drawing *drawing) { modify_drawing(*md, *ctx, *drawing); });
  }
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);
  const auto offset_mode = RNA_enum_get<GreasePencilOffsetModifierMode>(ptr, "offset_mode");

  layout.use_property_split_set(true);
  if (ui::Layout *general_panel = layout.panel_prop(
          C, ptr, "open_general_panel", IFACE_("General")))
  {
    general_panel->use_property_split_set(true);
    general_panel->prop(ptr, "location", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    general_panel->prop(ptr, "rotation", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    general_panel->prop(ptr, "scale", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  LayoutPanelState *advanced_panel_state = BKE_panel_layout_panel_state_ensure(
      panel, "advanced", true);
  PointerRNA advanced_state_ptr = RNA_pointer_create_discrete(
      nullptr, RNA_LayoutPanelState, advanced_panel_state);
  if (ui::Layout *advanced_panel = layout.panel_prop(
          C, &advanced_state_ptr, "is_open", IFACE_("Advanced")))
  {
    advanced_panel->prop(ptr, "offset_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

    advanced_panel->prop(ptr, "stroke_location", UI_ITEM_NONE, IFACE_("Offset"), ICON_NONE);
    advanced_panel->prop(ptr, "stroke_rotation", UI_ITEM_NONE, IFACE_("Rotation"), ICON_NONE);
    advanced_panel->prop(ptr, "stroke_scale", UI_ITEM_NONE, IFACE_("Scale"), ICON_NONE);

    ui::Layout &col = advanced_panel->column(true);
    switch (offset_mode) {
      case MOD_GREASE_PENCIL_OFFSET_RANDOM:
        advanced_panel->prop(
            ptr, "use_uniform_random_scale", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        advanced_panel->prop(ptr, "seed", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        break;
      case MOD_GREASE_PENCIL_OFFSET_STROKE:
        col.prop(ptr, "stroke_step", UI_ITEM_NONE, IFACE_("Stroke Step"), ICON_NONE);
        col.prop(ptr, "stroke_start_offset", UI_ITEM_NONE, IFACE_("Offset"), ICON_NONE);
        break;
      case MOD_GREASE_PENCIL_OFFSET_MATERIAL:
        col.prop(ptr, "stroke_step", UI_ITEM_NONE, IFACE_("Material Step"), ICON_NONE);
        col.prop(ptr, "stroke_start_offset", UI_ITEM_NONE, IFACE_("Offset"), ICON_NONE);
        break;
      case MOD_GREASE_PENCIL_OFFSET_LAYER:
        col.prop(ptr, "stroke_step", UI_ITEM_NONE, IFACE_("Layer Step"), ICON_NONE);
        col.prop(ptr, "stroke_start_offset", UI_ITEM_NONE, IFACE_("Offset"), ICON_NONE);
        break;
    }
  }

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
  modifier_panel_register(region_type, eModifierType_GreasePencilOffset, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *omd = reinterpret_cast<const GreasePencilOffsetModifierData *>(md);

  writer->write_struct(omd);
  modifier::greasepencil::write_influence_data(writer, &omd->influence);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *omd = reinterpret_cast<GreasePencilOffsetModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &omd->influence);
}

ModifierTypeInfo modifierType_GreasePencilOffset = {
    /*idname*/ "GreasePencilOffset",
    /*name*/ N_("Offset"),
    /*struct_name*/ "GreasePencilOffsetModifierData",
    /*struct_size*/ sizeof(GreasePencilOffsetModifierData),
    /*srna*/ &RNA_GreasePencilOffsetModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_OFFSET,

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
    /*update_depsgraph*/ update_depsgraph,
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
