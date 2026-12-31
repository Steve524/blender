/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_tint.blood`. */

#include "MEM_guardedalloc.h"

#include "BLI_math_matrix.hh"

#include "DNA_material_types.h"
#include "DNA_modifier_types.h"
#include "DNA_scene_types.h"

#include "BKE_colorband.hh"
#include "BKE_colortools.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_idtype.hh"
#include "BKE_lib_query.hh"
#include "BKE_material.hh"
#include "BKE_modifier.hh"
#include "BKE_screen.hh"

#include "BLO_read_write.hh"

#include "DEG_depsgraph_query.hh"

#include "UI_interface.hh"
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
  GreasePencilTintModifierData *tmd = MEM_new<GreasePencilTintModifierData>(__func__);
  modifier::greasepencil::init_influence_data(&tmd->influence, true);

  /* Add default color ramp. */
  tmd->color_ramp = BKE_colorband_add(false);
  if (tmd->color_ramp) {
    BKE_colorband_init(tmd->color_ramp, true);
    CBData *data = tmd->color_ramp->data;
    data[0].r = data[0].g = data[0].b = data[0].a = 1.0f;
    data[0].pos = 0.0f;
    data[1].r = data[1].g = data[1].b = 0.0f;
    data[1].a = 1.0f;
    data[1].pos = 1.0f;

    tmd->color_ramp->tot = 2;
  }
  return &tmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *tmd = reinterpret_cast<const GreasePencilTintModifierData *>(md);
  GreasePencilTintModifierData *ttmd = MEM_new<GreasePencilTintModifierData>(__func__, *tmd);
  modifier::greasepencil::copy_influence_data(&tmd->influence, &ttmd->influence, flag);

  ttmd->color_ramp = BKE_colorband_copy_or_null(tmd->color_ramp);
  return &ttmd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);
  modifier::greasepencil::free_influence_data(&tmd->influence);

  MEM_SAFE_DELETE(tmd->color_ramp);
  MEM_delete(tmd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&tmd->influence, ob, walk, user_data);
  walk(user_data, ob, reinterpret_cast<ID **>(&tmd->object), IDWALK_CB_NOP);
}

static void foreach_working_space_color(ModifierData *md,
                                        const IDTypeForeachColorFunctionCallback &fn)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);
  fn.single(tmd->color);
  BKE_colorband_foreach_working_space_color(tmd->color_ramp, fn);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);
  if (tmd->tint_mode == MOD_GREASE_PENCIL_TINT_GRADIENT) {
    return tmd->object == nullptr;
  }
  return false;
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);
  if (tmd->object != nullptr) {
    DEG_add_object_relation(
        ctx->node, tmd->object, DEG_OB_COMP_TRANSFORM, "Grease Pencil Tint Modifier");
  }
  DEG_add_object_relation(
      ctx->node, ctx->object, DEG_OB_COMP_TRANSFORM, "Grease Pencil Tint Modifier");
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

static blender_mod_grease_pencil_tint_Settings blood_settings(
    const GreasePencilTintModifierData &tmd)
{
  blender_mod_grease_pencil_tint_Settings settings = {};
  settings.color = blood_vec(tmd.color);
  settings.factor = tmd.factor;
  settings.weight_as_factor = (tmd.flag & MOD_GREASE_PENCIL_TINT_USE_WEIGHT_AS_FACTOR) != 0;
  return settings;
}

/** The number of points in some strokes. */
static int offsets_size(const Span<int> offsets, const Span<int> strokes)
{
  int size = 0;
  for (const int stroke : strokes) {
    size += offsets[stroke + 1] - offsets[stroke];
  }
  return size;
}

/** The colors of the gradient at some places. */
static Array<ColorGeometry4f> gradient_colors(const GreasePencilTintModifierData &tmd,
                                              const Span<float> factors)
{
  Array<ColorGeometry4f> colors(factors.size());
  for (const int64_t i : factors.index_range()) {
    BKE_colorband_evaluate(tmd.color_ramp, factors[i], colors[i]);
  }
  return colors;
}

static void modify_stroke_color(Object &ob,
                                const GreasePencilTintModifierData &tmd,
                                bke::CurvesGeometry &curves,
                                const IndexMask &curves_mask,
                                const MutableSpan<ColorGeometry4f> vertex_colors)
{
  const VArray<int> stroke_materials = *curves.attributes().lookup_or_default<int>(
      "material_index", bke::AttrDomain::Curve, 0);
  const VArray<float> weights = modifier::greasepencil::get_influence_vertex_weights(
      curves, tmd.influence);
  const Span<int> offsets = curves.offsets();
  const blender_mod_grease_pencil_tint_Settings settings = blood_settings(tmd);

  switch (GreasePencilTintModifierMode(tmd.tint_mode)) {
    case MOD_GREASE_PENCIL_TINT_UNIFORM: {
      const BloodCurve curve(tmd.influence);
      blood_foreach_strokes(
          curves_mask,
          offsets,
          weights,
          512,
          [&](const Span<int> strokes, const int first_point, const Span<float> batch_weights) {
            const Array<ColorGeometry4f> materials = material_colors(
                ob, stroke_materials, strokes, false);
            bld_gp_tint_points(&settings,
                               BLOOD_CURVE(curve),
                               BLOOD_SPAN(offsets),
                               BLOOD_SPAN(strokes),
                               first_point,
                               BLOOD_SPAN(batch_weights),
                               BLOOD_COLORS(materials),
                               BLOOD_COLORS(vertex_colors));
          });
      break;
    }
    case MOD_GREASE_PENCIL_TINT_GRADIENT: {
      if (tmd.object == nullptr) {
        return;
      }

      const Span<float3> positions = curves.positions();
      /* Transforms points to the gradient object space. */
      const float4x4 matrix = tmd.object->world_to_object() * ob.object_to_world();
      const blender_mod_math_M4 mat = blood_m4(matrix.ptr());

      blood_foreach_strokes(
          curves_mask,
          offsets,
          weights,
          512,
          [&](const Span<int> strokes, const int first_point, const Span<float> batch_weights) {
            const Array<ColorGeometry4f> materials = material_colors(
                ob, stroke_materials, strokes, false);
            Array<float> factors(offsets_size(offsets, strokes));
            bld_gp_tint_ramp_points(&mat,
                                    tmd.radius,
                                    BLOOD_SPAN(offsets),
                                    BLOOD_SPAN(strokes),
                                    BLOOD_V3(positions),
                                    BLOOD_SPAN(factors));
            const Array<ColorGeometry4f> ramp = gradient_colors(tmd, factors);
            bld_gp_tint_gradient_points(&settings,
                                        BLOOD_SPAN(offsets),
                                        BLOOD_SPAN(strokes),
                                        first_point,
                                        BLOOD_SPAN(batch_weights),
                                        BLOOD_COLORS(materials),
                                        BLOOD_COLORS(ramp),
                                        BLOOD_COLORS(vertex_colors));
          });
      break;
    }
  }
}

static void modify_fill_color(Object &ob,
                              const GreasePencilTintModifierData &tmd,
                              Drawing &drawing,
                              const IndexMask &curves_mask)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const GreasePencilTintModifierMode tint_mode = GreasePencilTintModifierMode(tmd.tint_mode);

  /* Check early before getting attribute writers. */
  if (tint_mode == MOD_GREASE_PENCIL_TINT_GRADIENT && tmd.object == nullptr) {
    return;
  }

  bke::MutableAttributeAccessor attributes = drawing.strokes_for_write().attributes_for_write();
  /* Fill color per stroke. */
  MutableSpan<ColorGeometry4f> fill_colors = drawing.fill_colors_for_write();
  const VArray<int> stroke_materials = *attributes.lookup_or_default<int>(
      "material_index", bke::AttrDomain::Curve, 0);
  const VArray<float> weights = modifier::greasepencil::get_influence_vertex_weights(
      curves, tmd.influence);
  const Span<int> offsets = curves.offsets();
  const blender_mod_grease_pencil_tint_Settings settings = blood_settings(tmd);

  switch (tint_mode) {
    case MOD_GREASE_PENCIL_TINT_UNIFORM: {
      blood_foreach_strokes(
          curves_mask,
          offsets,
          weights,
          512,
          [&](const Span<int> strokes, const int first_point, const Span<float> batch_weights) {
            const Array<ColorGeometry4f> materials = material_colors(
                ob, stroke_materials, strokes, true);
            bld_gp_tint_fills(&settings,
                              BLOOD_SPAN(offsets),
                              BLOOD_SPAN(strokes),
                              first_point,
                              BLOOD_SPAN(batch_weights),
                              BLOOD_COLORS(materials),
                              BLOOD_COLORS(fill_colors));
          });
      break;
    }
    case MOD_GREASE_PENCIL_TINT_GRADIENT: {
      const Span<float3> positions = curves.positions();
      /* Transforms points to the gradient object space. */
      const float4x4 matrix = tmd.object->world_to_object() * ob.object_to_world();
      const blender_mod_math_M4 mat = blood_m4(matrix.ptr());

      blood_foreach_strokes(
          curves_mask,
          offsets,
          weights,
          512,
          [&](const Span<int> strokes, const int first_point, const Span<float> batch_weights) {
            const Array<ColorGeometry4f> materials = material_colors(
                ob, stroke_materials, strokes, true);
            Array<float> factors(strokes.size());
            bld_gp_tint_ramp_fills(&mat,
                                   tmd.radius,
                                   BLOOD_SPAN(offsets),
                                   BLOOD_SPAN(strokes),
                                   BLOOD_V3(positions),
                                   BLOOD_SPAN(factors));
            const Array<ColorGeometry4f> ramp = gradient_colors(tmd, factors);
            bld_gp_tint_gradient_fills(&settings,
                                       BLOOD_SPAN(offsets),
                                       BLOOD_SPAN(strokes),
                                       first_point,
                                       BLOOD_SPAN(batch_weights),
                                       BLOOD_COLORS(materials),
                                       BLOOD_COLORS(ramp),
                                       BLOOD_COLORS(fill_colors));
          });
      break;
    }
  }
}

static void modify_opacity(const GreasePencilTintModifierData &tmd,
                           bke::CurvesGeometry &curves,
                           const IndexMask &curves_mask)
{
  /* Only when factor is greater than 1. */
  if (tmd.factor <= 1.0f) {
    return;
  }

  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> opacities = attributes.ensure_for_write_span<float>(
      "opacity", bke::AttrDomain::Point);

  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_tint_opacity(tmd.factor,
                        BLOOD_SPAN(curves.offsets()),
                        BLOOD_SPAN(strokes),
                        BLOOD_SPAN(opacities.span));
  });

  opacities.finish();
}

static void modify_curves(ModifierData &md, const ModifierEvalContext &ctx, Drawing &drawing)
{
  auto &tmd = reinterpret_cast<GreasePencilTintModifierData &>(md);
  bke::CurvesGeometry &curves = drawing.strokes_for_write();

  IndexMaskMemory mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, curves, tmd.influence, mask_memory);

  /* Factor > 1.0 also affects the opacity of the stroke. */
  modify_opacity(tmd, curves, curves_mask);

  switch (tmd.color_mode) {
    case MOD_GREASE_PENCIL_COLOR_STROKE:
      modify_stroke_color(
          *ctx.object, tmd, curves, curves_mask, drawing.vertex_colors_for_write());
      break;
    case MOD_GREASE_PENCIL_COLOR_FILL:
      modify_fill_color(*ctx.object, tmd, drawing, curves_mask);
      break;
    case MOD_GREASE_PENCIL_COLOR_BOTH:
      modify_stroke_color(
          *ctx.object, tmd, curves, curves_mask, drawing.vertex_colors_for_write());
      modify_fill_color(*ctx.object, tmd, drawing, curves_mask);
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
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, tmd->influence, mask_memory);
  const Vector<Drawing *> drawings = modifier::greasepencil::get_drawings_for_write(
      grease_pencil, layer_mask, frame);
  threading::parallel_for_each(drawings,
                               [&](Drawing *drawing) { modify_curves(*md, *ctx, *drawing); });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  const GreasePencilTintModifierMode tint_mode = RNA_enum_get<GreasePencilTintModifierMode>(
      ptr, "tint_mode");
  const bool use_weight_as_factor = RNA_boolean_get(ptr, "use_weight_as_factor");

  layout.prop(ptr, "color_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout &row = layout.row(true);
  row.active_set(!use_weight_as_factor);
  row.prop(ptr, "factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  row.prop(ptr, "use_weight_as_factor", UI_ITEM_NONE, "", ICON_MOD_VERTEX_WEIGHT);

  layout.prop(ptr, "tint_mode", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
  switch (tint_mode) {
    case MOD_GREASE_PENCIL_TINT_UNIFORM:
      layout.prop(ptr, "color", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    case MOD_GREASE_PENCIL_TINT_GRADIENT:
      ui::Layout &col = layout.column(false);
      col.use_property_split_set(false);
      template_color_ramp(&col, ptr, "color_ramp", true);
      layout.separator();
      layout.prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      layout.prop(ptr, "radius", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
  }

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_material_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_vertex_group_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_custom_curve_settings(C, *influence_panel, ptr);
  }

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_GreasePencilTint, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *tmd = reinterpret_cast<const GreasePencilTintModifierData *>(md);

  writer->write_struct(tmd);
  modifier::greasepencil::write_influence_data(writer, &tmd->influence);
  if (tmd->color_ramp) {
    writer->write_struct(tmd->color_ramp);
  }
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *tmd = reinterpret_cast<GreasePencilTintModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &tmd->influence);
  BLO_read_struct(reader, ColorBand, &tmd->color_ramp);
}

ModifierTypeInfo modifierType_GreasePencilTint = {
    /*idname*/ "GreasePencilTint",
    /*name*/ N_("Tint"),
    /*struct_name*/ "GreasePencilTintModifierData",
    /*struct_size*/ sizeof(GreasePencilTintModifierData),
    /*srna*/ &RNA_GreasePencilTintModifier,
    /*type*/ ModifierTypeType::NonGeometrical,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_TINT,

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
    /*foreach_working_space_color*/ foreach_working_space_color,
};

}  // namespace blender
