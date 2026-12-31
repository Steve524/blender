/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_envelope.blood`. */

#include "DNA_modifier_types.h"

#include "BLI_array_utils.hh"
#include "BLI_math_geom_c.hh"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_instances.hh"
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
  GreasePencilEnvelopeModifierData *emd = MEM_new<GreasePencilEnvelopeModifierData>(__func__);
  modifier::greasepencil::init_influence_data(&emd->influence, false);
  return &emd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *emd = reinterpret_cast<const GreasePencilEnvelopeModifierData *>(md);
  GreasePencilEnvelopeModifierData *temd = MEM_new<GreasePencilEnvelopeModifierData>(__func__,
                                                                                     *emd);
  modifier::greasepencil::copy_influence_data(&emd->influence, &temd->influence, flag);
  return &temd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *emd = reinterpret_cast<GreasePencilEnvelopeModifierData *>(md);
  modifier::greasepencil::free_influence_data(&emd->influence);
  MEM_delete(emd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *emd = reinterpret_cast<GreasePencilEnvelopeModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&emd->influence, ob, walk, user_data);
}

static void deform_drawing_as_envelope(const GreasePencilEnvelopeModifierData &emd,
                                       bke::greasepencil::Drawing &drawing,
                                       const IndexMask &curves_mask)
{
  bke::CurvesGeometry &curves = drawing.strokes_for_write();
  const bke::AttributeAccessor attributes = curves.attributes();
  const MutableSpan<float3> positions = curves.positions_for_write();
  const MutableSpan<float> radii = drawing.radii_for_write();
  const Span<int> offsets = curves.offsets();
  const Array<float> weights = blood_values(
      modifier::greasepencil::get_influence_vertex_weights(curves, emd.influence));
  const Array<bool> cyclic = blood_values(
      *attributes.lookup_or_default("cyclic", bke::AttrDomain::Curve, false));

  /* Cache to avoid affecting neighboring point results when updating positions. */
  const Array<float3> old_positions(positions.as_span());

  blood_foreach_strokes(curves_mask, 512, [&](const Span<int> strokes) {
    bld_gp_envelope_deform(emd.spread,
                           emd.thickness,
                           BLOOD_SPAN(offsets),
                           BLOOD_SPAN(strokes),
                           BLOOD_FLAGS(cyclic),
                           BLOOD_SPAN(weights),
                           BLOOD_V3(old_positions),
                           BLOOD_V3(positions),
                           BLOOD_SPAN(radii));
  });

  drawing.tag_positions_changed();
  curves.tag_radii_changed();
}

struct EnvelopeInfo {
  /* Offset left and right from the source point. */
  int spread;
  /* Number of points to skip. */
  int skip;
  /* Number of points in each envelope stroke. */
  int points_per_curve;
  /* Material index assigned to new strokes. */
  int material_index;
  float thickness;
  float strength;
};

static EnvelopeInfo get_envelope_info(const GreasePencilEnvelopeModifierData &emd,
                                      const ModifierEvalContext &ctx)
{
  EnvelopeInfo info;
  info.spread = emd.spread;
  info.skip = emd.skip;
  switch (GreasePencilEnvelopeModifierMode(emd.mode)) {
    case MOD_GREASE_PENCIL_ENVELOPE_DEFORM:
      info.points_per_curve = 0;
      break;
    case MOD_GREASE_PENCIL_ENVELOPE_SEGMENTS:
      info.points_per_curve = 2;
      break;
    case MOD_GREASE_PENCIL_ENVELOPE_FILLS:
      info.points_per_curve = 2 * (2 + emd.skip);
      break;
  }
  info.material_index = std::min(emd.mat_nr, ctx.object->totcol - 1);
  info.thickness = emd.thickness;
  info.strength = emd.strength;
  return info;
}

static void create_envelope_strokes(const EnvelopeInfo &info,
                                    bke::greasepencil::Drawing &drawing,
                                    const IndexMask &curves_mask,
                                    const bool keep_original)
{
  const bke::CurvesGeometry &src_curves = drawing.strokes();
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  const Array<bool> src_cyclic = blood_values(
      *src_attributes.lookup_or_default("cyclic", bke::AttrDomain::Curve, false));
  const Array<int> src_material_indices = blood_values(
      *src_attributes.lookup_or_default("material_index", bke::AttrDomain::Curve, 0));
  const int src_curves_num = src_curves.curves_num();
  const int src_points_num = src_curves.points_num();

  Array<int> strokes(curves_mask.size());
  curves_mask.to_indices(strokes.as_mutable_span());
  blender_mod_grease_pencil_envelope_Info blood_info = {};
  blood_info.spread = info.spread;
  blood_info.skip = info.skip;
  blood_info.points_per_curve = info.points_per_curve;
  blood_info.material = info.material_index;
  const blender_mod_grease_pencil_envelope_Size size = bld_gp_envelope_count(
      &blood_info, BLOOD_SPAN(src_curves.offsets()), BLOOD_SPAN(strokes), BLOOD_SPAN(src_cyclic));

  const int dst_curve_start_offset = keep_original ? src_curves_num : 0;
  const int dst_points_start_offset = keep_original ? src_points_num : 0;
  const int dst_curve_num = size.curves + dst_curve_start_offset;
  const int dst_point_num = size.points + dst_points_start_offset;
  if (dst_curve_num == 0 || dst_point_num == 0) {
    return;
  }

  bke::CurvesGeometry dst_curves(dst_point_num, dst_curve_num);
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  bke::SpanAttributeWriter<int> dst_material_indices = dst_attributes.ensure_for_write_span<int>(
      "material_index", bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<bool> dst_cyclic = dst_attributes.ensure_for_write_span<bool>(
      "cyclic", bke::AttrDomain::Curve);
  /* Map each destination curve and point to its source. */
  Array<int> src_curve_indices(dst_curve_num, 0);
  Array<int> src_point_indices(dst_point_num, 0);

  if (keep_original) {
    /* Add indices to original data. */
    dst_curves.offsets_for_write()
        .slice(src_curves.curves_range())
        .copy_from(src_curves.offsets().drop_back(1));

    array_utils::fill_index_range(
        src_curve_indices.as_mutable_span().slice(src_curves.curves_range()));
    array_utils::fill_index_range(
        src_point_indices.as_mutable_span().slice(src_curves.points_range()));

    dst_material_indices.span.slice(src_curves.curves_range()).copy_from(src_material_indices);
  }

  const IndexRange new_curves(dst_curve_start_offset, size.curves);
  MutableSpan<int> new_offsets = dst_curves.offsets_for_write().slice(new_curves);
  MutableSpan<int> new_materials = dst_material_indices.span.slice(new_curves);
  MutableSpan<int> new_src_curves = src_curve_indices.as_mutable_span().slice(new_curves);
  MutableSpan<int> new_src_points = src_point_indices.as_mutable_span().drop_front(
      dst_points_start_offset);
  bld_gp_envelope_build(&blood_info,
                        BLOOD_SPAN(src_curves.offsets()),
                        BLOOD_SPAN(strokes),
                        BLOOD_SPAN(src_cyclic),
                        BLOOD_SPAN(src_material_indices),
                        dst_points_start_offset,
                        BLOOD_SPAN(new_offsets),
                        BLOOD_SPAN(new_materials),
                        BLOOD_SPAN(new_src_curves),
                        BLOOD_SPAN(new_src_points));
  dst_curves.offsets_for_write().last() = dst_point_num;

  bke::gather_attributes(src_attributes,
                         bke::AttrDomain::Point,
                         bke::AttrDomain::Point,
                         {},
                         src_point_indices,
                         dst_attributes);
  bke::gather_attributes(src_attributes,
                         bke::AttrDomain::Curve,
                         bke::AttrDomain::Curve,
                         bke::attribute_filter_from_skip_ref({"cyclic", "material_index"}),
                         src_curve_indices,
                         dst_attributes);

  /* Apply thickness and strength factors. */
  {
    bke::SpanAttributeWriter radius_writer = dst_attributes.ensure_for_write_span<float>(
        "radius", bke::AttrDomain::Point, bke::AttributeInitValue(0.01f));
    const IndexRange all_new_points(dst_points_start_offset, size.points);
    MutableSpan<float> new_radii = radius_writer.span.slice(all_new_points);
    bld_gp_envelope_scale(info.thickness, BLOOD_SPAN(new_radii));
    radius_writer.finish();
    if (bke::SpanAttributeWriter<float> opacity_writer =
            dst_attributes.ensure_for_write_span<float>(
                "opacity", bke::AttrDomain::Point, bke::AttributeInitValue(1.0f)))
    {
      MutableSpan<float> new_opacities = opacity_writer.span.slice(all_new_points);
      bld_gp_envelope_scale(info.strength, BLOOD_SPAN(new_opacities));
      opacity_writer.finish();
    }
  }

  dst_cyclic.finish();
  dst_material_indices.finish();
  dst_curves.update_curve_types();

  drawing.strokes_for_write() = std::move(dst_curves);
  drawing.tag_topology_changed();
}

static void modify_drawing(const GreasePencilEnvelopeModifierData &emd,
                           const ModifierEvalContext &ctx,
                           bke::greasepencil::Drawing &drawing)
{
  const EnvelopeInfo info = get_envelope_info(emd, ctx);

  modifier::greasepencil::ensure_no_bezier_curves(drawing);

  IndexMaskMemory mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, drawing.strokes(), emd.influence, mask_memory);

  const auto mode = GreasePencilEnvelopeModifierMode(emd.mode);
  switch (mode) {
    case MOD_GREASE_PENCIL_ENVELOPE_DEFORM:
      deform_drawing_as_envelope(emd, drawing, curves_mask);
      break;
    case MOD_GREASE_PENCIL_ENVELOPE_SEGMENTS:
      create_envelope_strokes(info, drawing, curves_mask, true);
      break;
    case MOD_GREASE_PENCIL_ENVELOPE_FILLS:
      create_envelope_strokes(info, drawing, curves_mask, false);
      break;
  }
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  using bke::greasepencil::Drawing;

  auto *emd = reinterpret_cast<GreasePencilEnvelopeModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, emd->influence, mask_memory);

  const Vector<Drawing *> drawings = modifier::greasepencil::get_drawings_for_write(
      grease_pencil, layer_mask, frame);
  threading::parallel_for_each(drawings,
                               [&](Drawing *drawing) { modify_drawing(*emd, *ctx, *drawing); });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);
  const GreasePencilEnvelopeModifierMode mode = RNA_enum_get<GreasePencilEnvelopeModifierMode>(
      ptr, "mode");

  layout.use_property_split_set(true);

  layout.prop(ptr, "mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "spread", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "thickness", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  switch (mode) {
    case MOD_GREASE_PENCIL_ENVELOPE_DEFORM:
      break;
    case MOD_GREASE_PENCIL_ENVELOPE_FILLS:
    case MOD_GREASE_PENCIL_ENVELOPE_SEGMENTS:
      layout.prop(ptr, "strength", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      layout.prop(ptr, "mat_nr", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      layout.prop(ptr, "skip", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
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
  modifier_panel_register(region_type, eModifierType_GreasePencilEnvelope, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *emd = reinterpret_cast<const GreasePencilEnvelopeModifierData *>(md);

  writer->write_struct(emd);
  modifier::greasepencil::write_influence_data(writer, &emd->influence);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *emd = reinterpret_cast<GreasePencilEnvelopeModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &emd->influence);
}

ModifierTypeInfo modifierType_GreasePencilEnvelope = {
    /*idname*/ "GreasePencilEnvelope",
    /*name*/ N_("Envelope"),
    /*struct_name*/ "GreasePencilEnvelopeModifierData",
    /*struct_size*/ sizeof(GreasePencilEnvelopeModifierData),
    /*srna*/ &RNA_GreasePencilEnvelopeModifier,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_ENVELOPE,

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
