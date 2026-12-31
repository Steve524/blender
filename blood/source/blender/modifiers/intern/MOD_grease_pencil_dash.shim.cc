/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_dash.blood`. */

#include "BLI_array_utils.hh"
#include "BLI_index_range.hh"
#include "BLI_span.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"

#include "DNA_modifier_types.h"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_instances.hh"
#include "BKE_modifier.hh"
#include "BKE_screen.hh"

#include "BLO_read_write.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLT_translation.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_grease_pencil_util.hh"
#include "MOD_ui_common.hh"

#include "GEO_join_geometries.hh"

#include "mod_grease_pencil.hh"

namespace blender {

static ModifierData *new_data()
{
  GreasePencilDashModifierData *dmd = MEM_new<GreasePencilDashModifierData>(__func__);

  modifier::greasepencil::init_influence_data(&dmd->influence, false);

  GreasePencilDashModifierSegment *ds = MEM_new<GreasePencilDashModifierSegment>(__func__);
  STRNCPY_UTF8(ds->name, DATA_("Segment"));
  dmd->segments_array = ds;
  dmd->segments_num = 1;
  return &dmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *dmd = reinterpret_cast<const GreasePencilDashModifierData *>(md);
  GreasePencilDashModifierData *tmmd = MEM_new<GreasePencilDashModifierData>(__func__, *dmd);
  modifier::greasepencil::copy_influence_data(&dmd->influence, &tmmd->influence, flag);

  tmmd->segments_array = static_cast<GreasePencilDashModifierSegment *>(
      MEM_dupalloc(dmd->segments_array));
  return &tmmd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *dmd = reinterpret_cast<GreasePencilDashModifierData *>(md);
  modifier::greasepencil::free_influence_data(&dmd->influence);

  MEM_SAFE_DELETE(dmd->segments_array);
  MEM_delete(dmd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *dmd = reinterpret_cast<GreasePencilDashModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&dmd->influence, ob, walk, user_data);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  const auto *dmd = reinterpret_cast<GreasePencilDashModifierData *>(md);
  /* Enable if at least one segment has non-zero length. */
  for (const GreasePencilDashModifierSegment &dash_segment : dmd->segments()) {
    if (dash_segment.dash + dash_segment.gap - 1 > 0) {
      return false;
    }
  }
  return true;
}

/* Combined segment info used by all strokes. */
struct PatternInfo {
  blender_mod_grease_pencil_dash_Pattern pattern = {};
  Array<blender_mod_grease_pencil_dash_Segment> segments;
};

static PatternInfo get_pattern_info(const GreasePencilDashModifierData &dmd)
{
  PatternInfo info;
  info.segments = Array<blender_mod_grease_pencil_dash_Segment>(
      dmd.segments().size(), blender_mod_grease_pencil_dash_Segment{});
  for (const int i : dmd.segments().index_range()) {
    const GreasePencilDashModifierSegment &src = dmd.segments()[i];
    blender_mod_grease_pencil_dash_Segment &segment = info.segments[i];
    segment.dash = src.dash;
    segment.gap = src.gap;
    segment.material = src.mat_nr;
    segment.radius = src.radius;
    segment.opacity = src.opacity;
    segment.cyclic = (src.flag & MOD_GREASE_PENCIL_DASH_USE_CYCLIC) != 0;
  }
  info.pattern = bld_gp_dash_pattern(dmd.dash_offset, BLOOD_SPAN(info.segments));
  return info;
}

static bke::CurvesGeometry create_dashes(const PatternInfo &pattern_info,
                                         const bke::CurvesGeometry &src_curves,
                                         const IndexMask &curves_mask)
{
  const bke::AttributeAccessor src_attributes = src_curves.attributes();
  const Array<bool> src_cyclic = blood_values(src_curves.cyclic());
  const Array<int> src_material = blood_values(
      *src_attributes.lookup_or_default("material_index", bke::AttrDomain::Curve, 0));
  const Array<float> src_radius = blood_values(
      *src_attributes.lookup_or_default<float>("radius", bke::AttrDomain::Point, 0.01f));
  const Array<float> src_opacity = blood_values(
      *src_attributes.lookup_or_default<float>("opacity", bke::AttrDomain::Point, 1.0f));
  const Array<int> src_fill_ids = blood_values(
      *src_attributes.lookup_or_default<int>("fill_id", bke::AttrDomain::Curve, 0));

  Array<int> strokes(curves_mask.size());
  curves_mask.to_indices(strokes.as_mutable_span());
  const blender_mod_grease_pencil_dash_Size size = bld_gp_dash_count(
      &pattern_info.pattern,
      BLOOD_SPAN(pattern_info.segments),
      BLOOD_SPAN(src_curves.offsets()),
      BLOOD_SPAN(strokes),
      BLOOD_SPAN(src_cyclic));
  const int dst_point_num = size.points;
  const int dst_curve_num = size.curves;

  bke::CurvesGeometry dst_curves(dst_point_num, dst_curve_num);
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  bke::SpanAttributeWriter<bool> dst_cyclic = dst_attributes.ensure_for_write_span<bool>(
      "cyclic", bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<int> dst_fill_ids = dst_attributes.ensure_for_write_span<int>(
      "fill_id", bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<int> dst_material = dst_attributes.ensure_for_write_span<int>(
      "material_index", bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<float> dst_radius = dst_attributes.ensure_for_write_span<float>(
      "radius", bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> dst_opacity = dst_attributes.ensure_for_write_span<float>(
      "opacity", bke::AttrDomain::Point);
  /* Map each destination point and curve to its source. */
  Array<int> src_point_indices(dst_point_num, 0);
  Array<int> src_curve_indices(dst_curve_num, 0);

  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  bld_gp_dash_build(&pattern_info.pattern,
                    BLOOD_SPAN(pattern_info.segments),
                    BLOOD_SPAN(src_curves.offsets()),
                    BLOOD_SPAN(strokes),
                    BLOOD_SPAN(src_cyclic),
                    BLOOD_SPAN(src_material),
                    BLOOD_SPAN(src_fill_ids),
                    BLOOD_SPAN(src_radius),
                    BLOOD_SPAN(src_opacity),
                    BLOOD_SPAN(dst_offsets),
                    BLOOD_SPAN(dst_cyclic.span),
                    BLOOD_SPAN(dst_material.span),
                    BLOOD_SPAN(dst_fill_ids.span),
                    BLOOD_SPAN(dst_radius.span),
                    BLOOD_SPAN(dst_opacity.span),
                    BLOOD_SPAN(src_curve_indices),
                    BLOOD_SPAN(src_point_indices));

  bke::gather_attributes(src_attributes,
                         bke::AttrDomain::Point,
                         bke::AttrDomain::Point,
                         bke::attribute_filter_from_skip_ref({"radius", "opacity"}),
                         src_point_indices,
                         dst_attributes);
  bke::gather_attributes(
      src_attributes,
      bke::AttrDomain::Curve,
      bke::AttrDomain::Curve,
      bke::attribute_filter_from_skip_ref({"cyclic", "material_index", "fill_id"}),
      src_curve_indices,
      dst_attributes);

  dst_cyclic.finish();
  dst_material.finish();
  dst_radius.finish();
  dst_opacity.finish();
  dst_fill_ids.finish();
  dst_curves.update_curve_types();

  return dst_curves;
}

static void modify_drawing(const GreasePencilDashModifierData &dmd,
                           const ModifierEvalContext &ctx,
                           const PatternInfo &pattern_info,
                           bke::greasepencil::Drawing &drawing)
{
  modifier::greasepencil::ensure_no_bezier_curves(drawing);
  const bke::CurvesGeometry &src_curves = drawing.strokes();
  if (src_curves.curve_num == 0) {
    return;
  }
  /* Selected source curves. */
  IndexMaskMemory curve_mask_memory;
  const IndexMask curves_mask = modifier::greasepencil::get_filtered_stroke_mask(
      ctx.object, src_curves, dmd.influence, curve_mask_memory);
  const IndexMask unselected_mask = curves_mask.complement(src_curves.curves_range(),
                                                           curve_mask_memory);
  bke::CurvesGeometry unselected_curves = bke::curves_copy_curve_selection(
      src_curves, unselected_mask, {});

  bke::CurvesGeometry dashed_curves = create_dashes(pattern_info, src_curves, curves_mask);

  Curves *masked_curves_id = bke::curves_new_nomain(dashed_curves);
  Curves *unselected_curves_id = bke::curves_new_nomain(unselected_curves);
  bke::GeometrySet masked_geo = bke::GeometrySet::from_curves(masked_curves_id);
  bke::GeometrySet unselected_geo = bke::GeometrySet::from_curves(unselected_curves_id);
  bke::GeometrySet joined_geo = geometry::join_geometries({unselected_geo, masked_geo}, {});

  if (!joined_geo.has_curves()) {
    drawing.strokes_for_write() = {};
  }
  else {
    drawing.strokes_for_write() = std::move(joined_geo.get_curves_for_write()->geometry.wrap());
  }
  drawing.tag_topology_changed();
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  using bke::greasepencil::Drawing;

  auto *dmd = reinterpret_cast<GreasePencilDashModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int frame = grease_pencil.runtime->eval_frame;

  const PatternInfo pattern_info = get_pattern_info(*dmd);

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, dmd->influence, mask_memory);

  const Vector<Drawing *> drawings = modifier::greasepencil::get_drawings_for_write(
      grease_pencil, layer_mask, frame);
  threading::parallel_for_each(
      drawings, [&](Drawing *drawing) { modify_drawing(*dmd, *ctx, pattern_info, *drawing); });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);
  auto *dmd = static_cast<GreasePencilDashModifierData *>(ptr->data);

  layout.use_property_split_set(true);

  layout.prop(ptr, "dash_offset", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout &row = layout.row(false);
  row.use_property_split_set(false);

  template_uilist(&row,
                  const_cast<bContext *>(C),
                  "MOD_UL_grease_pencil_dash_modifier_segments",
                  "",
                  ptr,
                  "segments",
                  ptr,
                  "segment_active_index",
                  nullptr,
                  3,
                  10,
                  0,
                  ui::TEMPLATE_LIST_FLAG_NONE);

  ui::Layout &col = row.column(false);
  ui::Layout *sub = &col.column(true);
  sub->op("OBJECT_OT_grease_pencil_dash_modifier_segment_add", "", ICON_ADD);
  sub->op("OBJECT_OT_grease_pencil_dash_modifier_segment_remove", "", ICON_REMOVE);
  col.separator();
  sub = &col.column(true);
  PointerRNA op_ptr = sub->op(
      "OBJECT_OT_grease_pencil_dash_modifier_segment_move", "", ICON_TRIA_UP);
  RNA_enum_set(&op_ptr, "type", /* ed::object::DashSegmentMoveDirection::Up */ -1);
  op_ptr = sub->op("OBJECT_OT_grease_pencil_dash_modifier_segment_move", "", ICON_TRIA_DOWN);
  RNA_enum_set(&op_ptr, "type", /* ed::object::DashSegmentMoveDirection::Down */ 1);

  if (dmd->segment_active_index >= 0 && dmd->segment_active_index < dmd->segments_num) {
    PointerRNA ds_ptr = RNA_pointer_create_discrete(ptr->owner_id,
                                                    RNA_GreasePencilDashModifierSegment,
                                                    &dmd->segments()[dmd->segment_active_index]);

    sub = &layout.column(true);
    sub->prop(&ds_ptr, "dash", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    sub->prop(&ds_ptr, "gap", UI_ITEM_NONE, std::nullopt, ICON_NONE);

    sub = &layout.column(false);
    sub->prop(&ds_ptr, "radius", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    sub->prop(&ds_ptr, "opacity", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    sub->prop(&ds_ptr, "material_index", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    sub->prop(&ds_ptr, "use_cyclic", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_material_filter_settings(C, *influence_panel, ptr);
  }

  modifier_error_message_draw(layout, ptr);
}

static void segment_list_item_draw(uiList * /*ui_list*/,
                                   const bContext * /*C*/,
                                   ui::Layout &layout,
                                   PointerRNA * /*idataptr*/,
                                   PointerRNA *itemptr,
                                   int /*icon*/,
                                   PointerRNA * /*active_dataptr*/,
                                   const char * /*active_propname*/,
                                   int /*index*/,
                                   int /*flt_flag*/)
{
  ui::Layout &row = layout.row(true);
  row.prop(itemptr, "name", ui::ITEM_R_NO_BG, "", ICON_NONE);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_GreasePencilDash, panel_draw);

  uiListType *list_type = MEM_new_zeroed<uiListType>("Grease Pencil Dash modifier segments");
  STRNCPY(list_type->idname, "MOD_UL_grease_pencil_dash_modifier_segments");
  list_type->draw_item = segment_list_item_draw;
  WM_uilisttype_add(list_type);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *dmd = reinterpret_cast<const GreasePencilDashModifierData *>(md);

  writer->write_struct(dmd);
  modifier::greasepencil::write_influence_data(writer, &dmd->influence);

  writer->write_struct_array(dmd->segments_num, dmd->segments_array);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *dmd = reinterpret_cast<GreasePencilDashModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &dmd->influence);

  BLO_read_array_and_validate_size(reader, &dmd->segments_array, &dmd->segments_num);
}

ModifierTypeInfo modifierType_GreasePencilDash = {
    /*idname*/ "GreasePencilDash",
    /*name*/ N_("Dot Dash"),
    /*struct_name*/ "GreasePencilDashModifierData",
    /*struct_size*/ sizeof(GreasePencilDashModifierData),
    /*srna*/ &RNA_GreasePencilDashModifierData,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_DASH,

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

Span<GreasePencilDashModifierSegment> GreasePencilDashModifierData::segments() const
{
  return {this->segments_array, this->segments_num};
}

MutableSpan<GreasePencilDashModifierSegment> GreasePencilDashModifierData::segments()
{
  return {this->segments_array, this->segments_num};
}

}  // namespace blender
