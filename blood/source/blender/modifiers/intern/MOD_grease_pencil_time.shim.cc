/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_time.blood`. */

#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_span.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"

#include "DNA_modifier_types.h"
#include "DNA_scene_types.h"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_instances.hh"
#include "BKE_modifier.hh"
#include "BKE_screen.hh"

#include "BLO_read_write.hh"

#include "DEG_depsgraph_query.hh"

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

#include "mod_grease_pencil.hh"

namespace blender {

static ModifierData *new_data()
{
  GreasePencilTimeModifierData *tmd = MEM_new<GreasePencilTimeModifierData>(__func__);

  modifier::greasepencil::init_influence_data(&tmd->influence, false);

  GreasePencilTimeModifierSegment *segment = MEM_new<GreasePencilTimeModifierSegment>(__func__);
  STRNCPY_UTF8(segment->name, DATA_("Segment"));
  tmd->segments_array = segment;
  tmd->segments_num = 1;
  return &tmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flag)
{
  const auto *tmd = reinterpret_cast<const GreasePencilTimeModifierData *>(md);
  GreasePencilTimeModifierData *tmmd = MEM_new<GreasePencilTimeModifierData>(__func__, *tmd);
  modifier::greasepencil::copy_influence_data(&tmd->influence, &tmmd->influence, flag);

  tmmd->segments_array = static_cast<GreasePencilTimeModifierSegment *>(
      MEM_dupalloc(tmd->segments_array));
  return &tmmd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *tmd = reinterpret_cast<GreasePencilTimeModifierData *>(md);
  modifier::greasepencil::free_influence_data(&tmd->influence);

  MEM_SAFE_DELETE(tmd->segments_array);
  MEM_delete(tmd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *tmd = reinterpret_cast<GreasePencilTimeModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&tmd->influence, ob, walk, user_data);
}

struct FrameMaps {
  const Map<int, GreasePencilFrame> &src;
  Span<int> sorted_keys;
  Map<int, GreasePencilFrame> &dst;
};

static void insert_frame(const uint64_t maps, const int scene_frame, const uint64_t index)
{
  const FrameMaps &m = *reinterpret_cast<const FrameMaps *>(maps);
  m.dst.add_overwrite(scene_frame, m.src.lookup(m.sorted_keys[index]));
}

static void fill_scene_timeline(const GreasePencilTimeModifierData &tmd,
                                const Scene &eval_scene,
                                const Map<int, GreasePencilFrame> &frames,
                                const Span<int> sorted_keys,
                                const int scene_start,
                                const int scene_end,
                                Map<int, GreasePencilFrame> &dst_frames)
{
  const bool use_custom_range = tmd.flag & MOD_GREASE_PENCIL_TIME_CUSTOM_RANGE;
  const FrameMaps maps = {frames, sorted_keys, dst_frames};

  blender_mod_grease_pencil_time_Settings settings = {};
  settings.mode = tmd.mode;
  settings.offset = tmd.offset;
  settings.scale = tmd.frame_scale;
  settings.loops = (tmd.flag & MOD_GREASE_PENCIL_TIME_KEEP_LOOP) != 0;
  settings.start = use_custom_range ? tmd.sfra : eval_scene.r.sfra;
  settings.end = use_custom_range ? tmd.efra : eval_scene.r.efra;
  settings.scene_start = eval_scene.r.sfra;
  settings.scene_end = eval_scene.r.efra;
  settings.insert = uint64_t(insert_frame);
  settings.map = uint64_t(&maps);

  Array<blender_mod_grease_pencil_time_Segment> segments(
      tmd.segments().size(), blender_mod_grease_pencil_time_Segment{});
  for (const int i : segments.index_range()) {
    const GreasePencilTimeModifierSegment &src = tmd.segments()[i];
    segments[i] = {src.segment_start, src.segment_end, src.segment_mode, src.segment_repeat};
  }
  bld_gp_time_fill(
      &settings, BLOOD_SPAN(segments), BLOOD_SPAN(sorted_keys), scene_start, scene_end);
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  using bke::greasepencil::Drawing;
  using bke::greasepencil::Layer;

  auto *tmd = reinterpret_cast<GreasePencilTimeModifierData *>(md);
  const Scene *scene = DEG_get_evaluated_scene(ctx->depsgraph);
  /* Just include the current frame for now. The method can be applied to arbitrary ranges. */
  const int dst_frame = scene->r.cfra;

  if (!geometry_set->has_grease_pencil()) {
    return;
  }
  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, tmd->influence, mask_memory);

  const Span<Layer *> layers_for_write = grease_pencil.layers_for_write();
  layer_mask.foreach_index([&](const int64_t layer_i) {
    Layer &layer = *layers_for_write[layer_i];
    const Span<int> sorted_keys = layer.sorted_keys();
    const Map<int, GreasePencilFrame> &src_frames = layer.frames();

    Map<int, GreasePencilFrame> new_frames;
    fill_scene_timeline(
        *tmd, *scene, src_frames, sorted_keys, dst_frame, dst_frame, new_frames);
    layer.frames_for_write() = std::move(new_frames);
    layer.tag_frames_map_keys_changed();
  });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);
  auto *tmd = static_cast<GreasePencilTimeModifierData *>(ptr->data);
  const auto mode = RNA_enum_get<GreasePencilTimeModifierMode>(ptr, "mode");
  const bool use_fixed_offset = (mode == MOD_GREASE_PENCIL_TIME_MODE_FIX);
  const bool use_custom_range = !ELEM(
      mode, MOD_GREASE_PENCIL_TIME_MODE_FIX, MOD_GREASE_PENCIL_TIME_MODE_CHAIN);
  ui::Layout *row, *col;

  layout.use_property_split_set(true);

  layout.prop(ptr, "mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  col = &layout.column(false);

  const char *text = use_fixed_offset ? IFACE_("Frame") : IFACE_("Frame Offset");
  col->prop(ptr, "offset", UI_ITEM_NONE, text, ICON_NONE);

  row = &col->row(false);
  row->active_set(!use_fixed_offset);
  row->prop(ptr, "frame_scale", UI_ITEM_NONE, IFACE_("Scale"), ICON_NONE);

  row = &layout.row(false);
  row->active_set(!use_fixed_offset);
  row->prop(ptr, "use_keep_loop", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  if (mode == MOD_GREASE_PENCIL_TIME_MODE_CHAIN) {
    row = &layout.row(false);
    row->use_property_split_set(false);

    ui::template_uilist(row,
                        const_cast<bContext *>(C),
                        "MOD_UL_grease_pencil_time_modifier_segments",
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

    col = &row->column(false);

    ui::Layout *sub = &col->column(true);
    sub->op("OBJECT_OT_grease_pencil_time_modifier_segment_add", "", ICON_ADD);
    sub->op("OBJECT_OT_grease_pencil_time_modifier_segment_remove", "", ICON_REMOVE);
    col->separator();
    sub = &col->column(true);
    PointerRNA op_ptr = layout.op(
        "OBJECT_OT_grease_pencil_time_modifier_segment_move", "", ICON_TRIA_UP);
    RNA_enum_set(&op_ptr, "type", /* ed::object::DashSegmentMoveDirection::Up */ -1);
    op_ptr = layout.op("OBJECT_OT_grease_pencil_time_modifier_segment_move", "", ICON_TRIA_DOWN);
    RNA_enum_set(&op_ptr, "type", /* ed::object::DashSegmentMoveDirection::Down */ 1);

    if (tmd->segments().index_range().contains(tmd->segment_active_index)) {
      PointerRNA segment_ptr = RNA_pointer_create_discrete(
          ptr->owner_id,
          RNA_GreasePencilTimeModifierSegment,
          &tmd->segments()[tmd->segment_active_index]);

      sub = &layout.column(true);
      sub->prop(&segment_ptr, "segment_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      sub = &layout.column(true);
      sub->prop(&segment_ptr, "segment_start", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      sub->prop(&segment_ptr, "segment_end", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      sub->prop(&segment_ptr, "segment_repeat", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    }
  }

  ui::PanelLayout custom_range_panel_layout = layout.panel_prop(C, ptr, "open_custom_range_panel");
  if (ui::Layout *header = custom_range_panel_layout.header) {
    header->use_property_split_set(false);
    header->active_set(use_custom_range);
    header->prop(ptr, "use_custom_frame_range", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  if (ui::Layout *body = custom_range_panel_layout.body) {
    body->use_property_split_set(true);
    body->active_set(use_custom_range && RNA_boolean_get(ptr, "use_custom_frame_range"));

    col = &body->column(true);
    col->prop(ptr, "frame_start", UI_ITEM_NONE, IFACE_("Frame Start"), ICON_NONE);
    col->prop(ptr, "frame_end", UI_ITEM_NONE, IFACE_("End"), ICON_NONE);
  }

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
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
  modifier_panel_register(region_type, eModifierType_GreasePencilTime, panel_draw);

  uiListType *list_type = MEM_new_zeroed<uiListType>("Grease Pencil Time modifier segments");
  STRNCPY_UTF8(list_type->idname, "MOD_UL_grease_pencil_time_modifier_segments");
  list_type->draw_item = segment_list_item_draw;
  WM_uilisttype_add(list_type);
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *tmd = reinterpret_cast<const GreasePencilTimeModifierData *>(md);

  writer->write_struct(tmd);
  modifier::greasepencil::write_influence_data(writer, &tmd->influence);

  writer->write_struct_array(tmd->segments_num, tmd->segments_array);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *tmd = reinterpret_cast<GreasePencilTimeModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &tmd->influence);

  BLO_read_array_and_validate_size(reader, &tmd->segments_array, &tmd->segments_num);
}

ModifierTypeInfo modifierType_GreasePencilTime = {
    /*idname*/ "GreasePencilTime",
    /*name*/ N_("TimeOffset"),
    /*struct_name*/ "GreasePencilTimeModifierData",
    /*struct_size*/ sizeof(GreasePencilTimeModifierData),
    /*srna*/ &RNA_GreasePencilTimeModifier,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/ eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_SupportsEditmode |
        eModifierTypeFlag_EnableInEditmode | eModifierTypeFlag_SupportsMapping,
    /*icon*/ ICON_MOD_TIME,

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

Span<GreasePencilTimeModifierSegment> GreasePencilTimeModifierData::segments() const
{
  return {this->segments_array, this->segments_num};
}

MutableSpan<GreasePencilTimeModifierSegment> GreasePencilTimeModifierData::segments()
{
  return {this->segments_array, this->segments_num};
}

}  // namespace blender
