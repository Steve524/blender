/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_color_balance.blood`: settings, UI and registration. */

#include "BLI_math_base_c.hh"

#include "BLT_translation.hh"

#include "DNA_sequence_types.h"

#include "PRF_profile.hh"

#include "SEQ_modifier.hh"
#include "SEQ_render.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"

#include "RNA_access.hh"

#include "modifier.hh"
#include "render.hh"

#include "modifier_pixels.hh"

namespace blender::seq {

/** Values per channel in the tables for byte images. */
static constexpr int CB_TABLE_SIZE = 1024;

static void colorBalance_apply(ModifierApplyContext &context, StripModifierData *smd)
{
  PRF_scope_with_name("SeqModColorBalance", ProfileCategory::Draw);
  ensure_ibuf_is_sequencer_space(context.render_data.scene, context.result.image, false);
  ImBuf *mask = modifier_render_mask_input(context, *smd);

  const ColorBalanceModifierData *cbmd = reinterpret_cast<const ColorBalanceModifierData *>(smd);

  const StripColorBalance &data = cbmd->color_balance;
  const bool is_lgg = data.method == SEQ_COLOR_BALANCE_METHOD_LIFTGAMMAGAIN;
  const bool is_byte = context.result.image && context.result.image->byte_data();
  blender_seq_color_balance_Balance balance = {};
  Array<float> tables(is_byte ? 3 * CB_TABLE_SIZE : 0, 0.0f);
  bld_seq_color_balance_prepare(is_lgg,
                                data.flag,
                                is_lgg ? data.lift : data.slope,
                                3,
                                is_lgg ? data.gain : data.offset,
                                3,
                                is_lgg ? data.gamma : data.power,
                                3,
                                cbmd->color_multiply,
                                &balance,
                                tables.data(),
                                tables.size());
  apply_blood_modifier(context.result.image, mask, context.transform, [&](const BloodRows &rows) {
    bld_seq_color_balance_apply(&balance, tables.data(), tables.size(), BLOOD_ROWS_ARGS(rows));
  });
  if (mask != nullptr) {
    IMB_freeImBuf(mask);
  }
}

static void colorBalance_panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = ui::panel_custom_data_get(panel);

  PointerRNA color_balance = RNA_pointer_get(ptr, "color_balance");
  const int correction_method = RNA_enum_get(&color_balance, "correction_method");

  layout.use_property_split_set(true);

  layout.prop(ptr, "color_multiply", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(&color_balance, "correction_method", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout &flow = layout.grid_flow(true, 0, true, false, false);
  flow.use_property_split_set(false);
  if (correction_method == SEQ_COLOR_BALANCE_METHOD_LIFTGAMMAGAIN) {
    /* Split into separate scopes to be able to reuse "split" and "col" variable names. */
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Lift"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "lift", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_lift", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "lift", true, false, false, true);
      col.separator();
    }
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Gamma"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "gamma", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_gamma", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "gamma", true, false, true, true);
      col.separator();
    }
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Gain"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "gain", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_gain", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "gain", true, false, true, true);
    }
  }
  else if (correction_method == SEQ_COLOR_BALANCE_METHOD_SLOPEOFFSETPOWER) {
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Offset"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "offset", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_offset", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "offset", true, false, false, true);
      col.separator();
    }
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Power"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "power", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_power", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "power", true, false, false, true);
      col.separator();
    }
    {
      ui::Layout &split = flow.column(false).split(0.35f, false);
      ui::Layout &col = split.column(true);
      col.label(IFACE_("Slope"), ICON_NONE);
      col.separator();
      col.separator();
      col.prop(&color_balance, "slope", UI_ITEM_NONE, "", ICON_NONE);
      col.prop(
          &color_balance, "invert_slope", UI_ITEM_NONE, IFACE_("Invert"), ICON_ARROW_LEFTRIGHT);
      template_color_picker(&split, &color_balance, "slope", true, false, false, true);
    }
  }
  else {
    BLI_assert_unreachable();
  }

  if (ui::Layout *mask_input_layout = layout.panel_prop(
          C, ptr, "open_mask_input_panel", IFACE_("Mask Input")))
  {
    draw_mask_input_type_settings(C, *mask_input_layout, ptr);
  }
}

static void colorBalance_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eSeqModifierType_ColorBalance, colorBalance_panel_draw);
}

StripModifierTypeInfo seqModifierType_ColorBalance = {
    /*idname*/ "ColorBalance",
    /*name*/ CTX_N_(BLT_I18NCONTEXT_ID_SEQUENCE, "Color Balance"),
    /*struct_name*/ "ColorBalanceModifierData",
    /*struct_size*/ sizeof(ColorBalanceModifierData),
    /*new_data*/ modifier_new_data_default<ColorBalanceModifierData>,
    /*free_data*/ nullptr,
    /*copy_data*/ modifier_copy_data_default<ColorBalanceModifierData>,
    /*apply*/ colorBalance_apply,
    /*panel_register*/ colorBalance_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
};

};  // namespace blender::seq
