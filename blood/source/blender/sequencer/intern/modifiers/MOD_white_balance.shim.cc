/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_white_balance.blood`: settings, UI and registration. */

#include "BLT_translation.hh"

#include "DNA_sequence_types.h"

#include "PRF_profile.hh"

#include "SEQ_modifier.hh"
#include "SEQ_render.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"

#include "modifier.hh"
#include "render.hh"

#include "modifier_pixels.hh"

namespace blender::seq {

static void whiteBalance_apply(ModifierApplyContext &context, StripModifierData *smd)
{
  PRF_scope_with_name("SeqModWhiteBalance", ProfileCategory::Draw);
  ensure_ibuf_is_sequencer_space(context.render_data.scene, context.result.image, false);
  ImBuf *mask = modifier_render_mask_input(context, *smd);

  const WhiteBalanceModifierData *data = reinterpret_cast<const WhiteBalanceModifierData *>(smd);

  apply_blood_modifier(context.result.image, mask, context.transform, [&](const BloodRows &rows) {
    bld_seq_white_balance_apply(data->white_value, 3, BLOOD_ROWS_ARGS(rows));
  });
  if (mask != nullptr) {
    IMB_freeImBuf(mask);
  }
}

static void whiteBalance_panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = ui::panel_custom_data_get(panel);

  layout.use_property_split_set(true);

  layout.prop(ptr, "white_value", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  if (ui::Layout *mask_input_layout = layout.panel_prop(
          C, ptr, "open_mask_input_panel", IFACE_("Mask Input")))
  {
    draw_mask_input_type_settings(C, *mask_input_layout, ptr);
  }
}

static void whiteBalance_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eSeqModifierType_WhiteBalance, whiteBalance_panel_draw);
}

StripModifierTypeInfo seqModifierType_WhiteBalance = {
    /*idname*/ "WhiteBalance",
    /*name*/ CTX_N_(BLT_I18NCONTEXT_ID_SEQUENCE, "White Balance"),
    /*struct_name*/ "WhiteBalanceModifierData",
    /*struct_size*/ sizeof(WhiteBalanceModifierData),
    /*new_data*/ modifier_new_data_default<WhiteBalanceModifierData>,
    /*free_data*/ nullptr,
    /*copy_data*/ modifier_copy_data_default<WhiteBalanceModifierData>,
    /*apply*/ whiteBalance_apply,
    /*panel_register*/ whiteBalance_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
};

};  // namespace blender::seq
