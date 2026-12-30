/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_mask.blood`: settings, UI and registration. */

#include "BLI_math_base_c.hh"
#include "BLI_math_matrix.hh"

#include "BLT_translation.hh"

#include "DNA_scene_types.h"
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

static void maskmodifier_apply(ModifierApplyContext &context, StripModifierData *smd)
{
  PRF_scope_with_name("SeqModMask", ProfileCategory::Draw);
  ImBuf *mask = modifier_render_mask_input(context, *smd);
  if (mask != nullptr && (mask->byte_data() != nullptr || mask->float_data() != nullptr)) {
    ensure_ibuf_is_sequencer_space(context.render_data.scene, context.result.image, false);

    apply_blood_modifier(
        context.result.image, mask, context.transform, [&](const BloodRows &rows) {
          bld_seq_mask_apply(BLOOD_ROWS_ARGS(rows));
        });

    /* Image has gained transparency. */
    context.result.image->color_mode = ImColorMode::RGBA;
  }

  if (mask != nullptr) {
    IMB_freeImBuf(mask);
  }
}

static void maskmodifier_panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = ui::panel_custom_data_get(panel);

  draw_mask_input_type_settings(C, layout, ptr);
}

static void maskmodifier_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eSeqModifierType_Mask, maskmodifier_panel_draw);
}

StripModifierTypeInfo seqModifierType_Mask = {
    /*idname*/ "Mask",
    /*name*/ CTX_N_(BLT_I18NCONTEXT_ID_SEQUENCE, "Mask"),
    /*struct_name*/ "SequencerMaskModifierData",
    /*struct_size*/ sizeof(SequencerMaskModifierData),
    /*new_data*/ modifier_new_data_default<SequencerMaskModifierData>,
    /*free_data*/ nullptr,
    /*copy_data*/ modifier_copy_data_default<SequencerMaskModifierData>,
    /*apply*/ maskmodifier_apply,
    /*panel_register*/ maskmodifier_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
};

};  // namespace blender::seq
