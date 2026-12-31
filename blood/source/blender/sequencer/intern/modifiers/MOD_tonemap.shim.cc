/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_tonemap.blood`: color spaces, settings, UI and registration. */

#include "BLI_array.hh"

#include "BLT_translation.hh"

#include "DNA_sequence_types.h"

#include "IMB_colormanagement.hh"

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

using Luminance = blender_seq_tonemap_Luminance;

/** Convert a chunk of byte image pixels to scene linear space, into a destination array. */
static void pixels_to_scene_linear_byte(const ImBuf *ibuf, const IndexRange pixels, float4 *dst)
{
  bld_seq_tonemap_from_bytes(blood_pixels(ibuf->byte_data() + pixels.first() * 4),
                             pixels.size(),
                             blood_pixels(&dst->x),
                             pixels.size());
  IMB_colormanagement_colorspace_to_scene_linear(
      &dst->x, int(pixels.size()), 1, 4, ibuf->byte_buffer.colorspace, false);
}

static Luminance tonemap_calc_input_luminance(ImBuf *ibuf)
{
  float *float_data = ibuf->float_data_for_write();
  const float3 luma = colorspace::luma_coefficients;
  Luminance lum = {};
  lum.least = FLT_MAX;
  lum.most = -FLT_MAX;
  if (ibuf->x <= 0) {
    return lum;
  }
  lum = threading::parallel_reduce(
      IndexRange(ibuf->y),
      32,
      lum,
      /* Calculate luminance for a chunk. */
      [&](const IndexRange y_range, const Luminance &init) {
        Luminance lum = init;
        const IndexRange pixels(y_range.first() * ibuf->x, y_range.size() * ibuf->x);
        /* For float images, convert to scene-linear in place. The rest
         * of tone-mapper can then continue with scene-linear values. */
        if (float_data != nullptr) {
          float *chunk = float_data + pixels.first() * 4;
          IMB_colormanagement_colorspace_to_scene_linear(
              chunk, int(pixels.size()), 1, 4, ibuf->float_buffer.colorspace, false);
          bld_seq_tonemap_measure(blood_pixels(chunk), pixels.size(), luma, 3, &lum);
        }
        else {
          Array<float4> scene_linear(pixels.size());
          pixels_to_scene_linear_byte(ibuf, pixels, scene_linear.data());
          bld_seq_tonemap_measure(
              blood_pixels(&scene_linear.data()->x), pixels.size(), luma, 3, &lum);
        }
        return lum;
      },
      /* Reduce luminance results. */
      [&](const Luminance &a, const Luminance &b) {
        Luminance res = {};
        res.count = a.count + b.count;
        res.sum = a.sum + b.sum;
        for (int i = 0; i < 3; i++) {
          res.color_sum[i] = a.color_sum[i] + b.color_sum[i];
        }
        res.log_sum = a.log_sum + b.log_sum;
        res.least = math::min(a.least, b.least);
        res.most = math::max(a.most, b.most);
        return res;
      });
  return lum;
}

static void tonemapmodifier_apply(ModifierApplyContext &context, StripModifierData *smd)
{
  PRF_scope_with_name("SeqModTonemap", ProfileCategory::Draw);
  ensure_ibuf_is_sequencer_space(context.render_data.scene, context.result.image, false);
  ImBuf *mask = modifier_render_mask_input(context, *smd);

  const SequencerTonemapModifierData *tmmd =
      reinterpret_cast<const SequencerTonemapModifierData *>(smd);

  ImBuf *ibuf = context.result.image;
  const Luminance lum = tonemap_calc_input_luminance(ibuf);
  if (lum.count == 0) {
    return; /* Strip is zero size or off-screen. */
  }

  blender_seq_tonemap_Options options = {};
  options.is_photoreceptor = tmmd->type == SEQ_TONEMAP_RD_PHOTORECEPTOR;
  copy_v3_v3(options.luma, colorspace::luma_coefficients);
  options.average = lum.sum / lum.count;
  for (int i = 0; i < 3; i++) {
    options.average_color[i] = lum.color_sum[i] / lum.count;
  }
  float maxl = log(double(lum.most) + 1e-5f);
  float minl = log(double(lum.least) + 1e-5f);
  float avl = lum.log_sum / lum.count;
  options.auto_key = (maxl > minl) ? ((maxl - avl) / (maxl - minl)) : 1.0f;
  float al = exp(double(avl));
  options.scale = (al == 0.0f) ? 0.0f : (tmmd->key / al);
  options.inverse_gamma = (tmmd->gamma == 0.0f) ? 1.0f : (1.0f / tmmd->gamma);
  options.offset = tmmd->offset;
  options.intensity = tmmd->intensity;
  options.contrast = tmmd->contrast;
  options.adaptation = tmmd->adaptation;
  options.correction = tmmd->correction;

  apply_blood_modifier(ibuf, mask, context.transform, [&](const BloodRows &rows) {
    /* Byte pixels need temporary storage. The luminance calculation already converted float pixels
     * to scene linear. */
    Array<float4> scene_linear;
    BloodF4 *pixels = rows.floats;
    if (rows.bytes) {
      scene_linear.reinitialize(rows.pixels.size());
      pixels_to_scene_linear_byte(ibuf, rows.pixels, scene_linear.data());
      pixels = blood_pixels(&scene_linear.data()->x);
    }
    bld_seq_tonemap_apply(&options,
                          &rows.view,
                          rows.mask_bytes,
                          rows.mask_bytes_num,
                          rows.mask_floats,
                          rows.mask_floats_num,
                          pixels,
                          rows.pixels.size());
    IMB_colormanagement_scene_linear_to_colorspace(reinterpret_cast<float *>(pixels),
                                                   int(rows.pixels.size()),
                                                   1,
                                                   4,
                                                   rows.bytes ? ibuf->byte_buffer.colorspace :
                                                                ibuf->float_buffer.colorspace);
    if (rows.bytes) {
      bld_seq_tonemap_to_bytes(pixels, rows.pixels.size(), rows.bytes, rows.bytes_num);
    }
  });

  if (mask != nullptr) {
    IMB_freeImBuf(mask);
  }
}

static void tonemapmodifier_panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = ui::panel_custom_data_get(panel);

  const int tonemap_type = RNA_enum_get(ptr, "tonemap_type");

  layout.use_property_split_set(true);

  ui::Layout &col = layout.column(false);
  col.prop(ptr, "tonemap_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (tonemap_type == SEQ_TONEMAP_RD_PHOTORECEPTOR) {
    col.prop(ptr, "intensity", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    col.prop(ptr, "contrast", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    col.prop(ptr, "adaptation", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    col.prop(ptr, "correction", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  else if (tonemap_type == SEQ_TONEMAP_RH_SIMPLE) {
    col.prop(ptr, "key", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    col.prop(ptr, "offset", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    col.prop(ptr, "gamma", UI_ITEM_NONE, std::nullopt, ICON_NONE);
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

static void tonemapmodifier_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eSeqModifierType_Tonemap, tonemapmodifier_panel_draw);
}

StripModifierTypeInfo seqModifierType_Tonemap = {
    /*idname*/ "Tonemap",
    /*name*/ CTX_N_(BLT_I18NCONTEXT_ID_SEQUENCE, "Tonemap"),
    /*struct_name*/ "SequencerTonemapModifierData",
    /*struct_size*/ sizeof(SequencerTonemapModifierData),
    /*new_data*/ modifier_new_data_default<SequencerTonemapModifierData>,
    /*free_data*/ nullptr,
    /*copy_data*/ modifier_copy_data_default<SequencerTonemapModifierData>,
    /*apply*/ tonemapmodifier_apply,
    /*panel_register*/ tonemapmodifier_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
};

};  // namespace blender::seq
