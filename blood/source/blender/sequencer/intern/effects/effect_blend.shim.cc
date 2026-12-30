/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_blend.blood`. */

#include "BLI_math_color_blend.hh"

#include "DNA_sequence_types.h"

#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

/* -------------------------------------------------------------------- */
/* Alpha Over Effect */

static void init_alpha_over_or_under(Strip *strip)
{
  Strip *input1 = strip->input1;
  Strip *input2 = strip->input2;

  strip->input2 = input1;
  strip->input1 = input2;
}

/* dst = src1 over src2 (alpha from src1) */
struct AlphaOverEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    blood_blend(bld_effect_blend_over_byte, this->factor, src1, src2, dst, size);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_blend_over_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_alphaover_effect(const RenderData *context,
                                     SeqRenderState * /*state*/,
                                     Strip * /*strip*/,
                                     float /*timeline_frame*/,
                                     float fac,
                                     const SeqResult &src1,
                                     const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxOver", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  AlphaOverEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  return dst;
}

/* -------------------------------------------------------------------- */
/* Alpha Under Effect */

/* dst = src1 under src2 (alpha from src2) */
struct AlphaUnderEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    blood_blend(bld_effect_blend_under_byte, this->factor, src1, src2, dst, size);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_blend_under_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_alphaunder_effect(const RenderData *context,
                                      SeqRenderState * /*state*/,
                                      Strip * /*strip*/,
                                      float /*timeline_frame*/,
                                      float fac,
                                      const SeqResult &src1,
                                      const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxUnder", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  AlphaUnderEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  return dst;
}

/* -------------------------------------------------------------------- */
/* Blend Mode Effect */

struct BlendModeEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    const size_t len = size_t(size) * 4;
    bld_effect_blend_byte(this->blend_mode, this->factor, src1, len, src2, len, dst, len);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    const size_t len = size_t(size);
    bld_effect_blend_float(this->blend_mode,
                           this->factor,
                           blood_pixels(src1),
                           len,
                           blood_pixels(src2),
                           len,
                           blood_pixels(dst),
                           len,
                           src1 == src2);
  }
  StripBlendMode blend_mode;
  float factor;
};

static SeqResult do_blend_mode_effect(const RenderData *context,
                                      SeqRenderState * /*state*/,
                                      Strip *strip,
                                      float /*timeline_frame*/,
                                      float fac,
                                      const SeqResult &src1,
                                      const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxBlend", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  BlendModeEffectOp op;
  op.factor = fac;
  op.blend_mode = strip->blend_mode;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  return dst;
}

/* -------------------------------------------------------------------- */
/* Color Mix Effect */

static void init_colormix_effect(Strip *strip)
{
  strip->effectdata = MEM_new<ColorMixVars>("colormixvars");
}

static void free_colormix_effect(Strip *strip, const bool /*do_id_user*/)
{
  if (strip->effectdata) {
    MEM_delete(static_cast<ColorMixVars *>(strip->effectdata));
    strip->effectdata = nullptr;
  }
}

static SeqResult do_colormix_effect(const RenderData *context,
                                    SeqRenderState * /*state*/,
                                    Strip *strip,
                                    float /*timeline_frame*/,
                                    float /*fac*/,
                                    const SeqResult &src1,
                                    const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxColorMix", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  const ColorMixVars *data = static_cast<const ColorMixVars *>(strip->effectdata);
  BlendModeEffectOp op;
  op.blend_mode = data->blend_effect;
  op.factor = data->factor;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  return dst;
}

void blend_mode_effect_get_handle(EffectHandle &rval)
{
  rval.execute = do_blend_mode_effect;
  rval.early_out = early_out_mul_input2;
}

void color_mix_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_colormix_effect;
  rval.free = free_colormix_effect;
  rval.copy = copy_effect_data<ColorMixVars>;
  rval.execute = do_colormix_effect;
  rval.early_out = early_out_mul_input2;
}

void alpha_over_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_alpha_over_or_under;
  rval.execute = do_alphaover_effect;
  rval.early_out = early_out_mul_input1;
}

void alpha_under_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_alpha_over_or_under;
  rval.execute = do_alphaunder_effect;
}

}  // namespace blender::seq
