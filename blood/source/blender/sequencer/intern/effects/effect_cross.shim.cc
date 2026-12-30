/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_cross.blood`. */

#include "DNA_sequence_types.h"

#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

struct CrossEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    blood_blend(bld_effect_cross_linear_byte, this->factor, src1, src2, dst, size);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_cross_linear_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_cross_effect(const RenderData *context,
                                 SeqRenderState * /*state*/,
                                 Strip * /*strip*/,
                                 float /*timeline_frame*/,
                                 float fac,
                                 const SeqResult &src1,
                                 const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxCross", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  CrossEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  dst.is_opaque_before_transform = !src1.image->can_contain_alpha() &&
                                   !src2.image->can_contain_alpha();
  return dst;
}

struct GammaCrossEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    blood_blend(bld_effect_cross_gamma_byte, this->factor, src1, src2, dst, size);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_cross_gamma_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_gammacross_effect(const RenderData *context,
                                      SeqRenderState * /*state*/,
                                      Strip * /*strip*/,
                                      float /*timeline_frame*/,
                                      float fac,
                                      const SeqResult &src1,
                                      const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxGammaCross", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  GammaCrossEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  dst.is_opaque_before_transform = !src1.image->can_contain_alpha() &&
                                   !src2.image->can_contain_alpha();
  return dst;
}

void cross_effect_get_handle(EffectHandle &rval)
{
  rval.execute = do_cross_effect;
  rval.early_out = early_out_fade;
}

void gamma_cross_effect_get_handle(EffectHandle &rval)
{
  rval.early_out = early_out_fade;
  rval.execute = do_gammacross_effect;
}

}  // namespace blender::seq
