/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_add_sub_mul.blood`. */

#include "DNA_sequence_types.h"

#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

/* -------------------------------------------------------------------- */
/* Color Add Effect */

struct AddEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    const size_t len = size_t(size) * 4;
    bld_effect_add_sub_mul_add_byte(this->factor, src1, len, src2, len, dst, len);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_add_sub_mul_add_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_add_effect(const RenderData *context,
                               SeqRenderState * /*state*/,
                               Strip * /*strip*/,
                               float /*timeline_frame*/,
                               float fac,
                               const SeqResult &src1,
                               const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxAdd", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  AddEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  /* Destination uses alpha from src1 */
  dst.is_opaque_before_transform = !src1.image->can_contain_alpha();
  return dst;
}

/* -------------------------------------------------------------------- */
/* Color Subtract Effect */

struct SubEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    const size_t len = size_t(size) * 4;
    bld_effect_add_sub_mul_sub_byte(this->factor, src1, len, src2, len, dst, len);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_add_sub_mul_sub_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_sub_effect(const RenderData *context,
                               SeqRenderState * /*state*/,
                               Strip * /*strip*/,
                               float /*timeline_frame*/,
                               float fac,
                               const SeqResult &src1,
                               const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxSub", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  SubEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  /* Destination uses alpha from src1 */
  dst.is_opaque_before_transform = !src1.image->can_contain_alpha();
  return dst;
}

/* -------------------------------------------------------------------- */
/* Multiply Effect */

struct MulEffectOp {
  void apply(const uchar *src1, const uchar *src2, uchar *dst, int64_t size) const
  {
    blood_blend(bld_effect_add_sub_mul_mul_byte, this->factor, src1, src2, dst, size);
  }
  void apply(const float *src1, const float *src2, float *dst, int64_t size) const
  {
    blood_blend(bld_effect_add_sub_mul_mul_float, this->factor, src1, src2, dst, size);
  }
  float factor;
};

static SeqResult do_mul_effect(const RenderData *context,
                               SeqRenderState * /*state*/,
                               Strip * /*strip*/,
                               float /*timeline_frame*/,
                               float fac,
                               const SeqResult &src1,
                               const SeqResult &src2)
{
  PRF_scope_with_name("SeqFxMul", ProfileCategory::Draw);
  SeqResult dst = prepare_effect_imbufs(context, src1, src2);
  MulEffectOp op;
  op.factor = fac;
  apply_effect_op(op, src1.image, src2.image, dst.image);
  return dst;
}

void add_effect_get_handle(EffectHandle &rval)
{
  rval.execute = do_add_effect;
  rval.early_out = early_out_mul_input2;
}

void sub_effect_get_handle(EffectHandle &rval)
{
  rval.execute = do_sub_effect;
  rval.early_out = early_out_mul_input2;
}

void mul_effect_get_handle(EffectHandle &rval)
{
  rval.execute = do_mul_effect;
  rval.early_out = early_out_mul_input2;
}

}  // namespace blender::seq
