/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_wipe.blood`. */

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_sequence_types.h"

#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

static void init_wipe_effect(Strip *strip)
{
  strip->effectdata = MEM_new<WipeVars>("wipevars");
}

static void free_wipe_effect(Strip *strip, const bool /*do_id_user*/)
{
  if (strip->effectdata) {
    MEM_delete(static_cast<WipeVars *>(strip->effectdata));
    strip->effectdata = nullptr;
  }
}

template<typename T, typename FnT>
static void do_wipe_effect(FnT fn,
                           const Strip *strip,
                           float fac,
                           int width,
                           int height,
                           const T *rect1,
                           const T *rect2,
                           T *out)
{
  const WipeVars *wipe = static_cast<const WipeVars *>(strip->effectdata);

  blender_effect_wipe_Settings settings = {};
  settings.kind = wipe->wipetype;
  settings.width = width;
  settings.height = height;
  settings.edge_width = wipe->edgeWidth;
  settings.angle = wipe->angle;
  settings.fac = fac;
  settings.forward = wipe->forward != 0;

  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange y_range) {
    const int64_t offset = y_range.first() * width * 4;
    const size_t len = size_t(y_range.size()) * width;
    fn(&settings,
       int(y_range.first()),
       blood_pixels(rect1 + offset),
       len,
       blood_pixels(rect2 + offset),
       len,
       blood_pixels(out + offset),
       len);
  });
}

static SeqResult do_wipe_effect(const RenderData *context,
                                SeqRenderState * /*state*/,
                                Strip *strip,
                                float /*timeline_frame*/,
                                float fac,
                                const SeqResult &ibuf1,
                                const SeqResult &ibuf2)
{
  PRF_scope_with_name("SeqFxWipe", ProfileCategory::Draw);
  SeqResult out = prepare_effect_imbufs(context, ibuf1, ibuf2);

  if (out.image->float_data()) {
    do_wipe_effect(bld_effect_wipe_float,
                   strip,
                   fac,
                   context->rectx,
                   context->recty,
                   ibuf1.image->float_data(),
                   ibuf2.image->float_data(),
                   out.image->float_data_for_write());
  }
  else {
    do_wipe_effect(bld_effect_wipe_byte,
                   strip,
                   fac,
                   context->rectx,
                   context->recty,
                   ibuf1.image->byte_data(),
                   ibuf2.image->byte_data(),
                   out.image->byte_data_for_write());
  }

  out.is_opaque_before_transform = !ibuf1.image->can_contain_alpha() &&
                                   !ibuf2.image->can_contain_alpha();
  return out;
}

void wipe_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_wipe_effect;
  rval.free = free_wipe_effect;
  rval.copy = copy_effect_data<WipeVars>;
  rval.early_out = early_out_fade;
  rval.execute = do_wipe_effect;
}

}  // namespace blender::seq
