/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_gaussian_blur.blood`. */

#include "BLI_math_base.hh"
#include "BLI_task.hh"

#include "DNA_sequence_types.h"

#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

static void init_gaussian_blur_effect(Strip *strip)
{
  strip->effectdata = MEM_new<GaussianBlurVars>("gaussianblurvars");
}

static void free_gaussian_blur_effect(Strip *strip, const bool /*do_id_user*/)
{
  if (strip->effectdata) {
    GaussianBlurVars *data = static_cast<GaussianBlurVars *>(strip->effectdata);
    MEM_delete(data);
    strip->effectdata = nullptr;
  }
}

static StripEarlyOut early_out_gaussian_blur(const Strip *strip, float /*fac*/)
{
  GaussianBlurVars *data = static_cast<GaussianBlurVars *>(strip->effectdata);
  if (data->size_x == 0.0f && data->size_y == 0) {
    return StripEarlyOut::UseInput1;
  }
  return StripEarlyOut::DoEffect;
}

/* These blur `height` lines from `start_line` on. `rect` and `dst` are whole images. */

template<typename T, typename FnT>
static void gaussian_blur_x(FnT fn,
                            const Span<float> gaussian,
                            int half_size,
                            int start_line,
                            int width,
                            int height,
                            const T *rect,
                            T *dst)
{
  const int64_t offset = int64_t(start_line) * width * 4;
  const size_t len = size_t(height) * width * 4;
  fn(gaussian.data(),
     size_t(gaussian.size()),
     half_size,
     width,
     height,
     rect + offset,
     len,
     dst + offset,
     len);
}

template<typename T, typename FnT>
static void gaussian_blur_y(FnT fn,
                            const Span<float> gaussian,
                            int half_size,
                            int start_line,
                            int width,
                            int height,
                            int frame_height,
                            const T *rect,
                            T *dst)
{
  fn(gaussian.data(),
     size_t(gaussian.size()),
     half_size,
     width,
     frame_height,
     start_line,
     height,
     rect,
     size_t(frame_height) * width * 4,
     dst + int64_t(start_line) * width * 4,
     size_t(height) * width * 4);
}

static SeqResult do_gaussian_blur_effect(const RenderData *context,
                                         SeqRenderState * /*state*/,
                                         Strip *strip,
                                         float /*timeline_frame*/,
                                         float /*fac*/,
                                         const SeqResult &ibuf1,
                                         const SeqResult & /*ibuf2*/)
{
  PRF_scope_with_name("SeqFxBlur", ProfileCategory::Draw);
  /* Create blur kernel weights. */
  const GaussianBlurVars *data = static_cast<const GaussianBlurVars *>(strip->effectdata);

  const float size_scale = seq::get_render_scale_factor(*context);
  const float size_x = data->size_x * size_scale;
  const float size_y = data->size_y * size_scale;

  const int half_size_x = int(size_x + 0.5f);
  const int half_size_y = int(size_y + 0.5f);
  Array<float> gaussian_x = make_gaussian_blur_kernel(size_x, half_size_x);
  Array<float> gaussian_y = make_gaussian_blur_kernel(size_y, half_size_y);

  const int width = context->rectx;
  const int height = context->recty;

  /* Horizontal blur: create output, blur ibuf1 into it. */
  SeqResult out = prepare_effect_imbufs(context, ibuf1, {});

  {
    const bool is_float = out.image->float_data();
    float *out_float = out.image->float_data_for_write();
    uint8_t *out_byte = out.image->byte_data_for_write();
    threading::parallel_for(IndexRange(context->recty), 32, [&](const IndexRange y_range) {
      const int y_first = y_range.first();
      const int y_size = y_range.size();
      if (is_float) {
        gaussian_blur_x(bld_effect_gaussian_blur_x_float,
                        gaussian_x,
                        half_size_x,
                        y_first,
                        width,
                        y_size,
                        ibuf1.image->float_data(),
                        out_float);
      }
      else {
        gaussian_blur_x(bld_effect_gaussian_blur_x_byte,
                        gaussian_x,
                        half_size_x,
                        y_first,
                        width,
                        y_size,
                        ibuf1.image->byte_data(),
                        out_byte);
      }
    });
  }
  /* Vertical blur: create output, blur previous output into it. */
  SeqResult vin = out;
  out = prepare_effect_imbufs(context, vin, {});
  {
    const bool is_float = out.image->float_data();
    float *out_float = out.image->float_data_for_write();
    uint8_t *out_byte = out.image->byte_data_for_write();
    threading::parallel_for(IndexRange(context->recty), 32, [&](const IndexRange y_range) {
      const int y_first = y_range.first();
      const int y_size = y_range.size();
      if (is_float) {
        gaussian_blur_y(bld_effect_gaussian_blur_y_float,
                        gaussian_y,
                        half_size_y,
                        y_first,
                        width,
                        y_size,
                        height,
                        vin.image->float_data(),
                        out_float);
      }
      else {
        gaussian_blur_y(bld_effect_gaussian_blur_y_byte,
                        gaussian_y,
                        half_size_y,
                        y_first,
                        width,
                        y_size,
                        height,
                        vin.image->byte_data(),
                        out_byte);
      }
    });
  }
  /* Free the first output. */
  IMB_freeImBuf(vin.image);

  return out;
}

void gaussian_blur_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_gaussian_blur_effect;
  rval.free = free_gaussian_blur_effect;
  rval.copy = copy_effect_data<GaussianBlurVars>;
  rval.early_out = early_out_gaussian_blur;
  rval.execute = do_gaussian_blur_effect;
}

}  // namespace blender::seq
