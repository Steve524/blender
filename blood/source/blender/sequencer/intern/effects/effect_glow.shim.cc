/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_glow.blood`. */

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_scene_types.h"
#include "DNA_sequence_types.h"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"

#include "PRF_profile.hh"

#include "SEQ_render.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

static void glow_blur_bitmap(
    const float4 *src, float4 *map, int width, int height, float blur, int quality)
{
  /* Zero when there is nothing to blur. */
  const int half_width = bld_effect_glow_half_width(blur, quality);
  if (half_width == 0) {
    return;
  }
  Array<float> filter(half_width * 2);
  const size_t filter_len = size_t(filter.size());
  bld_effect_glow_make_filter(blur, half_width, filter.data(), filter_len);

  Array<float4> temp(int64_t(width) * height, NoInitialization());

  /* Blur the rows: read map, write temp */
  threading::parallel_for(IndexRange(height), 32, [&](const IndexRange y_range) {
    const int64_t offset = y_range.first() * width;
    const size_t len = size_t(y_range.size()) * width;
    bld_effect_glow_blur_x(filter.data(),
                           filter_len,
                           half_width,
                           width,
                           int(y_range.size()),
                           blood_pixels(&map[offset].x),
                           len,
                           blood_pixels(&temp[offset].x),
                           len);
  });

  /* Blur the columns: read temp, write map */
  threading::parallel_for(IndexRange(height), 32, [&](const IndexRange y_range) {
    const int64_t offset = y_range.first() * width;
    const size_t len = size_t(y_range.size()) * width;
    bld_effect_glow_blur_y(filter.data(),
                           filter_len,
                           half_width,
                           width,
                           height,
                           int(y_range.first()),
                           int(y_range.size()),
                           blood_pixels(&temp.data()->x),
                           size_t(temp.size()),
                           src ? blood_pixels(&src[offset].x) : nullptr,
                           src ? len : 0,
                           blood_pixels(&map[offset].x),
                           len);
  });
}

static void blur_isolate_highlights(const float4 *in,
                                    float4 *out,
                                    int width,
                                    int height,
                                    float threshold,
                                    float boost,
                                    float clamp)
{
  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange y_range) {
    const int64_t offset = y_range.first() * width;
    const size_t len = size_t(y_range.size()) * width;
    bld_effect_glow_isolate_highlights(blood_pixels(&in[offset].x),
                                       len,
                                       blood_pixels(&out[offset].x),
                                       len,
                                       threshold,
                                       boost,
                                       clamp);
  });
}

static void init_glow_effect(Strip *strip)
{
  strip->effectdata = MEM_new<GlowVars>("glowvars");
}

static void free_glow_effect(Strip *strip, const bool /*do_id_user*/)
{
  if (strip->effectdata) {
    GlowVars *data = static_cast<GlowVars *>(strip->effectdata);
    MEM_delete(data);
    strip->effectdata = nullptr;
  }
}

static void do_glow_effect_byte(Strip *strip,
                                int render_size,
                                float fac,
                                int x,
                                int y,
                                const uchar *rect1,
                                const uchar * /*rect2*/,
                                uchar *out)
{
  GlowVars *glow = static_cast<GlowVars *>(strip->effectdata);

  Array<float4> inbuf(x * y);
  Array<float4> outbuf(x * y);

  IMB_colormanagement_transform_byte_to_float(*inbuf.data(), rect1, x, y, 4, "sRGB", "sRGB");

  blur_isolate_highlights(
      inbuf.data(), outbuf.data(), x, y, glow->fMini * 3.0f, glow->fBoost * fac, glow->fClamp);
  glow_blur_bitmap(glow->bNoComp ? nullptr : inbuf.data(),
                   outbuf.data(),
                   x,
                   y,
                   glow->dDist * (render_size / 100.0f),
                   glow->dQuality);

  threading::parallel_for(IndexRange(y), 64, [&](const IndexRange y_range) {
    size_t offset = y_range.first() * x;
    IMB_buffer_byte_from_float(
        out + offset * 4, *(outbuf.data() + offset), 4, 0.0f, true, x, y_range.size(), x);
  });
}

static void do_glow_effect_float(Strip *strip,
                                 int render_size,
                                 float fac,
                                 int x,
                                 int y,
                                 const float *rect1,
                                 const float * /*rect2*/,
                                 float *out)
{
  float4 *outbuf = reinterpret_cast<float4 *>(out);
  const float4 *inbuf = reinterpret_cast<const float4 *>(rect1);
  GlowVars *glow = static_cast<GlowVars *>(strip->effectdata);

  blur_isolate_highlights(
      inbuf, outbuf, x, y, glow->fMini * 3.0f, glow->fBoost * fac, glow->fClamp);
  glow_blur_bitmap(glow->bNoComp ? nullptr : inbuf,
                   outbuf,
                   x,
                   y,
                   glow->dDist * (render_size / 100.0f),
                   glow->dQuality);
}

static SeqResult do_glow_effect(const RenderData *context,
                                SeqRenderState * /*state*/,
                                Strip *strip,
                                float /*timeline_frame*/,
                                float fac,
                                const SeqResult &ibuf1,
                                const SeqResult & /*ibuf2*/)
{
  PRF_scope_with_name("SeqFxGlow", ProfileCategory::Draw);
  SeqResult out = prepare_effect_imbufs(context, ibuf1, {});

  int render_size = 100 * context->rectx / context->scene->r.xsch;

  if (out.image->float_data()) {
    do_glow_effect_float(strip,
                         render_size,
                         fac,
                         context->rectx,
                         context->recty,
                         ibuf1.image->float_data(),
                         nullptr,
                         out.image->float_data_for_write());
  }
  else {
    do_glow_effect_byte(strip,
                        render_size,
                        fac,
                        context->rectx,
                        context->recty,
                        ibuf1.image->byte_data(),
                        nullptr,
                        out.image->byte_data_for_write());
  }

  return out;
}

void glow_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_glow_effect;
  rval.free = free_glow_effect;
  rval.copy = copy_effect_data<GlowVars>;
  rval.execute = do_glow_effect;
}

}  // namespace blender::seq
