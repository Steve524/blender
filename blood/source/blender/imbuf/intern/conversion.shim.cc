/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `conversion.blood`: threading, allocation and color management. */

#include "BLI_array.hh"
#include "BLI_rect.hh"
#include "BLI_task.hh"

#include "IMB_colormanagement.hh"
#include "IMB_filter.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "OCIO_colorspace.hh"

#include "blender_blood.h"

namespace blender {

static size_t pixel_count(const int w, const int h)
{
  return (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
}

bool IMB_alpha_affects_rgb(const ImBuf *ibuf)
{
  return ibuf && !flag_is_set(ibuf->flags, ImBufFlags::AlphaChannelPacked);
}

void IMB_buffer_byte_from_float(uchar *dest,
                                const float *src,
                                int src_channels,
                                float dither,
                                bool predivide,
                                int width,
                                int height,
                                int stride,
                                int start_y)
{
  /* Rows that are not packed go one by one, since another thread may own what is between them. */
  const bool packed = stride == width;
  const size_t len = pixel_count(width, packed ? height : 1);
  for (int y = 0; y < (packed ? std::min(height, 1) : height); y++) {
    const size_t offset = size_t(stride) * y;
    bld_conversion_bytes_from_floats(dest + offset * 4,
                                     len * 4,
                                     src + offset * src_channels,
                                     len * src_channels,
                                     src_channels,
                                     dither,
                                     predivide,
                                     width,
                                     y + start_y);
  }
}

void IMB_buffer_byte_from_float_mask(uchar *dest,
                                     const float *src,
                                     int src_channels,
                                     float dither,
                                     int width,
                                     int height,
                                     const char *mask)
{
  const size_t len = pixel_count(width, height);
  bld_conversion_bytes_from_floats_masked(dest,
                                          len * 4,
                                          src,
                                          len * src_channels,
                                          src_channels,
                                          dither,
                                          width,
                                          reinterpret_cast<const uint8_t *>(mask),
                                          len);
}

void IMB_buffer_float_from_byte(
    float *dest, const uchar *src, int width, int height, int dest_stride, int src_stride)
{
  /* Rows that are not packed go one by one, since another thread may own what is between them. */
  const bool packed = dest_stride == width && src_stride == width;
  const size_t len = pixel_count(width, packed ? height : 1) * 4;
  for (int y = 0; y < (packed ? std::min(height, 1) : height); y++) {
    bld_conversion_floats_from_bytes(
        dest + size_t(dest_stride) * y * 4, len, src + size_t(src_stride) * y * 4, len);
  }
}

void IMB_buffer_float_rgba_from_float(
    float *dest, const float *src, int src_channels, int width, int height)
{
  const size_t len = pixel_count(width, height);
  bld_conversion_rgba_from_floats(
      dest, len * 4, src, len * src_channels, src_channels, nullptr, 0);
}

void IMB_buffer_float_rgba_from_float_mask(
    float *dest, const float *src, int src_channels, int width, int height, const char *mask)
{
  const size_t len = pixel_count(width, height);
  bld_conversion_rgba_from_floats(dest,
                                  len * 4,
                                  src,
                                  len * src_channels,
                                  src_channels,
                                  reinterpret_cast<const uint8_t *>(mask),
                                  len);
}

void IMB_buffer_float_rgba_srgb_to_linear(float *buffer, int width, int height)
{
  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange y_range) {
    bld_conversion_srgb_to_linear_premultiplied(buffer + size_t(width) * y_range.first() * 4,
                                                size_t(width) * y_range.size() * 4);
  });
}

void IMB_byte_from_float(ImBuf *ibuf)
{
  /* Nothing to do if there's no float buffer */
  const float *float_data = ibuf->float_data();
  if (float_data == nullptr) {
    return;
  }

  /* Allocate byte buffer if needed. */
  if (ibuf->byte_data() == nullptr) {
    if (!IMB_alloc_byte_pixels(ibuf, false)) {
      return;
    }
  }

  const char *from_colorspace = IMB_colormanagement_get_float_colorspace(ibuf);
  const char *to_colorspace = IMB_colormanagement_get_byte_colorspace(ibuf);
  const bool predivide = IMB_alpha_affects_rgb(ibuf);
  ColormanageProcessor processor = ColormanageProcessor::colorspace_processor_new(from_colorspace,
                                                                                  to_colorspace);

  /* At 4 floats per pixel, this is 32KB of data, and fits into typical CPU L1 cache. */
  static constexpr int grain_size = 2048;
  uchar *byte_data = ibuf->byte_data_for_write();
  threading::parallel_for(
      IndexRange(IMB_get_pixel_count(ibuf)), grain_size, [&](const IndexRange range) {
        /* Copy chunk of source float pixels into a local buffer. */
        Array<float, grain_size * 4> buffer(range.size() * ibuf->channels);
        buffer.as_mutable_span().copy_from(
            Span(float_data + range.first() * ibuf->channels, buffer.size()));
        /* Un-premultiply alpha if needed. */
        if (predivide) {
          IMB_unpremultiply_rect_float(buffer.data(), ibuf->channels, range.size(), 1);
        }
        /* Convert to byte color space if needed. */
        if (!processor.is_noop()) {
          processor.apply(buffer.data(), range.size(), 1, ibuf->channels, false);
        }
        /* Convert to bytes. */
        IMB_buffer_byte_from_float(byte_data + range.first() * 4,
                                   buffer.data(),
                                   ibuf->channels,
                                   ibuf->dither,
                                   false,
                                   range.size(),
                                   1,
                                   ibuf->x);
      });
}

void IMB_float_from_byte_ex(ImBuf *dst, const ImBuf *src, const rcti *region_to_update)
{
  BLI_assert_msg(dst->float_data() != nullptr,
                 "Destination buffer should have a float buffer assigned.");
  BLI_assert_msg(src->byte_data() != nullptr, "Source buffer should have a byte buffer assigned.");
  BLI_assert_msg(dst->x == src->x, "Source and destination buffer should have the same dimension");
  BLI_assert_msg(dst->y == src->y, "Source and destination buffer should have the same dimension");
  BLI_assert_msg(dst->channels == 4, "Destination buffer should have 4 channels.");
  BLI_assert_msg(region_to_update->xmin >= 0,
                 "Region to update should be clipped to the given buffers.");
  BLI_assert_msg(region_to_update->ymin >= 0,
                 "Region to update should be clipped to the given buffers.");
  BLI_assert_msg(region_to_update->xmax <= dst->x,
                 "Region to update should be clipped to the given buffers.");
  BLI_assert_msg(region_to_update->ymax <= dst->y,
                 "Region to update should be clipped to the given buffers.");

  const int region_width = BLI_rcti_size_x(region_to_update);
  const int region_height = BLI_rcti_size_y(region_to_update);
  const bool premultiply_alpha = IMB_alpha_affects_rgb(src);

  const uchar *byte_data = src->byte_data();
  float *float_data = dst->float_data_for_write();
  threading::parallel_for(
      IndexRange(region_to_update->ymin, region_height), 64, [&](const IndexRange y_range) {
        const uchar *src_ptr = byte_data + (region_to_update->xmin + y_range.first() * dst->x) * 4;
        float *dst_ptr = float_data + (region_to_update->xmin + y_range.first() * dst->x) * 4;

        /* Convert byte -> float without color or alpha conversions. */
        IMB_buffer_float_from_byte(dst_ptr, src_ptr, region_width, y_range.size(), src->x, dst->x);

        /* Convert to scene linear color space, and premultiply alpha if needed. */
        float *dst_ptr_line = dst_ptr;
        for ([[maybe_unused]] const int64_t y : y_range) {
          IMB_colormanagement_colorspace_to_scene_linear(
              dst_ptr_line, region_width, 1, dst->channels, src->byte_buffer.colorspace, false);
          if (premultiply_alpha) {
            IMB_premultiply_rect_float(dst_ptr_line, dst->channels, region_width, 1);
          }
          dst_ptr_line += 4 * dst->x;
        }
      });
}

void IMB_float_from_byte(ImBuf *ibuf)
{
  /* Nothing to do if there's no byte buffer. */
  if (ibuf->byte_data() == nullptr) {
    return;
  }

  /* Allocate float buffer if needed. */
  if (ibuf->float_data() == nullptr) {
    if (!IMB_alloc_float_pixels(ibuf, 4, false)) {
      return;
    }
  }

  /* Pixels get converted to scene linear, so clear colorspace. */
  ibuf->float_buffer.colorspace = nullptr;

  rcti region_to_update;
  BLI_rcti_init(&region_to_update, 0, ibuf->x, 0, ibuf->y);
  IMB_float_from_byte_ex(ibuf, ibuf, &region_to_update);
}

void IMB_color_to_bw(ImBuf *ibuf)
{
  const size_t len = IMB_get_pixel_count(ibuf);
  float *float_data = ibuf->float_data_for_write();
  uchar *byte_data = ibuf->byte_data_for_write();

  float weights[3];
  IMB_colormanagement_get_luminance_coefficients(weights);

  if (float_data && ibuf->channels >= 3) {
    bld_conversion_gray_from_floats(
        float_data, len * ibuf->channels, ibuf->channels, weights, 3);
  }
  if (byte_data) {
    bld_conversion_gray_from_bytes(byte_data, len * 4, weights, 3);
  }
}

void IMB_saturation(ImBuf *ibuf, float sat)
{
  const size_t pixel_count = IMB_get_pixel_count(ibuf);
  if (uchar *byte_data = ibuf->byte_data_for_write()) {
    threading::parallel_for(IndexRange(pixel_count), 64 * 1024, [&](IndexRange range) {
      bld_conversion_saturation_bytes(byte_data + range.first() * 4, range.size() * 4, sat);
    });
  }

  float *float_data = ibuf->float_data_for_write();
  if (float_data != nullptr && ibuf->channels >= 3) {
    threading::parallel_for(IndexRange(pixel_count), 64 * 1024, [&](IndexRange range) {
      const int channels = ibuf->channels;
      bld_conversion_saturation_floats(
          float_data + range.first() * channels, range.size() * channels, channels, sat);
    });
  }
}

}  // namespace blender
