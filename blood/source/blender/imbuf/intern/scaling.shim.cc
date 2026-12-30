/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `scaling.blood`. Threads split the destination rows, so each one writes its own
 * slice. */

#include <type_traits>

#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "MEM_guardedalloc.h"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"
#include "IMB_metadata.hh"

#include "blender_blood.h"

namespace blender {

/* Changes only the width, or only the height when `along_y` is set. */
template<typename T>
static void scale_box_pass(const T *src,
                           const int2 src_size,
                           const int src_stride,
                           const int channels,
                           T *dst,
                           const int2 dst_size,
                           const bool along_y,
                           const bool threaded)
{
  const size_t src_len = (size_t(src_stride) * (src_size.y - 1) + src_size.x) * channels;
  const size_t row_len = size_t(dst_size.x) * channels;
  const int old_size = along_y ? src_size.y : src_size.x;
  const int new_size = along_y ? dst_size.y : dst_size.x;
  const int grain_size = threaded ? 32 : dst_size.y;
  threading::parallel_for(IndexRange(dst_size.y), grain_size, [&](const IndexRange rows) {
    T *dst_rows = dst + rows.first() * row_len;
    const size_t dst_len = rows.size() * row_len;
    if constexpr (std::is_same_v<T, uchar>) {
      bld_scaling_box_bytes(src,
                            src_len,
                            dst_rows,
                            dst_len,
                            along_y,
                            src_stride,
                            old_size,
                            new_size,
                            dst_size.x,
                            rows.first());
    }
    else {
      bld_scaling_box_floats(src,
                             src_len,
                             dst_rows,
                             dst_len,
                             channels,
                             along_y,
                             src_stride,
                             old_size,
                             new_size,
                             dst_size.x,
                             rows.first());
    }
  });
}

template<typename BufferT>
static void imb_scale_box(const BufferT *src_buffer,
                          const int2 src_size,
                          const int channels,
                          BufferT *dst_buffer,
                          const int2 dst_size,
                          const bool threaded,
                          const int src_stride = 0)
{
  const int stride = (src_stride != 0) ? src_stride : src_size.x;
  const int2 tmp_size(dst_size.x, src_size.y);
  BufferT *tmp_buffer = MEM_new_array_uninitialized<BufferT>(
      int64_t(channels) * tmp_size.x * tmp_size.y, __func__);
  scale_box_pass(src_buffer, src_size, stride, channels, tmp_buffer, tmp_size, false, threaded);
  scale_box_pass(
      tmp_buffer, tmp_size, tmp_size.x, channels, dst_buffer, dst_size, true, threaded);
  MEM_delete(tmp_buffer);
}

void IMB_scale_box(const float *src_buffer,
                   const int2 src_size,
                   const int channels,
                   float *dst_buffer,
                   const int2 dst_size,
                   const bool threaded,
                   const int src_stride)
{
  imb_scale_box(src_buffer, src_size, channels, dst_buffer, dst_size, threaded, src_stride);
}

void IMB_scale_box(const uchar *src_buffer,
                   const int2 src_size,
                   const int channels,
                   uchar *dst_buffer,
                   const int2 dst_size,
                   const bool threaded,
                   const int src_stride)
{
  imb_scale_box(src_buffer, src_size, channels, dst_buffer, dst_size, threaded, src_stride);
}

template<typename BufferT>
static void scale_nearest_func(const BufferT *src_buffer,
                               const int2 src_size,
                               const int channels,
                               BufferT *dst_buffer,
                               const int2 dst_size,
                               bool threaded)
{
  /* Pixels are moved as whole 32 bit words. */
  const size_t words = channels * sizeof(BufferT) / sizeof(uint32_t);
  const size_t row_len = size_t(dst_size.x) * words;
  const uint32_t *src = reinterpret_cast<const uint32_t *>(src_buffer);
  uint32_t *dst = reinterpret_cast<uint32_t *>(dst_buffer);
  const int grain_size = threaded ? 64 : dst_size.y;
  threading::parallel_for(IndexRange(dst_size.y), grain_size, [&](IndexRange y_range) {
    bld_scaling_nearest(src,
                        size_t(src_size.x) * src_size.y * words,
                        dst + y_range.first() * row_len,
                        y_range.size() * row_len,
                        words,
                        src_size.x,
                        src_size.y,
                        dst_size.x,
                        dst_size.y,
                        y_range.first());
  });
}

template<typename BufferT>
static void scale_bilinear(const BufferT *src_buffer,
                           const int2 src_size,
                           const int channels,
                           BufferT *dst_buffer,
                           const int2 dst_size,
                           bool threaded)
{
  const size_t src_len = size_t(src_size.x) * src_size.y * channels;
  const size_t row_len = size_t(dst_size.x) * channels;
  const int grain_size = threaded ? 32 : dst_size.y;
  threading::parallel_for(IndexRange(dst_size.y), grain_size, [&](IndexRange y_range) {
    BufferT *dst = dst_buffer + y_range.first() * row_len;
    const size_t dst_len = y_range.size() * row_len;
    if constexpr (std::is_same_v<BufferT, uchar>) {
      bld_scaling_bilinear_bytes(src_buffer,
                                 src_len,
                                 dst,
                                 dst_len,
                                 src_size.x,
                                 src_size.y,
                                 dst_size.x,
                                 dst_size.y,
                                 y_range.first());
    }
    else {
      bld_scaling_bilinear_floats(src_buffer,
                                  src_len,
                                  dst,
                                  dst_len,
                                  channels,
                                  src_size.x,
                                  src_size.y,
                                  dst_size.x,
                                  dst_size.y,
                                  y_range.first());
    }
  });
}

bool IMB_scale(ImBuf *ibuf, const int2 new_size, IMBScaleFilter filter, bool threaded)
{
  BLI_assert_msg(new_size.x > 0 && new_size.y > 0,
                 "Images must be at least 1 on both dimensions!");
  if (ibuf == nullptr) {
    return false;
  }
  const int2 src_size = int2(ibuf->x, ibuf->y);
  if (src_size == new_size) {
    return false;
  }

  switch (filter) {
    case IMBScaleFilter::Nearest: {
      if (const float *src = ibuf->float_data()) {
        float *dst = MEM_new_array_uninitialized<float>(
            size_t(ibuf->channels) * new_size.x * new_size.y, __func__);
        scale_nearest_func(src, src_size, ibuf->channels, dst, new_size, threaded);
        ibuf->assign_float_data(dst);
      }
      if (const uchar *src = ibuf->byte_data()) {
        uchar *dst = MEM_new_array_uninitialized<uchar>(size_t(new_size.x) * new_size.y * 4,
                                                        __func__);
        scale_nearest_func(src, src_size, 4, dst, new_size, threaded);
        ibuf->assign_byte_data(dst);
      }
      break;
    }
    case IMBScaleFilter::Bilinear: {
      if (const float *src = ibuf->float_data()) {
        float *dst = MEM_new_array_uninitialized<float>(
            size_t(ibuf->channels) * new_size.x * new_size.y, __func__);
        scale_bilinear(src, src_size, ibuf->channels, dst, new_size, threaded);
        ibuf->assign_float_data(dst);
      }
      if (const uchar *src = ibuf->byte_data()) {
        uchar *dst = MEM_new_array_uninitialized<uchar>(size_t(new_size.x) * new_size.y * 4,
                                                        __func__);
        scale_bilinear(src, src_size, 4, dst, new_size, threaded);
        ibuf->assign_byte_data(dst);
      }
      break;
    }
    case IMBScaleFilter::Box: {
      if (const float *src = ibuf->float_data()) {
        float *dst = MEM_new_array_uninitialized<float>(
            size_t(ibuf->channels) * new_size.x * new_size.y, __func__);
        imb_scale_box(src, src_size, ibuf->channels, dst, new_size, threaded);
        ibuf->assign_float_data(dst);
      }
      if (const uchar *src = ibuf->byte_data()) {
        uchar *dst = MEM_new_array_uninitialized<uchar>(size_t(new_size.x) * new_size.y * 4,
                                                        __func__);
        imb_scale_box(src, src_size, 4, dst, new_size, threaded);
        ibuf->assign_byte_data(dst);
      }
      break;
    }
  }
  ibuf->x = new_size.x;
  ibuf->y = new_size.y;
  return true;
}

ImBuf *IMB_scale_into_new(const ImBuf *ibuf,
                          const int2 new_size,
                          IMBScaleFilter filter,
                          bool threaded)
{
  BLI_assert_msg(new_size.x > 0 && new_size.y > 0,
                 "Images must be at least 1 on both dimensions!");
  if (ibuf == nullptr) {
    return nullptr;
  }
  /* Size same as source: just copy source image. */
  const int2 src_size = int2(ibuf->x, ibuf->y);
  if (src_size == new_size) {
    return IMB_dupImBuf(ibuf);
  }

  /* Allocate destination buffers. */
  ImBufFlags flags = ImBufFlags::UninitializedPixels | (ibuf->flags & ImBufFlags::PoolPixels);
  if (ibuf->byte_data()) {
    flags |= ImBufFlags::ByteData;
  }
  if (ibuf->float_data()) {
    flags |= ImBufFlags::FloatData;
  }
  ImBuf *dst = IMB_allocImBuf(new_size.x, new_size.y, flags);
  dst->color_mode = ibuf->color_mode;
  dst->channels = ibuf->channels;
  IMB_metadata_copy(dst, ibuf);
  uchar *dst_byte = dst->byte_data_for_write();
  float *dst_float = dst->float_data_for_write();
  if (dst_byte == nullptr && dst_float == nullptr) {
    IMB_freeImBuf(dst);
    return nullptr;
  }

  switch (filter) {
    case IMBScaleFilter::Nearest: {
      if (const float *src = ibuf->float_data()) {
        scale_nearest_func(src, src_size, ibuf->channels, dst_float, new_size, threaded);
      }
      if (const uchar *src = ibuf->byte_data()) {
        scale_nearest_func(src, src_size, 4, dst_byte, new_size, threaded);
      }
      break;
    }
    case IMBScaleFilter::Bilinear: {
      if (const float *src = ibuf->float_data()) {
        scale_bilinear(src, src_size, ibuf->channels, dst_float, new_size, threaded);
      }
      if (const uchar *src = ibuf->byte_data()) {
        scale_bilinear(src, src_size, 4, dst_byte, new_size, threaded);
      }
      break;
    }
    case IMBScaleFilter::Box: {
      if (const float *src = ibuf->float_data()) {
        imb_scale_box(src, src_size, ibuf->channels, dst_float, new_size, threaded);
      }
      if (const uchar *src = ibuf->byte_data()) {
        imb_scale_box(src, src_size, 4, dst_byte, new_size, threaded);
      }
      break;
    }
  }

  dst->byte_buffer.colorspace = ibuf->byte_buffer.colorspace;
  dst->float_buffer.colorspace = ibuf->float_buffer.colorspace;

  return dst;
}

}  // namespace blender
