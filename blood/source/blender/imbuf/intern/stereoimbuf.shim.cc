/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `stereoimbuf.blood`: image allocation and metadata. */

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"
#include "IMB_metadata.hh"

#include "BLI_utildefines.hh"

#include "DNA_scene_types.h"

#include "blender_blood.h"

namespace blender {

using StereoLayout = blender_imbuf_stereo_StereoLayout;

static StereoLayout stereo_layout(const Stereo3dFormat &format, const ImBuf *view)
{
  StereoLayout layout = {};
  layout.width = view->x;
  layout.height = view->y;
  layout.channels = view->channels;
  layout.display = format.display_mode;
  layout.interlace = format.interlace_type;
  layout.anaglyph = format.anaglyph_type;
  layout.swap = (format.flag & S3D_INTERLACE_SWAP) != 0;
  layout.cross_eyed = (format.flag & S3D_SIDEBYSIDE_CROSSEYED) != 0;
  return layout;
}

void IMB_stereo3d_write_dimensions(const char mode,
                                   const bool is_squeezed,
                                   const size_t width,
                                   const size_t height,
                                   size_t *r_width,
                                   size_t *r_height)
{
  uint64_t size[2] = {width, height};
  bld_stereoimbuf_write_size(mode, is_squeezed, &size[0], &size[1]);
  *r_width = size[0];
  *r_height = size[1];
}

void IMB_stereo3d_read_dimensions(const char mode,
                                  const bool is_squeezed,
                                  const size_t width,
                                  const size_t height,
                                  size_t *r_width,
                                  size_t *r_height)
{
  uint64_t size[2] = {width, height};
  bld_stereoimbuf_read_size(mode, is_squeezed, &size[0], &size[1]);
  *r_width = size[0];
  *r_height = size[1];
}

static void imb_stereo3d_squeeze_ImBuf(ImBuf *ibuf,
                                       const Stereo3dFormat *s3d,
                                       const size_t x,
                                       const size_t y)
{
  if (ELEM(s3d->display_mode, S3D_DISPLAY_SIDEBYSIDE, S3D_DISPLAY_TOPBOTTOM) == false) {
    return;
  }

  if ((s3d->flag & S3D_SQUEEZED_FRAME) == 0) {
    return;
  }

  IMB_scale(ibuf, x, y, IMBScaleFilter::Bilinear);
}

static void imb_stereo3d_unsqueeze_ImBuf(ImBuf *ibuf,
                                         const Stereo3dFormat *s3d,
                                         const size_t x,
                                         const size_t y)
{
  if (ELEM(s3d->display_mode, S3D_DISPLAY_SIDEBYSIDE, S3D_DISPLAY_TOPBOTTOM) == false) {
    return;
  }

  if ((s3d->flag & S3D_SQUEEZED_FRAME) == 0) {
    return;
  }

  IMB_scale(ibuf, x, y, IMBScaleFilter::Bilinear);
}

ImBuf *IMB_stereo3d_ImBuf(const ImageFormatData *im_format, ImBuf *ibuf_left, ImBuf *ibuf_right)
{
  ImBuf *ibuf_stereo = nullptr;
  size_t width, height;
  const bool is_byte = ibuf_left->byte_data() && ibuf_right->byte_data();
  const bool is_float = ibuf_left->float_data() && ibuf_right->float_data() &&
                        !(is_byte && im_format->depth <= 8);

  if (!(is_float || is_byte)) {
    return nullptr;
  }

  IMB_stereo3d_write_dimensions(
      im_format->stereo3d_format.display_mode, false, ibuf_left->x, ibuf_left->y, &width, &height);
  ibuf_stereo = IMB_allocImBuf(width, height, ImBufFlags::Zero);
  ibuf_stereo->color_mode = ibuf_left->color_mode;

  if (is_float) {
    IMB_alloc_float_pixels(ibuf_stereo, ibuf_left->channels);
    ibuf_stereo->float_buffer.colorspace = ibuf_left->float_buffer.colorspace;
  }
  else {
    IMB_alloc_byte_pixels(ibuf_stereo);
    ibuf_stereo->byte_buffer.colorspace = ibuf_left->byte_buffer.colorspace;
  }

  ibuf_stereo->flags = ibuf_left->flags;
  ibuf_stereo->meta = ibuf_left->meta;
  IMB_metadata_copy(ibuf_stereo, ibuf_left);

  const StereoLayout layout = stereo_layout(im_format->stereo3d_format, ibuf_left);
  const size_t view_len = layout.width * layout.height * layout.channels;
  const size_t stereo_len = width * height * layout.channels;
  if (is_float) {
    bld_stereoimbuf_write_floats(ibuf_stereo->float_data_for_write(),
                                 stereo_len,
                                 ibuf_left->float_data(),
                                 view_len,
                                 ibuf_right->float_data(),
                                 view_len,
                                 &layout);
  }
  else {
    bld_stereoimbuf_write_bytes(ibuf_stereo->byte_data_for_write(),
                                stereo_len,
                                ibuf_left->byte_data(),
                                view_len,
                                ibuf_right->byte_data(),
                                view_len,
                                &layout);
  }
  imb_stereo3d_squeeze_ImBuf(ibuf_stereo, &im_format->stereo3d_format, ibuf_left->x, ibuf_left->y);

  return ibuf_stereo;
}

void IMB_ImBufFromStereo3d(const Stereo3dFormat *s3d,
                           ImBuf *ibuf_stereo3d,
                           ImBuf **r_ibuf_left,
                           ImBuf **r_ibuf_right)
{
  ImBuf *ibuf_left, *ibuf_right;
  size_t width, height;
  const bool is_float = (ibuf_stereo3d->float_data() != nullptr);

  IMB_stereo3d_read_dimensions(s3d->display_mode,
                               ((s3d->flag & S3D_SQUEEZED_FRAME) == 0),
                               ibuf_stereo3d->x,
                               ibuf_stereo3d->y,
                               &width,
                               &height);

  ibuf_left = IMB_allocImBuf(width, height, ImBufFlags::Zero);
  ibuf_right = IMB_allocImBuf(width, height, ImBufFlags::Zero);
  ibuf_left->color_mode = ibuf_right->color_mode = ibuf_stereo3d->color_mode;

  if (is_float) {
    IMB_alloc_float_pixels(ibuf_left, ibuf_stereo3d->channels);
    IMB_alloc_float_pixels(ibuf_right, ibuf_stereo3d->channels);
    ibuf_left->float_buffer.colorspace = ibuf_stereo3d->float_buffer.colorspace;
    ibuf_right->float_buffer.colorspace = ibuf_stereo3d->float_buffer.colorspace;
  }
  else {
    IMB_alloc_byte_pixels(ibuf_left);
    IMB_alloc_byte_pixels(ibuf_right);
    ibuf_left->byte_buffer.colorspace = ibuf_stereo3d->byte_buffer.colorspace;
    ibuf_right->byte_buffer.colorspace = ibuf_stereo3d->byte_buffer.colorspace;
  }

  ibuf_left->flags = ibuf_stereo3d->flags;
  ibuf_right->flags = ibuf_stereo3d->flags;
  ibuf_left->fileframe = ibuf_stereo3d->fileframe;
  ibuf_right->fileframe = ibuf_stereo3d->fileframe;
  ibuf_left->meta = ibuf_stereo3d->meta;
  ibuf_right->meta = ibuf_stereo3d->meta;
  IMB_metadata_copy(ibuf_left, ibuf_stereo3d);
  IMB_metadata_copy(ibuf_right, ibuf_stereo3d);

  /* we always work with unsqueezed formats */
  IMB_stereo3d_write_dimensions(s3d->display_mode,
                                ((s3d->flag & S3D_SQUEEZED_FRAME) == 0),
                                ibuf_stereo3d->x,
                                ibuf_stereo3d->y,
                                &width,
                                &height);
  imb_stereo3d_unsqueeze_ImBuf(ibuf_stereo3d, s3d, width, height);

  const StereoLayout layout = stereo_layout(*s3d, ibuf_left);
  const size_t view_len = layout.width * layout.height * layout.channels;
  const size_t stereo_len = size_t(ibuf_stereo3d->x) * ibuf_stereo3d->y * layout.channels;
  if (is_float) {
    bld_stereoimbuf_read_floats(ibuf_left->float_data_for_write(),
                                view_len,
                                ibuf_right->float_data_for_write(),
                                view_len,
                                ibuf_stereo3d->float_data(),
                                stereo_len,
                                &layout);
  }
  else {
    bld_stereoimbuf_read_bytes(ibuf_left->byte_data_for_write(),
                               view_len,
                               ibuf_right->byte_data_for_write(),
                               view_len,
                               ibuf_stereo3d->byte_data(),
                               stereo_len,
                               &layout);
  }

  IMB_freeImBuf(ibuf_stereo3d);

  *r_ibuf_left = ibuf_left;
  *r_ibuf_right = ibuf_right;
}

}  // namespace blender
