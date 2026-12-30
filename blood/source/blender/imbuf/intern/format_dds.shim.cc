/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `format_dds.blood`: decoding with OpenImageIO, and file access. */

#include "oiio/openimageio_support.hh"

#include "IMB_filetype.hh"
#include "IMB_imbuf_types.hh"

#include "BLI_math_base_c.hh"
#include "BLI_mmap.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "MEM_guardedalloc.h"

#include "blender_blood.h"

namespace blender {

const char *imb_file_extensions_dds[] = {".dds", nullptr};

OIIO_NAMESPACE_USING
using namespace blender::imbuf;

void imb_init_dds()
{
  /* To match historical behavior for DDS file loading, tell OpenImageIO
   * to process BC5 compressed textures as normal maps. But only do so
   * if the environment does not already contain a directive that might
   * say otherwise. */
  const char *bc5normal = "dds:bc5normal";
  const char *oiio_env = BLI_getenv("OPENIMAGEIO_OPTIONS");
  if (!oiio_env || !BLI_strcasestr(oiio_env, bc5normal)) {
    OIIO::attribute(bc5normal, 1);
  }
}

bool imb_is_a_dds(const uchar *mem, size_t size)
{
  return imb_oiio_check(mem, size, "dds");
}

ImBuf *imb_load_dds(const uchar *mem,
                    size_t size,
                    ImBufFlags flags,
                    ImFileColorSpace &r_colorspace)
{
  ImageSpec config, spec;
  ReadContext ctx{mem, size, "dds", IMB_FTYPE_DDS, flags};

  ImBuf *ibuf = imb_oiio_read(ctx, config, r_colorspace, spec);
  if (ibuf) {
    std::string compression = spec.get_string_attribute("compression", "");
    if (compression == "DXT1") {
      ibuf->foptions.flag |= DDS_COMPRESSED_DXT1;
    }
    if (compression == "DXT3") {
      ibuf->foptions.flag |= DDS_COMPRESSED_DXT3;
    }
    if (compression == "DXT5") {
      ibuf->foptions.flag |= DDS_COMPRESSED_DXT5;
    }
  }

  return ibuf;
}

uint8_t *imb_load_dds_compressed_data(const char *filepath, int width, int height, int &r_mipcount)
{
  r_mipcount = 0;

  /* Due to upside down flipping, we only support compressed DDS files with power of two heights.
   */
  if (!is_power_of_2_i(height)) {
    return nullptr;
  }

  const std::optional<FileContents> contents = FileContents::from_path(filepath);
  if (!contents) {
    return nullptr;
  }

  uint8_t *result = nullptr;

  const uchar *file_data = contents->data().cast<uchar>().data();
  const size_t file_size = contents->data().size();

  constexpr size_t dds_header_size = 128;
  if (file_size < dds_header_size) {
    return nullptr;
  }

  blender_imbuf_dds_DdsHeader header = {};
  if (bld_format_dds_read_header(file_data, file_size, &header)) {
    const size_t pixel_data_size = file_size - dds_header_size;

    result = MEM_new_array_uninitialized<uint8_t>(pixel_data_size, "DDS compressed data");
    memcpy(result, file_data + dds_header_size, pixel_data_size);

    r_mipcount = bld_format_dds_flip_image(
        result, pixel_data_size, width, height, header.mip_count, header.fourcc);
  }

  if (contents->any_io_error()) {
    MEM_SAFE_DELETE(result);
    r_mipcount = 0;
  }

  return result;
}

}  // namespace blender
