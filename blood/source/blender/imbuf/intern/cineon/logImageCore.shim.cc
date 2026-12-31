/* SPDX-FileCopyrightText: 1999-2001 David Hodson <hodsond@acm.org>.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `logImageCore.blood`: opening files, buffers and errors. */

#include "logImageCore.h"
#include "cineonlib.h"
#include "logmemfile.h"

#include <cstddef>

#include "BLI_assert.hh"
#include "BLI_memory_utils.hh"
#include "BLI_utildefines.hh"

#include "IMB_imbuf.hh"

#include "MEM_guardedalloc.h"

#include "blender_blood.h"

namespace blender {

/*
 * For debug purpose
 */

static int verbose = 0;

void logImageSetVerbose(int verbosity)
{
  verbose = verbosity;
  cineonSetVerbose(verbosity);
}

/*
 * IO stuff
 */

int logImageIsCineon(const void *buffer, const uint size)
{
  uint magicNum;
  if (size < sizeof(magicNum)) {
    return 0;
  }
  magicNum = *static_cast<uint *>(const_cast<void *>(buffer));
  return (magicNum == CINEON_FILE_MAGIC || magicNum == swap_uint(CINEON_FILE_MAGIC, 1));
}

LogImageFile *logImageOpenFromMemory(const uchar *buffer, uint size)
{
  if (logImageIsCineon(buffer, size)) {
    return cineonOpen(buffer, size);
  }

  return nullptr;
}

LogImageFile *logImageCreate(const char *filepath, int width, int height, const char *creator)
{
  return cineonCreate(filepath, width, height, creator);
}

void logImageClose(LogImageFile *logImage)
{
  if (logImage != nullptr) {
    if (logImage->file) {
      fclose(logImage->file);
      logImage->file = nullptr;
    }
    MEM_delete(logImage);
  }
}

void logImageGetSize(const LogImageFile *logImage, int *width, int *height, int *depth)
{
  *width = logImage->width;
  *height = logImage->height;
  *depth = logImage->depth;
}

/*
 * Helper
 */

using BloodElement = blender_imbuf_log_image_Element;
using BloodImage = blender_imbuf_log_image_Image;

static_assert(sizeof(BloodElement) == sizeof(LogImageElement));
static_assert(offsetof(BloodElement, max_value) == offsetof(LogImageElement, maxValue));

static const BloodElement *to_blood(const LogImageElement &element)
{
  return reinterpret_cast<const BloodElement *>(&element);
}

static BloodImage to_blood(const LogImageFile &file)
{
  BloodImage image = {};
  image.width = file.width;
  image.height = file.height;
  image.is_msb = file.isMSB;
  image.reference_black = file.referenceBlack;
  image.reference_white = file.referenceWhite;
  image.gamma = file.gamma;
  return image;
}

static size_t pixels_num(const LogImageFile *logImage)
{
  return size_t(logImage->width) * size_t(logImage->height);
}

size_t getRowLength(size_t width, const LogImageElement *logElement)
{
  return bld_logImageCore_row_length(width, to_blood(*logElement));
}

/*
 * Data writing
 */

static int logImageSetData10(LogImageFile *logImage,
                             const LogImageElement &logElement,
                             const float *data)
{
  const size_t rowLength = getRowLength(logImage->width, &logElement);
  const size_t samples = size_t(logImage->width) * size_t(logImage->depth);
  uint *row = static_cast<uint *>(MEM_new_zeroed(rowLength, __func__));
  if (row == nullptr) {
    if (verbose) {
      printf("Cineon: Cannot allocate row.\n");
    }
    return 1;
  }

  for (size_t y = 0; y < logImage->height; y++) {
    bld_logImageCore_pack_row_10(
        data + y * samples, samples, logImage->isMSB, row, rowLength / sizeof(*row));
    if (logimage_fwrite(row, rowLength, 1, logImage) == 0) {
      if (verbose) {
        printf("Cineon: Error while writing file.\n");
      }
      MEM_delete(row);
      return 1;
    }
  }
  MEM_delete(row);
  return 0;
}

int logImageSetDataRGBA(LogImageFile *logImage, const float *data, int dataIsLinearRGB)
{
  float *elementData = static_cast<float *>(imb_alloc_pixels(
      logImage->width, logImage->height, logImage->depth, sizeof(float), true, __func__));
  if (elementData == nullptr) {
    return 1;
  }

  const LogImageElement &element = logImage->element[0];
  BLI_assert(element.descriptor == descriptor_RGB);
  const size_t num = pixels_num(logImage);
  const BloodImage image = to_blood(*logImage);
  bld_logImageCore_from_rgba(
      data, num * 4, &image, to_blood(element), dataIsLinearRGB, elementData, num * 3);

  /* Writing only supports 10 bits. */
  const int returnValue = logImageSetData10(logImage, element, elementData);
  MEM_delete(elementData);
  return returnValue;
}

/*
 * Data reading
 */

/** Same as in Blood. */
enum ReadStatus {
  READ_OK = 0,
  READ_UNSUPPORTED = 1,
  READ_EOF = 2,
  READ_BAD_OFFSET = 3,
};

static int logImageElementGetData(LogImageFile *logImage,
                                  const LogImageElement &logElement,
                                  float *data)
{
  const BloodImage image = to_blood(*logImage);
  blender_imbuf_log_image_ReadResult result = {};
  /* In case of a trap. */
  result.status = READ_UNSUPPORTED;
  bld_logImageCore_read(logImage->memBuffer,
                        logImage->memBufferSize,
                        &image,
                        to_blood(logElement),
                        data,
                        pixels_num(logImage) * size_t(logElement.depth),
                        &result);
  if (verbose) {
    if (result.status == READ_EOF) {
      printf("Cineon: EOF reached\n");
    }
    else if (result.status == READ_BAD_OFFSET) {
      printf("Cineon: Couldn't seek at %u\n", result.offset);
    }
  }
  return result.status == READ_OK ? 0 : 1;
}

static int convertLogElementToRGBA(const float *src,
                                   float *dst,
                                   const LogImageFile *logImage,
                                   const LogImageElement &logElement,
                                   int dstIsLinearRGB)
{
  const size_t num = pixels_num(logImage);
  const BloodImage image = to_blood(*logImage);
  return bld_logImageCore_to_rgba(src,
                                  num * size_t(logElement.depth),
                                  &image,
                                  to_blood(logElement),
                                  dstIsLinearRGB,
                                  dst,
                                  num * 4) ?
             0 :
             1;
}

int logImageGetDataRGBA(LogImageFile *logImage, float *data, int dataIsLinearRGB)
{
  /* Fills data with 32 bits float RGBA values. The image is either a single RGB or
   * luminance element, or separate R, G and B elements. */
  BLI_assert(ELEM(logImage->numElements, 1, 3));

  float *elementData[3] = {};
  BLI_SCOPED_DEFER([&]() {
    for (float *element_data : elementData) {
      MEM_delete(element_data);
    }
  });

  for (int i = 0; i < logImage->numElements; i++) {
    elementData[i] = static_cast<float *>(imb_alloc_pixels(logImage->width,
                                                           logImage->height,
                                                           logImage->element[i].depth,
                                                           sizeof(float),
                                                           true,
                                                           __func__));
    if (elementData[i] == nullptr) {
      if (verbose) {
        printf("Cineon: Cannot allocate memory for elementData[%d]\n.", i);
      }
      return 1;
    }

    if (logImageElementGetData(logImage, logImage->element[i], elementData[i]) != 0) {
      if (verbose) {
        printf("Cineon: Cannot read elementData[%d]\n.", i);
      }
      return 1;
    }
  }

  if (logImage->numElements == 1) {
    return convertLogElementToRGBA(
        elementData[0], data, logImage, logImage->element[0], dataIsLinearRGB);
  }

  /* Interleave separate R, G and B elements into a single RGB element. */
  LogImageElement mergedElement = logImage->element[0];
  mergedElement.descriptor = descriptor_RGB;
  mergedElement.depth = 3;

  float *mergedData = static_cast<float *>(
      imb_alloc_pixels(logImage->width, logImage->height, 3, sizeof(float), true, __func__));
  if (mergedData == nullptr) {
    if (verbose) {
      printf("Cineon: Cannot allocate mergedData.\n");
    }
    return 1;
  }

  const size_t num = pixels_num(logImage);
  bld_logImageCore_interleave(
      elementData[0], num, elementData[1], num, elementData[2], num, mergedData, num * 3);

  const int returnValue = convertLogElementToRGBA(
      mergedData, data, logImage, mergedElement, dataIsLinearRGB);
  MEM_delete(mergedData);
  return returnValue;
}

}  // namespace blender
