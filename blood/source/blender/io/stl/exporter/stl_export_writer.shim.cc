/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `stl_export_writer.blood`. Has the file, and writes binary triangles as they are. */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>

#include "stl_data.hh"
#include "stl_export_writer.hh"

#include "BLI_fileops.hh"

#include "blender_blood.h"

namespace blender::io::stl {

FileWriter::FileWriter(const char *filepath, bool ascii) : tris_num_(0), ascii_(ascii)
{
  file_ = BLI_fopen(filepath, "wb");
  if (file_ == nullptr) {
    throw std::runtime_error("STL export: failed to open file");
  }

  /* Write header */
  if (ascii_) {
    fputs("solid \n", file_);
  }
  else {
    const char header[BINARY_HEADER_SIZE] = {};
    fwrite(header, 1, BINARY_HEADER_SIZE, file_);
    /* Write placeholder for number of triangles, so that it can be updated later (after all
     * triangles have been written). */
    fwrite(&tris_num_, sizeof(uint32_t), 1, file_);
  }
}

FileWriter::~FileWriter()
{
  if (file_ == nullptr) {
    return;
  }
  if (ascii_) {
    fputs("endsolid \n", file_);
  }
  else {
    fseek(file_, BINARY_HEADER_SIZE, SEEK_SET);
    fwrite(&tris_num_, sizeof(uint32_t), 1, file_);
  }
  fclose(file_);
}

void FileWriter::write_triangle(const PackedTriangle &data)
{
  tris_num_++;
  if (ascii_) {
    float values[12];
    memcpy(values, &data, sizeof(values));
    /* A number is at most 15 characters. */
    char text[512];
    const size_t len = bld_stl_writer_triangle(
        values, std::size(values), reinterpret_cast<uint8_t *>(text), sizeof(text));
    fwrite(text, 1, len, file_);
  }
  else {
    fwrite(&data, sizeof(data), 1, file_);
  }
}

}  // namespace blender::io::stl
