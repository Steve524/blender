/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ply_import_buffer.blood`. Has the file and the memory. */

#include "ply_import_buffer.hh"

#include "BLI_fileops.hh"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "blender_blood.h"

namespace blender::io::ply {

using BloodState = blender_io_ply_buffer_State;

/* The results in `ply_import_buffer.blood`. */
enum { STATUS_OK = 0, STATUS_END_OF_FILE = 1, STATUS_LONG_LINE = 2 };

static uint64_t read_file(const uint64_t ctx, uint8_t *dst, const size_t size)
{
  return fread(dst, 1, size, reinterpret_cast<FILE *>(ctx));
}

static uint8_t *bytes(Array<char> &buffer)
{
  return reinterpret_cast<uint8_t *>(buffer.data());
}

PlyReadBuffer::PlyReadBuffer(const char *file_path, size_t read_buffer_size)
    : buffer_(read_buffer_size), read_buffer_size_(read_buffer_size)
{
  file_ = BLI_fopen(file_path, "rb");
}

PlyReadBuffer::~PlyReadBuffer()
{
  if (file_ != nullptr) {
    fclose(file_);
  }
}

void PlyReadBuffer::after_header(bool is_binary)
{
  is_binary_ = is_binary;
}

Span<char> PlyReadBuffer::read_line()
{
  return try_read_line().value_or(Span<char>());
}

/* The members as the state for Blood, which is stored back afterwards. */
#define BLOOD_STATE_BEGIN() \
  BloodState state = {}; \
  state.ctx = uint64_t(file_); \
  state.read = uint64_t(&read_file); \
  state.pos = uint64_t(pos_); \
  state.used = uint64_t(buf_used_); \
  state.last_newline = uint64_t(last_newline_); \
  state.at_eof = at_eof_ || file_ == nullptr; \
  state.is_binary = is_binary_

#define BLOOD_STATE_END() \
  pos_ = int(state.pos); \
  buf_used_ = int(state.used); \
  last_newline_ = int(state.last_newline); \
  at_eof_ = state.at_eof

std::optional<Span<char>> PlyReadBuffer::try_read_line()
{
  if (is_binary_) {
    throw std::runtime_error("PLY read_line should not be used in binary mode");
  }
  BLOOD_STATE_BEGIN();
  blender_io_ply_buffer_Line line = {};
  const int status = bld_ply_import_buffer_next_line(
      &state, bytes(buffer_), read_buffer_size_, &line);
  BLOOD_STATE_END();
  if (status == STATUS_LONG_LINE) {
    throw std::runtime_error("PLY text line did not fit into the read buffer");
  }
  if (status == STATUS_END_OF_FILE) {
    return std::nullopt;
  }
  return Span<char>(buffer_.data() + line.start, int64_t(line.end - line.start));
}

bool PlyReadBuffer::read_bytes(void *dst, size_t size)
{
  /* Most reads are a few bytes that are in the buffer already, so don't call Blood for those. */
  if (size <= size_t(buf_used_ - pos_)) {
    memcpy(dst, buffer_.data() + pos_, size);
    pos_ += int(size);
    return true;
  }
  BLOOD_STATE_BEGIN();
  const int status = bld_ply_import_buffer_read_bytes(
      &state, bytes(buffer_), read_buffer_size_, static_cast<uint8_t *>(dst), size);
  BLOOD_STATE_END();
  return status == STATUS_OK;
}

}  // namespace blender::io::ply
