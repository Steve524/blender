/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ply_file_buffer_ascii.blood`. */

#include "BLI_array.hh"

#include "ply_file_buffer_ascii.hh"

#include "blender_blood.h"

namespace blender::io::ply {

/** Text for a few numbers. */
struct NumberText {
  uint8_t data[80];
  size_t len;

  /** The first number has a space before it if `space_first` is set. */
  NumberText(const std::initializer_list<float> values, const bool space_first)
      : len(bld_ply_writer_floats(values.begin(), values.size(), space_first, data, sizeof(data)))
  {
  }

  NumberText(const std::initializer_list<int> values, const bool space_first)
      : len(bld_ply_writer_ints(values.begin(), values.size(), space_first, data, sizeof(data)))
  {
  }

  Span<char> bytes() const
  {
    return {reinterpret_cast<const char *>(data), int64_t(len)};
  }
};

void FileBufferAscii::write_vertex(float x, float y, float z)
{
  write_bytes(NumberText({x, y, z}, false).bytes());
}

void FileBufferAscii::write_UV(float u, float v)
{
  write_bytes(NumberText({u, v}, true).bytes());
}

void FileBufferAscii::write_data(float v)
{
  write_bytes(NumberText({v}, true).bytes());
}

void FileBufferAscii::write_data(const void *value, PlyDataTypes type)
{
  int number = 0;
  switch (type) {
    case CHAR:
      number = *static_cast<const int8_t *>(value);
      break;
    case UCHAR:
      number = *static_cast<const uint8_t *>(value);
      break;
    case SHORT:
      number = *static_cast<const int16_t *>(value);
      break;
    case INT:
      number = *static_cast<const int32_t *>(value);
      break;
    case FLOAT:
      write_data(*static_cast<const float *>(value));
      return;
    default:
      BLI_assert_unreachable();
      return;
  }
  write_bytes(NumberText({number}, true).bytes());
}

void FileBufferAscii::write_vertex_normal(float nx, float ny, float nz)
{
  write_bytes(NumberText({nx, ny, nz}, true).bytes());
}

void FileBufferAscii::write_vertex_color(uchar r, uchar g, uchar b, uchar a)
{
  write_bytes(NumberText({int(r), int(g), int(b), int(a)}, true).bytes());
}

void FileBufferAscii::write_vertex_end()
{
  write_newline();
}

void FileBufferAscii::write_face(char count, Span<uint32_t> const &vertex_indices)
{
  Array<uint8_t, 512> text(vertex_indices.size() * 16 + 16, NoInitialization());
  const size_t len = bld_ply_writer_face(uint32_t(int(count)),
                                         vertex_indices.data(),
                                         size_t(vertex_indices.size()),
                                         text.data(),
                                         size_t(text.size()));
  write_bytes(Span<char>(reinterpret_cast<const char *>(text.data()), int64_t(len)));
}

void FileBufferAscii::write_edge(int first, int second)
{
  write_bytes(NumberText({first, second}, false).bytes());
  write_newline();
}

}  // namespace blender::io::ply
