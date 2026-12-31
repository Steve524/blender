/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `stl_import_ascii_reader.blood`. */

#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "stl_data.hh"
#include "stl_import_ascii_reader.hh"
#include "stl_import_mesh.hh"

#include "blender_blood.h"

namespace blender::io::stl {

/* The value used in `stl_import_ascii_reader.blood`. */
static_assert(sizeof(PackedTriangle) == 50);

static Vector<PackedTriangle> read_ascii_triangles(const Span<char> data)
{
  Vector<PackedTriangle> tris;
  blender_io_stl_reader_Progress progress{};
  /* The smallest facet with single digit numbers and single separators takes 86 bytes, so this
   * is enough for any well-formed file. Unused memory is never written to. */
  int64_t capacity = data.size() / 86 + 1;
  while (true) {
    tris.reserve(capacity);
    MutableSpan<PackedTriangle> buffer(tris.data(), capacity);
    const bool is_done = bld_stl_reader_read(reinterpret_cast<const uint8_t *>(data.data()),
                                             size_t(data.size()),
                                             reinterpret_cast<uint8_t *>(buffer.data()),
                                             size_t(buffer.size_in_bytes()),
                                             &progress);
    /* The triangles are in the reserved memory already. */
    tris.increase_size_by_unchecked(int64_t(progress.triangles_num) - tris.size());
    if (is_done) {
      return tris;
    }
    capacity *= 2;
  }
}

Mesh *read_stl_ascii(const Span<char> data, const bool use_custom_normals)
{
  const Vector<PackedTriangle> tris = read_ascii_triangles(data);
  return stl_mesh_from_triangles(tris, use_custom_normals);
}

}  // namespace blender::io::stl
