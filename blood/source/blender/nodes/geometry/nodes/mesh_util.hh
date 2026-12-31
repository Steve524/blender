/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Meshes for the Blood geometry nodes in this folder. See `mesh_util.blood`. */

#pragma once

#include "BLI_index_mask.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

#include "DNA_mesh_types.h"

#include "blender_blood.h"

namespace blender::nodes {

template<typename BloodT, typename T> inline const BloodT *blood_cast(const Span<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<const BloodT *>(span.data());
}

template<typename BloodT, typename T> inline BloodT *blood_cast(const MutableSpan<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<BloodT *>(span.data());
}

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_VECTORS(span) blender::nodes::blood_cast<blender_vec3_V3>(span), size_t((span).size())
#define BLOOD_EDGES(span) \
  blender::nodes::blood_cast<blender_nodes_geo_mesh_Edge>(span), size_t((span).size())

/** Without faces, #Mesh::face_offsets gives no pointer but a size of 1, which Blood doesn't allow. */
inline Span<int> blood_face_offsets(const Mesh &mesh)
{
  return mesh.faces_num == 0 ? Span<int>() : mesh.face_offsets();
}

}  // namespace blender::nodes
