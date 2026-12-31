/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `gpu_vertex_format_normals.blood`. */

#include "BLI_assert.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"

#include "GPU_attribute_convert.hh"

#include "blender_blood.h"

namespace blender::gpu {

template<> void convert_normals(const Span<float3> src, MutableSpan<int1010102_norm> dst)
{
  threading::parallel_for(src.index_range(), 2048, [&](const IndexRange range) {
    bld_gpu_vertex_format_normals_10(
        reinterpret_cast<const blender_geom_V3 *>(src.data() + range.start()),
        range.size(),
        reinterpret_cast<uint32_t *>(dst.data() + range.start()),
        range.size());
  });
}

template<> void convert_normals(const Span<float3> src, MutableSpan<short4> dst)
{
  /* Blood writes each normal as one 64 bit value. Vertex buffers are aligned enough for that. */
  BLI_assert(uintptr_t(dst.data()) % alignof(uint64_t) == 0);
  threading::parallel_for(src.index_range(), 2048, [&](const IndexRange range) {
    bld_gpu_vertex_format_normals_16(
        reinterpret_cast<const blender_geom_V3 *>(src.data() + range.start()),
        range.size(),
        reinterpret_cast<uint64_t *>(dst.data() + range.start()),
        range.size());
  });
}

}  // namespace blender::gpu
