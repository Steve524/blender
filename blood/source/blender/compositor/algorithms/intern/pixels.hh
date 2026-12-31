/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Results as flat arrays of floats, for the ports in this folder. */

#pragma once

#include "BLI_generic_pointer.hh"
#include "BLI_index_range.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"

#include "COM_result.hh"

#include "blender_blood.h"

namespace blender::compositor {

/* A single value is an array of one pixel. */
inline Span<float> blood_pixels(const Result &result)
{
  if (result.is_single_value()) {
    const GPointer value = result.single_value();
    return Span<float>(static_cast<const float *>(value.get()),
                       value.type()->size / int64_t(sizeof(float)));
  }
  const GSpan data = result.cpu_data();
  return Span<float>(static_cast<const float *>(data.data()),
                     data.size_in_bytes() / int64_t(sizeof(float)));
}

inline MutableSpan<float> blood_pixels_for_write(Result &result)
{
  const GMutableSpan data = result.cpu_data_for_write();
  return MutableSpan<float>(static_cast<float *>(data.data()),
                            data.size_in_bytes() / int64_t(sizeof(float)));
}

/* Split the rows of an output over threads. The function gets the index of the first row and the
 * floats of all rows in the range. */
template<typename Function>
inline void blood_parallel_rows(Result &output, const int64_t grain_size, const Function &function)
{
  const int64_t rows = output.domain().data_size.y;
  const MutableSpan<float> pixels = blood_pixels_for_write(output);
  if (pixels.is_empty()) {
    return;
  }
  const int64_t row_size = pixels.size() / rows;
  threading::parallel_for(IndexRange(rows), grain_size, [&](const IndexRange range) {
    function(range.start(), pixels.slice(range.start() * row_size, range.size() * row_size));
  });
}

/* Rows per task for passes that write transposed. Must not be less than `STRIP` in
 * `transposed.blood`, or the strips get smaller. */
constexpr int64_t BLOOD_STRIP_GRAIN = 64;

}  // namespace blender::compositor
