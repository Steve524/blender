/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `length_parameterize.blood`. Splits the samples over threads. */

#include <algorithm>

#include "BLI_length_parameterize.hh"
#include "BLI_task.hh"

#include "blender_blood.h"

namespace blender::length_parameterize {

static void sample_uniform_impl(const Span<float> lengths,
                                const bool include_end,
                                const bool reverse,
                                MutableSpan<int> r_segment_indices,
                                MutableSpan<float> r_factors)
{
  const int count = r_segment_indices.size();
  BLI_assert(count > 0);
  BLI_assert(lengths.size() >= 1);
  BLI_assert(std::is_sorted(lengths.begin(), lengths.end()));

  if (count == 1) {
    r_segment_indices[0] = reverse ? lengths.size() - 1 : 0;
    r_factors[0] = reverse ? 1.0f : 0.0f;
    return;
  }
  const float step_length = lengths.last() / (count - include_end);
  threading::parallel_for(IndexRange(count), 512, [&](const IndexRange range) {
    bld_length_parameterize_uniform(lengths.data(),
                                    lengths.size(),
                                    step_length,
                                    reverse,
                                    int(range.start()),
                                    r_segment_indices.data() + range.start(),
                                    range.size(),
                                    r_factors.data() + range.start(),
                                    range.size());
  });
}

void sample_uniform(const Span<float> accumulated_segment_lengths,
                    const bool include_last_point,
                    MutableSpan<int> r_segment_indices,
                    MutableSpan<float> r_factors)
{
  sample_uniform_impl(
      accumulated_segment_lengths, include_last_point, false, r_segment_indices, r_factors);
}

void sample_uniform_reverse(const Span<float> accumulated_segment_lengths,
                            const bool include_first_point,
                            MutableSpan<int> r_segment_indices,
                            MutableSpan<float> r_factors)
{
  sample_uniform_impl(
      accumulated_segment_lengths, include_first_point, true, r_segment_indices, r_factors);
}

void sample_at_lengths(const Span<float> accumulated_segment_lengths,
                       const Span<float> sample_lengths,
                       MutableSpan<int> r_segment_indices,
                       MutableSpan<float> r_factors)
{
  BLI_assert(
      std::is_sorted(accumulated_segment_lengths.begin(), accumulated_segment_lengths.end()));
  BLI_assert(std::is_sorted(sample_lengths.begin(), sample_lengths.end()));
  BLI_assert(sample_lengths.size() == r_segment_indices.size());
  BLI_assert(sample_lengths.size() == r_factors.size());

  threading::parallel_for(sample_lengths.index_range(), 512, [&](const IndexRange range) {
    bld_length_parameterize_at_lengths(accumulated_segment_lengths.data(),
                                       accumulated_segment_lengths.size(),
                                       sample_lengths.data() + range.start(),
                                       range.size(),
                                       r_segment_indices.data() + range.start(),
                                       range.size(),
                                       r_factors.data() + range.start(),
                                       range.size());
  });
}

}  // namespace blender::length_parameterize
