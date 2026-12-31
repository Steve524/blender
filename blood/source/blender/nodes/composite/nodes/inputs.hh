/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Inputs for the Blood functions that change one color at a time. See `inputs.blood`. */

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "NOD_menu_value.hh"

#include "blender_blood.h"

namespace blender::nodes {

/* How many pixels one call is for. */
constexpr int64_t BLOOD_CHUNK_SIZE = 256;

class BloodInputs {
 private:
  using Input = blender_nodes_composite_inputs_Input;

  Vector<float, 2048> values_;
  Vector<Input, 32> inputs_;

  void set(const int64_t offset, const float value)
  {
    values_[offset] = value;
  }
  void set(const int64_t offset, const bool value)
  {
    values_[offset] = value ? 1.0f : 0.0f;
  }
  void set(const int64_t offset, const MenuValue value)
  {
    values_[offset] = float(value.value);
  }
  template<typename T> void set(const int64_t offset, const T &color)
  {
    static_assert(sizeof(T) == sizeof(float[4]));
    memcpy(&values_[offset], &color, sizeof(T));
  }

  template<typename T> static constexpr int channels()
  {
    return sizeof(T) == sizeof(float[4]) ? 4 : 1;
  }

 public:
  void clear()
  {
    values_.clear();
    inputs_.clear();
  }

  template<typename T> void add(const VArray<T> &varray, const IndexMask &chunk)
  {
    const int64_t offset = values_.size();
    if (const std::optional<T> value = varray.get_if_single()) {
      inputs_.append({int(offset), 0});
      values_.resize(offset + channels<T>());
      this->set(offset, *value);
      return;
    }
    inputs_.append({int(offset), channels<T>()});
    values_.resize(offset + chunk.size() * channels<T>());
    if constexpr (std::is_same_v<T, float> || channels<T>() == 4) {
      varray.materialize_compressed_to_uninitialized(
          chunk, MutableSpan(reinterpret_cast<T *>(&values_[offset]), chunk.size()));
    }
    else {
      chunk.foreach_index(
          [&](const int64_t i, const int64_t pos) { this->set(offset + pos, varray[i]); });
    }
  }

  /** Values that are the same for all pixels, or `channels` of them for each pixel. */
  void add(const Span<float> values, const int channels, const bool is_single)
  {
    inputs_.append({int(values_.size()), is_single ? 0 : channels});
    values_.extend(values);
  }

  Span<float> values() const
  {
    return values_;
  }

  Span<Input> inputs() const
  {
    return inputs_;
  }
};

/** Calls `function` with chunks of the mask, and an array of colors to write. */
template<typename Color, typename Function>
inline void blood_foreach_chunk(const IndexMask &mask,
                                MutableSpan<Color> result,
                                const Function &function)
{
  static_assert(sizeof(Color) == sizeof(float[4]));
  std::array<float, BLOOD_CHUNK_SIZE * 4> buffer;
  for (int64_t start = 0; start < mask.size(); start += BLOOD_CHUNK_SIZE) {
    const IndexMask chunk = mask.slice(start, std::min(BLOOD_CHUNK_SIZE, mask.size() - start));
    if (const std::optional<IndexRange> range = chunk.to_range()) {
      function(chunk, reinterpret_cast<float *>(&result[range->start()]));
      continue;
    }
    function(chunk, buffer.data());
    chunk.foreach_index(
        [&](const int64_t i, const int64_t pos) { memcpy(&result[i], &buffer[pos * 4], 16); });
  }
}

}  // namespace blender::nodes
