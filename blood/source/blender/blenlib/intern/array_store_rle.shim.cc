/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `array_store_rle.blood`: the memory. */

#include <cstring>

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_vector.hh"

#include "BLI_array_store.hh" /* Own include. */

#include "blender_blood.h"

namespace blender {

/* The empty block at the end. */
static constexpr size_t terminator_size = sizeof(uint64_t[2]);
static_assert(sizeof(size_t) == sizeof(uint64_t));

Array<uint8_t> BLI_array_store_rle_encode(const uint8_t *data_dec,
                                          const size_t data_dec_len,
                                          const size_t data_enc_extra_size)
{
  blender_array_store_rle_Search search = {};
  Vector<blender_array_store_rle_Block, 128> blocks;
  while (search.offset < data_dec_len) {
    /* Most arrays have few blocks, so start small. */
    const int64_t start = blocks.size();
    blocks.resize(std::max<int64_t>(128, start * 2));
    const uint64_t found = bld_array_store_rle_find_blocks(
        data_dec, data_dec_len, &search, blocks.data() + start, size_t(blocks.size() - start));
    if (found == 0) {
      BLI_assert_unreachable();
      break;
    }
    blocks.resize(start + int64_t(found));
  }

  Array<uint8_t> data_enc(int64_t(data_enc_extra_size + search.encoded_size + terminator_size),
                          NoInitialization{});
  bld_array_store_rle_encode(blocks.data(),
                             size_t(blocks.size()),
                             data_dec,
                             data_dec_len,
                             data_enc.data() + data_enc_extra_size,
                             search.encoded_size);
  memset(data_enc.data() + data_enc_extra_size + search.encoded_size, 0x0, terminator_size);
  return data_enc;
}

void BLI_array_store_rle_decode(const uint8_t *data_enc,
                                const size_t data_enc_len,
                                void *data_dec_v,
                                const size_t data_dec_len)
{
  bld_array_store_rle_decode(
      data_enc, data_enc_len, static_cast<uint8_t *>(data_dec_v), data_dec_len);
}

}  // namespace blender
