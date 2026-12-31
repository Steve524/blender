/* SPDX-FileCopyrightText: 1995 Free Software Foundation, Inc.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `hash_md5.blood`. Reads the stream, since `FILE` belongs to the C runtime. */

#include <cstdio>
#include <cstring>

#include "BLI_hash_md5.hh"

#include "blender_blood.h"

namespace blender {

int BLI_hash_md5_stream(FILE *stream, void *resblock)
{
  constexpr size_t block_size = 4096; /* Must be a multiple of 64. */
  uint8_t buffer[block_size];
  uint64_t total = 0;
  blender_hash_md5_Ctx ctx = {};
  bld_hash_md5_stream_begin(&ctx);

  while (true) {
    size_t sum = 0;
    size_t n;
    do {
      n = fread(buffer, 1, block_size - sum, stream);
      sum += n;
    } while (sum < block_size && n != 0);

    if (n == 0 && ferror(stream)) {
      return 1;
    }
    total += sum;
    if (n == 0) {
      uint8_t digest[16];
      bld_hash_md5_stream_end(&ctx, buffer, sum, total, digest, sizeof(digest));
      memcpy(resblock, digest, sizeof(digest));
      return 0;
    }
    bld_hash_md5_stream_update(&ctx, buffer, block_size);
  }
}

void *BLI_hash_md5_buffer(const char *buffer, size_t len, void *resblock)
{
  /* `resblock` may be inside `buffer`. */
  uint8_t digest[16];
  bld_hash_md5_buffer(reinterpret_cast<const uint8_t *>(buffer), len, digest, sizeof(digest));
  return memcpy(resblock, digest, sizeof(digest));
}

char *BLI_hash_md5_to_hexdigest(const void *resblock, char r_hex_digest[33])
{
  uint8_t digest[16];
  memcpy(digest, resblock, sizeof(digest));
  bld_hash_md5_to_hexdigest(
      digest, sizeof(digest), reinterpret_cast<uint8_t *>(r_hex_digest), 33);
  return r_hex_digest;
}

}  // namespace blender
