/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Zlib */

/* C++ side of `md5.blood`. */

#include "util/md5.h"
#include "util/log.h"
#include "util/path.h"

#include <cstdio>
#include <cstring>

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

MD5Hash::MD5Hash()
{
  static_assert(sizeof(MD5Hash) == sizeof(cycles_md5_State));
  count[0] = count[1] = 0;
  abcd[0] = 0x67452301;
  abcd[1] = 0xefcdab89;
  abcd[2] = 0x98badcfe;
  abcd[3] = 0x10325476;
}

MD5Hash::~MD5Hash() = default;

void MD5Hash::append(const uint8_t *data, const int nbytes)
{
  if (nbytes <= 0) {
    return;
  }
  /* Most appended data is small, and only needs a copy. */
  const uint32_t offset = (count[0] >> 3) & 63;
  if (offset + uint32_t(nbytes) < 64) {
    const uint32_t bits = uint32_t(nbytes) << 3;
    count[0] += bits;
    count[1] += (count[0] < bits);
    memcpy(buf + offset, data, nbytes);
    return;
  }
  bld_md5_append(reinterpret_cast<cycles_md5_State *>(this), data, nbytes);
}

void MD5Hash::append(const string &str)
{
  if (!str.empty()) {
    append((const uint8_t *)str.c_str(), str.size());
  }
}

bool MD5Hash::append_file(const string &filepath)
{
  FILE *f = path_fopen(filepath, "rb");
  if (!f) {
    LOG_ERROR << "MD5: failed to open file " << filepath;
    return false;
  }

  const size_t buffer_size = 1024;
  uint8_t buffer[buffer_size];
  size_t n;
  do {
    n = fread(buffer, 1, buffer_size, f);
    append(buffer, n);
  } while (n == buffer_size);

  const bool success = (ferror(f) == 0);
  fclose(f);
  return success;
}

string MD5Hash::get_hex()
{
  uint8_t hex[32];
  bld_md5_hex(reinterpret_cast<cycles_md5_State *>(this), hex, sizeof(hex));
  return string(reinterpret_cast<const char *>(hex), sizeof(hex));
}

string util_md5_string(const string &str)
{
  MD5Hash md5;
  md5.append((uint8_t *)str.c_str(), str.size());
  return md5.get_hex();
}

CCL_NAMESPACE_END
