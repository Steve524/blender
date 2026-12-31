/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `structure_of_array_conversion.blood`. */

#include "BLI_structure_of_array_conversion.hh"

#include "blender_blood.h"

namespace blender {

template<typename T> static const T *in(const void *data)
{
  return static_cast<const T *>(data);
}

template<typename T> static T *out(void *data)
{
  return static_cast<T *>(data);
}

void aos_to_soa_3x4byte(const int64_t size,
                        const void *__restrict src,
                        void *__restrict a,
                        void *__restrict b,
                        void *__restrict c)
{
  if (size > 0) {
    bld_soa_split_3(in<blender_soa_Triple>(src),
                    size,
                    out<uint32_t>(a),
                    size,
                    out<uint32_t>(b),
                    size,
                    out<uint32_t>(c),
                    size);
  }
}

void soa_to_aos_3x4byte(const int64_t size,
                        const void *__restrict a,
                        const void *__restrict b,
                        const void *__restrict c,
                        void *__restrict dst)
{
  if (size > 0) {
    bld_soa_join_3(in<uint32_t>(a),
                   size,
                   in<uint32_t>(b),
                   size,
                   in<uint32_t>(c),
                   size,
                   out<blender_soa_Triple>(dst),
                   size);
  }
}

void aos_to_soa_4x4byte(const int64_t size,
                        const void *__restrict src,
                        void *__restrict a,
                        void *__restrict b,
                        void *__restrict c,
                        void *__restrict d)
{
  if (size > 0) {
    bld_soa_split_4(in<blender_soa_Quad>(src),
                    size,
                    out<uint32_t>(a),
                    size,
                    out<uint32_t>(b),
                    size,
                    out<uint32_t>(c),
                    size,
                    out<uint32_t>(d),
                    size);
  }
}

void soa_to_aos_4x4byte(const int64_t size,
                        const void *__restrict a,
                        const void *__restrict b,
                        const void *__restrict c,
                        const void *__restrict d,
                        void *__restrict dst)
{
  if (size > 0) {
    bld_soa_join_4(in<uint32_t>(a),
                   size,
                   in<uint32_t>(b),
                   size,
                   in<uint32_t>(c),
                   size,
                   in<uint32_t>(d),
                   size,
                   out<blender_soa_Quad>(dst),
                   size);
  }
}

}  // namespace blender
