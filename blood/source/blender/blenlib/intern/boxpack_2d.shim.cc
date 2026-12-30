/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `boxpack_2d.blood`. */

#include <cstddef>
#include <cstdlib>

#include "BLI_boxpack_2d.hh"
#include "BLI_listbase.hh"
#include "BLI_sys_types.hh"
#include "BLI_vector.hh"

#include "blender_blood.h"

namespace blender {

using Box = blender_boxpack_2d_PackBox;

static_assert(sizeof(void *) != 8 || sizeof(BoxPack) == sizeof(Box));
static_assert(sizeof(void *) != 8 || offsetof(BoxPack, index) == offsetof(Box, index));

/* Largest to smallest. */
static int box_areasort(const void *p1, const void *p2)
{
  const BoxPack *b1 = static_cast<const BoxPack *>(p1);
  const BoxPack *b2 = static_cast<const BoxPack *>(p2);
  const float a1 = b1->w * b1->h;
  const float a2 = b2->w * b2->h;
  return (a1 < a2) ? 1 : (a1 > a2) ? -1 : 0;
}

void BLI_box_pack_2d(
    BoxPack *boxarray, const uint len, const bool sort_boxes, float *r_tot_x, float *r_tot_y)
{
  if (sort_boxes && len) {
    /* The sort stays here: boxes of the same area are common, and which one comes first
     * depends on the C library. */
    qsort(boxarray, size_t(len), sizeof(BoxPack), box_areasort);
  }
  const blender_boxpack_2d_PackSize size = bld_boxpack_2d_pack(reinterpret_cast<Box *>(boxarray),
                                                               len);
  *r_tot_x = size.x;
  *r_tot_y = size.y;
  for (uint i = 0; i < len; i++) {
    boxarray[i].v[0] = boxarray[i].v[1] = boxarray[i].v[2] = boxarray[i].v[3] = nullptr;
  }
}

void BLI_box_pack_2d_fixedarea(ListBaseT<FixedSizeBoxPack> *boxes,
                               int width,
                               int height,
                               ListBaseT<FixedSizeBoxPack> *packed)
{
  Vector<blender_boxpack_2d_FixedBox> items;
  for (const FixedSizeBoxPack &box : *boxes) {
    items.append({box.x, box.y, box.w, box.h, 0});
  }
  bld_boxpack_2d_pack_fixed_area(items.data(), size_t(items.size()), width, height);

  int64_t i = 0;
  for (FixedSizeBoxPack &box : boxes->items_mutable()) {
    const blender_boxpack_2d_FixedBox &item = items[i++];
    if (item.packed) {
      box.x = item.x;
      box.y = item.y;
      BLI_remlink(boxes, &box);
      BLI_addtail(packed, &box);
    }
  }
}

}  // namespace blender
