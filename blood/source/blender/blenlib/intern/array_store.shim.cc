/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `array_store.blood`: the handles that the rest of Blender uses. */

#include <mutex>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_listbase.hh"
#include "BLI_vector.hh"

#include "BLI_array_store.hh" /* Own include. */

#include "blender_blood.h"

namespace blender {

struct BArrayStore {
  uint stride;
  uint chunk_count;
  /** Handle of the store in Blood, which can only be used by one thread at a time. */
  uint64_t blood;
  std::mutex mutex;
  ListBaseT<BArrayState> states;
};

struct BArrayState {
  /** Linked list in #BArrayStore.states. */
  BArrayState *next, *prev;
  BArrayStore *store;
  /** The chunks of this array. Can be the same for equal states. */
  uint64_t list;
  size_t size;
};

BArrayStore *BLI_array_store_create(const uint stride, const uint chunk_count)
{
  BLI_assert(stride > 0 && chunk_count > 0);
  BArrayStore *bs = MEM_new<BArrayStore>(__func__);
  bs->stride = stride;
  bs->chunk_count = chunk_count;
  bs->states.clear_no_delete();
  bs->blood = bld_array_store_new(stride, chunk_count);
  return bs;
}

static void array_store_free_data(BArrayStore *bs)
{
  bld_array_store_free(bs->blood);
  for (BArrayState *state = bs->states.first(), *state_next; state; state = state_next) {
    state_next = state->next;
    MEM_delete(state);
  }
}

void BLI_array_store_destroy(BArrayStore *bs)
{
  array_store_free_data(bs);
  MEM_delete(bs);
}

void BLI_array_store_clear(BArrayStore *bs)
{
  array_store_free_data(bs);
  bs->states.clear_no_delete();
  bs->blood = bld_array_store_new(bs->stride, bs->chunk_count);
}

size_t BLI_array_store_calc_size_expanded_get(const BArrayStore *bs)
{
  std::scoped_lock lock(const_cast<BArrayStore *>(bs)->mutex);
  return size_t(bld_array_store_expanded_size(bs->blood));
}

size_t BLI_array_store_calc_size_compacted_get(const BArrayStore *bs)
{
  std::scoped_lock lock(const_cast<BArrayStore *>(bs)->mutex);
  return size_t(bld_array_store_compacted_size(bs->blood));
}

BArrayState *BLI_array_store_state_add(BArrayStore *bs,
                                       const void *data,
                                       const size_t data_len,
                                       const BArrayState *state_reference)
{
  /* Ensure we're aligned to the stride. */
  BLI_assert((data_len % bs->stride) == 0);
  BArrayState *state = MEM_new_zeroed<BArrayState>(__func__);
  state->store = bs;
  state->size = data_len;

  std::scoped_lock lock(bs->mutex);
  state->list = bld_array_store_add(bs->blood,
                                    static_cast<const uint8_t *>(data),
                                    data_len,
                                    state_reference ? int64_t(state_reference->list) : -1);
  BLI_addtail(&bs->states, state);
  return state;
}

void BLI_array_store_state_remove(BArrayStore *bs, BArrayState *state)
{
  {
    std::scoped_lock lock(bs->mutex);
    bld_array_store_remove(bs->blood, state->list);
    BLI_remlink(&bs->states, state);
  }
  MEM_delete(state);
}

size_t BLI_array_store_state_size_get(const BArrayState *state)
{
  return state->size;
}

void BLI_array_store_state_data_get(const BArrayState *state, void *data)
{
  std::scoped_lock lock(state->store->mutex);
  bld_array_store_read(
      state->store->blood, state->list, static_cast<uint8_t *>(data), state->size);
}

Array<uint8_t> BLI_array_store_state_data_get(const BArrayState *state)
{
  Array<uint8_t> data(int64_t(state->size), NoInitialization{});
  BLI_array_store_state_data_get(state, data.data());
  return data;
}

bool BLI_array_store_is_valid(BArrayStore *bs)
{
  Vector<uint64_t> lists;
  for (const BArrayState &state : bs->states) {
    lists.append(state.list);
  }
  std::scoped_lock lock(bs->mutex);
  return bld_array_store_is_valid(bs->blood, lists.data(), size_t(lists.size()));
}

}  // namespace blender
