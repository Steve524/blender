/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `uuid.blood`. Holds the random state and reads the clock. */

#include "BLI_assert.hh"
#include "BLI_uuid.hh"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <sstream>
#include <stdexcept>
#include <string>

#include "blender_blood.h"

namespace blender {

static_assert(sizeof(UUID) == 16, "expect UUIDs to be 128 bit exactly");
static_assert(sizeof(blender_uuid_Id) == sizeof(bUUID));

static blender_uuid_Id to_blood(const bUUID &uuid)
{
  blender_uuid_Id id = {};
  memcpy(&id, &uuid, sizeof(id));
  return id;
}

struct Halves {
  uint64_t low, high;
  Halves(const bUUID &uuid)
  {
    memcpy(this, &uuid, sizeof(*this));
  }
};

bUUID BLI_uuid_generate_random()
{
  static blender_uuid_Rng rng = []() {
    blender_uuid_Rng rng = {};
    timespec ts;
    timespec_get(&ts, TIME_UTC);
    /* XOR the nanosecond and second fields, just in case the clock only has seconds resolution. */
    bld_uuid_rng_seed(&rng, uint64_t(ts.tv_nsec) ^ uint64_t(ts.tv_sec));
    return rng;
  }();

  uint64_t halves[2] = {};
  bld_uuid_generate_random(&rng, &halves[0], &halves[1]);
  bUUID uuid;
  memcpy(&uuid, halves, sizeof(uuid));
  return uuid;
}

bUUID BLI_uuid_nil()
{
  return bUUID{};
}

bool BLI_uuid_is_nil(bUUID uuid)
{
  return BLI_uuid_equal(BLI_uuid_nil(), uuid);
}

bool BLI_uuid_equal(const bUUID uuid1, const bUUID uuid2)
{
  const Halves a(uuid1), b(uuid2);
  return bld_uuid_equal(a.low, a.high, b.low, b.high);
}

void BLI_uuid_format(char *buffer, const bUUID uuid)
{
  const blender_uuid_Id id = to_blood(uuid);
  bld_uuid_format(&id, reinterpret_cast<uint8_t *>(buffer), UUID_STRING_SIZE);
}

bool BLI_uuid_parse_string(bUUID *uuid, const char *buffer)
{
  /* `buffer` may be inside `uuid`. */
  blender_uuid_Id id = to_blood(*uuid);
  const bool ok = bld_uuid_parse(
      reinterpret_cast<const uint8_t *>(buffer), strlen(buffer), &id);
  memcpy(static_cast<void *>(uuid), &id, sizeof(*uuid));
  return ok;
}

std::ostream &operator<<(std::ostream &stream, bUUID uuid)
{
  stream << UUID(uuid).str();
  return stream;
}

UUID::UUID(const std::initializer_list<uint32_t> field_values)
{
  BLI_assert_msg(field_values.size() == 11, "UUID requires 5 regular fields + 6 `node` values");

  const auto *field_iter = field_values.begin();

  this->time_low = *field_iter++;
  this->time_mid = uint16_t(*field_iter++);
  this->time_hi_and_version = uint16_t(*field_iter++);
  this->clock_seq_hi_and_reserved = uint8_t(*field_iter++);
  this->clock_seq_low = uint8_t(*field_iter++);

  std::copy(field_iter, field_values.end(), this->node);
}

UUID::UUID(const StringRefNull string_formatted_uuid)
{
  if (!BLI_uuid_parse_string(this, string_formatted_uuid.c_str())) {
    std::stringstream ss;
    ss << "invalid UUID string " << string_formatted_uuid;
    throw std::runtime_error(ss.str());
  }
}

UUID::UUID(const bUUID &struct_uuid)
{
  *(static_cast<bUUID *>(this)) = struct_uuid;
}

std::string UUID::str() const
{
  std::string string(UUID_STRING_SIZE - 1, '\0');
  BLI_uuid_format(string.data(), *this);
  return string;
}

uint64_t UUID::hash() const
{
  const Halves halves(*this);
  return bld_uuid_hash(halves.low, halves.high);
}

bool operator==(const UUID uuid1, const UUID uuid2)
{
  return BLI_uuid_equal(uuid1, uuid2);
}

bool operator!=(const UUID uuid1, const UUID uuid2)
{
  return !(uuid1 == uuid2);
}

bool operator<(const UUID uuid1, const UUID uuid2)
{
  const Halves a(uuid1), b(uuid2);
  return bld_uuid_less(a.low, a.high, b.low, b.high);
}

}  // namespace blender
