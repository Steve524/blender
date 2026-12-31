/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `unit.blood`. Keeps a copy of the units, for the functions that return their texts.
 */

#include <cmath>
#include <cstring>
#include <string>

#include "BLI_array.hh"
#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "DNA_scene_types.h"

#include "BKE_unit.hh" /* own include */

#include "blender_blood.h"

namespace blender {

using PreferredUnits = blender_unit_Preferred;

/* The values in `unit.blood`. */
static_assert(B_UNIT_LENGTH == 1 && B_UNIT_MASS == 4 && B_UNIT_TIME == 6 && B_UNIT_CAMERA == 10 &&
              B_UNIT_TEMPERATURE == 12 && B_UNIT_WAVELENGTH_UM == 16 && B_UNIT_TYPE_TOT == 18);
static_assert(USER_UNIT_NONE == 0 && USER_UNIT_ADAPTIVE == 0xFF && USER_UNIT_ROT_RADIANS == 2);

#define UNIT_SYSTEM_TOT 3

static const uint8_t *text_data(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

static uint8_t *text_data(char *str)
{
  return reinterpret_cast<uint8_t *>(str);
}

/* -------------------------------------------------------------------- */
/** \name Units
 * \{ */

struct bUnitDef {
  enum { Name = 0, NameShort = 1, NameDisplay = 2, Identifier = 3 };
  char texts[4][48];
  blender_unit_Numbers numbers;
};

struct bUnitCollection {
  Array<bUnitDef> units;
  int base_unit = 0;

  /** The text, or null when there is none. */
  const char *text(const int index, const int which) const
  {
    const char *str = units[index].texts[which];
    return str[0] ? str : nullptr;
  }
};

/** Copies of the units in Blood. Collections without units are empty. */
struct bUnitSystems {
  bUnitCollection collections[UNIT_SYSTEM_TOT][B_UNIT_TYPE_TOT];

  bUnitSystems()
  {
    for (const int system : IndexRange(UNIT_SYSTEM_TOT)) {
      for (const int type : IndexRange(B_UNIT_TYPE_TOT)) {
        bUnitCollection &usys = collections[system][type];
        int length = 0;
        const uint64_t id = bld_unit_collection(system, type, &length, &usys.base_unit);
        if (id == 0) {
          continue;
        }
        usys.units = Array<bUnitDef>(length, bUnitDef{});
        for (const int index : usys.units.index_range()) {
          bUnitDef &unit = usys.units[index];
          unit.numbers = bld_unit_numbers(id, uint64_t(index));
          for (const int which : IndexRange(ARRAY_SIZE(unit.texts))) {
            const size_t len = bld_unit_text(id,
                                             uint64_t(index),
                                             which,
                                             text_data(unit.texts[which]),
                                             sizeof(unit.texts[which]));
            BLI_assert(len + 1 < sizeof(unit.texts[which]));
            UNUSED_VARS_NDEBUG(len);
          }
        }
      }
    }
  }
};

static const bUnitCollection *unit_get_system(const int system, const int type)
{
  static const bUnitSystems systems;
  if (system < 0 || system >= UNIT_SYSTEM_TOT || type < 0 || type >= B_UNIT_TYPE_TOT) {
    return nullptr;
  }
  const bUnitCollection &usys = systems.collections[system][type];
  return usys.units.is_empty() ? nullptr : &usys;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Numbers with Units
 * \{ */

static PreferredUnits preferred_units_from_UnitSettings(const UnitSettings &settings)
{
  PreferredUnits units = {0};
  units.system = settings.system;
  units.rotation = settings.system_rotation;
  units.length = settings.length_unit;
  units.mass = settings.mass_unit;
  units.time = settings.time_unit;
  units.temperature = settings.temperature_unit;
  return units;
}

/** Returns the length of the generated string. */
static size_t unit_as_string_main(MutableCStr str,
                                  double value,
                                  int prec,
                                  int type,
                                  bool split,
                                  bool pad,
                                  bool do_unit_suffix,
                                  const PreferredUnits &units)
{
  char nan[16] = "";
  if (!std::isfinite(value)) {
    SNPRINTF(nan, "%f", std::isnan(value) ? value : value - value);
  }
  return bld_unit_write(text_data(str.data()),
                        size_t(str.size()),
                        value,
                        prec,
                        type,
                        split,
                        pad,
                        do_unit_suffix,
                        &units,
                        text_data(nan),
                        strlen(nan));
}

size_t BKE_unit_value_as_string_adaptive(MutableCStr str,
                                         double value,
                                         int prec,
                                         int system,
                                         int type,
                                         bool split,
                                         bool pad,
                                         bool do_unit_suffix)
{
  PreferredUnits units;
  units.system = system;
  units.rotation = 0;
  units.length = USER_UNIT_ADAPTIVE;
  units.mass = USER_UNIT_ADAPTIVE;
  units.time = USER_UNIT_ADAPTIVE;
  units.temperature = USER_UNIT_ADAPTIVE;
  return unit_as_string_main(str, value, prec, type, split, pad, do_unit_suffix, units);
}

size_t BKE_unit_value_as_string(MutableCStr str,
                                double value,
                                int prec,
                                int type,
                                const UnitSettings &settings,
                                bool pad,
                                bool do_unit_suffix)
{
  bool do_split = (settings.flag & USER_UNIT_OPT_SPLIT) != 0;
  PreferredUnits units = preferred_units_from_UnitSettings(settings);
  return unit_as_string_main(str, value, prec, type, do_split, pad, do_unit_suffix, units);
}

size_t BKE_unit_value_as_string_scaled(MutableCStr str,
                                       double value,
                                       int prec,
                                       int type,
                                       const UnitSettings &settings,
                                       bool pad,
                                       bool do_unit_suffix)
{
  return BKE_unit_value_as_string(
      str, BKE_unit_value_scale(settings, type, value), prec, type, settings, pad, do_unit_suffix);
}

double BKE_unit_value_scale(const UnitSettings &settings, const int unit_type, double value)
{
  /* As in the upstream file, a call to Blood would take longer than this. */
  if (settings.system == USER_UNIT_NONE) {
    /* Never apply scale_length when not using a unit setting! */
    return value;
  }

  switch (unit_type) {
    case B_UNIT_LENGTH:
    case B_UNIT_VELOCITY:
    case B_UNIT_ACCELERATION:
      return value * double(settings.scale_length);
    case B_UNIT_AREA:
    case B_UNIT_POWER:
      return value * pow(settings.scale_length, 2);
    case B_UNIT_VOLUME:
    case B_UNIT_MASS:
      return value * pow(settings.scale_length, 3);
    default:
      /* Camera focal lengths and wavelengths don't depend on the scale of the scene. */
      return value;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Units in Expressions
 * \{ */

bool BKE_unit_string_contains_unit(const char *str, int type)
{
  return bld_unit_is_in_text(text_data(str), strlen(str), type);
}

double BKE_unit_apply_preferred_unit(const UnitSettings &settings, int type, double value)
{
  PreferredUnits units = preferred_units_from_UnitSettings(settings);
  const int index = bld_unit_preferred_index(type, &units);
  if (index == -1) {
    /* Base unit shouldn't have a bias. */
    return value * BKE_unit_base_scalar(units.system, type) + 0.0;
  }
  const bUnitDef &unit = unit_get_system(units.system, type)->units[index];
  return value * unit.numbers.scalar + unit.numbers.bias;
}

bool BKE_unit_replace_string(
    MutableCStr str, const char *str_prev, double scale_pref, int system, int type)
{
  /* Blood does not allow the texts to overlap. */
  const std::string prev = str_prev ? str_prev : "";
  return bld_unit_replace(text_data(str.data()),
                          size_t(str.size()),
                          text_data(prev.c_str()),
                          prev.size(),
                          scale_pref,
                          system,
                          type);
}

void BKE_unit_name_to_alt(MutableCStr str, const char *orig_str, int system, int type)
{
  /* Blood does not allow the texts to overlap. */
  const std::string orig = orig_str;
  bld_unit_name_to_alt(text_data(str.data()),
                       size_t(str.size()),
                       text_data(orig.c_str()),
                       orig.size(),
                       system,
                       type);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Access to the Units
 * \{ */

double BKE_unit_closest_scalar(double value, int system, int type)
{
  return bld_unit_closest_scalar(value, system, type);
}

double BKE_unit_base_scalar(int system, int type)
{
  const bUnitCollection *usys = unit_get_system(system, type);
  return usys ? usys->units[usys->base_unit].numbers.scalar : 1.0;
}

bool BKE_unit_is_valid(int system, int type)
{
  return !(system < 0 || system > UNIT_SYSTEM_TOT || type < 0 || type > B_UNIT_TYPE_TOT);
}

bool BKE_unit_system_has_type(int system, int type)
{
  return unit_get_system(system, type) != nullptr;
}

void BKE_unit_system_get(int system, int type, void const **r_usys_pt, int *r_len)
{
  const bUnitCollection *usys = unit_get_system(system, type);
  *r_usys_pt = usys;

  if (usys == nullptr) {
    *r_len = 0;
    return;
  }

  *r_len = int(usys->units.size());
}

int BKE_unit_base_get(const void *usys_pt)
{
  return (static_cast<bUnitCollection *>(const_cast<void *>(usys_pt)))->base_unit;
}

int BKE_unit_base_of_type_get(int system, int type)
{
  return unit_get_system(system, type)->base_unit;
}

int BKE_preffered_unit_of_type_or_base_get(const UnitSettings &settings, int type)
{
  PreferredUnits units = preferred_units_from_UnitSettings(settings);
  const int unit_index = bld_unit_preferred_index(type, &units);
  if (unit_index == -1) {
    return BKE_unit_base_of_type_get(units.system, type);
  }
  return unit_index;
}

const char *BKE_unit_name_get(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  return usys->units[index].texts[bUnitDef::Name];
}
const char *BKE_unit_display_name_get(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  return usys->text(index, bUnitDef::NameDisplay);
}
const char *BKE_unit_display_name_short_get(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  return usys->units[index].texts[bUnitDef::NameShort];
}
const char *BKE_unit_identifier_get(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  const char *identifier = usys->text(index, bUnitDef::Identifier);
  BLI_assert_msg(identifier, "identifier for this unit is not specified yet");
  return identifier;
}

double BKE_unit_scalar_get(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  return usys->units[index].numbers.scalar;
}

bool BKE_unit_is_suppressed(const void *usys_pt, int index)
{
  const bUnitCollection *usys = static_cast<const bUnitCollection *>(usys_pt);
  BLI_assert(uint(index) < uint(usys->units.size()));
  return usys->units[index].numbers.is_suppressed;
}

bool BKE_unit_is_adaptive(const UnitSettings &settings, int type)
{
  PreferredUnits units = preferred_units_from_UnitSettings(settings);
  return bld_unit_is_adaptive(type, &units);
}

UnitConversion BKE_unit_preferred_conversion_get(const UnitSettings &settings, int unit_type)
{
  const PreferredUnits units = preferred_units_from_UnitSettings(settings);
  const bUnitCollection *usys = unit_get_system(units.system, unit_type);
  if (usys == nullptr) {
    return {};
  }
  /* An adaptive unit is picked per value at display time. */
  const int index = bld_unit_preferred_index(unit_type, &units);
  const bUnitDef &unit = usys->units[index == -1 ? usys->base_unit : index];
  return {unit.numbers.scalar, unit.numbers.bias};
}

/** \} */

}  // namespace blender
