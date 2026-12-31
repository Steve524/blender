/* SPDX-FileCopyrightText: 2017 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `string_utils.blood`. Allocates the results and calls the user back. */

#include <cstring>
#include <optional>
#include <string>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_listbase.hh"
#include "BLI_string.hh"
#include "BLI_string_utils.hh"
#include "BLI_utildefines.hh"

#include "DNA_listBase.h"

#include "blender_blood.h"

namespace blender {

static const uint8_t *text_data(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

static uint8_t *text_data(char *str)
{
  return reinterpret_cast<uint8_t *>(str);
}

/** Input text for a function that writes to `out`. Blood does not allow them to overlap, so in
 * that case this is a copy. */
class Input {
  std::string copy_;

 public:
  const uint8_t *data;

  Input(const char *str, const size_t size, const MutableCStr out) : data(text_data(str))
  {
    if (str < out.data() + out.size() && out.data() < str + size) {
      copy_.assign(str, size);
      data = text_data(copy_.data());
    }
  }
};

static const uint64_t *array_data(const char *const *strings)
{
  static_assert(sizeof(const char *) == sizeof(uint64_t));
  return reinterpret_cast<const uint64_t *>(strings);
}

/* -------------------------------------------------------------------- */
/** \name String Replace
 * \{ */

char *BLI_string_replaceN(const char *__restrict str,
                          const char *__restrict substr_old,
                          const char *__restrict substr_new)
{
  BLI_assert(substr_old[0] != '\0');
  const size_t len = strlen(str), len_old = strlen(substr_old), len_new = strlen(substr_new);
  const uint8_t *text = text_data(str), *old = text_data(substr_old), *neu = text_data(substr_new);

  const int64_t size = bld_string_utils_replaced_size(text, len, old, len_old, neu, len_new);
  if (size == -1) {
    return BLI_strdupn(str, len);
  }
  char *result = MEM_new_array_uninitialized<char>(size_t(size) + 1, __func__);
  bld_string_utils_replace(text, len, old, len_old, neu, len_new, text_data(result), size_t(size));
  result[size] = '\0';
  return result;
}

void BLI_string_replace(std::string &haystack, const StringRef needle, const StringRef other)
{
  const uint8_t *text = text_data(haystack.data());
  const uint8_t *old = text_data(needle.data()), *neu = text_data(other.data());
  const size_t len_old = size_t(needle.size()), len_new = size_t(other.size());

  const int64_t size = bld_string_utils_replaced_size(
      text, haystack.size(), old, len_old, neu, len_new);
  if (size == -1) {
    return;
  }
  std::string result(size_t(size), '\0');
  bld_string_utils_replace(
      text, haystack.size(), old, len_old, neu, len_new, text_data(result.data()), result.size());
  haystack = std::move(result);
}

std::string BLI_string_pad_number_sign(const blender::StringRef str)
{
  std::string result(size_t(str.size()) + 4, '\0');
  result.resize(bld_string_utils_pad_number_sign(
      text_data(str.data()), size_t(str.size()), text_data(result.data()), result.size()));
  return result;
}

void BLI_string_replace_char(char *str, char src, char dst)
{
  bld_string_utils_replace_char(text_data(str), strlen(str), uint8_t(src), uint8_t(dst));
}

bool BLI_string_replace_table_exact(MutableCStr string,
                                    const char *replace_table[][2],
                                    int replace_table_len)
{
  BLI_string_debug_size_after_nil(string);
  if (replace_table_len <= 0) {
    return false;
  }
  return bld_string_utils_replace_table_exact(text_data(string.data()),
                                              size_t(string.size()),
                                              strlen(string.data()),
                                              array_data(&replace_table[0][0]),
                                              uint64_t(replace_table_len));
}

size_t BLI_string_replace_range(MutableCStr string, int src_beg, int src_end, const char *dst)
{
  const size_t string_len = strlen(string.data());
  BLI_assert(src_beg <= src_end);
  BLI_assert(size_t(src_end) <= string_len);
  const size_t dst_len = strlen(dst);
  return bld_string_utils_replace_range(text_data(string.data()),
                                        size_t(string.size()),
                                        string_len,
                                        uint64_t(src_beg),
                                        uint64_t(src_end),
                                        Input(dst, dst_len, string).data,
                                        dst_len);
}

/** \} */

StringRef BLI_string_split_name_number(const StringRef name_full, const char delim, int &r_number)
{
  int number = 0;
  const size_t base_len = bld_string_utils_split_name_number(
      text_data(name_full.data()), size_t(name_full.size()), uint8_t(delim), &number);
  r_number = number;
  return name_full.substr(0, int64_t(base_len));
}

size_t BLI_string_split_name_number(const char *name,
                                    const char delim,
                                    char *r_name_left,
                                    int *r_number)
{
  const StringRef name_base = BLI_string_split_name_number(StringRef(name), delim, *r_number);
  const size_t size = size_t(name_base.size());
  memmove(r_name_left, name_base.data(), size);
  r_name_left[size] = '\0';
  return size;
}

bool BLI_string_is_decimal(const char *string)
{
  return bld_string_utils_is_decimal(text_data(string), strlen(string));
}

void BLI_string_split_suffix(const char *string,
                             const size_t string_maxlen,
                             char *r_body,
                             char *r_suf)
{
  BLI_string_debug_size(r_body, string_maxlen);
  BLI_string_debug_size(r_suf, string_maxlen);
  /* The byte that ends the string is used too. */
  const size_t size = BLI_strnlen(string, string_maxlen) + 1;
  bld_string_utils_split_suffix(
      text_data(string), size, text_data(r_body), size, text_data(r_suf), size);
}

void BLI_string_split_prefix(const char *string,
                             const size_t string_maxlen,
                             char *r_pre,
                             char *r_body)
{
  BLI_string_debug_size(r_pre, string_maxlen);
  BLI_string_debug_size(r_body, string_maxlen);
  const size_t len = BLI_strnlen(string, string_maxlen);
  bld_string_utils_split_prefix(
      text_data(string), len, text_data(r_pre), len + 1, text_data(r_body), len + 1);
}

size_t BLI_string_flip_side_name(MutableCStr name_dst,
                                 const char *name_src,
                                 const bool strip_number)
{
  BLI_string_debug_size(name_dst);
  const size_t src_len = strlen(name_src);
  const Input input(name_src, src_len, name_dst);
  return bld_string_utils_flip_side_name(
      input.data, src_len, strip_number, text_data(name_dst.data()), size_t(name_dst.size()));
}

/* Unique name utils. */

void BLI_uniquename_cb(FunctionRef<bool(StringRefNull)> unique_check,
                       const char *defname,
                       char delim,
                       MutableCStr name)
{
  BLI_string_debug_size_after_nil(name);
  uint8_t *name_data = text_data(name.data());
  const size_t name_size = size_t(name.size());

  if (name[0] == '\0') {
    const size_t defname_len = strlen(defname);
    const Input input(defname, defname_len, name);
    bld_string_utils_copy_utf8(input.data, defname_len, name_data, name_size);
  }
  if (!unique_check(name.data())) {
    return;
  }

  int number;
  const StringRef left = BLI_string_split_name_number(StringRef(name.data()), delim, number);
  Array<char> tempname(name.size());
  do {
    bld_string_utils_numbered_name(text_data(left.data()),
                                   size_t(left.size()),
                                   uint8_t(delim),
                                   ++number,
                                   text_data(tempname.data()),
                                   name_size);
  } while (unique_check(tempname.data()));
  bld_string_utils_copy_utf8(
      text_data(tempname.data()), strlen(tempname.data()), name_data, name_size);
}

std::string BLI_uniquename_cb(FunctionRef<bool(StringRef)> unique_check,
                              const char delim,
                              const StringRef name)
{
  std::string new_name = name;
  if (!unique_check(new_name)) {
    return new_name;
  }

  int number;
  /* The name ends at the first null byte, if it has any. */
  const std::string full = new_name.c_str();
  const StringRef left = BLI_string_split_name_number(StringRef(full), delim, number);
  do {
    /* Space for the delimiter, the number and the null terminator. */
    new_name.assign(size_t(left.size()) + 16, '\0');
    new_name.resize(bld_string_utils_numbered_name(text_data(left.data()),
                                                   size_t(left.size()),
                                                   uint8_t(delim),
                                                   ++number,
                                                   text_data(new_name.data()),
                                                   new_name.size()));
  } while (unique_check(new_name));
  return new_name;
}

void BLI_uniquename(const ListBase *list,
                    void *vlink,
                    const char *defname,
                    char delim,
                    int name_offset,
                    size_t name_maxncpy)
{
  BLI_assert(name_maxncpy > 1);
  if (vlink == nullptr) {
    return;
  }
  BLI_uniquename_cb(
      [&](const StringRefNull name) {
        for (Link *link = static_cast<Link *>(list->first_); link; link = link->next) {
          if (link != vlink && name == POINTER_OFFSET((const char *)link, name_offset)) {
            return true;
          }
        }
        return false;
      },
      defname,
      delim,
      MutableCStr(static_cast<char *>(POINTER_OFFSET(vlink, name_offset)), int64_t(name_maxncpy)));
}

/* -------------------------------------------------------------------- */
/** \name Join Strings
 * \{ */

size_t BLI_string_len_array(const char *strings[], uint strings_num)
{
  if (strings_num == 0) {
    return 0;
  }
  return bld_string_utils_total_len(array_data(strings), strings_num);
}

static size_t join(const char *strings[],
                   const uint strings_num,
                   const std::optional<char> sep,
                   char *result,
                   const size_t result_size,
                   char **table = nullptr)
{
  if (strings_num == 0) {
    result[0] = '\0';
    return 0;
  }
  return bld_string_utils_join(array_data(strings),
                               strings_num,
                               sep.has_value(),
                               uint8_t(sep.value_or('\0')),
                               text_data(result),
                               result_size,
                               uint64_t(result),
                               reinterpret_cast<uint64_t *>(table),
                               table ? strings_num : 0);
}

size_t BLI_string_join_array(MutableCStr result, const char *strings[], uint strings_num)
{
  BLI_string_debug_size(result);
  return join(strings, strings_num, std::nullopt, result.data(), size_t(result.size()));
}

size_t BLI_string_join_array_by_sep_char(MutableCStr result,
                                         char sep,
                                         const char *strings[],
                                         uint strings_num)
{
  BLI_string_debug_size(result);
  return join(strings, strings_num, sep, result.data(), size_t(result.size()));
}

/** Joins into a new string that is large enough. */
static char *joinN(const char *strings[],
                   const uint strings_num,
                   const std::optional<char> sep,
                   char **table = nullptr)
{
  const size_t sep_num = (sep && strings_num) ? strings_num - 1 : 0;
  const size_t size = (strings_num ? BLI_string_len_array(strings, strings_num) : 0) + sep_num + 1;
  char *result = MEM_new_array_uninitialized<char>(size, __func__);
  join(strings, strings_num, sep, result, size, table);
  return result;
}

char *BLI_string_join_arrayN(const char *strings[], uint strings_num)
{
  return joinN(strings, strings_num, std::nullopt);
}

char *BLI_string_join_array_by_sep_charN(char sep, const char *strings[], uint strings_num)
{
  return joinN(strings, strings_num, sep);
}

char *BLI_string_join_array_by_sep_char_with_tableN(char sep,
                                                    char *table[],
                                                    const char *strings[],
                                                    uint strings_num)
{
  return joinN(strings, strings_num, sep, table);
}

/** \} */

}  // namespace blender
