/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `path_utils.blood`. Talks to the system: the environment, the file system and
 * UTF-16 conversion. */

#include <algorithm>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_fileops.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#ifdef WIN32
#  include "utf_winfunc.hh"
#  include "utfconv.hh"
#  include <io.h>
#  include "BLI_alloca.hh"
#  include "BLI_winstuff.hh"
#  include <windows.h>
#else
#  include <unistd.h>
#endif /* WIN32 */

#include "blender_blood.h"

namespace blender {

/* The value used in `path_utils.blood`. */
static_assert(FILE_MAX == 1024);

static const uint8_t *text_data(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

static uint8_t *text_data(char *str)
{
  return reinterpret_cast<uint8_t *>(str);
}

/** Input text for a function that writes to `out`. Blood does not allow them to overlap, so in that
 * case this is a copy. */
class Input {
  std::string copy_;

 public:
  const uint8_t *data;
  size_t size;

  Input(const char *str, const MutableCStr out = {}) : data(text_data(str)), size(strlen(str))
  {
    if (str < out.data() + out.size() && out.data() <= str + size) {
      copy_.assign(str, size);
      data = text_data(copy_.data());
    }
  }
};

/** A string in place, with its null terminator. */
static MutableCStr in_place(char *str)
{
  return MutableCStr(str, int64_t(strlen(str)) + 1);
}

/* For the arguments of Blood functions. */
#define ARG_IN(input) (input).data, (input).size
#define ARG_OUT(buffer) text_data((buffer).data()), size_t((buffer).size())
#define ARG_TEXT(str) text_data(str), strlen(str)

/* -------------------------------------------------------------------- */
/** \name Kinds of Paths
 * \{ */

enum {
  KIND_BLEND_RELATIVE = 1,
  KIND_UNC = 2,
  KIND_DRIVE = 4,
  KIND_DRIVE_ONLY = 8,
  KIND_DRIVE_WITH_SLASH = 16,
};

static uint32_t path_kind(const char *path)
{
  /* Don't read past the end. */
  const uint8_t c0 = uint8_t(path[0]);
  const uint8_t c1 = c0 ? uint8_t(path[1]) : 0;
  const uint8_t c2 = c1 ? uint8_t(path[2]) : 0;
  return bld_path_utils_kind(c0, c1, c2);
}

bool BLI_path_is_rel(const char *path)
{
  return path_kind(path) & KIND_BLEND_RELATIVE;
}

bool BLI_path_is_unc(const char *path)
{
  return path_kind(path) & KIND_UNC;
}

bool BLI_path_is_win32_drive(const char *path)
{
  return path_kind(path) & KIND_DRIVE;
}

bool BLI_path_is_win32_drive_only(const char *path)
{
  return path_kind(path) & KIND_DRIVE_ONLY;
}

bool BLI_path_is_win32_drive_with_slash(const char *path)
{
  return path_kind(path) & KIND_DRIVE_WITH_SLASH;
}

bool BLI_path_is_abs_from_cwd(const char *path)
{
#ifdef WIN32
  return path_kind(path) & (KIND_DRIVE | KIND_UNC);
#else
  return path[0] == '/';
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sequences & Frames
 * \{ */

int BLI_path_sequence_decode(const char *path,
                             std::optional<MutableCStr> head,
                             std::optional<MutableCStr> tail,
                             ushort *r_digits_len)
{
  blender_path_utils_Sequence r = {};
  bld_path_utils_sequence_decode(ARG_TEXT(path), &r);
  if (tail) {
    STRNCPY(*tail, path + r.digits_end);
  }
  if (head) {
    STRNCPY(head->take_front(int64_t(r.digits_start) + 1), path);
  }
  if (r_digits_len) {
    *r_digits_len = ushort(r.digits_end - r.digits_start);
  }
  return r.number;
}

void BLI_path_sequence_encode(
    MutableCStr path, const char *head, const char *tail, ushort numlen, int pic)
{
  BLI_string_debug_size(path);
  const Input head_in(head, path), tail_in(tail, path);
  bld_path_utils_sequence_encode(ARG_OUT(path), ARG_IN(head_in), ARG_IN(tail_in), numlen, pic);
}

bool BLI_path_frame(MutableCStr path, int frame, int digits)
{
  BLI_string_debug_size_after_nil(path);
  return bld_path_utils_frame(ARG_OUT(path), frame, 0, false, digits);
}

bool BLI_path_frame_range(MutableCStr path, int sta, int end, int digits)
{
  BLI_string_debug_size_after_nil(path);
  return bld_path_utils_frame(ARG_OUT(path), sta, end, true, digits);
}

bool BLI_path_frame_get(const char *path, int *r_frame, int *r_digits_len)
{
  return bld_path_utils_frame_get(ARG_TEXT(path), r_frame, r_digits_len);
}

void BLI_path_frame_strip(char *path, MutableCStr r_ext)
{
  BLI_string_debug_size(r_ext);
  bld_path_utils_frame_strip(ARG_TEXT(path), ARG_OUT(r_ext));
}

bool BLI_path_frame_check_chars(const char *path)
{
  return bld_path_utils_frame_check_chars(ARG_TEXT(path));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Normalize & Safe Names
 * \{ */

int BLI_path_normalize(char *path)
{
  return int(bld_path_utils_normalize(ARG_OUT(in_place(path)), true));
}

int BLI_path_normalize_native(char *path)
{
  return int(bld_path_utils_normalize(ARG_OUT(in_place(path)), false));
}

int BLI_path_normalize_dir(MutableCStr dir)
{
  return int(bld_path_utils_normalize_dir(ARG_OUT(dir)));
}

int BLI_path_canonicalize_native(MutableCStr path)
{
  BLI_path_abs_from_cwd(path);
  return int(bld_path_utils_canonicalize(ARG_OUT(path)));
}

bool BLI_path_make_safe_filename_ex(char *filename, bool allow_tokens)
{
  return bld_path_utils_make_safe_filename(ARG_TEXT(filename), allow_tokens);
}

bool BLI_path_make_safe_filename(char *filename)
{
  return BLI_path_make_safe_filename_ex(filename, false);
}

bool BLI_path_make_safe(char *path)
{
  return bld_path_utils_make_safe(ARG_TEXT(path));
}

void BLI_path_to_display_name(MutableCStr display_name, const char *name)
{
  BLI_string_debug_size(display_name);
  const Input name_in(name, display_name);
  bld_path_utils_to_display_name(ARG_OUT(display_name), ARG_IN(name_in));
}

#ifdef WIN32
void BLI_path_normalize_unc(MutableCStr path)
{
  wchar_t *tmp_16 = alloc_utf16_from_8(path.data(), 1);
  BLI_path_normalize_unc_16(tmp_16);
  conv_utf_16_to_8(tmp_16, path.data(), path.size());
  free(tmp_16);
}

void BLI_path_normalize_unc_16(wchar_t *path_16)
{
  static_assert(sizeof(wchar_t) == sizeof(uint16_t));
  /* Callers leave space for one more slash. */
  const size_t len = wcslen(path_16);
  bld_path_utils_normalize_unc_16(reinterpret_cast<uint16_t *>(path_16), len + 2, len);
}
#endif

/** \} */

/* -------------------------------------------------------------------- */
/** \name Relative & Absolute
 * \{ */

void BLI_path_rel(char path[FILE_MAX], const char *basepath)
{
  BLI_assert_msg(!BLI_path_is_rel(basepath), "The 'basepath' cannot start with '//'!");
  const MutableCStr path_out(path, FILE_MAX);
  const Input base_in(basepath, path_out);
  char root[4] = "";
#ifdef WIN32
  /* Fix missing volume name in relative base,
   * can happen with old `recent-files.txt` files. */
  if (base_in.size > 2 && !BLI_path_is_abs_from_cwd(basepath)) {
    BLI_windows_get_default_root_dir(root);
  }
#endif
  bld_path_utils_rel(ARG_OUT(path_out), ARG_IN(base_in), ARG_TEXT(root));
}

bool BLI_path_abs(char path[FILE_MAX], const char *basepath)
{
  BLI_string_debug_size_after_nil(path, FILE_MAX);
  BLI_assert_msg(!BLI_path_is_rel(basepath), "The 'basepath' cannot start with '//'!");
  const MutableCStr path_out(path, FILE_MAX);
  const Input base_in(basepath, path_out);
  char root[4] = "";
#ifdef WIN32
  /* Check for an absolute path that is not in the current `.blend` file as a lib main,
   * basically the case that a UNIX root `/` is passed. */
  if (path[0] && !(path_kind(path) & (KIND_BLEND_RELATIVE | KIND_DRIVE | KIND_UNC))) {
    BLI_windows_get_default_root_dir(root);
  }
#endif
  return bld_path_utils_abs(ARG_OUT(path_out), ARG_IN(base_in), ARG_TEXT(root));
}

bool BLI_path_contains(const char *container_path, const char *containee_path)
{
  if (container_path[0] == '\0') {
    return false;
  }
  return BLI_path_relative_to(containee_path, container_path, false, std::nullopt);
}

bool BLI_path_relative_to(const char *path,
                          const char *base_dir,
                          const bool walk_up,
                          std::optional<MutableCStr> r_path_relative)
{
  BLI_assert_msg(base_dir[0] != '\0',
                 "BLI_path_relative_to should not be called with an empty base directory");
  const MutableCStr out = r_path_relative.value_or(MutableCStr());
  const Input path_in(path, out), base_in(base_dir, out);
  return bld_path_utils_relative_to(ARG_IN(path_in), ARG_IN(base_in), walk_up, ARG_OUT(out));
}

bool BLI_path_abs_from_cwd(MutableCStr path)
{
  BLI_string_debug_size_after_nil(path);

  if (!BLI_path_is_abs_from_cwd(path.data())) {
    char cwd[PATH_MAX];
    /* In case the full path to the blend isn't used. */
    if (BLI_current_working_dir(cwd)) {
      char origpath[PATH_MAX];
      STRNCPY(origpath, path.data());
      BLI_path_join(path, cwd, origpath);
    }
    else {
      printf("Could not get the current working directory - $PWD for an unknown reason.\n");
    }
    return true;
  }

  return false;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Programs & Environment
 * \{ */

#ifdef _WIN32
/**
 * Tries appending each of the semicolon-separated extensions in the `PATHEXT`
 * environment variable (Windows-only) onto `program_name` in turn until such a file is found.
 * Returns success/failure.
 */
bool BLI_path_program_extensions_add_win32(MutableCStr program_name)
{
  bool retval = false;
  int type;

  type = BLI_file_stat_mode(program_name.data());
  if ((type == 0) || S_ISDIR(type)) {
    /* Typically 3-5, ".EXE", ".BAT"... etc. */
    const int ext_max = 12;
    const char *ext = BLI_getenv("PATHEXT");
    if (ext) {
      const int program_name_len = strlen(program_name.data());
      char *filename = static_cast<char *>(alloca(program_name_len + ext_max));
      char *filename_ext;
      const char *ext_next;

      /* Null terminated in the loop. */
      memcpy(filename, program_name.data(), program_name_len);
      filename_ext = filename + program_name_len;

      do {
        int ext_len;
        ext_next = strchr(ext, ';');
        ext_len = ext_next ? ((ext_next++) - ext) : strlen(ext);

        if (ext_len < ext_max) [[likely]] {
          memcpy(filename_ext, ext, ext_len);
          filename_ext[ext_len] = '\0';

          type = BLI_file_stat_mode(filename);
          if (type && (!S_ISDIR(type))) {
            retval = true;
            STRNCPY(program_name, filename);
            break;
          }
        }
      } while ((ext = ext_next));
    }
  }
  else {
    retval = true;
  }

  return retval;
}
#endif /* WIN32 */

bool BLI_path_program_search(MutableCStr program_filepath, const char *program_name)
{
  BLI_string_debug_size(program_filepath);

  const char *path;
  bool retval = false;

#ifdef _WIN32
  const char separator = ';';
#else
  const char separator = ':';
#endif

  path = BLI_getenv("PATH");
  if (path) {
    char filepath_test[PATH_MAX];
    const char *temp;

    do {
      temp = strchr(path, separator);
      if (temp) {
        memcpy(filepath_test, path, temp - path);
        filepath_test[temp - path] = 0;
        path = temp + 1;
      }
      else {
        STRNCPY(filepath_test, path);
      }

      BLI_path_append(filepath_test, program_name);
      if (
#ifdef _WIN32
          BLI_path_program_extensions_add_win32(filepath_test)
#else
          BLI_exists(filepath_test)
#endif
      )
      {
        STRNCPY(program_filepath, filepath_test);
        retval = true;
        break;
      }
    } while (temp);
  }

  if (retval == false) {
    program_filepath[0] = '\0';
  }

  return retval;
}

void BLI_setenv(const char *env, const char *val)
{
#if (defined(_WIN32) || defined(_WIN64))
  /* MS-Windows. */
  uputenv(env, val);
#else
  /* Linux/macOS/BSD */
  if (val) {
    setenv(env, val, 1);
  }
  else {
    unsetenv(env);
  }
#endif
}

void BLI_setenv_if_new(const char *env, const char *val)
{
  if (BLI_getenv(env) == nullptr) {
    BLI_setenv(env, val);
  }
}

const char *BLI_getenv(const char *env)
{
#ifdef _MSC_VER
  const char *result = nullptr;
  /* 32767 is the maximum size of the environment variable on windows,
   * reserve one more character for the zero terminator. */
  static wchar_t buffer[32768];
  wchar_t *env_16 = alloc_utf16_from_8(env, 0);
  if (env_16) {
    /* Skip zero for both empty strings and when the environment variable isn't found. */
    if (GetEnvironmentVariableW(env_16, buffer, ARRAY_SIZE(buffer))) {
      /* NOTE: unpaired UTF16 surrogates are encoded as-is (as Python's `surrogatepass` does),
       * so the result may not be valid UTF8. */
      char *res_utf8 = alloc_utf_8_from_16(buffer, 0);
      /* Make sure the result is valid, and will fit into our temporary storage buffer. */
      if (res_utf8) {
        if (strlen(res_utf8) + 1 < sizeof(buffer)) {
          /* We are re-using the utf16 buffer here, since allocating a second static buffer to
           * contain the UTF8 version to return would be wasteful. */
          memcpy(buffer, res_utf8, strlen(res_utf8) + 1);
          result = (const char *)buffer;
        }
        free(res_utf8);
      }
    }
    free(env_16);
  }
  return result;
#else
  return getenv(env);
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Extensions
 * \{ */

bool BLI_path_extension_check(const char *path, const char *ext)
{
  return bld_path_utils_extension_check(ARG_TEXT(path), ARG_TEXT(ext));
}

bool BLI_path_extension_check_n(const char *path, ...)
{
  Vector<const char *, 16> exts;
  va_list args;
  va_start(args, path);
  while (const char *ext = static_cast<const char *>(va_arg(args, void *))) {
    exts.append(ext);
  }
  va_end(args);
  exts.append(nullptr);
  return BLI_path_extension_check_array(path, exts.data());
}

bool BLI_path_extension_check_array(const char *path, const char **ext_array)
{
  return bld_path_utils_extension_check_array(ARG_TEXT(path),
                                              reinterpret_cast<const uint64_t *>(ext_array));
}

bool BLI_path_extension_check_glob(const char *path, const char *ext_fnmatch)
{
  return bld_path_utils_extension_check_glob(ARG_TEXT(path), ARG_TEXT(ext_fnmatch));
}

bool BLI_path_extension_glob_validate(char *ext_fnmatch)
{
  return bld_path_utils_extension_glob_validate(ARG_TEXT(ext_fnmatch));
}

bool BLI_path_extension_replace(MutableCStr path, const char *ext)
{
  BLI_string_debug_size_after_nil(path);
  const Input ext_in(ext, path);
  return bld_path_utils_extension_replace(ARG_OUT(path), ARG_IN(ext_in));
}

bool BLI_path_extension_strip(char *path)
{
  char *ext = const_cast<char *>(BLI_path_extension(path));
  if (ext == nullptr) {
    return false;
  }
  *ext = '\0';
  return true;
}

bool BLI_path_extension_ensure(MutableCStr path, const char *ext)
{
  BLI_string_debug_size_after_nil(path);
  const Input ext_in(ext, path);
  return bld_path_utils_extension_ensure(ARG_OUT(path), ARG_IN(ext_in));
}

const char *BLI_path_extension_or_end(const char *filepath)
{
  return filepath + bld_path_utils_extension(ARG_TEXT(filepath));
}

const char *BLI_path_extension(const char *filepath)
{
  const char *ext = BLI_path_extension_or_end(filepath);
  return *ext ? ext : nullptr;
}

bool BLI_path_suffix(MutableCStr path, const char *suffix, const char *sep)
{
  BLI_string_debug_size_after_nil(path);
  const Input suffix_in(suffix, path), sep_in(sep, path);
  return bld_path_utils_suffix(ARG_OUT(path), ARG_IN(suffix_in), ARG_IN(sep_in));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Components
 * \{ */

const char *BLI_path_basename(const char *path)
{
  return path + bld_path_utils_basename(ARG_TEXT(path));
}

bool BLI_path_filename_ensure(MutableCStr filepath, const char *filename)
{
  BLI_string_debug_size_after_nil(filepath);
  const Input name_in(filename, filepath);
  return bld_path_utils_filename_ensure(ARG_OUT(filepath), ARG_IN(name_in));
}

void BLI_path_split_dir_file(const char *filepath, MutableCStr dir, MutableCStr file)
{
  BLI_string_debug_size(dir);
  BLI_string_debug_size(file);
  const char *basename = BLI_path_basename(filepath);
  STRNCPY(dir.take_front(basename - filepath + 1), filepath);
  STRNCPY(file, basename);
}

void BLI_path_split_dir_part(const char *filepath, MutableCStr dir)
{
  BLI_string_debug_size(dir);
  STRNCPY(dir.take_front(BLI_path_basename(filepath) - filepath + 1), filepath);
}

void BLI_path_split_file_part(const char *filepath, MutableCStr file)
{
  BLI_string_debug_size(file);
  STRNCPY(file, BLI_path_basename(filepath));
}

const char *BLI_path_parent_dir_end(const char *path, size_t path_len)
{
  const size_t end = bld_path_utils_parent_dir_end(text_data(path), path_len);
  return end < path_len ? path + end : nullptr;
}

bool BLI_path_parent_dir(char *path)
{
  return bld_path_utils_parent_dir(ARG_TEXT(path));
}

bool BLI_path_parent_dir_until_exists(char *path)
{
  bool valid_path = true;

  /* Loop as long as cur path is not a dir, and we can get a parent path. */
  while ((BLI_access(path, R_OK) != 0) && (valid_path = BLI_path_parent_dir(path))) {
    /* Pass. */
  }
  return (valid_path && path[0]);
}

bool BLI_path_name_at_index(const char *__restrict path,
                            const int index,
                            int *__restrict r_offset,
                            int *__restrict r_len)
{
  return bld_path_utils_name_at_index(ARG_TEXT(path), index, r_offset, r_len);
}

size_t BLI_path_append(MutableCStr dst, const char *file)
{
  const Input file_in(file, dst);
  return bld_path_utils_append(ARG_OUT(dst), ARG_IN(file_in), false);
}

size_t BLI_path_append_dir(MutableCStr dst, const char *dir)
{
  const Input dir_in(dir, dst);
  return bld_path_utils_append(ARG_OUT(dst), ARG_IN(dir_in), true);
}

size_t BLI_path_join_array(MutableCStr dst, const char *path_array[], const int path_array_num)
{
  BLI_assert(path_array_num > 0);
  BLI_string_debug_size(dst);
  Vector<Input, 8> inputs;
  inputs.reserve(path_array_num);
  Array<uint64_t, 8> paths(path_array_num), lens(path_array_num);
  for (const int i : IndexRange(path_array_num)) {
    inputs.append_as(path_array[i], dst);
    paths[i] = uint64_t(inputs[i].data);
    lens[i] = inputs[i].size;
  }
  return bld_path_utils_join(ARG_OUT(dst),
                             paths.data(),
                             size_t(paths.size()),
                             lens.data(),
                             size_t(lens.size()));
}

bool BLI_path_has_hidden_component(const char *path)
{
  return bld_path_utils_has_hidden_component(ARG_TEXT(path));
}

int BLI_path_cmp_normalized(const char *p1, const char *p2)
{
  BLI_assert_msg(!BLI_path_is_rel(p1) && !BLI_path_is_rel(p2), "Paths arguments must be absolute");
  return bld_path_utils_cmp_normalized(ARG_TEXT(p1), ARG_TEXT(p2));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Slashes
 * \{ */

const char *BLI_path_slash_find(const char *path)
{
  const char *slash = path + bld_path_utils_slash_find(ARG_TEXT(path));
  return *slash ? slash : nullptr;
}

const char *BLI_path_slash_rfind(const char *path)
{
  const size_t start = bld_path_utils_basename(ARG_TEXT(path));
  return start ? path + start - 1 : nullptr;
}

int BLI_path_slash_ensure_ex(MutableCStr path, size_t path_len)
{
  BLI_string_debug_size_after_nil(path);
  BLI_assert(strlen(path.data()) == path_len);
  BLI_assert(path_len < size_t(path.size()));
  return int(bld_path_utils_slash_ensure(ARG_OUT(path), path_len));
}

int BLI_path_slash_ensure(MutableCStr path)
{
  return BLI_path_slash_ensure_ex(path, strlen(path.data()));
}

void BLI_path_slash_rstrip(char *path)
{
  bld_path_utils_slash_rstrip(ARG_TEXT(path));
}

const char *BLI_path_slash_skip(const char *path)
{
  return path + bld_path_utils_slash_skip(ARG_TEXT(path));
}

void BLI_path_slash_native(char *path)
{
#ifdef WIN32
  if (path == nullptr) {
    return;
  }
#endif
  bld_path_utils_slash_native(ARG_TEXT(path));
}

void BLI_path_slash_forward_from_native(char *path)
{
  bld_path_utils_slash_forward_from_native(ARG_TEXT(path));
}

/** \} */

}  // namespace blender
