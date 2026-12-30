/* SPDX-FileCopyrightText: 2009-2015 Artyom Beilis (Tonkikh)
 * SPDX-FileCopyrightText: 2021-2023 Alexander Grund
 * SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: BSL-1.0
 *
 * Adapted from boost::locale */

/* C++ side of `messages.blood`. Reads the files, asks the system for its locale, and keeps the
 * messages in a map. */

#include "messages.hh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "BLI_assert.hh"
#include "BLI_fileops.hh"
#include "BLI_hash.hh"
#include "BLI_map.hh"
#include "BLI_path_utils.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#ifdef _WIN32
#  include "BLI_winstuff.hh"
#endif

#include "CLG_log.h"

#include "blender_blood.h"

namespace blender::locale {

static CLG_LogRef LOG = {"translation"};

static const uint8_t *bytes(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

#define ARG_STR(str) bytes((str).data()), (str).size()

/* Info about a locale. */

class Info {
 public:
  std::string language = "C";
  std::string script;
  std::string country;
  std::string variant;

  Info(const StringRef locale_full_name)
  {
    std::string locale_name(locale_full_name);

    /* If locale name not specified, try to get the appropriate one from the system. */
#if defined(__APPLE__) && !defined(WITH_HEADLESS) && !defined(WITH_GHOST_SDL)
    if (locale_name.empty()) {
      locale_name = macos_user_locale();
    }
#endif

    if (locale_name.empty()) {
      const char *lc_all = BLI_getenv("LC_ALL");
      if (lc_all) {
        locale_name = lc_all;
      }
    }
    if (locale_name.empty()) {
      const char *lang = BLI_getenv("LANG");
      if (lang) {
        locale_name = lang;
      }
    }

#ifdef _WIN32
    if (locale_name.empty()) {
      char buf[128] = {};
      if (GetLocaleInfoA(LOCALE_USER_DEFAULT, LOCALE_SISO639LANGNAME, buf, sizeof(buf)) != 0) {
        locale_name = buf;
        if (GetLocaleInfoA(LOCALE_USER_DEFAULT, LOCALE_SISO3166CTRYNAME, buf, sizeof(buf)) != 0) {
          std::string region = buf;
          if (locale_name == "zh") {
            if (region == "TW" || region == "HK" || region == "MO") {
              /* Traditional for Taiwan, Hong Kong, Macau. */
              locale_name += "_HANT";
            }
            else {
              /* Simplified for all other areas. */
              locale_name += "_HANS";
            }
          }
          else {
            locale_name += "_" + region;
          }
        }
      }
    }
#endif

    blender_messages_Info info{};
    bld_messages_parse_locale(
        reinterpret_cast<uint8_t *>(locale_name.data()), locale_name.size(), &info);
    const auto part = [&](const blender_messages_Part &p) {
      return locale_name.substr(size_t(p.start), size_t(p.end - p.start));
    };
    if (!info.is_c) {
      language = part(info.language);
    }
    script = part(info.script);
    country = part(info.country);
    variant = part(info.variant);
  }

  std::string to_full_name() const
  {
    return get_text(bld_messages_full_name);
  }

  /** Folders to look for translations in, the most specific one first. */
  Vector<std::string> folders() const
  {
    const std::string text = get_text(bld_messages_folders);
    Vector<std::string> result;
    for (size_t start = 0; start < text.size();) {
      const std::string folder = text.c_str() + start;
      start += folder.size() + 1;
      result.append(folder);
    }
    return result;
  }

 private:
  template<typename Fn> std::string get_text(const Fn &fn) const
  {
    std::string result(128, '\0');
    while (true) {
      const size_t size = fn(ARG_STR(language),
                             ARG_STR(script),
                             ARG_STR(country),
                             ARG_STR(variant),
                             reinterpret_cast<uint8_t *>(result.data()),
                             result.size());
      const bool fits = size <= result.size();
      result.resize(size);
      if (fits) {
        return result;
      }
    }
  }
};

/** Read a whole file. Returns an error, which is null when the file does not exist. */
static std::optional<Vector<char>> read_file(const std::string &filepath, const char **r_error)
{
  FILE *file = BLI_fopen(filepath.c_str(), "rb");
  if (!file) {
    return std::nullopt;
  }
  Vector<char> data;
  fseek(file, 0, SEEK_END);
  const int64_t len = BLI_ftell(file);
  if (len >= 0) {
    fseek(file, 0, SEEK_SET);
    data.resize(len);
    if (int64_t(fread(data.data(), 1, size_t(len), file)) != len) {
      *r_error = "Failed to read file";
    }
  }
  else {
    *r_error = "Wrong file object";
  }
  fclose(file);
  return data;
}

/* Message lookup key. */

struct MessageKeyRef {
  StringRef context;
  StringRef str;

  uint64_t hash() const
  {
    return get_default_hash(this->context, this->str);
  }
};

struct MessageKey {
  std::string context;
  std::string str;

  uint64_t hash() const
  {
    return get_default_hash(this->context, this->str);
  }

  static uint64_t hash_as(const MessageKeyRef &key)
  {
    return key.hash();
  }
};

inline bool operator==(const MessageKey &a, const MessageKey &b)
{
  return a.context == b.context && a.str == b.str;
}

inline bool operator==(const MessageKeyRef &a, const MessageKey &b)
{
  return a.context == b.context && a.str == b.str;
}

/* Messages translation based on .mo files. */

class MOMessages {
  using Catalog = Map<MessageKey, std::string>;
  Vector<Catalog> catalogs_;
  std::string error_;

 public:
  MOMessages(const Info &info,
             const Vector<std::string> &domains,
             const Vector<std::string> &paths)
  {
    const Vector<std::string> folders = info.folders();
    for (size_t i = 0; i < domains.size(); i++) {
      const std::string &domain_name = domains[i];
      const std::string filename = domain_name + ".mo";
      Catalog catalog;
      load_catalog(folders, paths, filename, catalog);
      catalogs_.append(std::move(catalog));
    }
  }

  std::optional<StringRefNull> translate(const int domain,
                                         const StringRef context,
                                         const StringRef str) const
  {
    if (domain < 0 || domain >= catalogs_.size()) {
      return std::nullopt;
    }
    const MessageKeyRef key{context, str};
    const std::string *result = catalogs_[domain].lookup_ptr_as(key);
    if (!result) {
      return std::nullopt;
    }
    return *result;
  }

  const std::string &error()
  {
    return error_;
  }

 private:
  void load_catalog(const Span<std::string> folders,
                    const Span<std::string> paths,
                    const std::string &filename,
                    Catalog &catalog)
  {
    for (const std::string &folder : folders) {
      for (const std::string &path : paths) {
        if (load_file(path + "/" + folder + "/LC_MESSAGES/" + filename, catalog)) {
          return;
        }
      }
    }
  }

  bool load_file(const std::string &filepath, Catalog &catalog)
  {
    const char *read_error = nullptr;
    const std::optional<Vector<char>> data = read_file(filepath, &read_error);
    if (read_error) {
      error_ = read_error;
      return false;
    }
    if (!data) {
      return false;
    }

    /* In the order of the values in `messages.blood`. The first is success, the second is for a
     * file without messages. */
    static const char *errors[] = {
        nullptr,
        nullptr,
        "Invalid 'mo' file format - the file is too short",
        "Invalid file format - invalid magic number",
        "Invalid mo-format, encoding is not specified",
        "supported mo-format, encoding must be UTF-8",
        "Bad mo-file format",
    };
    const uint8_t *data_ptr = bytes(data->data());
    const size_t data_size = size_t(data->size());
    blender_messages_Catalog mo{};
    const int status = bld_messages_open(data_ptr, data_size, &mo);
    if (errors[status]) {
      error_ = errors[status];
    }
    if (status != 0) {
      return false;
    }

    CLOG_INFO(&LOG, "Load messages from \"%s\"", filepath.c_str());

    /* Create context + key to translated string mapping. */
    const auto part = [&](const blender_messages_Part &p) {
      return std::string(data->data() + p.start, size_t(p.end - p.start));
    };
    blender_messages_Message messages[256] = {};
    for (size_t i = 0; i < mo.size;) {
      const size_t num = std::min(size_t(mo.size) - i, std::size(messages));
      bld_messages_read(data_ptr, data_size, &mo, uint32_t(i), messages, num);
      for (const blender_messages_Message &message : Span(messages, int64_t(num))) {
        catalog.add(MessageKey{part(message.context), part(message.key)},
                    part(message.translation));
      }
      i += num;
    }

    return true;
  }
};

/* Public API */

/* Lazily init inside function so it gets destructed before guardedalloc leak check. */
static std::unique_ptr<MOMessages> &global_messages()
{
  static std::unique_ptr<MOMessages> global_messages_;
  return global_messages_;
}

static std::string global_full_name;

void init(const StringRef locale_full_name,
          const Vector<std::string> &domains,
          const Vector<std::string> &paths)
{
  Info info(locale_full_name);
  if (global_full_name == info.to_full_name()) {
    return;
  }

  global_messages() = std::make_unique<MOMessages>(info, domains, paths);
  global_full_name = info.to_full_name();

  if (global_messages()->error().empty()) {
    CLOG_INFO(&LOG, "Locale %s used for translation", global_full_name.c_str());
  }
  else {
    CLOG_ERROR(
        &LOG, "Locale %s: %s", global_full_name.c_str(), global_messages()->error().c_str());
    free();
  }
}

void free()
{
  global_messages().reset();
  global_full_name = "";
}

std::optional<StringRefNull> translate(const int domain,
                                       const StringRef context,
                                       const StringRef key)
{
  if (!global_messages()) {
    return std::nullopt;
  }

  return global_messages()->translate(domain, context, key);
}

const char *full_name()
{
  return global_full_name.c_str();
}

}  // namespace blender::locale
