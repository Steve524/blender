/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `string_search.blood`. Owns the items and scores them in parallel. */

#include <algorithm>
#include <cstddef>

#include "BLI_array.hh"
#include "BLI_linear_allocator.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_search.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"

#include "blender_blood.h"

namespace blender::string_search {

using BloodItem = blender_string_search_Item;
using BloodRef = blender_string_search_Ref;

static_assert(sizeof(StringRef) == sizeof(BloodRef));
static_assert(sizeof(SearchItem) == sizeof(BloodItem));
static_assert(offsetof(SearchItem, normalized_words) == offsetof(BloodItem, words_data));
static_assert(offsetof(SearchItem, word_group_ids) == offsetof(BloodItem, group_ids_data));
static_assert(offsetof(SearchItem, main_group_id) == offsetof(BloodItem, main_group_id));
static_assert(offsetof(SearchItem, weight) == offsetof(BloodItem, weight));
static_assert(offsetof(SearchItem, recent_time) == offsetof(BloodItem, recent_time));
static_assert(offsetof(SearchItem, is_deprecated) == offsetof(BloodItem, is_deprecated));
static_assert(int(MainWordsHeuristic::FirstGroup) == 0 && int(MainWordsHeuristic::LastGroup) == 1);

static const uint8_t *text_data(const StringRef str)
{
  return reinterpret_cast<const uint8_t *>(str.data());
}

static const BloodRef *words_data(const Span<StringRef> words)
{
  return reinterpret_cast<const BloodRef *>(words.data());
}

/** The text all the words are in, from the first to the last. */
static StringRef words_text(const Span<StringRef> words)
{
  return words.is_empty() ? StringRef() : StringRef(words.first().begin(), words.last().end());
}

int damerau_levenshtein_distance(StringRef a, StringRef b)
{
  return bld_string_search_distance(
      text_data(a), size_t(a.size()), text_data(b), size_t(b.size()));
}

int get_fuzzy_match_errors(StringRef query, StringRef full)
{
  return bld_string_search_fuzzy_errors(
      text_data(query), size_t(query.size()), text_data(full), size_t(full.size()));
}

void extract_normalized_words(StringRef str,
                              LinearAllocator<> &allocator,
                              Vector<StringRef, 64> &r_words,
                              Vector<int, 64> &r_word_group_ids)
{
  /* Make a copy of the string so that it can be edited. */
  const StringRef str_copy = allocator.copy_string(str);
  const int64_t words_max = str.size() / 2 + 1;
  const int64_t old_size = r_words.size();
  r_words.resize(old_size + words_max);
  r_word_group_ids.resize(old_size + words_max);
  const size_t words_num = bld_string_search_extract_words(
      reinterpret_cast<uint8_t *>(const_cast<char *>(str_copy.data())),
      size_t(str_copy.size()),
      uint64_t(str_copy.data()),
      reinterpret_cast<BloodRef *>(r_words.data() + old_size),
      size_t(words_max),
      r_word_group_ids.data() + old_size,
      size_t(words_max));
  r_words.resize(old_size + int64_t(words_num));
  r_word_group_ids.resize(old_size + int64_t(words_num));
}

void StringSearchBase::add_impl(const StringRef str, void *user_data, const float weight)
{
  BLI_assert(BLI_str_utf8_invalid_byte(str.data(), size_t(str.size())) == -1);
  Vector<StringRef, 64> words;
  Vector<int, 64> word_group_ids;
  string_search::extract_normalized_words(str, allocator_, words, word_group_ids);

  SearchItem item{};
  item.user_data = user_data;
  item.weight = weight;
  item.recent_time = recent_cache_ ? recent_cache_->logical_time_by_str.lookup_default(str, -1) :
                                     -1;
  bld_string_search_init_item(text_data(str),
                              size_t(str.size()),
                              words_data(words),
                              size_t(words.size()),
                              word_group_ids.data(),
                              size_t(word_group_ids.size()),
                              int(main_words_heuristic_),
                              reinterpret_cast<BloodItem *>(&item));
  item.normalized_words = allocator_.construct_array_copy(words.as_span());
  item.word_group_ids = allocator_.construct_array_copy(word_group_ids.as_span());
  items_.append(item);
}

Vector<void *> StringSearchBase::query_impl(const StringRef query) const
{
  LinearAllocator<> allocator;
  Vector<StringRef, 64> query_words;
  /* This is just a dummy value that is not used for the query. */
  Vector<int, 64> word_group_ids;
  string_search::extract_normalized_words(query, allocator, query_words, word_group_ids);
  const StringRef query_text = words_text(query_words);

  /* Compute score of every result. */
  Array<float> all_scores(items_.size());
  threading::parallel_for(items_.index_range(), 256, [&](const IndexRange range) {
    Vector<int, 64> used;
    for (const int64_t i : range) {
      const SearchItem &item = items_[i];
      const StringRef item_text = words_text(item.normalized_words);
      used.resize(item.normalized_words.size());
      all_scores[i] = bld_string_search_score(text_data(query_text),
                                              size_t(query_text.size()),
                                              words_data(query_words),
                                              size_t(query_words.size()),
                                              text_data(item_text),
                                              size_t(item_text.size()),
                                              words_data(item.normalized_words),
                                              size_t(item.normalized_words.size()),
                                              item.word_group_ids.data(),
                                              size_t(item.word_group_ids.size()),
                                              item.main_group_id,
                                              item.is_deprecated,
                                              used.data(),
                                              size_t(used.size()));
    }
  });

  Array<int> order(items_.size());
  uint64_t top_num = 0;
  const int64_t results_num = int64_t(bld_string_search_rank(
      all_scores.data(), size_t(all_scores.size()), order.data(), size_t(order.size()), &top_num));

  MutableSpan<int> top = order.as_mutable_span().take_front(int64_t(top_num));
  if (!query.is_empty()) {
    /* Sort items with best score by length. Shorter items are more likely the ones you are
     * looking for. This also ensures that exact matches will be at the top, even if the query
     * is a sub-string of another item.
     *
     * This sort is not stable, so the order of items with the same length depends on the C++
     * library. It stays here because users see that order. */
    std::ranges::sort(top, [&](int a, int b) {
      const SearchItem &item_a = items_[a];
      const SearchItem &item_b = items_[b];
      return item_a.main_group_length < item_b.main_group_length ||
             (item_a.main_group_length == item_b.main_group_length &&
              item_a.total_length < item_b.total_length);
    });
  }
  bld_string_search_rank_top(reinterpret_cast<const BloodItem *>(items_.data()),
                             size_t(items_.size()),
                             uint64_t(query.size()),
                             top.data(),
                             size_t(top.size()));

  Vector<void *> sorted_data;
  sorted_data.reserve(results_num);
  for (const int i : order.as_span().take_front(results_num)) {
    sorted_data.append(items_[i].user_data);
  }
  return sorted_data;
}

}  // namespace blender::string_search
