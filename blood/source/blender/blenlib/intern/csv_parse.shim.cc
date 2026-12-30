/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `csv_parse.blood`. Runs the chunks in parallel and calls the user back, since
 * `FunctionRef` and `Any` can't cross into Blood. */

#include <algorithm>
#include <atomic>

#include "BLI_csv_parse.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_task.hh"

#include "blender_blood.h"

namespace blender::csv_parse {

static_assert(sizeof(Span<char>) == sizeof(blender_csv_parse_Field));
static_assert(alignof(Span<char>) == alignof(blender_csv_parse_Field));

static const uint8_t *bytes(const char *data)
{
  return reinterpret_cast<const uint8_t *>(data);
}

static Span<Span<char>> as_spans(const Span<blender_csv_parse_Field> fields, const uint64_t num)
{
  return {reinterpret_cast<const Span<char> *>(fields.data()), int64_t(num)};
}

/** Memory that is reused between chunks. The vectors only grow, their size is the capacity. */
struct RecordsBuffer {
  Vector<int64_t> offsets;
  Vector<blender_csv_parse_Field> fields;
};

static std::optional<CsvRecords> parse_records(const Span<char> buffer,
                                               const CsvParseOptions &options,
                                               RecordsBuffer &r_data)
{
  if (r_data.offsets.is_empty()) {
    /* A guess that is enough for most files. */
    r_data.offsets.resize(buffer.size() / 16 + 16);
    r_data.fields.resize(buffer.size() / 6 + 16);
  }
  blender_csv_parse_Progress progress{};
  while (true) {
    const int status = bld_csv_parse_records(bytes(buffer.data()),
                                             size_t(buffer.size()),
                                             uint64_t(buffer.data()),
                                             uint8_t(options.delimiter),
                                             uint8_t(options.quote),
                                             bytes(options.quote_escape_chars.data()),
                                             size_t(options.quote_escape_chars.size()),
                                             r_data.fields.data(),
                                             size_t(r_data.fields.size()),
                                             r_data.offsets.data(),
                                             size_t(r_data.offsets.size()),
                                             &progress);
    if (status == 0) {
      break;
    }
    if (status == 1) {
      return std::nullopt;
    }
    r_data.offsets.resize(r_data.offsets.size() * 2);
    r_data.fields.resize(r_data.fields.size() * 2);
  }
  return CsvRecords(
      OffsetIndices<int64_t>(r_data.offsets.as_span().take_front(int64_t(progress.offsets_num))),
      as_spans(r_data.fields, progress.fields_num));
}

std::optional<Vector<Any<>>> parse_csv_in_chunks(
    const Span<char> buffer,
    const CsvParseOptions &options,
    FunctionRef<void(const CsvRecord &record)> process_header,
    FunctionRef<Any<>(const CsvRecords &records)> process_records)
{
  Vector<Span<char>> header_fields;
  const std::optional<int64_t> first_data_record_start = detail::parse_record_fields(
      buffer, 0, options.delimiter, options.quote, options.quote_escape_chars, header_fields);
  if (!first_data_record_start.has_value()) {
    return std::nullopt;
  }
  /* Call this before starting to process the remaining data. This allows the caller to do some
   * preprocessing that is used during chunk parsing. */
  process_header(CsvRecord(header_fields));

  const Span<char> data_buffer = buffer.drop_front(*first_data_record_start);
  Vector<Span<char>> chunks;
  for (int64_t start = 0; start < data_buffer.size();) {
    const int64_t end = int64_t(
        bld_csv_parse_chunk_end(bytes(data_buffer.data()),
                                size_t(data_buffer.size()),
                                uint64_t(start),
                                uint64_t(std::max<int64_t>(options.chunk_size_bytes, 1))));
    chunks.append(data_buffer.slice(start, end - start));
    start = end;
  }

  /* A chunk is malformed when it was split inside of a quoted multi-line field. In that rare case
   * the whole buffer is parsed again on a single thread. */
  std::atomic<bool> found_malformed_chunk = false;
  Vector<std::optional<Any<>>> chunk_results(chunks.size());
  threading::EnumerableThreadSpecific<RecordsBuffer> all_tls;
  threading::parallel_for(chunks.index_range(), 1, [&](const IndexRange range) {
    RecordsBuffer &tls = all_tls.local();
    for (const int64_t i : range) {
      if (found_malformed_chunk.load(std::memory_order_relaxed)) {
        return;
      }
      const std::optional<CsvRecords> records = parse_records(chunks[i], options, tls);
      if (!records.has_value()) {
        found_malformed_chunk.store(true, std::memory_order_relaxed);
        return;
      }
      chunk_results[i] = process_records(*records);
    }
  });

  if (found_malformed_chunk) {
    chunk_results.clear();
    const std::optional<CsvRecords> records = parse_records(data_buffer, options, all_tls.local());
    if (!records.has_value()) {
      return std::nullopt;
    }
    chunk_results.append(process_records(*records));
  }

  Vector<Any<>> results;
  for (std::optional<Any<>> &result : chunk_results) {
    BLI_assert(result.has_value());
    results.append(std::move(result.value()));
  }
  return results;
}

StringRef unescape_field(const StringRef str,
                         const CsvParseOptions &options,
                         LinearAllocator<> &allocator)
{
  const Span<char> escape_chars = options.quote_escape_chars;
  if (!bld_csv_parse_has_escape(bytes(str.data()),
                                size_t(str.size()),
                                bytes(escape_chars.data()),
                                size_t(escape_chars.size())))
  {
    return str;
  }
  /* The actual unescaped string may be shorter, but not longer. */
  MutableSpan<char> unescaped_str = allocator.allocate_array<char>(str.size());
  const size_t size = bld_csv_parse_unescape(bytes(str.data()),
                                             size_t(str.size()),
                                             uint8_t(options.quote),
                                             bytes(escape_chars.data()),
                                             size_t(escape_chars.size()),
                                             reinterpret_cast<uint8_t *>(unescaped_str.data()),
                                             size_t(unescaped_str.size()));
  return StringRef(unescaped_str.take_front(int64_t(size)));
}

namespace detail {

std::optional<int64_t> parse_record_fields(const Span<char> buffer,
                                           const int64_t start,
                                           const char delimiter,
                                           const char quote,
                                           const Span<char> quote_escape_chars,
                                           Vector<Span<char>> &r_fields)
{
  Vector<blender_csv_parse_Field, 32> fields(32);
  while (true) {
    uint64_t num = 0;
    const int64_t next = bld_csv_parse_record_fields(bytes(buffer.data()),
                                                     size_t(buffer.size()),
                                                     uint64_t(buffer.data()),
                                                     uint64_t(start),
                                                     uint8_t(delimiter),
                                                     uint8_t(quote),
                                                     bytes(quote_escape_chars.data()),
                                                     size_t(quote_escape_chars.size()),
                                                     fields.data(),
                                                     size_t(fields.size()),
                                                     &num);
    if (num > uint64_t(fields.size())) {
      fields.resize(int64_t(num));
      continue;
    }
    r_fields.extend(as_spans(fields, num));
    return next < 0 ? std::nullopt : std::optional<int64_t>(next);
  }
}

int64_t find_end_of_simple_field(const Span<char> buffer,
                                 const int64_t start,
                                 const char delimiter)
{
  return int64_t(bld_csv_parse_find_end_of_simple_field(
      bytes(buffer.data()), size_t(buffer.size()), uint64_t(start), uint8_t(delimiter)));
}

std::optional<int64_t> find_end_of_quoted_field(const Span<char> buffer,
                                                const int64_t start,
                                                const char quote,
                                                const Span<char> escape_chars)
{
  const int64_t end = bld_csv_parse_find_end_of_quoted_field(bytes(buffer.data()),
                                                             size_t(buffer.size()),
                                                             uint64_t(start),
                                                             uint8_t(quote),
                                                             bytes(escape_chars.data()),
                                                             size_t(escape_chars.size()));
  return end < 0 ? std::nullopt : std::optional<int64_t>(end);
}

}  // namespace detail
}  // namespace blender::csv_parse
