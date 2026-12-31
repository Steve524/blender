/* SPDX-FileCopyrightText: 2026 Clement Foucault
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `lexit.blood`. Has the memory of the tokens and the identifiers. */

#include "lexit.hh"
#include "identifier.hh"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "blender_blood.h"

#ifdef LEXIT_DEBUG
#  error "The debug mode of lexit needs the C++ version. Remove this shim to use it."
#endif

namespace lexit {

/* `lexit.blood` has the same values and types. */
static_assert(sizeof(TokenType) == 1 && sizeof(CharClass) == 1 && sizeof(TokenAtom) == 2);
static_assert(uint8_t(CharClass::MultiTok) == 4 && uint8_t(CharClass::WhiteSpace) == 8 &&
              uint8_t(CharClass::ClassToTypeThreshold) == 48);
static_assert(EndOfFile == 0 && Word == 'A' && Number == '1' && String == '"' && Slash == '/' &&
              Star == '*' && LThan == '<' && GThan == '>' && Assign == '=' && Minus == '-' &&
              Comment == 'Z' && AssignMul == '3');
static_assert(sizeof(IdentifierMap::Identifier) == sizeof(uint64_t) &&
              offsetof(IdentifierMap::Identifier, next) == 0 &&
              offsetof(IdentifierMap::Identifier, size) == 2 &&
              offsetof(IdentifierMap::Identifier, hash) == 4 &&
              IdentifierMap::hash_table_size == 16384);

static const uint8_t *text_data(const std::string_view str)
{
  return reinterpret_cast<const uint8_t *>(str.data());
}

static uint8_t *type_data(AlignedArrayPtr<TokenType> &types)
{
  return reinterpret_cast<uint8_t *>(types.get());
}

/* Helper function to realloc aligned array keeping elem_count data. */
template<typename T>
static void realloc_aligned_array(AlignedArrayPtr<T> &ptr, size_t elem_count, size_t new_size)
{
  assert(new_size >= elem_count);
  AlignedArrayPtr<T> new_ptr(new_size);
  if (ptr.get()) {
    std::memcpy(new_ptr.get(), ptr.get(), elem_count * sizeof(T));
  }
  ptr = std::move(new_ptr);
}

void TokenBuffer::clear()
{
  size_ = 0;
}

void TokenBuffer::reserve(const uint32_t count)
{
  if (allocated_size_ >= count + 1) {
    return;
  }
  allocated_size_ = count + 1;
  realloc_aligned_array(types_, size_ + 1, allocated_size_);
  realloc_aligned_array(offsets_, size_ + 1, allocated_size_);
  realloc_aligned_array(offsets_end_, size_ + 1, allocated_size_);
  realloc_aligned_array(atoms_, size_ + 1, allocated_size_);
  realloc_aligned_array(lengths_, size_ + 1, allocated_size_);
}

void TokenBuffer::tokenize(const CharClass char_class_table[128])
{
  /* Ensure enough space for the worse scenario, which is one token per character. */
  reserve(str_.size());
  size_ = bld_lexit_tokenize(text_data(str_),
                             str_.size(),
                             reinterpret_cast<const uint8_t *>(char_class_table),
                             128,
                             type_data(types_),
                             allocated_size_,
                             offsets_.get(),
                             allocated_size_,
                             offsets_end_.get(),
                             allocated_size_);
}

void TokenBuffer::compute_lengths()
{
  bld_lexit_lengths(offsets_.get(), size_, offsets_end_.get(), size_, lengths_.get(), size_);
}

void TokenBuffer::merge_complex_literals(bool do_bsl_literals)
{
  size_ = bld_lexit_merge(text_data(str_),
                          str_.size(),
                          do_bsl_literals,
                          size_,
                          type_data(types_),
                          allocated_size_,
                          offsets_.get(),
                          allocated_size_,
                          offsets_end_.get(),
                          allocated_size_);
}

void TokenBuffer::atomize_words(IdentifierMap &identifiers, const KeywordTable &keywords)
{
  static_assert(sizeof(keywords.map) == 64);
  /* Blood stops when there is no space left for an identifier. */
  int extra = 4096;
  uint32_t token = 0;
  while (token < size_) {
    const int old_size = identifiers.identifier_buffer.size();
    identifiers.identifier_buffer.reserve(old_size + extra);
    uint64_t new_size = uint64_t(old_size);
    token = bld_lexit_atomize(text_data(str_),
                              str_.size(),
                              offsets_.get(),
                              size_,
                              offsets_end_.get(),
                              size_,
                              reinterpret_cast<const uint8_t *>(keywords.map.data()),
                              keywords.map.size(),
                              token,
                              size_,
                              type_data(types_),
                              size_,
                              atoms_.get(),
                              size_,
                              reinterpret_cast<uint64_t *>(identifiers.identifier_buffer.data()),
                              size_t(old_size + extra),
                              &new_size,
                              identifiers.hash_table.data(),
                              identifiers.hash_table.size());
    identifiers.identifier_buffer.increase_size_by_unchecked(int(new_size) - old_size);
    extra *= 2;
  }
}

}  // namespace lexit
