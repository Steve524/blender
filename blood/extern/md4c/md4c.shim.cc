/* SPDX-FileCopyrightText: 2016-2024 Martin Mitáš
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `md4c.blood`. Calls the functions of the `MD_PARSER`, with the details as the types of
 * `md4c.h`. */

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "md4c.h" /* own include */

#include "blender_blood.h"

/* The values in `md4c.blood`. */
static_assert(MD_BLOCK_DOC == 0 && MD_BLOCK_LI == 4 && MD_BLOCK_CODE == 7 && MD_BLOCK_TABLE == 10 &&
              MD_BLOCK_TD == 15);
static_assert(MD_SPAN_EM == 0 && MD_SPAN_A == 2 && MD_SPAN_IMG == 3 && MD_SPAN_WIKILINK == 8 &&
              MD_SPAN_U == 9);
static_assert(MD_TEXT_NORMAL == 0 && MD_TEXT_ENTITY == 4 && MD_TEXT_LATEXMATH == 7);
static_assert(MD_ALIGN_LEFT == 1 && MD_ALIGN_CENTER == 2 && MD_ALIGN_RIGHT == 3);
static_assert(sizeof(MD_TEXTTYPE) == sizeof(int32_t) && sizeof(MD_OFFSET) == sizeof(uint32_t) &&
              sizeof(MD_CHAR) == 1);

namespace {

/* The same as `Detail` in `md4c.blood`. */
struct Detail {
  uint32_t number;
  uint32_t rows;
  bool is_tight;
  bool is_task;
  uint8_t mark;
};
static_assert(sizeof(Detail) == 12);

struct Context {
  const MD_PARSER *parser;
  void *userdata;
};

MD_ATTRIBUTE attribute(const uint8_t *text,
                       const size_t size,
                       const int32_t *types,
                       const uint32_t *offsets)
{
  MD_ATTRIBUTE attr = {};
  attr.text = size ? reinterpret_cast<const MD_CHAR *>(text) : nullptr;
  attr.size = MD_SIZE(size);
  attr.substr_types = reinterpret_cast<const MD_TEXTTYPE *>(types);
  attr.substr_offsets = offsets;
  return attr;
}

int32_t call_block(const Context *ctx, const bool enter, const int32_t type, void *detail)
{
  const MD_PARSER &parser = *ctx->parser;
  return (enter ? parser.enter_block : parser.leave_block)(
      MD_BLOCKTYPE(type), detail, ctx->userdata);
}

int32_t call_span(const Context *ctx, const bool enter, const int32_t type, void *detail)
{
  const MD_PARSER &parser = *ctx->parser;
  return (enter ? parser.enter_span : parser.leave_span)(
      MD_SPANTYPE(type), detail, ctx->userdata);
}

/* The functions of `Out` in `md4c.blood`. */

int32_t out_block(const uint64_t ctx_ptr,
                  const bool enter,
                  const int32_t type,
                  const Detail *detail)
{
  const Context *ctx = reinterpret_cast<const Context *>(ctx_ptr);
  union {
    MD_BLOCK_UL_DETAIL ul;
    MD_BLOCK_OL_DETAIL ol;
    MD_BLOCK_LI_DETAIL li;
    MD_BLOCK_H_DETAIL h;
    MD_BLOCK_CODE_DETAIL code;
    MD_BLOCK_TABLE_DETAIL table;
    MD_BLOCK_TD_DETAIL td;
  } r;
  memset(&r, 0, sizeof(r));
  switch (type) {
    case MD_BLOCK_DOC:
    case MD_BLOCK_THEAD:
    case MD_BLOCK_TBODY:
    case MD_BLOCK_TR:
      return call_block(ctx, enter, type, nullptr);
    case MD_BLOCK_UL:
      r.ul.is_tight = detail->is_tight;
      r.ul.mark = MD_CHAR(detail->mark);
      break;
    case MD_BLOCK_OL:
      r.ol.start = detail->number;
      r.ol.is_tight = detail->is_tight;
      r.ol.mark_delimiter = MD_CHAR(detail->mark);
      break;
    case MD_BLOCK_LI:
      r.li.is_task = detail->is_task;
      r.li.task_mark = MD_CHAR(detail->mark);
      r.li.task_mark_offset = detail->number;
      break;
    case MD_BLOCK_H:
      r.h.level = detail->number;
      break;
    case MD_BLOCK_TABLE:
      r.table.col_count = detail->number;
      r.table.head_row_count = 1;
      r.table.body_row_count = detail->rows;
      break;
    case MD_BLOCK_TH:
    case MD_BLOCK_TD:
      r.td.align = MD_ALIGN(detail->number);
      break;
    default:
      break;
  }
  return call_block(ctx, enter, type, &r);
}

int32_t out_code_block(const uint64_t ctx_ptr,
                       const bool enter,
                       const uint8_t fence,
                       const uint8_t *info,
                       const size_t info_size,
                       const int32_t *info_types,
                       size_t /*info_types_num*/,
                       const uint32_t *info_offsets,
                       size_t /*info_offsets_num*/,
                       const uint8_t *lang,
                       const size_t lang_size,
                       const int32_t *lang_types,
                       size_t /*lang_types_num*/,
                       const uint32_t *lang_offsets,
                       size_t /*lang_offsets_num*/)
{
  MD_BLOCK_CODE_DETAIL detail = {};
  detail.info = attribute(info, info_size, info_types, info_offsets);
  detail.lang = attribute(lang, lang_size, lang_types, lang_offsets);
  detail.fence_char = MD_CHAR(fence);
  return call_block(reinterpret_cast<const Context *>(ctx_ptr), enter, MD_BLOCK_CODE, &detail);
}

int32_t out_span(const uint64_t ctx_ptr, const bool enter, const int32_t type)
{
  return call_span(reinterpret_cast<const Context *>(ctx_ptr), enter, type, nullptr);
}

int32_t out_link(const uint64_t ctx_ptr,
                 const bool enter,
                 const int32_t type,
                 const bool is_autolink,
                 const uint8_t *dest,
                 const size_t dest_size,
                 const int32_t *dest_types,
                 size_t /*dest_types_num*/,
                 const uint32_t *dest_offsets,
                 size_t /*dest_offsets_num*/,
                 const uint8_t *title,
                 const size_t title_size,
                 const int32_t *title_types,
                 size_t /*title_types_num*/,
                 const uint32_t *title_offsets,
                 size_t /*title_offsets_num*/)
{
  /* An `MD_SPAN_IMG_DETAIL` is the start of this. */
  static_assert(offsetof(MD_SPAN_A_DETAIL, title) == offsetof(MD_SPAN_IMG_DETAIL, title));
  MD_SPAN_A_DETAIL detail = {};
  detail.href = attribute(dest, dest_size, dest_types, dest_offsets);
  detail.title = attribute(title, title_size, title_types, title_offsets);
  detail.is_autolink = is_autolink;
  return call_span(reinterpret_cast<const Context *>(ctx_ptr), enter, type, &detail);
}

int32_t out_wiki_link(const uint64_t ctx_ptr,
                      const bool enter,
                      const uint8_t *target,
                      const size_t target_size,
                      const int32_t *types,
                      size_t /*types_num*/,
                      const uint32_t *offsets,
                      size_t /*offsets_num*/)
{
  MD_SPAN_WIKILINK_DETAIL detail = {};
  detail.target = attribute(target, target_size, types, offsets);
  return call_span(
      reinterpret_cast<const Context *>(ctx_ptr), enter, MD_SPAN_WIKILINK, &detail);
}

int32_t out_text(const uint64_t ctx_ptr, const int32_t type, const uint8_t *text, const size_t size)
{
  const Context *ctx = reinterpret_cast<const Context *>(ctx_ptr);
  return ctx->parser->text(MD_TEXTTYPE(type),
                           reinterpret_cast<const MD_CHAR *>(text),
                           MD_SIZE(size),
                           ctx->userdata);
}

void out_log(const uint64_t ctx_ptr, const uint8_t *message, const size_t size)
{
  const Context *ctx = reinterpret_cast<const Context *>(ctx_ptr);
  if (ctx->parser->debug_log == nullptr) {
    return;
  }
  char str[128];
  const size_t len = size < sizeof(str) ? size : sizeof(str) - 1;
  memcpy(str, message, len);
  str[len] = '\0';
  ctx->parser->debug_log(str, ctx->userdata);
}

}  // namespace

extern "C" int md_parse(const MD_CHAR *text,
                        MD_SIZE size,
                        const MD_PARSER *parser,
                        void *userdata)
{
  if (parser->abi_version != 0) {
    if (parser->debug_log != nullptr) {
      parser->debug_log("Unsupported abi_version.", userdata);
    }
    return -1;
  }
  const Context ctx = {parser, userdata};
  blender_md4c_Callbacks callbacks = {};
  callbacks.ctx = uint64_t(&ctx);
  callbacks.block = uint64_t(out_block);
  callbacks.code_block = uint64_t(out_code_block);
  callbacks.span = uint64_t(out_span);
  callbacks.link = uint64_t(out_link);
  callbacks.wiki_link = uint64_t(out_wiki_link);
  callbacks.text = uint64_t(out_text);
  callbacks.log = uint64_t(out_log);
  return bld_md4c_parse(
      reinterpret_cast<const uint8_t *>(text), size, parser->flags, &callbacks);
}
