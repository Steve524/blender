/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `vfont_curve.blood`. Has the fonts, puts text on curves, and makes the geometry. */

/** \file
 * \ingroup bke
 *
 * Utilities relating to converting VFont's to curves
 * as well as 3D text object layout.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cwctype>

#include "MEM_guardedalloc.h"

#include "BLI_listbase.hh"
#include "BLI_math_base_safe.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_rect.hh"
#include "BLI_string_utf8.hh"
#include "BLI_threads.hh"
#include "BLI_utildefines.hh"

#include "DNA_curve_types.h"
#include "DNA_object_types.h"
#include "DNA_vfont_types.h"

#include "BKE_anim_path.h"
#include "BKE_curve.hh"
#include "BKE_object_types.hh"
#include "BKE_vfont.hh"
#include "BKE_vfontdata.hh"

#include "blender_blood.h"

namespace blender {

/**
 * Locking on when manipulating the #VFont because multiple objects may share a VFont.
 * Depsgraph evaluation can evaluate multiple objects in different threads,
 * so any changes to the #VFont (such as glyph cache) must use locking.
 */
static ThreadRWMutex vfont_rwlock = BLI_RWLOCK_INITIALIZER;

/* -------------------------------------------------------------------- */
/** \name Private Utilities
 * \{ */

/**
 * Calculate the mid-point between two points and assign it to both of them.
 */
static void mid_v2v2(float a[2], float b[2])
{
  a[0] = b[0] = (a[0] * 0.5) + (b[0] * 0.5f);
  a[1] = b[1] = (a[1] * 0.5) + (b[1] * 0.5f);
}

static float vfont_metrics_ascent(const VFontData_Metrics *metrics)
{
  return metrics->ascend_ratio * metrics->em_ratio;
}
static float vfont_metrics_descent(const VFontData_Metrics *metrics)
{
  return metrics->em_ratio - vfont_metrics_ascent(metrics);
}

static VFont *vfont_from_charinfo(const Curve &cu, const CharInfo *info)
{
  switch (int(info->flag & (CU_CHINFO_BOLD | CU_CHINFO_ITALIC))) {
    case CU_CHINFO_BOLD:
      return cu.vfontb ? cu.vfontb : cu.vfont;
    case CU_CHINFO_ITALIC:
      return cu.vfonti ? cu.vfonti : cu.vfont;
    case (CU_CHINFO_BOLD | CU_CHINFO_ITALIC):
      return cu.vfontbi ? cu.vfontbi : cu.vfont;
    default:
      return cu.vfont;
  }
}

static VFontData *vfont_data_ensure(VFont *vfont)
{
  if (vfont == nullptr) {
    return nullptr;
  }

  /* Lazily initialize the data. */
  if (!vfont->data) {

    BLI_rw_mutex_lock(&vfont_rwlock, THREAD_LOCK_WRITE);

    if (vfont->data) {
      /* Check data again, since it might have been already initialized from other thread
       * (previous check is not accurate or threading,
       * just prevents unneeded lock if all the data is here for sure). */
      BLI_rw_mutex_unlock(&vfont_rwlock);
      return vfont->data;
    }

    BKE_vfont_data_ensure(vfont);

    BLI_rw_mutex_unlock(&vfont_rwlock);
  }

  return vfont->data;
}

/**
 * The caller is responsible for locking.
 *
 * \note Even when characters are known to exist, locking is needed
 * as the hash-table may be added to (and resized) by another thread.
 */
static bool vfont_char_find_no_lock(const VFontData *vfd, char32_t charcode, VChar **r_che)
{
  if (VChar **che_p = vfd->characters->lookup_ptr(charcode)) {
    *r_che = *che_p;
    return true;
  }
  *r_che = nullptr;
  return false;
}

static bool vfont_char_find(const VFontData *vfd, char32_t charcode, VChar **r_che)
{
  BLI_rw_mutex_lock(&vfont_rwlock, THREAD_LOCK_READ);
  bool che_found = vfont_char_find_no_lock(vfd, charcode, r_che);
  BLI_rw_mutex_unlock(&vfont_rwlock);
  return che_found;
}

/**
 * Find the character or lazily initialize it.
 *
 * The intended use-case for this function is that characters are initialized once.
 * Any future access can then use #vfont_char_find or #vfont_char_find_or_placeholder.
 */
static VChar *vfont_char_ensure(VFont *vfont, char32_t charcode)
{
  VChar *che;
  if (vfont && vfont->data) {
    VFontData *vfd = vfont->data;
    bool che_found = vfont_char_find(vfd, charcode, &che);

    /* The character wasn't in the current curve base so load it. */
    if (che_found == false) {
      BLI_rw_mutex_lock(&vfont_rwlock, THREAD_LOCK_WRITE);
      /* Check it once again, char might have been already load
       * between previous #BLI_rw_mutex_unlock() and this #BLI_rw_mutex_lock().
       *
       * Such a check should not be a bottleneck since it wouldn't
       * happen often once all the chars are load. */
      che_found = vfont_char_find_no_lock(vfd, charcode, &che);
      if (che_found == false) {
        che = BKE_vfontdata_char_from_freetypefont(vfont, charcode);
      }
      BLI_rw_mutex_unlock(&vfont_rwlock);
    }
  }
  else {
    che = nullptr;
  }
  return che;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: Character Placeholder
 *
 * Simple utility to create a dummy #VChar on demand which can be used
 * when the character's glyph isn't available.
 * \{ */

struct VCharPlaceHolder {
  /** Keep first, used for initializing. */
  const VFontData_Metrics *metrics = nullptr;

  bool initialized = false;

  /** Zeroed on initialization. */
  struct {
    /** The placeholder (blank & space). */
    VChar che[2] = {};

    /** Data for #VChar::nurbsbase. */
    Nurb nu[2] = {};
    /** Data for #Nurb::bezt. */
    BezTriple bezt[2][4] = {};
  } data;
};

/**
 * Return a "placeholder" character, used for the glyph not found symbol,
 * used when the font can't be loaded or it doesn't contain the requested glyph.
 */
static VChar *vfont_placeholder_ensure(VCharPlaceHolder &che_placeholder, char32_t charcode)
{
  const int che_index = (charcode == ' ') ? 0 : 1;

  if (!che_placeholder.initialized) {
    const VFontData_Metrics *metrics = che_placeholder.metrics;

    const float ascent = vfont_metrics_ascent(metrics);

    const float line_width = 0.05 * metrics->em_ratio;

    /* The rectangle size within the available bounds. */
    const float2 size_factor = {
        0.9f,
        0.9f - (line_width * 2),
    };
    const float size_factor_margin_y = ((1.0 - size_factor.x) / 2.0f);

    /* Always initialize all placeholders, only if one is used. */
    VChar *che;

    /* Space - approximately en width. */
    che = &che_placeholder.data.che[0];
    che->width = 0.5f * metrics->em_ratio;

    /* Hollow rectangle - approximately en width. */
    che = &che_placeholder.data.che[1];
    che->width = 0.5f * metrics->em_ratio;

    for (int nu_index = 0; nu_index < ARRAY_SIZE(che_placeholder.data.nu); nu_index++) {
      Nurb *nu = &che_placeholder.data.nu[nu_index];
      BLI_addtail(&che->nurbsbase, nu);

      /* In this case poly makes more sense, follow the convention for others. */
      nu->type = CU_BEZIER;
      nu->resolu = 8;

      nu->bezt = &che_placeholder.data.bezt[nu_index][0];
      nu->pntsu = 4;
      nu->pntsv = 1;
      nu->flagu |= CU_NURB_CYCLIC;

      rctf bounds;
      bounds.xmin = (che->width * size_factor_margin_y);
      bounds.xmax = (che->width * 1.0 - size_factor_margin_y);
      bounds.ymin = 0.0f;
      bounds.ymax = ascent * size_factor.y;

      if (nu_index == 1) {
        bounds.xmin += line_width;
        bounds.xmax -= line_width;
        bounds.ymin += line_width;
        bounds.ymax -= line_width;
      }

      if (nu_index == 0) {
        ARRAY_SET_ITEMS(nu->bezt[0].vec[1], bounds.xmin, bounds.ymin);
        ARRAY_SET_ITEMS(nu->bezt[1].vec[1], bounds.xmin, bounds.ymax);
        ARRAY_SET_ITEMS(nu->bezt[2].vec[1], bounds.xmax, bounds.ymax);
        ARRAY_SET_ITEMS(nu->bezt[3].vec[1], bounds.xmax, bounds.ymin);
      }
      else {
        /* Holes are meant to use reverse winding, while not essential for Blender.
         * Do this for the sake of correctness. */
        ARRAY_SET_ITEMS(nu->bezt[3].vec[1], bounds.xmin, bounds.ymin);
        ARRAY_SET_ITEMS(nu->bezt[2].vec[1], bounds.xmin, bounds.ymax);
        ARRAY_SET_ITEMS(nu->bezt[1].vec[1], bounds.xmax, bounds.ymax);
        ARRAY_SET_ITEMS(nu->bezt[0].vec[1], bounds.xmax, bounds.ymin);
      }

      for (int bezt_index = 0; bezt_index < 4; bezt_index++) {
        BezTriple *bezt = &nu->bezt[bezt_index];
        bezt->radius = 1.0;
        bezt->h1 = HD_VECT;
        bezt->h2 = HD_VECT;
      }
    }
    che_placeholder.initialized = true;
  }
  return &che_placeholder.data.che[che_index];
}

/**
 * A version of #vfont_char_find that returns a place-holder if the glyph cannot be found.
 *
 * This relies on a previous lookup having ensured the character has been loaded.
 */
static VChar *vfont_char_find_or_placeholder(const VFontData *vfd,
                                             char32_t charcode,
                                             VCharPlaceHolder &che_placeholder)
{
  VChar *che = nullptr;
  if (vfd) {
    /* While the characters are known to exist, locking is needed
     * as the hash-table may be added to (and resized) by another thread. */
    vfont_char_find(vfd, charcode, &che);
  }
  if (che == nullptr) [[unlikely]] {
    che = vfont_placeholder_ensure(che_placeholder, charcode);
  }
  return che;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont Build Character
 * \{ */

/**
 * \param ul_prev_nu: The previous adjacent underline
 * which has it's right edge welded with this underlines left edge
 * to prevent gaps or overlapping geometry which can cause Z-fighting.
 *
 * \return The shape used for the underline which may be passed in
 * as the `ul_prev_nu` in future calls to this function.
 */
static Nurb *build_underline(const Curve &cu,
                             ListBaseT<Nurb> *nubase,
                             const rctf *rect,
                             const float yofs,
                             const float rotate,
                             const int charidx,
                             const short mat_nr,
                             const float font_size,
                             Nurb *ul_prev_nu)
{
  Nurb *nu;
  BPoint *bp;

  nu = MEM_new<Nurb>("underline_nurb");
  nu->resolu = cu.resolu;
  nu->bezt = nullptr;
  nu->knotsu = nu->knotsv = nullptr;
  nu->charidx = charidx + 1000;
  if (mat_nr >= 0) {
    nu->mat_nr = mat_nr;
  }
  nu->pntsu = 4;
  nu->pntsv = 1;
  nu->orderu = 4;
  nu->orderv = 1;
  nu->flagu = CU_NURB_CYCLIC;

  bp = MEM_new_array_zeroed<BPoint>(4, "underline_bp");

  copy_v4_fl4(bp[0].vec, rect->xmin, (rect->ymax + yofs), 0.0f, 1.0f);
  copy_v4_fl4(bp[1].vec, rect->xmax, (rect->ymax + yofs), 0.0f, 1.0f);
  copy_v4_fl4(bp[2].vec, rect->xmax, (rect->ymin + yofs), 0.0f, 1.0f);
  copy_v4_fl4(bp[3].vec, rect->xmin, (rect->ymin + yofs), 0.0f, 1.0f);

  /* Used by curve extrusion. */
  bp[0].radius = bp[1].radius = bp[2].radius = bp[3].radius = 1.0f;

  nu->bp = bp;
  BLI_addtail(nubase, nu);

  if (rotate != 0.0f) {
    float si = sinf(rotate);
    float co = cosf(rotate);

    for (int i = nu->pntsu; i > 0; i--) {
      float *fp = bp->vec;

      float x = fp[0] - rect->xmin;
      float y = fp[1] - rect->ymin;

      fp[0] = (+co * x + si * y) + rect->xmin;
      fp[1] = (-si * x + co * y) + rect->ymin;

      bp++;
    }

    bp = nu->bp;
  }

  mul_v2_fl(bp[0].vec, font_size);
  mul_v2_fl(bp[1].vec, font_size);
  mul_v2_fl(bp[2].vec, font_size);
  mul_v2_fl(bp[3].vec, font_size);

  if (ul_prev_nu) {
    /* Weld locations with the previous, adjacent underline. */
    BPoint *bp_prev = ul_prev_nu->bp;
    mid_v2v2(bp_prev[1].vec, bp[0].vec); /* Lower line. */
    mid_v2v2(bp_prev[2].vec, bp[3].vec); /* Upper line. */
  }

  return nu;
}

static void vfont_char_build_impl(const Curve &cu,
                                  ListBaseT<Nurb> *nubase,
                                  const VChar *che,
                                  const CharInfo *info,
                                  const bool is_smallcaps,
                                  const float2 &offset,
                                  const float rotate,
                                  const int charidx,
                                  const float fsize)
{
  /* Make a copy at distance `offset` with shear. */
  float shear = cu.shear;
  float si = sinf(rotate);
  float co = cosf(rotate);

  /* Select the glyph data */
  const Nurb *nu_from_vchar = nullptr;
  if (che) {
    nu_from_vchar = che->nurbsbase.first();
  }

  /* Create the character. */
  while (nu_from_vchar) {
    const BezTriple *bezt_from_vchar = nu_from_vchar->bezt;
    if (bezt_from_vchar) {
      Nurb *nu = MEM_new<Nurb>("duplichar_nurb");
      if (nu == nullptr) {
        break;
      }
      *nu = dna::shallow_copy(*nu_from_vchar);
      nu->resolu = cu.resolu;
      nu->bp = nullptr;
      nu->knotsu = nu->knotsv = nullptr;
      nu->flag = CU_SMOOTH;
      nu->charidx = charidx;
      if (info->mat_nr > 0) {
        nu->mat_nr = info->mat_nr;
      }
      else {
        nu->mat_nr = 0;
      }
      int u = nu->pntsu;

      BezTriple *bezt = MEM_new_array_uninitialized<BezTriple>(size_t(u), "duplichar_bezt2");
      if (bezt == nullptr) {
        MEM_delete(nu);
        break;
      }
      memcpy(bezt, bezt_from_vchar, u * sizeof(BezTriple));
      nu->bezt = bezt;

      if (shear != 0.0f) {
        bezt = nu->bezt;

        for (int i = nu->pntsu; i > 0; i--) {
          bezt->vec[0][0] += shear * bezt->vec[0][1];
          bezt->vec[1][0] += shear * bezt->vec[1][1];
          bezt->vec[2][0] += shear * bezt->vec[2][1];
          bezt++;
        }
      }
      if (rotate != 0.0f) {
        bezt = nu->bezt;
        for (int i = nu->pntsu; i > 0; i--) {
          float *fp = bezt->vec[0];

          float x = fp[0];
          fp[0] = co * x + si * fp[1];
          fp[1] = -si * x + co * fp[1];
          x = fp[3];
          fp[3] = co * x + si * fp[4];
          fp[4] = -si * x + co * fp[4];
          x = fp[6];
          fp[6] = co * x + si * fp[7];
          fp[7] = -si * x + co * fp[7];

          bezt++;
        }
      }
      bezt = nu->bezt;

      if (is_smallcaps) {
        const float sca = cu.smallcaps_scale;
        for (int i = nu->pntsu; i > 0; i--) {
          float *fp = bezt->vec[0];
          fp[0] *= sca;
          fp[1] *= sca;
          fp[3] *= sca;
          fp[4] *= sca;
          fp[6] *= sca;
          fp[7] *= sca;
          bezt++;
        }
      }
      bezt = nu->bezt;

      for (int i = nu->pntsu; i > 0; i--) {
        float *fp = bezt->vec[0];
        fp[0] = (fp[0] + offset.x) * fsize;
        fp[1] = (fp[1] + offset.y) * fsize;
        fp[3] = (fp[3] + offset.x) * fsize;
        fp[4] = (fp[4] + offset.y) * fsize;
        fp[6] = (fp[6] + offset.x) * fsize;
        fp[7] = (fp[7] + offset.y) * fsize;
        bezt++;
      }

      BLI_addtail(nubase, nu);
    }

    nu_from_vchar = nu_from_vchar->next;
  }
}

void BKE_vfont_char_build(const Curve &cu,
                          ListBaseT<Nurb> *nubase,
                          uint charcode,
                          const CharInfo *info,
                          const bool is_smallcaps,
                          const float2 &offset,
                          float rotate,
                          int charidx,
                          const float fsize)
{
  VFontData *vfd = vfont_data_ensure(vfont_from_charinfo(cu, info));
  if (!vfd) {
    return;
  }
  VChar *che = nullptr;
  /* C0 control characters should not generate geometry. */
  if (charcode >= 32) {
    VCharPlaceHolder che_placeholder = {
        /*metrics*/ &vfd->metrics,
    };
    che = vfont_char_find_or_placeholder(vfd, charcode, che_placeholder);
  }
  vfont_char_build_impl(cu, nubase, che, info, is_smallcaps, offset, rotate, charidx, fsize);
}

static float vfont_char_width(const Curve &cu, VChar *che, const bool is_smallcaps)
{
  /* The character wasn't found, probably `charcode = 0`, then the width shall be 0 as well. */
  if (che == nullptr) {
    return 0.0f;
  }
  if (is_smallcaps) {
    return che->width * cu.smallcaps_scale;
  }

  return che->width;
}

/**
 * Return the advance of a character, without the character spacing that follows it
 * (see #XTRAX_WITH_CHAR_WIDTH).
 */
static float vfont_char_advance(const Curve &cu,
                                const CharInfo &info,
                                const char32_t charcode,
                                const float twidth)
{
  /* Word spacing only applies to spaces. */
  const float wsfac = (charcode == ' ') ? cu.wordspace : 1.0f;
  return twidth * wsfac * (1.0f + (info.kern / 40.0f));
}

/**
 * A combining character, drawn over the previous base character.
 *
 * Check the code-point as well as the width since some fonts use
 * zero-width glyphs for spacing characters (the "." in LCD style digit fonts for e.g.)
 * which must not be drawn over the previous character, see #162036.
 * See also: `blf_glyph_is_combining` which also uses this logic.
 */
static bool vfont_char_is_combining(const char32_t charcode, const float char_width)
{
  return (char_width == 0.0f) && (BLI_wcwidth_or_error(charcode) == 0);
}

static char32_t vfont_char_apply_smallcaps(char32_t charcode, const bool is_smallcaps)
{
  if (is_smallcaps) [[unlikely]] {
    return toupper(charcode);
  }
  return charcode;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: Input Text
 * \{ */

struct VFontInputTextInfo {
  const char32_t *str = nullptr;
  int len = 0;
  const CharInfo *strinfo = nullptr;
  /** When true, `str` is owned & must be freed. */
  bool str_free = false;
};

static bool vfont_input_text_info_init(VFontInputTextInfo &text_info, const Curve &cu)
{
  if (const EditFont *ef = cu.editfont) {
    text_info.str = ef->textbuf;
    text_info.len = ef->len;
    text_info.strinfo = ef->textbufinfo;
    text_info.str_free = false;
    return true;
  }

  if (cu.str == nullptr) [[unlikely]] {
    BLI_assert(0);
    return false;
  }

  const int len = cu.len_char32;
  /* Create unicode string. */
  char32_t *str = MEM_new_array_uninitialized<char32_t>(size_t(len) + 1, "convertedmem");
  if (!str) {
    return false;
  }
  BLI_str_utf8_as_utf32(str, cu.str, len + 1);

  text_info.str = str;
  text_info.len = len;
  text_info.strinfo = cu.strinfo;
  text_info.str_free = true;
  return true;
}

static void vfont_input_text_info_free(VFontInputTextInfo &text_info)
{
  if (text_info.str_free) {
    MEM_delete(text_info.str);
  }
  text_info = {};
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: Scale Overflow
 *
 * Scale the font to fit inside #TextBox bounds.
 *
 * - Scale horizontally when #TextBox.h is zero,
 *   otherwise scale vertically, allowing the text to wrap horizontally.
 * - Never increase scale to fit, only ever scale on overflow.
 * \{ */

enum {
  VFONT_TO_CURVE_INIT = 0,
  VFONT_TO_CURVE_BISECT = 1,
  VFONT_TO_CURVE_SCALE_ONCE = 2,
  VFONT_TO_CURVE_DONE = 3,
};

#define FONT_TO_CURVE_SCALE_ITERATIONS 20

using BloodGlyph = blender_vfont_Glyph;
using BloodChar = blender_vfont_Char;
using BloodLine = blender_vfont_Line;
using BloodBox = blender_vfont_Box;
using BloodBounds = blender_vfont_Bounds;
using BloodSelection = blender_vfont_Selection;

/* The values and types in `vfont_curve.blood`. */
static_assert(CU_ALIGN_X_LEFT == 0 && CU_ALIGN_X_MIDDLE == 1 && CU_ALIGN_X_RIGHT == 2 &&
              CU_ALIGN_X_JUSTIFY == 3 && CU_ALIGN_X_FLUSH == 4);
static_assert(CU_ALIGN_Y_TOP_BASELINE == 0 && CU_ALIGN_Y_TOP == 1 && CU_ALIGN_Y_CENTER == 2 &&
              CU_ALIGN_Y_BOTTOM_BASELINE == 3 && CU_ALIGN_Y_BOTTOM == 4);
static_assert(CU_OVERFLOW_NONE == 0 && CU_OVERFLOW_SCALE == 1 && CU_OVERFLOW_TRUNCATE == 2);
static_assert(sizeof(TextBox) == sizeof(BloodBox));
static_assert(sizeof(EditFontSelBox) == sizeof(BloodSelection));

/* Copied by field, as compilers pack the bit-fields of #CharTrans differently. */
static void chars_to_blood(const Span<CharTrans> src, MutableSpan<BloodChar> dst)
{
  for (const int64_t i : src.index_range()) {
    const CharTrans &ct = src[i];
    dst[i].x = ct.offset.x;
    dst[i].y = ct.offset.y;
    dst[i].rotate = ct.rotate;
    dst[i].line = ct.linenr;
    dst[i].column = ct.charnr;
    dst[i].word = ct.wordnr;
    dst[i].bits = uint32_t(ct.do_break) | uint32_t(ct.is_overflow) << 1 |
                  uint32_t(ct.is_wrap) << 2 | uint32_t(ct.is_smallcaps) << 3;
  }
}

static void chars_from_blood(const Span<BloodChar> src, MutableSpan<CharTrans> dst)
{
  for (const int64_t i : src.index_range()) {
    CharTrans &ct = dst[i];
    ct.offset = {src[i].x, src[i].y};
    ct.rotate = src[i].rotate;
    ct.linenr = src[i].line;
    ct.charnr = src[i].column;
    ct.wordnr = src[i].word;
    ct.do_break = src[i].bits & 1;
    ct.is_overflow = (src[i].bits >> 1) & 1;
    ct.is_wrap = (src[i].bits >> 2) & 1;
    ct.is_smallcaps = (src[i].bits >> 3) & 1;
  }
}

struct VFontToCurveIter {
  bool ok = true;
  blender_vfont_Fit fit = {};
  /** The text and what the fonts have for it, which is the same for all scales. */
  Array<BloodGlyph, 64> glyphs;

  VFontToCurveIter(const Curve &cu)
  {
    fit.iteration = cu.totbox * FONT_TO_CURVE_SCALE_ITERATIONS;
    fit.scale = 1.0f;
    fit.word_wrap = true;
    fit.status = VFONT_TO_CURVE_INIT;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: Mouse Cursor to Text Offset
 *
 * This is an optional argument to `vfont_to_curve` for getting the text
 * offset into the string at a mouse cursor location. Used for getting
 * text cursor (caret) position or selection range.
 * \{ */

/** Used when translating a mouse cursor location to a position within the string. */
struct VFontCursor_Params {
  /** Mouse cursor location in Object coordinate space as input. */
  float2 cursor_location;
  /** Character position within #EditFont::textbuf as output. */
  int r_string_offset;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: Info Context
 * \{ */

struct VFontInfoContext {
  VFont *vfont;
  VFontData *vfd;
};

static void vfont_info_context_init(VFontInfoContext *vfinfo_ctx, const Curve &cu)
{
  BLI_assert(!vfinfo_ctx->vfont);
  BLI_assert(!vfinfo_ctx->vfd);

  vfinfo_ctx->vfont = cu.vfont;
  vfinfo_ctx->vfd = vfont_data_ensure(vfinfo_ctx->vfont);
}

static void vfont_info_context_update(VFontInfoContext *vfinfo_ctx,
                                      const Curve &cu,
                                      const CharInfo *info)
{
  VFont *vfont = vfont_from_charinfo(cu, info);
  if (vfinfo_ctx->vfont != vfont) {
    vfinfo_ctx->vfont = vfont;
    vfinfo_ctx->vfd = vfont_data_ensure(vfont);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve: 3D Text Layout Implementation
 * \{ */

/** Get the text and what the fonts have for each character, and for the terminator. */
static Array<BloodGlyph, 64> vfont_get_glyphs(const Curve &cu,
                                              const VFontInputTextInfo &text_info,
                                              VFontInfoContext &vfinfo_ctx,
                                              VCharPlaceHolder &che_placeholder)
{
  Array<BloodGlyph, 64> glyphs(text_info.len + 1, BloodGlyph{});
  for (const int i : glyphs.index_range()) {
    const CharInfo *info = &text_info.strinfo[i];
    BloodGlyph &glyph = glyphs[i];
    char32_t charcode = text_info.str[i];
    if (info->flag & CU_CHINFO_SMALLCAPS) {
      charcode = towupper(charcode);
      glyph.is_smallcaps = charcode != text_info.str[i];
    }
    glyph.code = charcode;
    glyph.kern = info->kern;
    if (ELEM(charcode, '\n', '\0')) {
      continue;
    }
    vfont_info_context_update(&vfinfo_ctx, cu, info);
    VChar *che = vfont_char_ensure(vfinfo_ctx.vfont, charcode);
    if (che == nullptr) {
      che = vfont_placeholder_ensure(che_placeholder, charcode);
    }
    glyph.width = vfont_char_width(cu, che, glyph.is_smallcaps);
    glyph.is_combining = vfont_char_is_combining(charcode, glyph.width);
    glyph.xmin = che->bounds.xmin;
    glyph.xmax = che->bounds.xmax;
    glyph.ymin = che->bounds.ymin;
    glyph.ymax = che->bounds.ymax;
  }
  return glyphs;
}

/**
 * This function implements text layout & formatting
 * with font styles, text boxes as well as text cursor placement.
 */
static bool vfont_to_curve(Object *ob,
                           const Curve &cu,
                           const VFontInputTextInfo &text_info,
                           const eEditFontMode mode,
                           VFontToCurveIter &iter_data,
                           VFontCursor_Params *cursor_params,
                           ListBaseT<Nurb> *r_nubase,
                           const char32_t **r_text,
                           int *r_text_len,
                           bool *r_text_free,
                           CharTrans **r_chartransdata,
                           float *r_font_size_eval)
{
  EditFont *ef = cu.editfont;
  EditFontSelBox *selboxes = nullptr;
  const CharInfo *info = nullptr;
  VChar *che;
  CharTrans *chartransdata = nullptr, *ct;
  float twidth = 0;
  int i;
  /* These values are only set to the selection range when `selboxes` is non-null. */
  int selstart = 0, selend = 0;
  const float font_size = cu.fsize * iter_data.fit.scale;
  /* Shift down vertically to be 25% below & 75% above baseline (before font scale is applied). */
  const float font_select_y_offset = 0.25;
  /* NOTE: do calculations including the trailing `\0` of a string
   * because the cursor can be at that location. */

  BLI_assert(ob == nullptr || ob->type == OB_FONT);

  /* Read-file ensures non-null, must have become null at run-time, this is a bug! */
  if (!(cu.str && cu.tb && (ef ? ef->textbufinfo : cu.strinfo))) [[unlikely]] {
    BLI_assert(0);
    return false;
  }

  /* Set font data */
  VFontInfoContext vfinfo_ctx = {nullptr};
  vfont_info_context_init(&vfinfo_ctx, cu);

  /* This must only be used for calculations which apply to all text,
   * for character level queries, values from `vfinfo_ctx` must be updated & used.
   * Note that this can be null. */
  VFontData_Metrics _vfont_metrics_default_buf;
  const VFontData_Metrics *metrics;
  if (vfinfo_ctx.vfd) {
    metrics = &vfinfo_ctx.vfd->metrics;
  }
  else {
    BKE_vfontdata_metrics_get_defaults(&_vfont_metrics_default_buf);
    metrics = &_vfont_metrics_default_buf;
  }

  VCharPlaceHolder che_placeholder = {
      /*metrics*/ metrics,
  };

  const int slen = text_info.len;
  const char32_t *mem = text_info.str;
  const CharInfo *custrinfo = text_info.strinfo;

  /* Only manipulate the edit-font if this object is in edit-mode, otherwise it's unnecessary
   * as well as crashing since manipulating the #EditFont here isn't thread-safe, see: #144970.
   *
   * NOTE(@ideasman42): Relying on the objects mode here isn't as fool-proof as I'd like,
   * however, even in cases where object data is shared between two different objects,
   * both active in different windows - it's not possible to enter edit on both at the same time.
   * If problems are found with this method, other checks could be investigated. */
  if (ef) {
    if (ob && (ob->mode & OB_MODE_EDIT)) {
      /* Pass. */
    }
    else {
      /* Other modes manipulate `ef->pos` which must only be done when this object is in edit-mode.
       * Not when a curve that happens to have edit-mode data is evaluated
       * (typically a linked duplicate). */
      BLI_assert(!FO_CURS_IS_MOTION(mode));

      /* Since all data has been accessed that's needed, set as null since it's
       * important never to manipulate this data from multiple threads at once. */
      ef = nullptr;
    }
  }

  if (ef != nullptr) {
    if (ef->selboxes) {
      MEM_delete(ef->selboxes);
    }

    if (BKE_vfont_select_get(&cu, &selstart, &selend)) {
      ef->selboxes_len = (selend - selstart) + 1;
      ef->selboxes = MEM_new_array_zeroed<EditFontSelBox>(ef->selboxes_len, "font selboxes");
    }
    else {
      ef->selboxes_len = 0;
      ef->selboxes = nullptr;
    }

    selboxes = ef->selboxes;
  }

  if (iter_data.glyphs.is_empty()) {
    iter_data.glyphs = vfont_get_glyphs(cu, text_info, vfinfo_ctx, che_placeholder);
  }
  const Span<BloodGlyph> glyphs = iter_data.glyphs;

  /* Calculate the offset of each char. */
  chartransdata = MEM_new_array_zeroed<CharTrans>(size_t(slen) + 1, "buildtext");
  Array<BloodChar> blood_chars_buffer(int64_t(slen) + 1);
  BloodChar *blood_chars = blood_chars_buffer.data();
  MutableSpan<CharTrans> chars_span(chartransdata, int64_t(slen) + 1);
  chars_to_blood(chars_span, blood_chars_buffer);
  const size_t chars_num = size_t(slen) + 1;

  /* We assume the worst case: 1 character per line. */
  Array<BloodLine, 64> lines(slen + 1, BloodLine{});
  /* Text at the beginning of the text-boxes, with one more to simplify getting the last char. */
  Array<int> i_textbox_array(cu.totbox + 1, 0);
  /* Bounds of the text in each box, for the cursor. */
  Array<BloodBounds> tb_bounds;
  if (cursor_params != nullptr && cu.textoncurve == nullptr && cu.totbox > 1 && slen > 0) {
    tb_bounds = Array<BloodBounds>(cu.totbox,
                                   BloodBounds{FLT_MAX, -FLT_MAX, FLT_MAX, -FLT_MAX, -1});
  }
  const BloodBox *boxes = reinterpret_cast<const BloodBox *>(cu.tb);
  BloodSelection *selections = reinterpret_cast<BloodSelection *>(selboxes);
  const size_t selections_num = selboxes ? size_t(selend - selstart) + 1 : 0;

  blender_vfont_Settings settings = {};
  settings.font_size = font_size;
  settings.line_distance = cu.linedist;
  settings.spacing = cu.spacing;
  settings.word_spacing = cu.wordspace;
  settings.offset_x = cu.xof;
  settings.offset_y = cu.yof;
  settings.em_ratio = metrics->em_ratio;
  settings.ascend_ratio = metrics->ascend_ratio;
  settings.align_x = cu.spacemode;
  settings.align_y = cu.align_y;
  settings.overflow = cu.overflow;
  settings.word_wrap = iter_data.fit.word_wrap;
  settings.selection_start = selstart;
  blender_vfont_Result layout = bld_vfont_layout(&settings,
                                                 glyphs.data(),
                                                 size_t(glyphs.size()),
                                                 boxes,
                                                 size_t(cu.totbox),
                                                 blood_chars,
                                                 chars_num,
                                                 lines.data(),
                                                 size_t(lines.size()),
                                                 i_textbox_array.data(),
                                                 size_t(i_textbox_array.size()),
                                                 selections,
                                                 selections_num,
                                                 tb_bounds.data(),
                                                 size_t(tb_bounds.size()));
  chars_from_blood(blood_chars_buffer, chars_span);

  if (ef && selboxes) {
    /* Set combined style flags for the selected string. Start with all styles then
     * remove one if ANY characters do not have it. Break out if we've removed them all. */
    ef->select_char_info_flag = CU_CHINFO_STYLE_ALL;
    for (int k = selstart; k <= selend && ef->select_char_info_flag; k++) {
      info = &custrinfo[k];
      ef->select_char_info_flag &= info->flag;
    }
  }

  /* Return true for characters past the line's width: trailing blank-space that hangs past the end
   * of the line & the character that ends it, unless it's a hyphen the line wraps at. */
  auto char_is_past_line_width_fn = [chartransdata, &lines](const int char_index) -> bool {
    const CharTrans &char_ct = chartransdata[char_index];
    return char_ct.charnr >= lines[char_ct.linenr].width_chars_num;
  };

  /* TEXT ON CURVE */
  /* NOTE: Only #OB_CURVES_LEGACY objects could have a path. */
  if (cu.textoncurve && cu.textoncurve->type == OB_CURVES_LEGACY) {
    BLI_assert(cu.textoncurve->runtime->curve_cache != nullptr);
    if (cu.textoncurve->runtime->curve_cache != nullptr &&
        cu.textoncurve->runtime->curve_cache->anim_path_accum_length != nullptr)
    {
      float distfac, imat[4][4], imat3[3][3], cmat[3][3];
      float minx, maxx;
      float timeofs, sizefac;

      if (ob != nullptr) {
        invert_m4_m4(imat, ob->object_to_world().ptr());
      }
      else {
        unit_m4(imat);
      }
      copy_m3_m4(imat3, imat);

      copy_m3_m4(cmat, cu.textoncurve->object_to_world().ptr());
      mul_m3_m3m3(cmat, cmat, imat3);
      sizefac = normalize_v3(cmat[0]) / font_size;

      ct = chartransdata;
      minx = maxx = ct->offset.x;
      ct++;
      for (i = 1; i <= slen; i++, ct++) {
        minx = std::min(minx, ct->offset.x);
        /* Line ends bound the text, visible characters don't start past their line's end. */
        if (ELEM(mem[i], '\n', '\0') || ct->do_break) {
          maxx = std::max(maxx, ct->offset.x + lines[ct->linenr].end_relative);
        }
      }

      /* We put the x-coordinate exact at the curve, the y is rotated. */

      /* Length correction. */
      const float chartrans_size_x = maxx - minx;
      if (chartrans_size_x != 0.0f) {
        const CurveCache *cc = cu.textoncurve->runtime->curve_cache;
        const float totdist = BKE_anim_path_get_length(cc);
        distfac = (sizefac * totdist) / chartrans_size_x;
        distfac = (distfac > 1.0f) ? (1.0f / distfac) : 1.0f;
      }
      else {
        /* Happens when there are no characters, set this value to place the text cursor. */
        distfac = 0.0f;
      }

      timeofs = 0.0f;

      if (distfac < 1.0f) {
        /* Path longer than text: space-mode is involved. */

        if (cu.spacemode == CU_ALIGN_X_RIGHT) {
          timeofs = 1.0f - distfac;
        }
        else if (cu.spacemode == CU_ALIGN_X_MIDDLE) {
          timeofs = (1.0f - distfac) / 2.0f;
        }
        else if (cu.spacemode == CU_ALIGN_X_FLUSH) {
          distfac = 1.0f;
        }
      }

      if (chartrans_size_x != 0.0f) {
        distfac /= chartrans_size_x;
      }

      timeofs += distfac * cu.xof; /* Not cyclic. */

      ct = chartransdata;
      for (i = 0; i <= slen; i++, ct++) {
        float ctime, dtime, vec[4], rotvec[3];
        float si, co;

        /* Rotate around center character. */
        info = &custrinfo[i];
        BLI_assert(ct == &chartransdata[i]);
        const char32_t charcode = vfont_char_apply_smallcaps(mem[i], ct->is_smallcaps);

        vfont_info_context_update(&vfinfo_ctx, cu, info);
        che = vfont_char_find_or_placeholder(vfinfo_ctx.vfd, charcode, che_placeholder);

        twidth = vfont_char_width(cu, che, ct->is_smallcaps);

        dtime = distfac * 0.5f * twidth;

        ctime = timeofs + distfac * (ct->offset.x - minx);
        CLAMP(ctime, 0.0f, 1.0f);

        /* Calculate the right loc AND the right rot separately. */
        BKE_where_on_path(cu.textoncurve, ctime, vec, nullptr, nullptr, nullptr, nullptr);
        BKE_where_on_path(
            cu.textoncurve, ctime + dtime, nullptr, rotvec, nullptr, nullptr, nullptr);

        mul_v3_fl(vec, sizefac);

        ct->rotate = float(M_PI) - atan2f(rotvec[1], rotvec[0]);

        si = sinf(ct->rotate);
        co = cosf(ct->rotate);

        const float offset_y = ct->offset.y;

        ct->offset = {
            vec[0] + si * offset_y,
            vec[1] + co * offset_y,
        };

        if (selboxes && (i >= selstart) && (i <= selend)) {
          EditFontSelBox *sb;
          sb = &selboxes[i - selstart];
          sb->rotate = -ct->rotate;
        }
      }
    }
  }

  /* Text on a curve moved the characters. */
  chars_to_blood(chars_span, blood_chars_buffer);

  if (selboxes) {
    bld_vfont_place_selection(
        blood_chars, chars_num, selstart, font_size, selections, selections_num);
  }

  if (ELEM(mode, FO_CURSUP, FO_CURSDOWN, FO_PAGEUP, FO_PAGEDOWN, FO_LINE_BEGIN, FO_LINE_END) &&
      iter_data.fit.status == VFONT_TO_CURVE_INIT)
  {
    ct = &chartransdata[ef->pos];

    if (ELEM(mode, FO_CURSUP, FO_PAGEUP) && ct->linenr == 0) {
      /* Pass. */
    }
    else if (ELEM(mode, FO_CURSDOWN, FO_PAGEDOWN) && ct->linenr == layout.lines_num) {
      /* Pass. */
    }
    else if (ELEM(mode, FO_LINE_BEGIN, FO_LINE_END)) {
      /* Line wrap aware line beginning & end. */
      ef->pos = bld_vfont_line_limit(blood_chars, chars_num, ef->pos, mode == FO_LINE_END);
    }
    else {
      const int lines_offset = ELEM(mode, FO_CURSUP, FO_CURSDOWN) ? 1 : 10;
      const int lines_move = ELEM(mode, FO_CURSUP, FO_PAGEUP) ? -lines_offset : lines_offset;
      /* Scaling to fit uses this instead of the number of lines, same as in upstream. */
      layout.lines_num = ct->linenr + lines_move;
      ef->pos = bld_vfont_move_cursor(blood_chars, chars_num, ef->pos, lines_move);
    }
  }

  /* Cursor first. */
  if (ef) {
    ct = &chartransdata[ef->pos];
    const float cursor_width = 0.04f;
    const float cursor_half = 0.02f;

    /* By default the cursor is exactly between the characters
     * and matches the rotation of the character to the right. */
    float cursor_left = 0.0f - cursor_half;
    float cursor_rotate = ct->rotate;

    if (ef->selboxes) {
      if (ef->selend >= ef->selstart) {
        /* Cursor at right edge of a text selection. Match rotation to the character at the
         * end of selection. Cursor is further right to show the selected characters better. */
        cursor_rotate = chartransdata[max_ii(0, ef->selend - 1)].rotate;
        cursor_left = 0.0f;
      }
      else {
        /* Cursor at the left edge of a text selection. Cursor
         * is further left to show the selected characters better. */
        cursor_left = 0.0f - cursor_width;
      }
    }
    else if ((ef->pos == ef->len) && (ef->len > 0)) {
      /* Nothing selected, but at the end of the string. Match rotation to previous character. */
      cursor_rotate = chartransdata[ef->len - 1].rotate;
    }

    /* We need the rotation to be around the bottom-left corner. So we make
     * that the zero point before rotation, rotate, then apply offsets afterward. */

    /* Bottom left. */
    ef->textcurs[0] = float2(cursor_left, 0.0f - font_select_y_offset);
    /* Bottom right. */
    ef->textcurs[1] = float2(cursor_left + cursor_width, 0.0f - font_select_y_offset);
    /* Top left. */
    ef->textcurs[3] = float2(cursor_left, 1.0f - font_select_y_offset);
    /* Top right. */
    ef->textcurs[2] = float2(cursor_left + cursor_width, 1.0f - font_select_y_offset);

    for (int vert = 0; vert < 4; vert++) {
      float2 temp_fl;
      /* Rotate around the cursor's bottom-left corner. */
      rotate_v2_v2fl(temp_fl, &ef->textcurs[vert][0], -cursor_rotate);
      ef->textcurs[vert] = font_size * (ct->offset + temp_fl);
    }
  }

  if (mode == FO_SELCHANGE) {
    MEM_delete(chartransdata);
    chartransdata = nullptr;
  }
  else if (mode == FO_EDIT) {
    /* Make NURBS-data. */
    BKE_nurbList_free(r_nubase);

    /* Track the previous underline so contiguous underlines can be welded together.
     * This is done to prevent overlapping geometry, see: #122540. */
    int ul_prev_i = -1;
    Nurb *ul_prev_nu = nullptr;

    ct = chartransdata;
    for (i = 0; i < slen; i++) {

      if ((cu.overflow == CU_OVERFLOW_TRUNCATE) && (ob && ob->mode != OB_MODE_EDIT) &&
          /* Overflow is flagged on the character that ends the line, truncate after it
           * (as the "String to Curves" node does) since a hyphen there is visible,
           * a space there is past the line's width so it isn't underlined. */
          (i != 0) && (ct - 1)->is_overflow)
      {
        break;
      }

      info = &(custrinfo[i]);
      const char32_t charcode = vfont_char_apply_smallcaps(mem[i], ct->is_smallcaps);
      /* We don't want to see any character for `\n`. */
      if (charcode != '\n') {

        vfont_info_context_update(&vfinfo_ctx, cu, info);
        /* Find the character, the characters has to be in the memory already
         * since character checking has been done earlier already. */
        che = vfont_char_find_or_placeholder(vfinfo_ctx.vfd, charcode, che_placeholder);
        vfont_char_build_impl(
            cu, r_nubase, che, info, ct->is_smallcaps, ct->offset, ct->rotate, i, font_size);

        /* Don't underline blank-space hanging past the end of the line, as it extends past the
         * text-box (LibreOffice doesn't underline past the margin either). */
        if ((info->flag & CU_CHINFO_UNDERLINE) && !char_is_past_line_width_fn(i)) {
          float ulwidth, uloverlap = 0.0f;
          rctf rect;

          twidth = vfont_char_width(cu, che, ct->is_smallcaps);

          BLI_assert(&ct[1] == &chartransdata[i + 1]);
          if (((mem[i + 1] != ' ') || (custrinfo[i + 1].flag & CU_CHINFO_UNDERLINE)) &&
              ((ct[1].is_wrap) == 0) && !char_is_past_line_width_fn(i + 1))
          {
            /* New-lines & the terminator are past the line's width. */
            BLI_assert((i < (slen - 1)) && (mem[i + 1] != '\n'));
            uloverlap = (cu.spacing < 1.0f) ? ((cu.spacing - 1.0f) * twidth) :
                                              (0.5f * cu.spacing - 0.5f);
          }
          ulwidth = (twidth * (1.0f + (info->kern / 40.0f))) + uloverlap;

          rect.xmin = ct->offset.x;
          rect.xmax = rect.xmin + ulwidth;

          rect.ymin = ct->offset.y;
          rect.ymax = rect.ymin - cu.ulheight;

          if ((ul_prev_i != -1) &&
              /* Skip welding underlines when there are gaps. */
              ((ul_prev_i + 1 != i) ||
               /* Skip welding on new lines. */
               (chartransdata[ul_prev_i].linenr != ct->linenr)))
          {
            ul_prev_nu = nullptr;
          }

          ul_prev_nu = build_underline(cu,
                                       r_nubase,
                                       &rect,
                                       cu.ulpos - 0.05f,
                                       ct->rotate,
                                       i,
                                       info->mat_nr,
                                       font_size,
                                       ul_prev_nu);
          ul_prev_i = ul_prev_nu ? i : -1;
        }
      }
      ct++;
    }
  }

  /* Scale the text to fit. */
  bld_vfont_fit(
      cu.overflow, cu.fsize, cu.linedist, boxes, size_t(cu.totbox), &layout, &iter_data.fit);

  if (cursor_params) {
    const float2 &cursor_location = cursor_params->cursor_location;
    /* Erasing all text could give `slen = 0`. */
    if (slen == 0) {
      cursor_params->r_string_offset = -1;
    }
    else if (cu.textoncurve != nullptr) {
      cursor_params->r_string_offset = bld_vfont_closest_char(
          blood_chars, chars_num, font_size, cursor_location.x, cursor_location.y);
    }
    else {
      /* The cursor isn't placed between combining characters, these have a negative width. */
      Array<float> widths(slen + 1);
      for (const int64_t char_index : widths.index_range()) {
        info = &custrinfo[char_index];
        const bool is_smallcaps = chartransdata[char_index].is_smallcaps;
        const char32_t charcode = vfont_char_apply_smallcaps(mem[char_index], is_smallcaps);
        vfont_info_context_update(&vfinfo_ctx, cu, info);
        che = vfont_char_find_or_placeholder(vfinfo_ctx.vfd, charcode, che_placeholder);
        const float charwidth = vfont_char_width(cu, che, is_smallcaps);
        widths[char_index] = vfont_char_is_combining(charcode, charwidth) ? -1.0f : charwidth;
      }
      cursor_params->r_string_offset = bld_vfont_char_at(blood_chars,
                                                         chars_num,
                                                         widths.data(),
                                                         chars_num,
                                                         tb_bounds.data(),
                                                         size_t(tb_bounds.size()),
                                                         font_size,
                                                         cu.linedist,
                                                         cursor_location.x,
                                                         cursor_location.y);
    }
  }

  /* Scale to fit only works for single text box layouts. */
  if (ELEM(iter_data.fit.status, VFONT_TO_CURVE_SCALE_ONCE, VFONT_TO_CURVE_BISECT)) {
    /* Always cleanup before going to the scale-to-fit repetition. */
    if (r_nubase != nullptr) {
      BKE_nurbList_free(r_nubase);
    }

    if (chartransdata != nullptr) {
      MEM_delete(chartransdata);
    }
    return true;
  }

  if (r_text) {
    *r_text = mem;
    *r_text_len = slen;
    *r_text_free = text_info.str_free;
  }

  if (chartransdata) {
    if (r_chartransdata) {
      *r_chartransdata = chartransdata;
    }
    else {
      MEM_delete(chartransdata);
    }
  }

  /* Store the effective scale, to use for the text-box lines. */
  if (ef != nullptr) {
    ef->font_size_eval = font_size;
  }
  if (r_font_size_eval) {
    *r_font_size_eval = font_size;
  }
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name VFont to Curve Public API
 *
 * Access to 3D text layout.
 * \{ */

bool BKE_vfont_to_curve_ex(Object *ob,
                           const Curve &cu,
                           const eEditFontMode mode,
                           ListBaseT<Nurb> *r_nubase,
                           const char32_t **r_text,
                           int *r_text_len,
                           bool *r_text_free,
                           CharTrans **r_chartransdata,
                           float *r_font_size_eval)
{
  VFontToCurveIter data(cu);

  VFontInputTextInfo text_info;
  if (!vfont_input_text_info_init(text_info, cu)) {
    return false;
  }

  do {
    data.ok &= vfont_to_curve(ob,
                              cu,
                              text_info,
                              mode,
                              data,
                              nullptr,
                              r_nubase,
                              r_text,
                              r_text_len,
                              r_text_free,
                              r_chartransdata,
                              r_font_size_eval);
  } while (data.ok && ELEM(data.fit.status, VFONT_TO_CURVE_SCALE_ONCE, VFONT_TO_CURVE_BISECT));

  if (r_text && data.ok) {
    /* Ownership is passed to the caller. */
    text_info.str_free = false;
  }
  vfont_input_text_info_free(text_info);

  return data.ok;
}

int BKE_vfont_cursor_to_text_index(Object *ob, const float2 &cursor_location)
{
  Curve &cu = *id_cast<Curve *>(ob->data);
  ListBaseT<Nurb> *r_nubase = &cu.nurb;

  /* TODO: iterating to calculate the scale can be avoided. */
  VFontToCurveIter data(cu);

  VFontCursor_Params cursor_params = {};
  cursor_params.cursor_location = cursor_location;
  cursor_params.r_string_offset = -1;

  VFontInputTextInfo text_info;
  if (!vfont_input_text_info_init(text_info, cu)) {
    return cursor_params.r_string_offset;
  }

  do {
    data.ok &= vfont_to_curve(ob,
                              cu,
                              text_info,
                              FO_CURS,
                              data,
                              &cursor_params,
                              r_nubase,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr);
  } while (data.ok && ELEM(data.fit.status, VFONT_TO_CURVE_SCALE_ONCE, VFONT_TO_CURVE_BISECT));

  vfont_input_text_info_free(text_info);

  return cursor_params.r_string_offset;
}

#undef FONT_TO_CURVE_SCALE_ITERATIONS

bool BKE_vfont_to_curve_nubase(Object *ob, const eEditFontMode mode, ListBaseT<Nurb> *r_nubase)
{
  BLI_assert(ob->type == OB_FONT);
  const Curve &cu = *id_cast<const Curve *>(ob->data);
  return BKE_vfont_to_curve_ex(
      ob, cu, mode, r_nubase, nullptr, nullptr, nullptr, nullptr, nullptr);
}

bool BKE_vfont_to_curve(Object *ob, const eEditFontMode mode)
{
  Curve &cu = *id_cast<Curve *>(ob->data);
  return BKE_vfont_to_curve_ex(
      ob, cu, mode, &cu.nurb, nullptr, nullptr, nullptr, nullptr, nullptr);
}

/** \} */

}  // namespace blender
