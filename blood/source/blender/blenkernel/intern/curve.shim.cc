/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve.blood`. */

#include <algorithm>
#include <cmath> /* floor */
#include <cstdlib>
#include <cstring>
#include <optional>

#include "MEM_guardedalloc.h"

#include "BLI_index_range.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base_safe.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_solvers.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"
#include "BLI_utildefines.hh"
#include "BLT_translation.hh"

/* Allow using deprecated functionality for .blend file I/O. */
#define DNA_DEPRECATED_ALLOW

#include "DNA_anim_types.h"
#include "DNA_curve_types.h"
#include "DNA_material_types.h"

/* For dereferencing pointers. */
#include "DNA_key_types.h"
#include "DNA_object_types.h"
#include "DNA_vfont_types.h"

#include "BKE_curve.hh"
#include "BKE_curveprofile.h"
#include "BKE_idtype.hh"
#include "BKE_key.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_object_types.hh"
#include "BKE_vfont.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "BLO_read_write.hh"

#include "blender_blood.h"

namespace blender {

/* globals */

/* local */
// static CLG_LogRef LOG = {"geom.curve"};

enum class NURBSValidationStatus {
  Valid,
  AtLeastTwoPointsRequired,
  MorePointsThanOrderRequired,
  MoreRowsForBezierRequired,
  MorePointsForBezierRequired
};

static void curve_init_data(ID *id)
{
  Curve *curve = id_cast<Curve *>(id);

  INIT_DEFAULT_STRUCT_AFTER(curve, id);
}

static void curve_copy_data(Main *bmain,
                            std::optional<Library *> owner_library,
                            ID *id_dst,
                            const ID *id_src,
                            const int flag)
{
  Curve *curve_dst = id_cast<Curve *>(id_dst);
  const Curve *curve_src = id_cast<const Curve *>(id_src);

  curve_dst->nurb.clear_no_delete();
  BKE_nurbList_duplicate(&(curve_dst->nurb), &(curve_src->nurb));

  curve_dst->mat = MEM_dupalloc(curve_src->mat);

  curve_dst->str = MEM_dupalloc(curve_src->str);
  curve_dst->strinfo = MEM_dupalloc(curve_src->strinfo);
  curve_dst->tb = MEM_dupalloc(curve_src->tb);
  curve_dst->batch_cache = nullptr;

  curve_dst->bevel_profile = BKE_curveprofile_copy(curve_src->bevel_profile);

  if (curve_src->key && (flag & LIB_ID_COPY_SHAPEKEY)) {
    BKE_id_copy_in_lib(bmain,
                       owner_library,
                       &curve_src->key->id,
                       &curve_dst->id,
                       reinterpret_cast<ID **>(&curve_dst->key),
                       flag);
    /* It has one user, but its owner reference (added in #id_copy_libmanagement_cb)
     * is the real owner, remove the reference here, see: #159691. */
    if ((flag & LIB_ID_CREATE_NO_USER_REFCOUNT) == 0) {
      id_us_min(&curve_dst->key->id);
    }
  }

  curve_dst->editnurb = nullptr;
  curve_dst->editfont = nullptr;
}

static void curve_free_data(ID *id)
{
  Curve *curve = id_cast<Curve *>(id);

  BKE_curve_batch_cache_free(curve);

  BKE_nurbList_free(&curve->nurb);

  if (!curve->edit_data_from_original) {
    BKE_curve_editfont_free(curve);

    BKE_curve_editNurb_free(curve);
  }

  BKE_curveprofile_free(curve->bevel_profile);

  MEM_SAFE_DELETE(curve->mat);
  MEM_SAFE_DELETE(curve->str);
  MEM_SAFE_DELETE(curve->strinfo);
  MEM_SAFE_DELETE(curve->tb);
}

static void curve_foreach_id(ID *id, LibraryForeachIDData *data)
{
  Curve *curve = reinterpret_cast<Curve *>(id);

  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->bevobj, IDWALK_CB_NOP);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->taperobj, IDWALK_CB_NOP);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->textoncurve, IDWALK_CB_NOP);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->key, IDWALK_CB_USER);
  for (int i = 0; i < curve->totcol; i++) {
    BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->mat[i], IDWALK_CB_USER);
  }
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->vfont, IDWALK_CB_USER);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->vfontb, IDWALK_CB_USER);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->vfonti, IDWALK_CB_USER);
  BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, curve->vfontbi, IDWALK_CB_USER);
}

static void curve_blend_write(BlendWriter *writer, ID *id, const void *id_address)
{
  Curve *cu = id_cast<Curve *>(id);

  /* Clean up, important in undo case to reduce false detection of changed datablocks. */
  cu->editnurb = nullptr;
  cu->editfont = nullptr;
  cu->batch_cache = nullptr;

  /* write LibData */
  writer->write_id_struct(id_address, cu);
  BKE_id_blend_write(writer, &cu->id);

  /* direct data */
  writer->write_pointer_array(cu->totcol, cu->mat);

  if (cu->ob_type == OB_FONT) {
    writer->write_string(cu->str);
    writer->write_struct_array(cu->len_char32 + 1, cu->strinfo);
    writer->write_struct_array(cu->totbox, cu->tb);
  }
  else {
    /* is also the order of reading */
    for (Nurb &nu : cu->nurb) {
      writer->write_struct(&nu);
    }
    for (Nurb &nu : cu->nurb) {
      if (nu.type == CU_BEZIER) {
        writer->write_struct_array(nu.pntsu, nu.bezt);
      }
      else {
        writer->write_struct_array(nu.pntsu * nu.pntsv, nu.bp);
        if (nu.knotsu) {
          writer->write_float_array(KNOTSU(&nu), nu.knotsu);
        }
        if (nu.knotsv) {
          writer->write_float_array(KNOTSV(&nu), nu.knotsv);
        }
      }
    }
  }

  if (cu->bevel_profile != nullptr) {
    BKE_curveprofile_blend_write(writer, cu->bevel_profile);
  }
}

static void curve_blend_read_data(BlendDataReader *reader, ID *id)
{
  Curve *cu = id_cast<Curve *>(id);

  BLO_read_string(reader, &cu->str);

  /* Old files don't have `cu->len_char32` set. */
  if ((cu->len_char32 == 0) && (cu->str != nullptr) && (cu->str[0] != '\0')) {
    size_t len_bytes;
    size_t len_char32 = BLI_strlen_utf8_ex(cu->str, &len_bytes);
    cu->len_char32 = len_char32;
  }
  /* Protect against integer overflow vulnerability. */
  CLAMP(cu->len_char32, 0, INT_MAX - 4);

  BLO_read_pointer_array_and_validate_size(reader, &cu->mat, &cu->totcol);

  if (!BLO_read_array(reader, &cu->strinfo, cu->len_char32 + 1)) {
    cu->len_char32 = 0;
  }
  BLO_read_array_and_validate_size(reader, &cu->tb, &cu->totbox);

  /* WARNING: for old files `cu->ob_type` won't be initialized,
   * versioning detects fonts based on `cu->vfont` (which won't have run yet)
   * so do the same here. */
  const bool is_font = cu->ob_type ? (cu->ob_type == OB_FONT) : (cu->vfont != nullptr);

  if (is_font == false) {
    BLO_read_struct_list(reader, Nurb, &(cu->nurb));
  }
  else {
    cu->nurb.first_ = cu->nurb.last_ = nullptr;

    if (cu->str == nullptr) [[unlikely]] {
      cu->len_char32 = 0;
      cu->str = MEM_new_array_zeroed<char>(cu->len_char32 + 1, "str new");
    }
    if (cu->strinfo == nullptr) [[unlikely]] {
      cu->strinfo = MEM_new_array<CharInfo>(cu->len_char32 + 1, "strinfo new");
    }

    TextBox *tb = MEM_new_array<TextBox>(MAXTEXTBOX, "TextBoxread");
    if (cu->tb) {
      memcpy(tb, cu->tb, cu->totbox * sizeof(TextBox));
      MEM_delete(cu->tb);
      cu->tb = tb;
    }
    else {
      cu->totbox = 1;
      cu->actbox = 1;
      cu->tb = tb;
      cu->tb[0].w = cu->linewidth;
    }
    if (cu->wordspace == 0.0f) {
      cu->wordspace = 1.0f;
    }
  }

  cu->editnurb = nullptr;
  cu->editfont = nullptr;
  cu->batch_cache = nullptr;

  for (Nurb &nu : cu->nurb) {
    /* Only read the arrays that were written, so we don't get errors due
     * to mismatched size. Checking nu.type to find the right arrays to read
     * here is tricky as it is affected by versioning. */
    bool ok = true;
    if (nu.bezt) {
      ok &= BLO_read_array(reader, &nu.bezt, nu.pntsu);
    }
    if (nu.bp) {
      ok &= BLO_read_array(reader, &nu.bp, nu.pntsu, nu.pntsv);
    }
    if (nu.knotsu) {
      ok &= BLO_read_array(reader, &nu.knotsu, KNOTSU(&nu));
    }
    if (nu.knotsv) {
      ok &= BLO_read_array(reader, &nu.knotsv, KNOTSV(&nu));
    }
    if (!ok) {
      nu.pntsu = 0;
      nu.pntsv = 0;
    }
    if (is_font == false) {
      nu.charidx = 0;
    }
  }
  cu->texspace_flag &= ~CU_TEXSPACE_FLAG_AUTO_EVALUATED;

  BLO_read_struct(reader, CurveProfile, &cu->bevel_profile);
  if (cu->bevel_profile != nullptr) {
    BKE_curveprofile_blend_read(reader, cu->bevel_profile);
  }
}

IDTypeInfo IDType_ID_CU_LEGACY = {
    .id_code = Curve::id_type,
    .id_filter = FILTER_ID_CU_LEGACY,
    .dependencies_id_types = FILTER_ID_OB | FILTER_ID_MA | FILTER_ID_VF | FILTER_ID_KE,
    .main_listbase_index = INDEX_ID_CU_LEGACY,
    .struct_size = sizeof(Curve),
    .name = "Curve",
    .name_plural = N_("curves"),
    .translation_context = BLT_I18NCONTEXT_ID_CURVE_LEGACY,
    .flags = IDTYPE_FLAGS_APPEND_IS_REUSABLE,
    .asset_type_info = nullptr,

    .init_data = curve_init_data,
    .copy_data = curve_copy_data,
    .free_data = curve_free_data,
    .sanitize_data = nullptr,
    .make_local = nullptr,
    .foreach_id = curve_foreach_id,
    .foreach_cache = nullptr,
    .foreach_path = nullptr,
    .foreach_working_space_color = nullptr,
    .foreach_asset_weak_reference = nullptr,
    .owner_pointer_get = nullptr,
    .foreach_embedded_id = nullptr,

    .blend_write = curve_blend_write,
    .blend_read_data = curve_blend_read_data,
    .blend_read_after_liblink = nullptr,

    .blend_read_undo_preserve = nullptr,

    .lib_override_apply_post = nullptr,
};

void BKE_curve_editfont_free(Curve *cu)
{
  if (cu->editfont) {
    EditFont *ef = cu->editfont;

    if (ef->textbuf) {
      MEM_delete(ef->textbuf);
    }
    if (ef->textbufinfo) {
      MEM_delete(ef->textbufinfo);
    }
    if (ef->selboxes) {
      MEM_delete(ef->selboxes);
    }

    MEM_delete(ef);
    cu->editfont = nullptr;
  }
}

static void curve_editNurb_keyIndex_cv_free_cb(CVKeyIndex *index)
{
  MEM_delete(index);
}

void BKE_curve_editNurb_keyIndex_delCV(CVKeyIndexMap *keyindex, const void *cv)
{
  BLI_assert(keyindex != nullptr);
  if (CVKeyIndex *index = keyindex->pop_default(cv, nullptr)) {
    curve_editNurb_keyIndex_cv_free_cb(index);
  }
}

void BKE_curve_editNurb_keyIndex_free(CVKeyIndexMap **keyindex)
{
  if (!(*keyindex)) {
    return;
  }
  for (CVKeyIndex *index : (*keyindex)->values()) {
    curve_editNurb_keyIndex_cv_free_cb(index);
  }
  MEM_delete(*keyindex);
  *keyindex = nullptr;
}

void BKE_curve_editNurb_free(Curve *cu)
{
  if (cu->editnurb) {
    BKE_nurbList_free(&cu->editnurb->nurbs);
    BKE_curve_editNurb_keyIndex_free(&cu->editnurb->keyindex);
    MEM_delete(cu->editnurb);
    cu->editnurb = nullptr;
  }
}

void BKE_curve_init(Curve *cu, const ObjectType curve_type)
{
  curve_init_data(&cu->id);

  cu->ob_type = curve_type;

  if (cu->ob_type == OB_FONT) {
    cu->flag |= CU_FRONT | CU_BACK;
    cu->fill_solver = CU_FILL_SOLVER_CDT;
    cu->fill_rule = CU_FILL_RULE_NONZERO;
    cu->vfont = cu->vfontb = cu->vfonti = cu->vfontbi = BKE_vfont_builtin_ensure();
    cu->vfont->id.us += 4;

    const char *str = DATA_("Text");
    size_t len_bytes;
    size_t len_char32 = BLI_strlen_utf8_ex(str, &len_bytes);

    cu->str = MEM_new_array_uninitialized<char>(len_bytes + 1, "str");
    memcpy(cu->str, str, len_bytes + 1);
    BLI_assert(cu->str[len_bytes] == '\0');

    cu->len = len_bytes;
    cu->len_char32 = cu->pos = len_char32;

    cu->strinfo = MEM_new_array<CharInfo>(len_char32 + 1, "strinfo new");

    cu->totbox = cu->actbox = 1;
    cu->tb = MEM_new_array<TextBox>(MAXTEXTBOX, "textbox");
    cu->tb[0].w = cu->tb[0].h = 0.0;
  }
  else if (cu->ob_type == OB_SURF) {
    cu->flag |= CU_3D;
    cu->resolu = 4;
    cu->resolv = 4;
  }
  cu->bevel_profile = nullptr;
  /* Initialize the offset to 1.0, to compensate for it being set to -1.0
   * in the property getter. */
  cu->offset = 1.0f;
}

Curve *BKE_curve_add(Main *bmain, const char *name, ObjectType type)
{
  Curve *cu;

  /* We cannot use #BKE_id_new here as we need some custom initialization code. */
  cu = static_cast<Curve *>(BKE_libblock_alloc(bmain, ID_CU_LEGACY, name, 0));

  BKE_curve_init(cu, type);

  return cu;
}

ListBaseT<Nurb> *BKE_curve_editNurbs_get(Curve *cu)
{
  if (cu->editnurb) {
    return &cu->editnurb->nurbs;
  }

  return nullptr;
}

const ListBaseT<Nurb> *BKE_curve_editNurbs_get_for_read(const Curve *cu)
{
  if (cu->editnurb) {
    return &cu->editnurb->nurbs;
  }

  return nullptr;
}

void BKE_curve_dimension_update(Curve *cu)
{
  ListBaseT<Nurb> *nurbs = BKE_curve_nurbs_get(cu);
  bool is_2d = CU_IS_2D(cu);

  for (Nurb &nu : *nurbs) {
    if (is_2d) {
      BKE_nurb_project_2d(&nu);
    }

    /* since the handles are moved they need to be auto-located again */
    if (nu.type == CU_BEZIER) {
      BKE_nurb_handles_calc(&nu);
    }
  }
}

void BKE_curve_type_test(Object *ob, const bool dimension_update)
{
  Curve *cu = id_cast<Curve *>(ob->data);
  ob->type = cu->ob_type;

  if (dimension_update) {
    if (ob->type == OB_CURVES_LEGACY) {
      if (CU_IS_2D(cu)) {
        BKE_curve_dimension_update(cu);
      }
    }
  }
}

void BKE_curve_texspace_calc(Curve *cu)
{
  if (cu->texspace_flag & CU_TEXSPACE_FLAG_AUTO) {
    std::optional<Bounds<float3>> bounds = BKE_curve_minmax(cu, true);
    if (!bounds) {
      bounds = Bounds<float3>{float3(-FLT_MAX), -float3(FLT_MAX)};
    }

    float texspace_location[3], texspace_size[3];
    mid_v3_v3v3(texspace_location, bounds->min, bounds->max);

    texspace_size[0] = (bounds->max[0] - bounds->min[0]) / 2.0f;
    texspace_size[1] = (bounds->max[1] - bounds->min[1]) / 2.0f;
    texspace_size[2] = (bounds->max[2] - bounds->min[2]) / 2.0f;

    for (int a = 0; a < 3; a++) {
      if (texspace_size[a] == 0.0f) {
        texspace_size[a] = 1.0f;
      }
      else if (texspace_size[a] > 0.0f && texspace_size[a] < 0.00001f) {
        texspace_size[a] = 0.00001f;
      }
      else if (texspace_size[a] < 0.0f && texspace_size[a] > -0.00001f) {
        texspace_size[a] = -0.00001f;
      }
    }

    copy_v3_v3(cu->texspace_location, texspace_location);
    copy_v3_v3(cu->texspace_size, texspace_size);

    cu->texspace_flag |= CU_TEXSPACE_FLAG_AUTO_EVALUATED;
  }
}

void BKE_curve_texspace_ensure(Curve *cu)
{
  if ((cu->texspace_flag & CU_TEXSPACE_FLAG_AUTO) &&
      (cu->texspace_flag & CU_TEXSPACE_FLAG_AUTO_EVALUATED) == 0)
  {
    BKE_curve_texspace_calc(cu);
  }
}

bool BKE_nurbList_index_get_co(ListBaseT<Nurb> *nurb, const int index, float r_co[3])
{
  int tot = 0;

  for (Nurb &nu : *nurb) {
    int tot_nu;
    if (nu.type == CU_BEZIER) {
      tot_nu = nu.pntsu;
      if (index - tot < tot_nu) {
        copy_v3_v3(r_co, nu.bezt[index - tot].vec[1]);
        return true;
      }
    }
    else {
      tot_nu = nu.pntsu * nu.pntsv;
      if (index - tot < tot_nu) {
        copy_v3_v3(r_co, nu.bp[index - tot].vec);
        return true;
      }
    }
    tot += tot_nu;
  }

  return false;
}

int BKE_nurbList_verts_count(const ListBaseT<Nurb> *nurb)
{
  int tot = 0;

  for (const Nurb &nu : *nurb) {
    if (nu.bezt) {
      tot += 3 * nu.pntsu;
    }
    else if (nu.bp) {
      tot += nu.pntsu * nu.pntsv;
    }
  }

  return tot;
}

int BKE_nurbList_verts_count_without_handles(const ListBaseT<Nurb> *nurb)
{
  int tot = 0;

  for (Nurb &nu : *nurb) {
    if (nu.bezt) {
      tot += nu.pntsu;
    }
    else if (nu.bp) {
      tot += nu.pntsu * nu.pntsv;
    }
  }

  return tot;
}

/* **************** NURBS ROUTINES ******************** */

void BKE_nurb_free(Nurb *nu)
{
  if (nu == nullptr) {
    return;
  }

  if (nu->bezt) {
    MEM_delete(nu->bezt);
  }
  nu->bezt = nullptr;
  if (nu->bp) {
    MEM_delete(nu->bp);
  }
  nu->bp = nullptr;
  if (nu->knotsu) {
    MEM_delete(nu->knotsu);
  }
  nu->knotsu = nullptr;
  if (nu->knotsv) {
    MEM_delete(nu->knotsv);
  }
  nu->knotsv = nullptr;

  MEM_delete(nu);
}

void BKE_nurbList_free(ListBaseT<Nurb> *lb)
{
  if (lb == nullptr) {
    return;
  }

  for (Nurb &nu : lb->items_mutable()) {
    BKE_nurb_free(&nu);
  }
  lb->clear_no_delete();
}

Nurb *BKE_nurb_duplicate(const Nurb *nu)
{
  Nurb *newnu;
  int len;

  newnu = MEM_new<Nurb>("duplicateNurb");
  if (newnu == nullptr) {
    return nullptr;
  }
  *newnu = dna::shallow_copy(*nu);

  if (nu->bezt) {
    newnu->bezt = MEM_new_array_uninitialized<BezTriple>(size_t(nu->pntsu), "duplicateNurb2");
    memcpy(newnu->bezt, nu->bezt, nu->pntsu * sizeof(BezTriple));
  }
  else {
    len = nu->pntsu * nu->pntsv;
    newnu->bp = MEM_new_array_uninitialized<BPoint>(size_t(len), "duplicateNurb3");
    memcpy(newnu->bp, nu->bp, len * sizeof(BPoint));

    newnu->knotsu = newnu->knotsv = nullptr;

    if (nu->knotsu) {
      len = KNOTSU(nu);
      if (len) {
        newnu->knotsu = MEM_new_array_uninitialized<float>(size_t(len), "duplicateNurb4");
        memcpy(newnu->knotsu, nu->knotsu, sizeof(float) * len);
      }
    }
    if (nu->pntsv > 1 && nu->knotsv) {
      len = KNOTSV(nu);
      if (len) {
        newnu->knotsv = MEM_new_array_uninitialized<float>(size_t(len), "duplicateNurb5");
        memcpy(newnu->knotsv, nu->knotsv, sizeof(float) * len);
      }
    }
  }
  return newnu;
}

Nurb *BKE_nurb_copy(Nurb *src, int pntsu, int pntsv)
{
  Nurb *newnu = MEM_new<Nurb>("copyNurb");
  *newnu = dna::shallow_copy(*src);

  if (pntsu == 1) {
    std::swap(pntsu, pntsv);
  }
  newnu->pntsu = pntsu;
  newnu->pntsv = pntsv;

  /* caller can manually handle these arrays */
  newnu->knotsu = nullptr;
  newnu->knotsv = nullptr;

  if (src->bezt) {
    newnu->bezt = MEM_new_array_uninitialized<BezTriple>(size_t(pntsu) * size_t(pntsv),
                                                         "copyNurb2");
  }
  else {
    newnu->bp = MEM_new_array_uninitialized<BPoint>(size_t(pntsu) * size_t(pntsv), "copyNurb3");
  }

  return newnu;
}

void BKE_nurbList_duplicate(ListBaseT<Nurb> *lb1, const ListBaseT<Nurb> *lb2)
{
  BKE_nurbList_free(lb1);

  for (const Nurb &nu : *lb2) {
    Nurb *nurb_new = BKE_nurb_duplicate(&nu);
    BLI_addtail(lb1, nurb_new);
  }
}

void BKE_nurb_project_2d(Nurb *nu)
{
  BezTriple *bezt;
  BPoint *bp;
  int a;

  if (nu->type == CU_BEZIER) {
    a = nu->pntsu;
    bezt = nu->bezt;
    while (a--) {
      bezt->vec[0][2] = 0.0;
      bezt->vec[1][2] = 0.0;
      bezt->vec[2][2] = 0.0;
      bezt++;
    }
  }
  else {
    a = nu->pntsu * nu->pntsv;
    bp = nu->bp;
    while (a--) {
      bp->vec[2] = 0.0;
      bp++;
    }
  }
}

static void calc_nurb_minmax(const Nurb *nu, bool use_radius, float min[3], float max[3])
{
  BezTriple *bezt;
  BPoint *bp;
  int a;
  float point[3];

  if (nu->type == CU_BEZIER) {
    a = nu->pntsu;
    bezt = nu->bezt;
    while (a--) {
      if (use_radius) {
        float radius_vector[3];
        radius_vector[0] = radius_vector[1] = radius_vector[2] = bezt->radius;

        add_v3_v3v3(point, bezt->vec[1], radius_vector);
        minmax_v3v3_v3(min, max, point);

        sub_v3_v3v3(point, bezt->vec[1], radius_vector);
        minmax_v3v3_v3(min, max, point);
      }
      else {
        minmax_v3v3_v3(min, max, bezt->vec[1]);
      }
      minmax_v3v3_v3(min, max, bezt->vec[0]);
      minmax_v3v3_v3(min, max, bezt->vec[2]);
      bezt++;
    }
  }
  else {
    a = nu->pntsu * nu->pntsv;
    bp = nu->bp;
    while (a--) {
      if (nu->pntsv == 1 && use_radius) {
        float radius_vector[3];
        radius_vector[0] = radius_vector[1] = radius_vector[2] = bp->radius;

        add_v3_v3v3(point, bp->vec, radius_vector);
        minmax_v3v3_v3(min, max, point);

        sub_v3_v3v3(point, bp->vec, radius_vector);
        minmax_v3v3_v3(min, max, point);
      }
      else {
        /* Surfaces doesn't use bevel, so no need to take radius into account. */
        minmax_v3v3_v3(min, max, bp->vec);
      }
      bp++;
    }
  }
}

float BKE_nurb_calc_length(const Nurb *nu, int resolution)
{
  BezTriple *bezt, *prevbezt;
  BPoint *bp, *prevbp;
  int a, b;
  float length = 0.0f;
  int resolu = resolution ? resolution : nu->resolu;
  int pntsu = nu->pntsu;
  float *points, *pntsit, *prevpntsit;

  if (nu->type == CU_POLY) {
    a = nu->pntsu - 1;
    bp = nu->bp;
    if (nu->flagu & CU_NURB_CYCLIC) {
      a++;
      prevbp = nu->bp + (nu->pntsu - 1);
    }
    else {
      prevbp = bp;
      bp++;
    }

    while (a--) {
      length += len_v3v3(prevbp->vec, bp->vec);
      prevbp = bp;
      bp++;
    }
  }
  else if (nu->type == CU_BEZIER) {
    points = MEM_new_array_uninitialized<float>(3 * (size_t(resolu) + 1), "getLength_bezier");
    a = nu->pntsu - 1;
    bezt = nu->bezt;
    if (nu->flagu & CU_NURB_CYCLIC) {
      a++;
      prevbezt = nu->bezt + (nu->pntsu - 1);
    }
    else {
      prevbezt = bezt;
      bezt++;
    }

    while (a--) {
      if (prevbezt->h2 == HD_VECT && bezt->h1 == HD_VECT) {
        length += len_v3v3(prevbezt->vec[1], bezt->vec[1]);
      }
      else {
        for (int j = 0; j < 3; j++) {
          BKE_curve_forward_diff_bezier(prevbezt->vec[1][j],
                                        prevbezt->vec[2][j],
                                        bezt->vec[0][j],
                                        bezt->vec[1][j],
                                        points + j,
                                        resolu,
                                        sizeof(float[3]));
        }

        prevpntsit = pntsit = points;
        b = resolu;
        while (b--) {
          pntsit += 3;
          length += len_v3v3(prevpntsit, pntsit);
          prevpntsit = pntsit;
        }
      }
      prevbezt = bezt;
      bezt++;
    }

    MEM_delete(points);
  }
  else if (nu->type == CU_NURBS) {
    if (nu->pntsv == 1) {
      /* important to zero for BKE_nurb_makeCurve. */
      points = MEM_new_array_zeroed<float>(3 * size_t(pntsu) * size_t(resolu), "getLength_nurbs");

      BKE_nurb_makeCurve(nu, points, nullptr, nullptr, nullptr, resolu, sizeof(float[3]));

      if (nu->flagu & CU_NURB_CYCLIC) {
        b = pntsu * resolu + 1;
        prevpntsit = points + 3 * (pntsu * resolu - 1);
        pntsit = points;
      }
      else {
        b = (pntsu - 1) * resolu;
        prevpntsit = points;
        pntsit = points + 3;
      }

      while (--b > 0) {
        length += len_v3v3(prevpntsit, pntsit);
        prevpntsit = pntsit;
        pntsit += 3;
      }

      MEM_delete(points);
    }
  }

  return length;
}

void BKE_nurb_points_add(Nurb *nu, int number)
{
  BPoint *points = MEM_new_array_uninitialized<BPoint>(nu->pntsu + number, __func__);
  std::copy_n(nu->bp, nu->pntsu, points);
  std::fill_n(points + nu->pntsu, number, BPoint{});
  MEM_delete(nu->bp);
  nu->bp = points;

  BPoint *bp;
  int i;
  for (i = 0, bp = &nu->bp[nu->pntsu]; i < number; i++, bp++) {
    bp->radius = 1.0f;
  }

  nu->pntsu += number;
}

void BKE_nurb_bezierPoints_add(Nurb *nu, int number)
{
  BezTriple *bezt;
  int i;

  BezTriple *points = MEM_new_array_uninitialized<BezTriple>(nu->pntsu + number, __func__);
  std::copy_n(nu->bezt, nu->pntsu, points);
  std::fill_n(points + nu->pntsu, number, BezTriple{});
  MEM_delete(nu->bezt);
  nu->bezt = points;

  for (i = 0, bezt = &nu->bezt[nu->pntsu]; i < number; i++, bezt++) {
    bezt->radius = 1.0f;
  }

  nu->pntsu += number;
}

int BKE_nurb_index_from_uv(Nurb *nu, int u, int v)
{
  const int totu = nu->pntsu;
  const int totv = nu->pntsv;

  if (nu->flagu & CU_NURB_CYCLIC) {
    u = mod_i(u, totu);
  }
  else if (u < 0 || u >= totu) {
    return -1;
  }

  if (nu->flagv & CU_NURB_CYCLIC) {
    v = mod_i(v, totv);
  }
  else if (v < 0 || v >= totv) {
    return -1;
  }

  return (v * totu) + u;
}

void BKE_nurb_index_to_uv(Nurb *nu, int index, int *r_u, int *r_v)
{
  const int totu = nu->pntsu;
  const int totv = nu->pntsv;
  BLI_assert(index >= 0 && index < (nu->pntsu * nu->pntsv));
  *r_u = (index % totu);
  *r_v = (index / totu) % totv;
}

BezTriple *BKE_nurb_bezt_get_next(Nurb *nu, BezTriple *bezt)
{
  BezTriple *bezt_next;

  BLI_assert(ARRAY_HAS_ITEM(bezt, nu->bezt, nu->pntsu));

  if (bezt == &nu->bezt[nu->pntsu - 1]) {
    if (nu->flagu & CU_NURB_CYCLIC) {
      bezt_next = nu->bezt;
    }
    else {
      bezt_next = nullptr;
    }
  }
  else {
    bezt_next = bezt + 1;
  }

  return bezt_next;
}

BPoint *BKE_nurb_bpoint_get_next(Nurb *nu, BPoint *bp)
{
  BPoint *bp_next;

  BLI_assert(ARRAY_HAS_ITEM(bp, nu->bp, nu->pntsu));

  if (bp == &nu->bp[nu->pntsu - 1]) {
    if (nu->flagu & CU_NURB_CYCLIC) {
      bp_next = nu->bp;
    }
    else {
      bp_next = nullptr;
    }
  }
  else {
    bp_next = bp + 1;
  }

  return bp_next;
}

BezTriple *BKE_nurb_bezt_get_prev(Nurb *nu, BezTriple *bezt)
{
  BezTriple *bezt_prev;

  BLI_assert(ARRAY_HAS_ITEM(bezt, nu->bezt, nu->pntsu));
  BLI_assert(nu->pntsv <= 1);

  if (bezt == nu->bezt) {
    if (nu->flagu & CU_NURB_CYCLIC) {
      bezt_prev = &nu->bezt[nu->pntsu - 1];
    }
    else {
      bezt_prev = nullptr;
    }
  }
  else {
    bezt_prev = bezt - 1;
  }

  return bezt_prev;
}

BPoint *BKE_nurb_bpoint_get_prev(Nurb *nu, BPoint *bp)
{
  BPoint *bp_prev;

  BLI_assert(ARRAY_HAS_ITEM(bp, nu->bp, nu->pntsu));
  BLI_assert(nu->pntsv == 1);

  if (bp == nu->bp) {
    if (nu->flagu & CU_NURB_CYCLIC) {
      bp_prev = &nu->bp[nu->pntsu - 1];
    }
    else {
      bp_prev = nullptr;
    }
  }
  else {
    bp_prev = bp - 1;
  }

  return bp_prev;
}

void BKE_nurb_bezt_calc_normal(Nurb * /*nu*/, BezTriple *bezt, float r_normal[3])
{
  /* calculate the axis matrix from the spline */
  float dir_prev[3], dir_next[3];

  sub_v3_v3v3(dir_prev, bezt->vec[0], bezt->vec[1]);
  sub_v3_v3v3(dir_next, bezt->vec[1], bezt->vec[2]);

  normalize_v3(dir_prev);
  normalize_v3(dir_next);

  add_v3_v3v3(r_normal, dir_prev, dir_next);
  normalize_v3(r_normal);
}

void BKE_nurb_bezt_calc_plane(Nurb *nu, BezTriple *bezt, float r_plane[3])
{
  float dir_prev[3], dir_next[3];

  sub_v3_v3v3(dir_prev, bezt->vec[0], bezt->vec[1]);
  sub_v3_v3v3(dir_next, bezt->vec[1], bezt->vec[2]);

  normalize_v3(dir_prev);
  normalize_v3(dir_next);

  cross_v3_v3v3(r_plane, dir_prev, dir_next);
  if (normalize_v3(r_plane) < FLT_EPSILON) {
    BezTriple *bezt_prev = BKE_nurb_bezt_get_prev(nu, bezt);
    BezTriple *bezt_next = BKE_nurb_bezt_get_next(nu, bezt);

    if (bezt_prev) {
      sub_v3_v3v3(dir_prev, bezt_prev->vec[1], bezt->vec[1]);
      normalize_v3(dir_prev);
    }
    if (bezt_next) {
      sub_v3_v3v3(dir_next, bezt->vec[1], bezt_next->vec[1]);
      normalize_v3(dir_next);
    }
    cross_v3_v3v3(r_plane, dir_prev, dir_next);
  }

  /* matches with bones more closely */
  {
    float dir_mid[3], tvec[3];
    add_v3_v3v3(dir_mid, dir_prev, dir_next);
    cross_v3_v3v3(tvec, r_plane, dir_mid);
    copy_v3_v3(r_plane, tvec);
  }

  normalize_v3(r_plane);
}

void BKE_nurb_bpoint_calc_normal(Nurb *nu, BPoint *bp, float r_normal[3])
{
  BPoint *bp_prev = BKE_nurb_bpoint_get_prev(nu, bp);
  BPoint *bp_next = BKE_nurb_bpoint_get_next(nu, bp);

  zero_v3(r_normal);

  if (bp_prev) {
    float dir_prev[3];
    sub_v3_v3v3(dir_prev, bp_prev->vec, bp->vec);
    normalize_v3(dir_prev);
    add_v3_v3(r_normal, dir_prev);
  }
  if (bp_next) {
    float dir_next[3];
    sub_v3_v3v3(dir_next, bp->vec, bp_next->vec);
    normalize_v3(dir_next);
    add_v3_v3(r_normal, dir_next);
  }

  normalize_v3(r_normal);
}

void BKE_nurb_bpoint_calc_plane(Nurb *nu, BPoint *bp, float r_plane[3])
{
  BPoint *bp_prev = BKE_nurb_bpoint_get_prev(nu, bp);
  BPoint *bp_next = BKE_nurb_bpoint_get_next(nu, bp);

  float dir_prev[3] = {0.0f}, dir_next[3] = {0.0f};

  if (bp_prev) {
    sub_v3_v3v3(dir_prev, bp_prev->vec, bp->vec);
    normalize_v3(dir_prev);
  }
  if (bp_next) {
    sub_v3_v3v3(dir_next, bp->vec, bp_next->vec);
    normalize_v3(dir_next);
  }
  cross_v3_v3v3(r_plane, dir_prev, dir_next);

  /* matches with bones more closely */
  {
    float dir_mid[3], tvec[3];
    add_v3_v3v3(dir_mid, dir_prev, dir_next);
    cross_v3_v3v3(tvec, r_plane, dir_mid);
    copy_v3_v3(r_plane, tvec);
  }

  normalize_v3(r_plane);
}

/* ~~~~~~~~~~~~~~~~~~~~Non Uniform Rational B Spline calculations ~~~~~~~~~~~ */

static_assert(sizeof(blender_curve_CurvePoint) == sizeof(BPoint));
static_assert(offsetof(blender_curve_CurvePoint, radius) == offsetof(BPoint, radius));
static_assert(sizeof(blender_curve_CurveBezt) == sizeof(BezTriple));
static_assert(offsetof(blender_curve_CurveBezt, auto_handle_type) ==
              offsetof(BezTriple, auto_handle_type));
static_assert(sizeof(blender_curve_CurveBevPoint) == sizeof(BevPoint));
static_assert(offsetof(blender_curve_CurveBevPoint, dupe_tag) == offsetof(BevPoint, dupe_tag));

static const blender_curve_CurvePoint *to_blood(const BPoint *points)
{
  return reinterpret_cast<const blender_curve_CurvePoint *>(points);
}

static const blender_curve_CurveBezt *to_blood(const BezTriple *points)
{
  return reinterpret_cast<const blender_curve_CurveBezt *>(points);
}

static blender_curve_CurveBezt *to_blood(BezTriple *points)
{
  return reinterpret_cast<blender_curve_CurveBezt *>(points);
}

static blender_curve_CurveBevPoint *to_blood(BevPoint *points)
{
  return reinterpret_cast<blender_curve_CurveBevPoint *>(points);
}

static void makeknots(Nurb *nu, short uv)
{
  if (nu->type == CU_NURBS) {
    if (uv == 1) {
      if (nu->knotsu) {
        MEM_delete(nu->knotsu);
      }
      if (BKE_nurb_check_valid_u(nu)) {
        nu->knotsu = MEM_new_array_zeroed<float>(size_t(KNOTSU(nu)) + 1, "makeknots");
        bld_curve_knots(nu->knotsu, size_t(KNOTSU(nu)), nu->pntsu, nu->orderu, nu->flagu);
        nu->flagu &= ~CU_NURB_CUSTOM;
      }
      else {
        nu->knotsu = nullptr;
      }
    }
    else if (uv == 2) {
      if (nu->knotsv) {
        MEM_delete(nu->knotsv);
      }
      if (BKE_nurb_check_valid_v(nu)) {
        nu->knotsv = MEM_new_array_zeroed<float>(size_t(KNOTSV(nu)) + 1, "makeknots");
        bld_curve_knots(nu->knotsv, size_t(KNOTSV(nu)), nu->pntsv, nu->orderv, nu->flagv);
        nu->flagv &= ~CU_NURB_CUSTOM;
      }
      else {
        nu->knotsv = nullptr;
      }
    }
  }
}

void BKE_nurb_knot_alloc_u(Nurb *nu)
{
  nu->knotsu = MEM_new_array_zeroed<float>(KNOTSU(nu) + 1, __func__);
}

void BKE_nurb_knot_calc_u(Nurb *nu)
{
  makeknots(nu, 1);
}

void BKE_nurb_knot_calc_v(Nurb *nu)
{
  makeknots(nu, 2);
}

static blender_curve_CurveNurbsAxis nurbs_axis(const int points_num,
                                               const short order,
                                               const int flag,
                                               const int samples_num)
{
  blender_curve_CurveNurbsAxis axis = {};
  axis.points_num = points_num;
  axis.order = order;
  axis.is_cyclic = (flag & CU_NURB_CYCLIC) != 0;
  axis.samples_num = samples_num;
  return axis;
}

void BKE_nurb_makeFaces(const Nurb *nu, float *coord_array, int rowstride, int resolu, int resolv)
{
  const int totu = nu->pntsu * resolu, totv = nu->pntsv * resolv;

  if (nu->knotsu == nullptr || nu->knotsv == nullptr) {
    return;
  }
  if (nu->orderu > nu->pntsu) {
    return;
  }
  if (nu->orderv > nu->pntsv) {
    return;
  }
  if (coord_array == nullptr) {
    return;
  }

  const int len = totu * totv;
  if (len == 0) {
    return;
  }

  Array<float3> coords(len);
  const blender_curve_CurveNurbsAxis u = nurbs_axis(nu->pntsu, nu->orderu, nu->flagu, totu);
  const blender_curve_CurveNurbsAxis v = nurbs_axis(nu->pntsv, nu->orderv, nu->flagv, totv);
  bld_curve_nurbs_surface(to_blood(nu->bp),
                          size_t(nu->pntsu) * size_t(nu->pntsv),
                          &u,
                          &v,
                          nu->knotsu,
                          size_t(KNOTSU(nu)),
                          nu->knotsv,
                          size_t(KNOTSV(nu)),
                          reinterpret_cast<blender_geom_V3 *>(coords.data()),
                          size_t(coords.size()));

  const size_t row_size = sizeof(float3) * size_t(totv);
  for (int row = 0; row < totu; row++) {
    memcpy(POINTER_OFFSET(coord_array, size_t(row) * (rowstride ? size_t(rowstride) : row_size)),
           &coords[row * totv],
           row_size);
  }
}

void BKE_nurb_makeCurve(const Nurb *nu,
                        float *coord_array,
                        float *tilt_array,
                        float *radius_array,
                        float *weight_array,
                        int resolu,
                        int stride)
{
  if (nu->knotsu == nullptr) {
    return;
  }
  if (nu->orderu > nu->pntsu) {
    return;
  }
  if (coord_array == nullptr) {
    return;
  }

  const int len = resolu * SEGMENTSU(nu);
  if (nu->pntsu == 0 || len == 0) {
    return;
  }

  Array<blender_curve_CurveSample> samples(len, blender_curve_CurveSample{});
  const blender_curve_CurveNurbsAxis axis = nurbs_axis(nu->pntsu, nu->orderu, nu->flagu, len);
  bld_curve_nurbs(to_blood(nu->bp),
                  size_t(nu->pntsu),
                  &axis,
                  nu->knotsu,
                  size_t(KNOTSU(nu)),
                  samples.data(),
                  size_t(len));

  for (const int i : samples.index_range()) {
    const blender_curve_CurveSample &sample = samples[i];
    const size_t offset = size_t(i) * size_t(stride);
    memcpy(POINTER_OFFSET(coord_array, offset), &sample.co, sizeof(float3));
    if (tilt_array) {
      *static_cast<float *> POINTER_OFFSET(tilt_array, offset) += sample.tilt;
    }
    if (radius_array) {
      *static_cast<float *> POINTER_OFFSET(radius_array, offset) += sample.radius;
    }
    if (weight_array) {
      *static_cast<float *> POINTER_OFFSET(weight_array, offset) += sample.weight;
    }
  }
}

uint BKE_curve_calc_coords_axis_len(const uint bezt_array_len,
                                    const uint resolu,
                                    const bool is_cyclic,
                                    const bool use_cyclic_duplicate_endpoint)
{
  const uint segments = bezt_array_len - (is_cyclic ? 0 : 1);
  const uint points_len = (segments * resolu) + (is_cyclic ? (use_cyclic_duplicate_endpoint) : 1);
  return points_len;
}

void BKE_curve_calc_coords_axis(const BezTriple *bezt_array,
                                const uint bezt_array_len,
                                const uint resolu,
                                const bool is_cyclic,
                                const bool use_cyclic_duplicate_endpoint,
                                /* Array parameters. */
                                const uint axis,
                                const uint stride,
                                float *r_points)
{
  const uint points_len = BKE_curve_calc_coords_axis_len(
      bezt_array_len, resolu, is_cyclic, use_cyclic_duplicate_endpoint);
  float *r_points_offset = r_points;

  const uint resolu_stride = resolu * stride;
  const uint bezt_array_last = bezt_array_len - 1;

  for (uint i = 0; i < bezt_array_last; i++) {
    const BezTriple *bezt_curr = &bezt_array[i];
    const BezTriple *bezt_next = &bezt_array[i + 1];
    BKE_curve_forward_diff_bezier(bezt_curr->vec[1][axis],
                                  bezt_curr->vec[2][axis],
                                  bezt_next->vec[0][axis],
                                  bezt_next->vec[1][axis],
                                  r_points_offset,
                                  int(resolu),
                                  stride);
    r_points_offset = static_cast<float *> POINTER_OFFSET(r_points_offset, resolu_stride);
  }

  if (is_cyclic) {
    const BezTriple *bezt_curr = &bezt_array[bezt_array_last];
    const BezTriple *bezt_next = &bezt_array[0];
    BKE_curve_forward_diff_bezier(bezt_curr->vec[1][axis],
                                  bezt_curr->vec[2][axis],
                                  bezt_next->vec[0][axis],
                                  bezt_next->vec[1][axis],
                                  r_points_offset,
                                  int(resolu),
                                  stride);
    r_points_offset = static_cast<float *> POINTER_OFFSET(r_points_offset, resolu_stride);
    if (use_cyclic_duplicate_endpoint) {
      *r_points_offset = *r_points;
      r_points_offset = static_cast<float *> POINTER_OFFSET(r_points_offset, stride);
    }
  }
  else {
    float *r_points_last = static_cast<float *> POINTER_OFFSET(r_points,
                                                               bezt_array_last * resolu_stride);
    *r_points_last = bezt_array[bezt_array_last].vec[1][axis];
    r_points_offset = static_cast<float *> POINTER_OFFSET(r_points_offset, stride);
  }

  BLI_assert((float *)POINTER_OFFSET(r_points, points_len * stride) == r_points_offset);
  UNUSED_VARS_NDEBUG(points_len);
}

void BKE_curve_forward_diff_bezier(
    float q0, float q1, float q2, float q3, float *p, int it, int stride)
{
  float rt0, rt1, rt2, rt3, f;
  int a;

  f = float(it);
  rt0 = q0;
  rt1 = 3.0f * (q1 - q0) / f;
  f *= f;
  rt2 = 3.0f * (q0 - 2.0f * q1 + q2) / f;
  f *= it;
  rt3 = (q3 - q0 + 3.0f * (q1 - q2)) / f;

  q0 = rt0;
  q1 = rt1 + rt2 + rt3;
  q2 = 2 * rt2 + 6 * rt3;
  q3 = 6 * rt3;

  for (a = 0; a <= it; a++) {
    *p = q0;
    p = static_cast<float *> POINTER_OFFSET(p, stride);
    q0 += q1;
    q1 += q2;
    q2 += q3;
  }
}

void BKE_curve_forward_diff_tangent_bezier(
    float q0, float q1, float q2, float q3, float *p, int it, int stride)
{
  float rt0, rt1, rt2, f;
  int a;

  f = 1.0f / float(it);

  rt0 = 3.0f * (q1 - q0);
  rt1 = f * (3.0f * (q3 - q0) + 9.0f * (q1 - q2));
  rt2 = 6.0f * (q0 + q2) - 12.0f * q1;

  q0 = rt0;
  q1 = f * (rt1 + rt2);
  q2 = 2.0f * f * rt1;

  for (a = 0; a <= it; a++) {
    *p = q0;
    p = static_cast<float *> POINTER_OFFSET(p, stride);
    q0 += q1;
    q1 += q2;
  }
}

struct BevelSort {
  BevList *bl;
  float left;
  int dir;
};

static int vergxcobev(const void *a1, const void *a2)
{
  const BevelSort *x1 = static_cast<BevelSort *>(const_cast<void *>(a1)),
                  *x2 = static_cast<BevelSort *>(const_cast<void *>(a2));

  if (x1->left > x2->left) {
    return 1;
  }
  if (x1->left < x2->left) {
    return -1;
  }
  return 0;
}

void BKE_curve_bevelList_free(ListBaseT<BevList> *bev)
{
  for (BevList &bl : bev->items_mutable()) {
    if (bl.seglen != nullptr) {
      MEM_delete(bl.seglen);
    }
    if (bl.segbevcount != nullptr) {
      MEM_delete(bl.segbevcount);
    }
    if (bl.bevpoints != nullptr) {
      MEM_delete(bl.bevpoints);
    }
    MEM_delete(&bl);
  }

  bev->clear_no_delete();
}

void BKE_curve_bevelList_make(Object *ob, const ListBaseT<Nurb> *nurbs, const bool for_render)
{
  /* - Convert all curves to polys, with indication of resolution and flags for double-vertices.
   * - Possibly; do a smart vertex removal (in case #Nurb).
   * - Separate in individual blocks with #BoundBox.
   * - Auto-hole detection.
   */

  /* This function needs an object, because of `tflag` and `upflag`. */
  Curve *cu = id_cast<Curve *>(ob->data);
  BevList *blnew;
  BevPoint *bevp1 = nullptr, *bevp0;
  BevelSort *sortdata, *sd, *sd1;
  /* Whether the last curve has segment lengths, see STEP 2. */
  bool use_offsets = false;
  int a, b, nr, poly, resolu = 0, len = 0, segcount;
  bool do_tilt, do_radius, do_weight;
  bool is_editmode = false;
  ListBaseT<BevList> *bev;

  /* segbevcount also requires seglen. */
  const bool need_seglen = ELEM(
                               cu->bevfac1_mapping, CU_BEVFAC_MAP_SEGMENT, CU_BEVFAC_MAP_SPLINE) ||
                           ELEM(cu->bevfac2_mapping, CU_BEVFAC_MAP_SEGMENT, CU_BEVFAC_MAP_SPLINE);

  bev = &ob->runtime->curve_cache->bev;

#if 0
  /* do we need to calculate the radius for each point? */
  do_radius = (cu->bevobj || cu->taperobj || (cu->flag & CU_FRONT) || (cu->flag & CU_BACK)) ? 0 :
                                                                                              1;
#endif

  /* STEP 1: MAKE POLYS */

  BKE_curve_bevelList_free(&ob->runtime->curve_cache->bev);
  if (cu->editnurb && ob->type != OB_FONT) {
    is_editmode = true;
  }

  for (const Nurb &nu : *nurbs) {
    if (nu.hide && is_editmode) {
      continue;
    }

    /* check we are a single point? also check we are not a surface and that the orderu is sane,
     * enforced in the UI but can go wrong possibly */
    if (!BKE_nurb_check_valid_u(&nu)) {
      BevList *bl = MEM_new<BevList>("makeBevelList1");
      bl->bevpoints = MEM_new_array_zeroed<BevPoint>(1, "makeBevelPoints1");
      BLI_addtail(bev, bl);
      bl->nr = 0;
      bl->charidx = nu.charidx;
      continue;
    }

    /* Tilt, as the rotation angle of curve control points, is only calculated for 3D curves,
     * (since this transformation affects the 3D space). */
    do_tilt = (cu->flag & CU_3D) != 0;

    /* Normal display uses the radius, better just to calculate them. */
    do_radius = CU_DO_RADIUS(cu, nu);

    do_weight = true;

    if (for_render && cu->resolu_ren != 0) {
      resolu = cu->resolu_ren;
    }
    else {
      resolu = nu.resolu;
    }

    segcount = SEGMENTSU(&nu);

    if (nu.type == CU_POLY) {
      len = nu.pntsu;
      BevList *bl = MEM_new<BevList>(__func__);
      bl->bevpoints = MEM_new_array_zeroed<BevPoint>(len, __func__);
      if (need_seglen && (nu.flagu & CU_NURB_CYCLIC) == 0) {
        bl->seglen = MEM_new_array_uninitialized<float>(size_t(segcount), __func__);
        bl->segbevcount = MEM_new_array_uninitialized<int>(size_t(segcount), __func__);
      }
      BLI_addtail(bev, bl);

      bl->poly = (nu.flagu & CU_NURB_CYCLIC) ? 0 : -1;
      bl->nr = len;
      bl->dupe_nr = 0;
      bl->charidx = nu.charidx;
      use_offsets = bl->seglen != nullptr;
      bld_curve_bevel_from_poly(to_blood(nu.bp),
                                size_t(len),
                                (nu.flagu & CU_NURB_CYCLIC) != 0,
                                to_blood(bl->bevpoints),
                                size_t(len),
                                bl->seglen,
                                use_offsets ? size_t(segcount) : 0,
                                bl->segbevcount,
                                use_offsets ? size_t(segcount) : 0);
    }
    else if (nu.type == CU_BEZIER) {
      /* in case last point is not cyclic */
      len = segcount * resolu + 1;

      BevList *bl = MEM_new<BevList>(__func__);
      bl->bevpoints = MEM_new_array_zeroed<BevPoint>(len, __func__);
      if (need_seglen && (nu.flagu & CU_NURB_CYCLIC) == 0) {
        bl->seglen = MEM_new_array_uninitialized<float>(size_t(segcount), __func__);
        bl->segbevcount = MEM_new_array_uninitialized<int>(size_t(segcount), __func__);
      }
      BLI_addtail(bev, bl);

      bl->poly = (nu.flagu & CU_NURB_CYCLIC) ? 0 : -1;
      bl->charidx = nu.charidx;

      use_offsets = bl->seglen != nullptr;
      blender_curve_CurveBezierSettings settings = {};
      settings.resolution = resolu;
      settings.is_cyclic = (nu.flagu & CU_NURB_CYCLIC) != 0;
      settings.use_tilt = do_tilt;
      settings.use_radius = do_radius;
      settings.use_tangents = cu->twist_mode == CU_TWIST_TANGENT;
      settings.tilt_interpolation = nu.tilt_interp;
      settings.radius_interpolation = nu.radius_interp;
      bl->nr = bld_curve_bevel_from_bezier(to_blood(nu.bezt),
                                           size_t(nu.pntsu),
                                           &settings,
                                           to_blood(bl->bevpoints),
                                           size_t(len),
                                           bl->seglen,
                                           use_offsets ? size_t(segcount) : 0,
                                           bl->segbevcount,
                                           use_offsets ? size_t(segcount) : 0);
    }
    else if (nu.type == CU_NURBS) {
      if (nu.pntsv == 1) {
        len = (resolu * segcount);

        BevList *bl = MEM_new<BevList>(__func__);
        bl->bevpoints = MEM_new_array_zeroed<BevPoint>(len, __func__);
        if (need_seglen && (nu.flagu & CU_NURB_CYCLIC) == 0) {
          bl->seglen = MEM_new_array_uninitialized<float>(size_t(segcount), __func__);
          bl->segbevcount = MEM_new_array_uninitialized<int>(size_t(segcount), __func__);
        }
        BLI_addtail(bev, bl);
        bl->nr = len;
        bl->dupe_nr = 0;
        bl->poly = (nu.flagu & CU_NURB_CYCLIC) ? 0 : -1;
        bl->charidx = nu.charidx;

        use_offsets = bl->seglen != nullptr;
        BevPoint *bevp = bl->bevpoints;

        BKE_nurb_makeCurve(&nu,
                           &bevp->vec[0],
                           do_tilt ? &bevp->tilt : nullptr,
                           do_radius ? &bevp->radius : nullptr,
                           do_weight ? &bevp->weight : nullptr,
                           resolu,
                           sizeof(BevPoint));
        bld_curve_bevel_from_nurbs(to_blood(nu.bp),
                                   size_t(nu.pntsu),
                                   (nu.flagu & CU_NURB_CYCLIC) != 0,
                                   resolu,
                                   to_blood(bevp),
                                   size_t(len),
                                   bl->seglen,
                                   use_offsets ? size_t(segcount) : 0,
                                   bl->segbevcount,
                                   use_offsets ? size_t(segcount) : 0);
      }
    }
  }

  /* STEP 2: DOUBLE POINTS AND AUTOMATIC RESOLUTION, REDUCE DATABLOCKS */
  for (BevList &bl : *bev) {
    if (bl.nr == 0) { /* null bevel items come from single points */
      continue;
    }

    /* Scale the threshold so high resolution shapes don't get over reduced, see: #49850. */
    const float threshold_resolu = 0.00001f / resolu;
    bl.dupe_nr += bld_curve_bevel_tag_doubles(
        to_blood(bl.bevpoints), size_t(bl.nr), bl.poly != -1, use_offsets, threshold_resolu);
  }

  for (BevList &bl : bev->items_mutable()) {
    if (bl.nr == 0 || bl.dupe_nr == 0) {
      continue;
    }

    nr = bl.nr - bl.dupe_nr + 1; /* +1 because vector-bezier sets flag too. */
    blnew = MEM_new<BevList>("makeBevelList4", bl);
    blnew->bevpoints = MEM_new_array_zeroed<BevPoint>(nr, "makeBevelPoints4");
    if (!blnew->bevpoints) {
      MEM_delete(blnew);
      break;
    }
    blnew->segbevcount = bl.segbevcount;
    blnew->seglen = bl.seglen;
    blnew->nr = 0;
    BLI_remlink(bev, &bl);
    BLI_insertlinkbefore(bev, bl.next, blnew); /* Ensure `bevlist` is tuned with `nurblist`. */
    bevp0 = bl.bevpoints;
    bevp1 = blnew->bevpoints;
    nr = bl.nr;
    while (nr--) {
      if (bevp0->dupe_tag == 0) {
        memcpy(bevp1, bevp0, sizeof(BevPoint));
        bevp1++;
        blnew->nr++;
      }
      bevp0++;
    }
    if (bl.bevpoints != nullptr) {
      MEM_delete(bl.bevpoints);
    }
    MEM_delete(&bl);
    blnew->dupe_nr = 0;
  }

  /* STEP 3: POLYS COUNT AND AUTOHOLE */
  poly = 0;
  for (BevList &bl : *bev) {
    if (bl.nr && bl.poly >= 0) {
      poly++;
      bl.poly = poly;
      bl.hole = 0;
    }
  }

  /* find extreme left points, also test (turning) direction */
  if (poly > 0) {
    sd = sortdata = MEM_new_array_uninitialized<BevelSort>(size_t(poly), __func__);
    for (BevList &bl : *bev) {
      if (bl.poly > 0) {
        sd->bl = &bl;
        sd->dir = bld_curve_bevel_turn(to_blood(bl.bevpoints), size_t(bl.nr), &sd->left);

        sd++;
      }
    }
    qsort(sortdata, poly, sizeof(BevelSort), vergxcobev);

    sd = sortdata + 1;
    for (a = 1; a < poly; a++, sd++) {
      BevList *bl = sd->bl; /* is bl a hole? */
      sd1 = sortdata + (a - 1);
      for (b = a - 1; b >= 0; b--, sd1--) {    /* all polys to the left */
        if (sd1->bl->charidx == bl->charidx) { /* for text, only check matching char */
          if (bld_curve_bevel_is_inside(to_blood(sd1->bl->bevpoints),
                                        size_t(sd1->bl->nr),
                                        to_blood(bl->bevpoints),
                                        size_t(bl->nr))) {
            bl->hole = 1 - sd1->bl->hole;
            break;
          }
        }
      }
    }

    /* turning direction */
    if (CU_IS_2D(cu)) {
      sd = sortdata;
      for (a = 0; a < poly; a++, sd++) {
        BLI_assert(sd->bl->reversed == false);
        if (sd->bl->hole == sd->dir) {
          sd->bl->reversed = true;
          BevList *bl = sd->bl;
          bevp1 = bl->bevpoints;
          BevPoint *bevp2 = bevp1 + (bl->nr - 1);
          nr = bl->nr / 2;
          while (nr--) {
            std::swap(*bevp1, *bevp2);
            bevp1++;
            bevp2--;
          }
        }
      }
    }
    MEM_delete(sortdata);
  }

  /* STEP 4: 2D-COSINES or 3D ORIENTATION */
  for (BevList &bl : *bev) {
    if (bl.nr < 2) {
      unit_qt(bl.bevpoints->quat);
      continue;
    }
    bld_curve_bevel_orient(to_blood(bl.bevpoints),
                           size_t(bl.nr),
                           bl.poly != -1,
                           CU_IS_2D(cu),
                           int(resolu * cu->twist_smooth),
                           cu->twist_mode);
  }
}

/* ****************** HANDLES ************** */

static void calchandleNurb_intern(BezTriple *bezt,
                                  const BezTriple *prev,
                                  const BezTriple *next,
                                  eBezTriple_Flag handle_sel_flag,
                                  bool is_fcurve,
                                  bool skip_align,
                                  char fcurve_smoothing)
{
  blender_curve_CurveHandleSettings settings = {};
  if (prev) {
    settings.has_prev = true;
    copy_v3_v3(&settings.prev.x, prev->vec[1]);
  }
  if (next) {
    settings.has_next = true;
    copy_v3_v3(&settings.next.x, next->vec[1]);
  }
  settings.select_flag = handle_sel_flag;
  settings.is_fcurve = is_fcurve;
  settings.skip_align = skip_align;
  settings.use_smoothing = fcurve_smoothing != FCURVE_SMOOTH_NONE;
  bld_curve_handles(to_blood(bezt), &settings);
}

static void calchandlesNurb_intern(Nurb *nu, eBezTriple_Flag handle_sel_flag, bool skip_align)
{
  if (nu->type != CU_BEZIER) {
    return;
  }
  if (nu->pntsu < 2) {
    return;
  }

  bld_curve_all_handles(to_blood(nu->bezt),
                        size_t(nu->pntsu),
                        (nu->flagu & CU_NURB_CYCLIC) != 0,
                        handle_sel_flag,
                        skip_align);
}

/* Called by Blood, once per solve. */
static bool solve_handles(const float *a,
                          size_t /*a_num*/,
                          const float *b,
                          size_t /*b_num*/,
                          const float *c,
                          size_t /*c_num*/,
                          const float *d,
                          size_t /*d_num*/,
                          float *r_x,
                          size_t num)
{
  return BLI_tridiagonal_solve_cyclic(a, b, c, d, r_x, int(num));
}

void BKE_nurb_handle_smooth_fcurve(BezTriple *bezt, int total, bool cyclic)
{
  bld_curve_smooth_fcurve(to_blood(bezt), size_t(total), cyclic, uint64_t(solve_handles));
}

void BKE_nurb_handle_calc(
    BezTriple *bezt, BezTriple *prev, BezTriple *next, const bool is_fcurve, const char smoothing)
{
  calchandleNurb_intern(bezt, prev, next, BEZT_FLAG_SELECT, is_fcurve, false, smoothing);
}

void BKE_nurb_handle_calc_ex(BezTriple *bezt,
                             BezTriple *prev,
                             BezTriple *next,
                             const eBezTriple_Flag__Alias handle_sel_flag,
                             const bool is_fcurve,
                             const char smoothing)
{
  calchandleNurb_intern(
      bezt, prev, next, eBezTriple_Flag(handle_sel_flag), is_fcurve, false, smoothing);
}

void BKE_nurb_handles_calc(Nurb *nu) /* first, if needed, set handle flags */
{
  calchandlesNurb_intern(nu, BEZT_FLAG_SELECT, false);
}

/**
 * Workaround #BKE_nurb_handles_calc logic
 * that makes unselected align to the selected handle.
 */
static void nurbList_handles_swap_select(Nurb *nu)
{
  BezTriple *bezt;
  int i;

  for (i = nu->pntsu, bezt = nu->bezt; i--; bezt++) {
    if ((bezt->f1 & SELECT) != (bezt->f3 & SELECT)) {
      bezt->f1 ^= BEZT_FLAG_SELECT;
      bezt->f3 ^= BEZT_FLAG_SELECT;
    }
  }
}

/* internal use only (weak) */
static void nurb_handles_calc__align_selected(Nurb *nu)
{
  nurbList_handles_swap_select(nu);
  BKE_nurb_handles_calc(nu);
  nurbList_handles_swap_select(nu);
}

void BKE_nurb_handle_calc_simple(Nurb *nu, BezTriple *bezt)
{
  if (nu->pntsu > 1) {
    BezTriple *prev = BKE_nurb_bezt_get_prev(nu, bezt);
    BezTriple *next = BKE_nurb_bezt_get_next(nu, bezt);
    BKE_nurb_handle_calc(bezt, prev, next, false, 0);
  }
}

void BKE_nurb_handle_calc_simple_auto(Nurb *nu, BezTriple *bezt)
{
  if (nu->pntsu > 1) {
    const eBezTriple_Handle h1_back = bezt->h1, h2_back = bezt->h2;

    bezt->h1 = bezt->h2 = HD_AUTO;

    /* Override handle types to HD_AUTO and recalculate */
    BKE_nurb_handle_calc_simple(nu, bezt);

    bezt->h1 = h1_back;
    bezt->h2 = h2_back;
  }
}

#define SEL_F1 (1 << 0)
#define SEL_F2 (1 << 1)
#define SEL_F3 (1 << 2)

short BKE_nurb_bezt_handle_test_calc_flag(const BezTriple *bezt,
                                          const eBezTriple_Flag__Alias sel_flag,
                                          const eNurbHandleTest_Mode handle_mode)
{
  short flag = 0;

  switch (handle_mode) {
    case NURB_HANDLE_TEST_KNOT_ONLY: {
      flag = (bezt->f2 & sel_flag) ? (SEL_F1 | SEL_F2 | SEL_F3) : 0;
      break;
    }
    case NURB_HANDLE_TEST_KNOT_OR_EACH:
      if (bezt->f2 & sel_flag) {
        flag = (bezt->f2 & sel_flag) ? (SEL_F1 | SEL_F2 | SEL_F3) : 0;
        break;
      }
      [[fallthrough]];
    case NURB_HANDLE_TEST_EACH: {
      if (bezt->f1 & sel_flag) {
        flag |= SEL_F1;
      }
      if (bezt->f2 & sel_flag) {
        flag |= SEL_F2;
      }
      if (bezt->f3 & sel_flag) {
        flag |= SEL_F3;
      }
      break;
    }
  }
  return flag;
}

void BKE_nurb_bezt_handle_test(BezTriple *bezt,
                               const eBezTriple_Flag__Alias sel_flag,
                               const eNurbHandleTest_Mode handle_mode,
                               const bool use_around_local)
{
  short flag = BKE_nurb_bezt_handle_test_calc_flag(bezt, sel_flag, handle_mode);
  if (use_around_local) {
    flag &= ~SEL_F2;
  }

  /* check for partial selection */
  if (!ELEM(flag, 0, SEL_F1 | SEL_F2 | SEL_F3)) {
    if (ELEM(bezt->h1, HD_AUTO, HD_AUTO_ANIM)) {
      bezt->h1 = HD_ALIGN;
    }
    if (ELEM(bezt->h2, HD_AUTO, HD_AUTO_ANIM)) {
      bezt->h2 = HD_ALIGN;
    }

    if (bezt->h1 == HD_VECT) {
      if (!(flag & SEL_F1) != !(flag & SEL_F2)) {
        bezt->h1 = HD_FREE;
      }
    }
    if (bezt->h2 == HD_VECT) {
      if (!(flag & SEL_F3) != !(flag & SEL_F2)) {
        bezt->h2 = HD_FREE;
      }
    }
  }
}

#undef SEL_F1
#undef SEL_F2
#undef SEL_F3

void BKE_nurb_handles_test(Nurb *nu,
                           const eNurbHandleTest_Mode handle_mode,
                           const bool use_around_local)
{
  BezTriple *bezt;
  int a;

  if (nu->type != CU_BEZIER) {
    return;
  }

  bezt = nu->bezt;
  a = nu->pntsu;
  while (a--) {
    BKE_nurb_bezt_handle_test(bezt, SELECT, handle_mode, use_around_local);
    bezt++;
  }

  BKE_nurb_handles_calc(nu);
}

void BKE_nurb_handles_autocalc(Nurb *nu, eBezTriple_Flag flag)
{
  /* checks handle coordinates and calculates type */
  const float eps = 0.0001f;
  const float eps_sq = eps * eps;

  if (nu == nullptr || nu->bezt == nullptr) {
    return;
  }

  BezTriple *bezt2 = nu->bezt;
  BezTriple *bezt1 = bezt2 + (nu->pntsu - 1);
  BezTriple *bezt0 = bezt1 - 1;
  int i = nu->pntsu;

  while (i--) {
    bool align = false, leftsmall = false, rightsmall = false;

    /* left handle: */
    if (flag == 0 || (bezt1->f1 & flag)) {
      bezt1->h1 = HD_FREE;
      /* Distance too short: vector-handle. */
      if (len_squared_v3v3(bezt1->vec[1], bezt0->vec[1]) < eps_sq) {
        bezt1->h1 = HD_VECT;
        leftsmall = true;
      }
      else {
        /* Aligned handle? */
        if (dist_squared_to_line_v3(bezt1->vec[1], bezt1->vec[0], bezt1->vec[2]) < eps_sq) {
          align = true;
          bezt1->h1 = HD_ALIGN;
        }
        /* or vector handle? */
        if (dist_squared_to_line_v3(bezt1->vec[0], bezt1->vec[1], bezt0->vec[1]) < eps_sq) {
          bezt1->h1 = HD_VECT;
        }
      }
    }
    /* right handle: */
    if (flag == 0 || (bezt1->f3 & flag)) {
      bezt1->h2 = HD_FREE;
      /* Distance too short: vector-handle. */
      if (len_squared_v3v3(bezt1->vec[1], bezt2->vec[1]) < eps_sq) {
        bezt1->h2 = HD_VECT;
        rightsmall = true;
      }
      else {
        /* Aligned handle? */
        if (align) {
          bezt1->h2 = HD_ALIGN;
        }

        /* or vector handle? */
        if (dist_squared_to_line_v3(bezt1->vec[2], bezt1->vec[1], bezt2->vec[1]) < eps_sq) {
          bezt1->h2 = HD_VECT;
        }
      }
    }
    if (leftsmall && bezt1->h2 == HD_ALIGN) {
      bezt1->h2 = HD_FREE;
    }
    if (rightsmall && bezt1->h1 == HD_ALIGN) {
      bezt1->h1 = HD_FREE;
    }

    /* undesired combination: */
    if (bezt1->h1 == HD_ALIGN && bezt1->h2 == HD_VECT) {
      bezt1->h1 = HD_FREE;
    }
    if (bezt1->h2 == HD_ALIGN && bezt1->h1 == HD_VECT) {
      bezt1->h2 = HD_FREE;
    }

    bezt0 = bezt1;
    bezt1 = bezt2;
    bezt2++;
  }

  BKE_nurb_handles_calc(nu);
}

void BKE_nurbList_handles_autocalc(ListBaseT<Nurb> *editnurb, eBezTriple_Flag flag)
{
  for (Nurb &nu : *editnurb) {
    BKE_nurb_handles_autocalc(&nu, flag);
  }
}

void BKE_nurbList_handles_set(ListBaseT<Nurb> *editnurb,
                              eNurbHandleTest_Mode handle_mode,
                              eBezTriple_Handle code)
{
  BezTriple *bezt;
  int a;

  if (ELEM(code, HD_AUTO, HD_VECT)) {
    for (Nurb &nu : *editnurb) {
      if (nu.type == CU_BEZIER) {
        bezt = nu.bezt;
        a = nu.pntsu;
        while (a--) {
          const short flag = BKE_nurb_bezt_handle_test_calc_flag(bezt, SELECT, handle_mode);
          if ((flag & (1 << 0)) || (flag & (1 << 2))) {
            if (flag & (1 << 0)) {
              bezt->h1 = code;
            }
            if (flag & (1 << 2)) {
              bezt->h2 = code;
            }
            if (bezt->h1 != bezt->h2) {
              if (ELEM(bezt->h1, HD_ALIGN, HD_AUTO)) {
                bezt->h1 = HD_FREE;
              }
              if (ELEM(bezt->h2, HD_ALIGN, HD_AUTO)) {
                bezt->h2 = HD_FREE;
              }
            }
          }
          bezt++;
        }

        /* like BKE_nurb_handles_calc but moves selected */
        nurb_handles_calc__align_selected(&nu);
      }
    }
  }
  else {
    eBezTriple_Handle h_new = HD_FREE;

    /* There is 1 handle not FREE: FREE it all, else make ALIGNED. */
    if (code == 5) {
      h_new = HD_ALIGN;
    }
    else if (code == 6) {
      h_new = HD_FREE;
    }
    else {
      /* Toggle */
      for (Nurb &nu : *editnurb) {
        if (nu.type == CU_BEZIER) {
          bezt = nu.bezt;
          a = nu.pntsu;
          while (a--) {
            const short flag = BKE_nurb_bezt_handle_test_calc_flag(bezt, SELECT, handle_mode);
            if (((flag & (1 << 0)) && bezt->h1 != HD_FREE) ||
                ((flag & (1 << 2)) && bezt->h2 != HD_FREE))
            {
              h_new = HD_AUTO;
              break;
            }
            bezt++;
          }
        }
      }
      h_new = (h_new == HD_FREE) ? HD_ALIGN : HD_FREE;
    }
    for (Nurb &nu : *editnurb) {
      if (nu.type == CU_BEZIER) {
        bezt = nu.bezt;
        a = nu.pntsu;
        while (a--) {
          const short flag = BKE_nurb_bezt_handle_test_calc_flag(bezt, SELECT, handle_mode);
          if (flag & (1 << 0)) {
            bezt->h1 = h_new;
          }
          if (flag & (1 << 2)) {
            bezt->h2 = h_new;
          }

          bezt++;
        }

        /* like BKE_nurb_handles_calc but moves selected */
        nurb_handles_calc__align_selected(&nu);
      }
    }
  }
}

void BKE_nurbList_handles_recalculate(ListBaseT<Nurb> *editnurb,
                                      const bool calc_length,
                                      const eBezTriple_Flag flag)
{
  BezTriple *bezt;
  int a;

  for (Nurb &nu : *editnurb) {
    if (nu.type != CU_BEZIER) {
      continue;
    }

    bool changed = false;

    for (a = nu.pntsu, bezt = nu.bezt; a--; bezt++) {

      const bool h1_select = (bezt->f1 & flag) == flag;
      const bool h2_select = (bezt->f3 & flag) == flag;

      if (h1_select || h2_select) {

        float co1_back[3], co2_back[3];

        copy_v3_v3(co1_back, bezt->vec[0]);
        copy_v3_v3(co2_back, bezt->vec[2]);

        BKE_nurb_handle_calc_simple_auto(&nu, bezt);

        if (h1_select) {
          if (!calc_length) {
            dist_ensure_v3_v3fl(bezt->vec[0], bezt->vec[1], len_v3v3(co1_back, bezt->vec[1]));
          }
        }
        else {
          copy_v3_v3(bezt->vec[0], co1_back);
        }

        if (h2_select) {
          if (!calc_length) {
            dist_ensure_v3_v3fl(bezt->vec[2], bezt->vec[1], len_v3v3(co2_back, bezt->vec[1]));
          }
        }
        else {
          copy_v3_v3(bezt->vec[2], co2_back);
        }

        changed = true;
      }
    }

    if (changed) {
      /* Recalculate the whole curve */
      BKE_nurb_handles_calc(&nu);
    }
  }
}

void BKE_nurbList_flag_set(ListBaseT<Nurb> *editnurb, eBezTriple_Flag flag, bool set)
{
  BezTriple *bezt;
  BPoint *bp;
  int a;

  for (Nurb &nu : *editnurb) {
    if (nu.type == CU_BEZIER) {
      a = nu.pntsu;
      bezt = nu.bezt;
      while (a--) {
        if (set) {
          bezt->f1 = eBezTriple_Flag(bezt->f1 | flag);
          bezt->f2 = eBezTriple_Flag(bezt->f2 | flag);
          bezt->f3 = eBezTriple_Flag(bezt->f3 | flag);
        }
        else {
          bezt->f1 &= ~flag;
          bezt->f2 &= ~flag;
          bezt->f3 &= ~flag;
        }
        bezt++;
      }
    }
    else {
      a = nu.pntsu * nu.pntsv;
      bp = nu.bp;
      while (a--) {
        SET_FLAG_FROM_TEST(bp->f1, set, flag);
        bp++;
      }
    }
  }
}

bool BKE_nurbList_flag_set_from_flag(ListBaseT<Nurb> *editnurb,
                                     eBezTriple_Flag from_flag,
                                     eBezTriple_Flag flag)
{
  bool changed = false;

  for (Nurb &nu : *editnurb) {
    if (nu.type == CU_BEZIER) {
      for (int i = 0; i < nu.pntsu; i++) {
        BezTriple *bezt = &nu.bezt[i];
        eBezTriple_Flag old_f1 = bezt->f1, old_f2 = bezt->f2, old_f3 = bezt->f3;

        SET_FLAG_FROM_TEST(bezt->f1, bezt->f1 & from_flag, flag);
        SET_FLAG_FROM_TEST(bezt->f2, bezt->f2 & from_flag, flag);
        SET_FLAG_FROM_TEST(bezt->f3, bezt->f3 & from_flag, flag);

        changed |= (old_f1 != bezt->f1) || (old_f2 != bezt->f2) || (old_f3 != bezt->f3);
      }
    }
    else {
      for (int i = 0; i < nu.pntsu * nu.pntsv; i++) {
        BPoint *bp = &nu.bp[i];
        uint8_t old_f1 = bp->f1;

        SET_FLAG_FROM_TEST(bp->f1, bp->f1 & from_flag, flag);
        changed |= (old_f1 != bp->f1);
      }
    }
  }

  return changed;
}

void BKE_nurb_direction_switch(Nurb *nu)
{
  BezTriple *bezt1, *bezt2;
  BPoint *bp1, *bp2;
  float *fp1, *fp2, *tempf;
  int a, b;

  if (nu->pntsu == 1 && nu->pntsv == 1) {
    return;
  }

  if (nu->type == CU_BEZIER) {
    a = nu->pntsu;
    bezt1 = nu->bezt;
    bezt2 = bezt1 + (a - 1);
    if (a & 1) {
      a += 1; /* if odd, also swap middle content */
    }
    a /= 2;
    while (a > 0) {
      if (bezt1 != bezt2) {
        std::swap(*bezt1, *bezt2);
      }

      swap_v3_v3(bezt1->vec[0], bezt1->vec[2]);

      if (bezt1 != bezt2) {
        swap_v3_v3(bezt2->vec[0], bezt2->vec[2]);
      }

      std::swap(bezt1->h1, bezt1->h2);
      std::swap(bezt1->f1, bezt1->f3);

      if (bezt1 != bezt2) {
        std::swap(bezt2->h1, bezt2->h2);
        std::swap(bezt2->f1, bezt2->f3);
        bezt1->tilt = -bezt1->tilt;
        bezt2->tilt = -bezt2->tilt;
      }
      else {
        bezt1->tilt = -bezt1->tilt;
      }
      a--;
      bezt1++;
      bezt2--;
    }
  }
  else if (nu->pntsv == 1) {
    a = nu->pntsu;
    bp1 = nu->bp;
    bp2 = bp1 + (a - 1);
    a /= 2;
    while (bp1 != bp2 && a > 0) {
      std::swap(*bp1, *bp2);
      a--;
      bp1->tilt = -bp1->tilt;
      bp2->tilt = -bp2->tilt;
      bp1++;
      bp2--;
    }
    /* If there are odd number of points no need to touch coord of middle one,
     * but still need to change its tilt.
     */
    if (nu->pntsu & 1) {
      bp1->tilt = -bp1->tilt;
    }
    if (nu->type == CU_NURBS) {
      /* no knots for too short paths */
      if (nu->knotsu) {
        /* inverse knots */
        a = KNOTSU(nu);
        fp1 = nu->knotsu;
        fp2 = fp1 + (a - 1);
        a /= 2;
        while (fp1 != fp2 && a > 0) {
          std::swap(*fp1, *fp2);
          a--;
          fp1++;
          fp2--;
        }
        /* and make in increasing order again */
        a = KNOTSU(nu);
        fp1 = nu->knotsu;
        fp2 = tempf = MEM_new_array_uninitialized<float>(size_t(a), "switchdirect");
        a--;
        fp2[a] = fp1[a];
        while (a--) {
          fp2[0] = fabsf(fp1[1] - fp1[0]);
          fp1++;
          fp2++;
        }

        a = KNOTSU(nu) - 1;
        fp1 = nu->knotsu;
        fp2 = tempf;
        fp1[0] = 0.0;
        fp1++;
        while (a--) {
          fp1[0] = fp1[-1] + fp2[0];
          fp1++;
          fp2++;
        }
        MEM_delete(tempf);
      }
    }
  }
  else {
    for (b = 0; b < nu->pntsv; b++) {
      bp1 = nu->bp + b * nu->pntsu;
      a = nu->pntsu;
      bp2 = bp1 + (a - 1);
      a /= 2;

      while (bp1 != bp2 && a > 0) {
        std::swap(*bp1, *bp2);
        a--;
        bp1++;
        bp2--;
      }
    }
  }
}

void BKE_curve_nurbs_vert_coords_get(const ListBaseT<Nurb> *lb, MutableSpan<float3> vert_coords)
{
  int index = 0;
  for (const Nurb &nu : *lb) {
    if (nu.type == CU_BEZIER) {
      const BezTriple *bezt = nu.bezt;
      for (int i = 0; i < nu.pntsu; i++, bezt++) {
        vert_coords[index] = bezt->vec[0];
        index++;
        vert_coords[index] = bezt->vec[1];
        index++;
        vert_coords[index] = bezt->vec[2];
        index++;
      }
    }
    else {
      const BPoint *bp = nu.bp;
      for (int i = 0; i < nu.pntsu * nu.pntsv; i++, bp++) {
        vert_coords[index] = bp->vec;
        index++;
      }
    }
  }
}

Array<float3> BKE_curve_nurbs_vert_coords_alloc(const ListBaseT<Nurb> *lb)
{
  Array<float3> vert_coords(BKE_nurbList_verts_count(lb));
  BKE_curve_nurbs_vert_coords_get(lb, vert_coords);
  return vert_coords;
}

void BKE_curve_nurbs_vert_coords_apply_with_mat4(ListBaseT<Nurb> *lb,
                                                 const Span<float3> vert_coords,
                                                 const float4x4 &transform,
                                                 const bool constrain_2d)
{
  int index = 0;
  for (Nurb &nu : *lb) {
    if (nu.type == CU_BEZIER) {
      BezTriple *bezt = nu.bezt;

      for (int i = 0; i < nu.pntsu; i++, bezt++) {
        mul_v3_m4v3(bezt->vec[0], transform.ptr(), vert_coords[index]);
        index++;
        mul_v3_m4v3(bezt->vec[1], transform.ptr(), vert_coords[index]);
        index++;
        mul_v3_m4v3(bezt->vec[2], transform.ptr(), vert_coords[index]);
        index++;
      }
    }
    else {
      BPoint *bp = nu.bp;

      for (int i = 0; i < nu.pntsu * nu.pntsv; i++, bp++) {
        mul_v3_m4v3(bp->vec, transform.ptr(), vert_coords[index]);
        index++;
      }
    }

    if (constrain_2d) {
      BKE_nurb_project_2d(&nu);
    }

    calchandlesNurb_intern(&nu, BEZT_FLAG_SELECT, true);
  }
}

void BKE_curve_nurbs_vert_coords_apply(ListBaseT<Nurb> *lb,
                                       const Span<float3> vert_coords,
                                       const bool constrain_2d)
{
  int index = 0;
  for (Nurb &nu : *lb) {
    if (nu.type == CU_BEZIER) {
      BezTriple *bezt = nu.bezt;

      for (int i = 0; i < nu.pntsu; i++, bezt++) {
        copy_v3_v3(bezt->vec[0], vert_coords[index]);
        index++;
        copy_v3_v3(bezt->vec[1], vert_coords[index]);
        index++;
        copy_v3_v3(bezt->vec[2], vert_coords[index]);
        index++;
      }
    }
    else {
      BPoint *bp = nu.bp;

      for (int i = 0; i < nu.pntsu * nu.pntsv; i++, bp++) {
        copy_v3_v3(bp->vec, vert_coords[index]);
        index++;
      }
    }

    if (constrain_2d) {
      BKE_nurb_project_2d(&nu);
    }

    calchandlesNurb_intern(&nu, BEZT_FLAG_SELECT, true);
  }
}

Array<float3> BKE_curve_nurbs_key_vert_coords_alloc(const ListBaseT<Nurb> *lb, const float *key)
{
  Array<float3> vert_coords(BKE_nurbList_verts_count(lb));

  int index = 0;
  for (const Nurb &nu : *lb) {
    if (nu.type == CU_BEZIER) {

      for (int i = 0; i < nu.pntsu; i++) {
        vert_coords[index] = &key[0];
        index++;
        vert_coords[index] = &key[3];
        index++;
        vert_coords[index] = &key[6];
        index++;
        key += KEYELEM_FLOAT_LEN_BEZTRIPLE;
      }
    }
    else {
      for (int i = 0; i < nu.pntsu * nu.pntsv; i++) {
        vert_coords[index] = key;
        index++;
        key += KEYELEM_FLOAT_LEN_BPOINT;
      }
    }
  }
  return vert_coords;
}

void BKE_curve_nurbs_key_vert_tilts_apply(ListBaseT<Nurb> *lb, const float *key)
{
  for (Nurb &nu : *lb) {
    if (nu.type == CU_BEZIER) {
      BezTriple *bezt = nu.bezt;

      for (int i = 0; i < nu.pntsu; i++, bezt++) {
        bezt->tilt = key[9];
        bezt->radius = key[10];
        key += KEYELEM_FLOAT_LEN_BEZTRIPLE;
      }
    }
    else {
      BPoint *bp = nu.bp;

      for (int i = 0; i < nu.pntsu * nu.pntsv; i++, bp++) {
        bp->tilt = key[3];
        bp->radius = key[4];
        key += KEYELEM_FLOAT_LEN_BPOINT;
      }
    }
  }
}

static NURBSValidationStatus nurb_check_valid(const int pnts,
                                              const short order,
                                              const short flag,
                                              const short type,
                                              const bool is_surf,
                                              int *r_points_needed)
{
  if (pnts <= 1) {
    return NURBSValidationStatus::AtLeastTwoPointsRequired;
  }
  if (type == CU_NURBS) {
    if (pnts < order) {
      return NURBSValidationStatus::MorePointsThanOrderRequired;
    }
    if (flag & CU_NURB_BEZIER) {
      int points_needed = 0;
      if (flag & CU_NURB_CYCLIC) {
        const int remainder = pnts % (order - 1);
        points_needed = remainder > 0 ? order - 1 - remainder : 0;
      }
      else if (((flag & CU_NURB_ENDPOINT) == 0) && pnts <= order) {
        points_needed = order + 1 - pnts;
      }
      if (points_needed) {
        *r_points_needed = points_needed;
        return is_surf ? NURBSValidationStatus::MoreRowsForBezierRequired :
                         NURBSValidationStatus::MorePointsForBezierRequired;
      }
    }
  }
  return NURBSValidationStatus::Valid;
}

bool BKE_nurb_valid_message(const int pnts,
                            const short order,
                            const short flag,
                            const short type,
                            const bool is_surf,
                            const int dir,
                            MutableCStr message_dst)
{
  int points_needed;
  NURBSValidationStatus status = nurb_check_valid(
      pnts, order, flag, type, is_surf, &points_needed);

  switch (status) {
    case NURBSValidationStatus::Valid:
      message_dst[0] = 0;
      return false;
    case NURBSValidationStatus::AtLeastTwoPointsRequired:
      if (dir == 1) {
        /* Exception made for curves as their pntsv == 1. */
        message_dst[0] = 0;
        return false;
      }
      STRNCPY(message_dst, RPT_("At least two points required"));
      break;
    case NURBSValidationStatus::MorePointsThanOrderRequired:
      STRNCPY(message_dst, RPT_("Must have more control points than Order"));
      break;
    case NURBSValidationStatus::MoreRowsForBezierRequired:
      SNPRINTF(message_dst,
               RPT_("%d more %s row(s) needed for Bézier"),
               points_needed,
               dir == 0 ? "U" : "V");
      break;
    case NURBSValidationStatus::MorePointsForBezierRequired:
      SNPRINTF(message_dst, RPT_("%d more point(s) needed for Bézier"), points_needed);
      break;
  }

  return true;
}

bool BKE_nurb_check_valid_u(const Nurb *nu)
{
  int points_needed;
  return NURBSValidationStatus::Valid ==
         nurb_check_valid(
             nu->pntsu, nu->orderu, nu->flagu, nu->type, nu->pntsv > 1, &points_needed);
}

bool BKE_nurb_check_valid_v(const Nurb *nu)
{
  int points_needed;
  return NURBSValidationStatus::Valid ==
         nurb_check_valid(
             nu->pntsv, nu->orderv, nu->flagv, nu->type, nu->pntsv > 1, &points_needed);
}

bool BKE_nurb_check_valid_uv(const Nurb *nu)
{
  if (!BKE_nurb_check_valid_u(nu)) {
    return false;
  }
  if ((nu->pntsv > 1) && !BKE_nurb_check_valid_v(nu)) {
    return false;
  }

  return true;
}

bool BKE_nurb_order_clamp_u(Nurb *nu)
{
  bool changed = false;
  if (nu->pntsu < nu->orderu) {
    nu->orderu = max_ii(2, nu->pntsu);
    changed = true;
  }
  return changed;
}

bool BKE_nurb_order_clamp_v(Nurb *nu)
{
  bool changed = false;
  if (nu->pntsv < nu->orderv) {
    nu->orderv = max_ii(2, nu->pntsv);
    changed = true;
  }
  return changed;
}

bool BKE_nurb_type_convert(Nurb *nu,
                           const eNurbType type,
                           const bool use_handles,
                           const char **r_err_msg)
{
  BezTriple *bezt;
  BPoint *bp;
  int a, c, nr;

  if (nu->type == CU_POLY) {
    if (type == CU_BEZIER) { /* To Bezier with vector-handles. */
      nr = nu->pntsu;
      bezt = MEM_new_array_zeroed<BezTriple>(nr, "setsplinetype2");
      nu->bezt = bezt;
      a = nr;
      bp = nu->bp;
      while (a--) {
        copy_v3_v3(bezt->vec[1], bp->vec);
        bezt->f1 = bezt->f2 = bezt->f3 = eBezTriple_Flag(bp->f1);
        bezt->h1 = bezt->h2 = HD_VECT;
        bezt->weight = bp->weight;
        bezt->radius = bp->radius;
        bp++;
        bezt++;
      }
      MEM_delete(nu->bp);
      nu->bp = nullptr;
      nu->pntsu = nr;
      nu->pntsv = 0;
      nu->type = CU_BEZIER;
      BKE_nurb_handles_calc(nu);
    }
    else if (type == CU_NURBS) {
      nu->type = CU_NURBS;
      nu->orderu = 4;
      nu->flagu &= CU_NURB_CYCLIC; /* disable all flags except for cyclic */
      BKE_nurb_knot_calc_u(nu);
      a = nu->pntsu * nu->pntsv;
      bp = nu->bp;
      while (a--) {
        bp->vec[3] = 1.0;
        bp++;
      }
    }
  }
  else if (nu->type == CU_BEZIER) { /* Bezier */
    if (ELEM(type, CU_POLY, CU_NURBS)) {
      nr = use_handles ? (3 * nu->pntsu) : nu->pntsu;
      nu->bp = MEM_new_array_zeroed<BPoint>(nr, "setsplinetype");
      a = nu->pntsu;
      bezt = nu->bezt;
      bp = nu->bp;
      while (a--) {
        if ((type == CU_POLY && bezt->h1 == HD_VECT && bezt->h2 == HD_VECT) ||
            (use_handles == false))
        {
          /* vector handle becomes one poly vertex */
          copy_v3_v3(bp->vec, bezt->vec[1]);
          bp->vec[3] = 1.0;
          bp->f1 = bezt->f2;
          if (use_handles) {
            nr -= 2;
          }
          bp->radius = bezt->radius;
          bp->weight = bezt->weight;
          bp++;
        }
        else {
          const eBezTriple_Flag *f = &bezt->f1;
          for (c = 0; c < 3; c++, f++) {
            copy_v3_v3(bp->vec, bezt->vec[c]);
            bp->vec[3] = 1.0;
            bp->f1 = *f;
            bp->radius = bezt->radius;
            bp->weight = bezt->weight;
            bp++;
          }
        }
        bezt++;
      }
      MEM_delete(nu->bezt);
      nu->bezt = nullptr;
      nu->pntsu = nr;
      nu->pntsv = 1;
      nu->orderu = 4;
      nu->orderv = 1;
      nu->type = type;

      if (type == CU_NURBS) {
        nu->flagu &= CU_NURB_CYCLIC; /* disable all flags except for cyclic */
        nu->flagu |= CU_NURB_BEZIER;
        BKE_nurb_knot_calc_u(nu);
      }
    }
  }
  else if (nu->type == CU_NURBS) {
    if (type == CU_POLY) {
      nu->type = CU_POLY;
      if (nu->knotsu) {
        MEM_delete(nu->knotsu); /* python created nurbs have a knotsu of zero */
      }
      nu->knotsu = nullptr;
      MEM_SAFE_DELETE(nu->knotsv);
    }
    else if (type == CU_BEZIER) { /* to Bezier */
      nr = nu->pntsu / 3;

      if (nr < 2) {
        if (r_err_msg != nullptr) {
          *r_err_msg = "At least 6 points required for conversion";
        }
        return false; /* conversion impossible */
      }

      bezt = MEM_new_array_zeroed<BezTriple>(nr, "setsplinetype2");
      nu->bezt = bezt;
      a = nr;
      bp = nu->bp;
      while (a--) {
        copy_v3_v3(bezt->vec[0], bp->vec);
        bezt->f1 = eBezTriple_Flag(bp->f1);
        bp++;
        copy_v3_v3(bezt->vec[1], bp->vec);
        bezt->f2 = eBezTriple_Flag(bp->f1);
        bp++;
        copy_v3_v3(bezt->vec[2], bp->vec);
        bezt->f3 = eBezTriple_Flag(bp->f1);
        bezt->radius = bp->radius;
        bezt->weight = bp->weight;
        bp++;
        bezt++;
      }
      MEM_delete(nu->bp);
      nu->bp = nullptr;
      MEM_delete(nu->knotsu);
      nu->knotsu = nullptr;
      nu->pntsu = nr;
      nu->type = CU_BEZIER;
    }
  }

  return true;
}

ListBaseT<Nurb> *BKE_curve_nurbs_get(Curve *cu)
{
  if (cu->editnurb) {
    return BKE_curve_editNurbs_get(cu);
  }

  return &cu->nurb;
}

const ListBaseT<Nurb> *BKE_curve_nurbs_get_for_read(const Curve *cu)
{
  if (cu->editnurb) {
    return BKE_curve_editNurbs_get_for_read(cu);
  }

  return &cu->nurb;
}

void BKE_curve_nurb_active_set(Curve *cu, const Nurb *nu)
{
  if (nu == nullptr) {
    cu->actnu = CU_ACT_NONE;
  }
  else {
    BLI_assert(!nu->hide);
    ListBaseT<Nurb> *nurbs = BKE_curve_editNurbs_get(cu);
    cu->actnu = BLI_findindex(nurbs, nu);
  }
}

Nurb *BKE_curve_nurb_active_get(Curve *cu)
{
  ListBaseT<Nurb> *nurbs = BKE_curve_editNurbs_get(cu);
  return static_cast<Nurb *>(BLI_findlink(nurbs, cu->actnu));
}

void *BKE_curve_vert_active_get(Curve *cu)
{
  Nurb *nu = nullptr;
  void *vert = nullptr;

  BKE_curve_nurb_vert_active_get(cu, &nu, &vert);
  return vert;
}

int BKE_curve_nurb_vert_index_get(const Nurb *nu, const void *vert)
{
  if (nu->type == CU_BEZIER) {
    BLI_assert(ARRAY_HAS_ITEM((BezTriple *)vert, nu->bezt, nu->pntsu));
    return static_cast<BezTriple *>(const_cast<void *>(vert)) - nu->bezt;
  }

  BLI_assert(ARRAY_HAS_ITEM((BPoint *)vert, nu->bp, nu->pntsu * nu->pntsv));
  return static_cast<BPoint *>(const_cast<void *>(vert)) - nu->bp;
}

void BKE_curve_nurb_vert_active_set(Curve *cu, const Nurb *nu, const void *vert)
{
  if (nu) {
    BKE_curve_nurb_active_set(cu, nu);

    if (vert) {
      cu->actvert = BKE_curve_nurb_vert_index_get(nu, vert);
    }
    else {
      cu->actvert = CU_ACT_NONE;
    }
  }
  else {
    cu->actnu = cu->actvert = CU_ACT_NONE;
  }
}

bool BKE_curve_nurb_vert_active_get(Curve *cu, Nurb **r_nu, void **r_vert)
{
  Nurb *nu = nullptr;
  void *vert = nullptr;

  if (cu->actvert != CU_ACT_NONE) {
    ListBaseT<Nurb> *nurbs = BKE_curve_editNurbs_get(cu);
    nu = static_cast<Nurb *>(BLI_findlink(nurbs, cu->actnu));

    if (nu) {
      if (nu->type == CU_BEZIER) {
        BLI_assert(nu->pntsu > cu->actvert);
        vert = &nu->bezt[cu->actvert];
      }
      else {
        BLI_assert((nu->pntsu * nu->pntsv) > cu->actvert);
        vert = &nu->bp[cu->actvert];
      }
    }
  }

  *r_nu = nu;
  *r_vert = vert;

  return (*r_vert != nullptr);
}

void BKE_curve_nurb_vert_active_validate(Curve *cu)
{
  Nurb *nu;
  void *vert;

  if (BKE_curve_nurb_vert_active_get(cu, &nu, &vert)) {
    if (nu->type == CU_BEZIER) {
      BezTriple *bezt = static_cast<BezTriple *>(vert);
      if (BEZT_ISSEL_ANY(bezt) == 0) {
        cu->actvert = CU_ACT_NONE;
      }
    }
    else {
      BPoint *bp = static_cast<BPoint *>(vert);
      if ((bp->f1 & SELECT) == 0) {
        cu->actvert = CU_ACT_NONE;
      }
    }

    if (nu->hide) {
      cu->actnu = CU_ACT_NONE;
    }
  }
}

static std::optional<Bounds<float3>> calc_nurblist_bounds(const ListBaseT<Nurb> *nurbs,
                                                          const bool use_radius)
{
  if (nurbs->is_empty()) {
    return std::nullopt;
  }
  float3 min(std::numeric_limits<float>::max());
  float3 max(std::numeric_limits<float>::lowest());
  for (const Nurb &nu : *nurbs) {
    calc_nurb_minmax(&nu, use_radius, min, max);
  }
  return Bounds<float3>{min, max};
}

std::optional<Bounds<float3>> BKE_curve_minmax(const Curve *cu, bool use_radius)
{
  const ListBaseT<Nurb> *nurb_lb = BKE_curve_nurbs_get_for_read(cu);
  const bool is_font = nurb_lb->is_empty() && (cu->len != 0);
  /* For font curves we generate temp list of splines.
   *
   * This is likely to be fine, this function is not supposed to be called
   * often, and it's the only way to get meaningful bounds for fonts.
   */
  if (is_font) {
    ListBaseT<Nurb> temp_nurb_lb{};
    BKE_vfont_to_curve_ex(
        nullptr, *cu, FO_EDIT, &temp_nurb_lb, nullptr, nullptr, nullptr, nullptr, nullptr);
    BLI_SCOPED_DEFER([&]() { BKE_nurbList_free(&temp_nurb_lb); });
    return calc_nurblist_bounds(&temp_nurb_lb, false);
  }

  return calc_nurblist_bounds(nurb_lb, use_radius);
}

bool BKE_curve_center_median(Curve *cu, float cent[3])
{
  ListBaseT<Nurb> *nurb_lb = BKE_curve_nurbs_get(cu);
  int total = 0;

  zero_v3(cent);

  for (Nurb &nu : *nurb_lb) {
    int i;

    if (nu.type == CU_BEZIER) {
      BezTriple *bezt;
      i = nu.pntsu;
      total += i * 3;
      for (bezt = nu.bezt; i--; bezt++) {
        add_v3_v3(cent, bezt->vec[0]);
        add_v3_v3(cent, bezt->vec[1]);
        add_v3_v3(cent, bezt->vec[2]);
      }
    }
    else {
      BPoint *bp;
      i = nu.pntsu * nu.pntsv;
      total += i;
      for (bp = nu.bp; i--; bp++) {
        add_v3_v3(cent, bp->vec);
      }
    }
  }

  if (total) {
    mul_v3_fl(cent, 1.0f / float(total));
  }

  return (total != 0);
}

void BKE_curve_transform_ex(Curve *cu,
                            const float mat[4][4],
                            const bool do_keys,
                            const bool do_props,
                            const float unit_scale)
{
  BPoint *bp;
  BezTriple *bezt;
  int i;

  const bool is_uniform_scaled = is_uniform_scaled_m4(mat);

  for (Nurb &nu : cu->nurb) {
    if (nu.type == CU_BEZIER) {
      i = nu.pntsu;
      for (bezt = nu.bezt; i--; bezt++) {
        mul_m4_v3(mat, bezt->vec[0]);
        mul_m4_v3(mat, bezt->vec[1]);
        mul_m4_v3(mat, bezt->vec[2]);
        if (do_props) {
          bezt->radius *= unit_scale;
        }
        if (!is_uniform_scaled) {
          if (ELEM(bezt->h1, HD_AUTO, HD_AUTO_ANIM) || ELEM(bezt->h2, HD_AUTO, HD_AUTO_ANIM)) {
            bezt->h1 = bezt->h2 = HD_ALIGN;
          }
        }
      }
      BKE_nurb_handles_calc(&nu);
    }
    else {
      i = nu.pntsu * nu.pntsv;
      for (bp = nu.bp; i--; bp++) {
        mul_m4_v3(mat, bp->vec);
        if (do_props) {
          bp->radius *= unit_scale;
        }
      }
    }
  }

  if (do_keys && cu->key) {
    for (KeyBlock &kb : cu->key->block) {
      float *fp = static_cast<float *>(kb.data);
      int n = kb.totelem;

      for (Nurb &nu : cu->nurb) {
        if (nu.type == CU_BEZIER) {
          for (i = nu.pntsu; i && (n -= KEYELEM_ELEM_LEN_BEZTRIPLE) >= 0; i--) {
            mul_m4_v3(mat, &fp[0]);
            mul_m4_v3(mat, &fp[3]);
            mul_m4_v3(mat, &fp[6]);
            if (do_props) {
              fp[10] *= unit_scale; /* radius */
            }
            fp += KEYELEM_FLOAT_LEN_BEZTRIPLE;
          }
        }
        else {
          for (i = nu.pntsu * nu.pntsv; i && (n -= KEYELEM_ELEM_LEN_BPOINT) >= 0; i--) {
            mul_m4_v3(mat, fp);
            if (do_props) {
              fp[4] *= unit_scale; /* radius */
            }
            fp += KEYELEM_FLOAT_LEN_BPOINT;
          }
        }
      }
    }
  }
}

void BKE_curve_transform(Curve *cu, const float mat[4][4], const bool do_keys, const bool do_props)
{
  float unit_scale = mat4_to_scale(mat);
  BKE_curve_transform_ex(cu, mat, do_keys, do_props, unit_scale);
}

void BKE_curve_translate(Curve *cu, const float offset[3], const bool do_keys)
{
  ListBaseT<Nurb> *nurb_lb = BKE_curve_nurbs_get(cu);

  for (Nurb &nu : *nurb_lb) {
    if (nu.type == CU_BEZIER) {
      int i = nu.pntsu;
      for (BezTriple *bezt = nu.bezt; i--; bezt++) {
        add_v3_v3(bezt->vec[0], offset);
        add_v3_v3(bezt->vec[1], offset);
        add_v3_v3(bezt->vec[2], offset);
      }
    }
    else {
      int i = nu.pntsu * nu.pntsv;
      for (BPoint *bp = nu.bp; i--; bp++) {
        add_v3_v3(bp->vec, offset);
      }
    }
  }

  if (do_keys && cu->key) {
    for (KeyBlock &kb : cu->key->block) {
      float *fp = static_cast<float *>(kb.data);
      int n = kb.totelem;

      for (Nurb &nu : cu->nurb) {
        if (nu.type == CU_BEZIER) {
          for (int i = nu.pntsu; i && (n -= KEYELEM_ELEM_LEN_BEZTRIPLE) >= 0; i--) {
            add_v3_v3(&fp[0], offset);
            add_v3_v3(&fp[3], offset);
            add_v3_v3(&fp[6], offset);
            fp += KEYELEM_FLOAT_LEN_BEZTRIPLE;
          }
        }
        else {
          for (int i = nu.pntsu * nu.pntsv; i && (n -= KEYELEM_ELEM_LEN_BPOINT) >= 0; i--) {
            add_v3_v3(fp, offset);
            fp += KEYELEM_FLOAT_LEN_BPOINT;
          }
        }
      }
    }
  }
}

void BKE_curve_material_index_remove(Curve *cu, int index)
{
  if (cu->ob_type == OB_FONT) {
    CharInfo *info = cu->strinfo;
    for (int i = cu->len_char32 - 1; i >= 0; i--, info++) {
      if (info->mat_nr && info->mat_nr >= index) {
        info->mat_nr--;
      }
    }
  }
  else {
    for (Nurb &nu : cu->nurb) {
      if (nu.mat_nr && nu.mat_nr >= index) {
        nu.mat_nr--;
      }
    }
  }
}

bool BKE_curve_material_index_used(const Curve *cu, int index)
{
  if (cu->ob_type == OB_FONT) {
    const CharInfo *info = cu->strinfo;
    for (int i = cu->len_char32 - 1; i >= 0; i--, info++) {
      if (info->mat_nr == index) {
        return true;
      }
    }
  }
  else {
    for (const Nurb &nu : cu->nurb) {
      if (nu.mat_nr == index) {
        return true;
      }
    }
  }

  return false;
}

void BKE_curve_material_index_clear(Curve *cu)
{
  if (cu->ob_type == OB_FONT) {
    CharInfo *info = cu->strinfo;
    for (int i = cu->len_char32 - 1; i >= 0; i--, info++) {
      info->mat_nr = 0;
    }
  }
  else {
    for (Nurb &nu : cu->nurb) {
      nu.mat_nr = 0;
    }
  }
}

bool BKE_curve_material_index_validate(Curve *cu)
{
  bool is_valid = true;

  if (cu->ob_type == OB_FONT) {
    CharInfo *info = cu->strinfo;
    const int max_idx = max_ii(0, cu->totcol); /* OB_FONT use 1 as first mat index, not 0!!! */
    int i;
    for (i = cu->len_char32 - 1; i >= 0; i--, info++) {
      if (info->mat_nr > max_idx) {
        info->mat_nr = 0;
        is_valid = false;
      }
    }
  }
  else {
    const int max_idx = max_ii(0, cu->totcol - 1);
    for (Nurb &nu : cu->nurb) {
      if (nu.mat_nr > max_idx) {
        nu.mat_nr = 0;
        is_valid = false;
      }
    }
  }

  if (!is_valid) {
    DEG_id_tag_update(&cu->id, ID_RECALC_GEOMETRY);
    return true;
  }
  return false;
}

void BKE_curve_material_remap(Curve *cu, const uint *remap, uint remap_len)
{
  const short remap_len_short = short(remap_len);

#define MAT_NR_REMAP(n) \
  if (n < remap_len_short) { \
    BLI_assert(n >= 0 && remap[n] < remap_len_short); \
    n = remap[n]; \
  } \
  ((void)0)

  if (cu->ob_type == OB_FONT) {
    CharInfo *strinfo;
    int charinfo_len, i;

    if (cu->editfont) {
      EditFont *ef = cu->editfont;
      strinfo = ef->textbufinfo;
      charinfo_len = ef->len;
    }
    else {
      strinfo = cu->strinfo;
      charinfo_len = cu->len_char32;
    }

    for (i = 0; i <= charinfo_len; i++) {
      MAT_NR_REMAP(strinfo[i].mat_nr);
    }
  }
  else {
    ListBaseT<Nurb> *nurbs = BKE_curve_editNurbs_get(cu);

    if (nurbs) {
      for (Nurb &nu : *nurbs) {
        MAT_NR_REMAP(nu.mat_nr);
      }
    }
  }

#undef MAT_NR_REMAP
}

void BKE_curve_smooth_flag_set(Curve *cu, const bool use_smooth)
{
  if (use_smooth) {
    for (Nurb &nu : cu->nurb) {
      nu.flag |= CU_SMOOTH;
    }
  }
  else {
    for (Nurb &nu : cu->nurb) {
      nu.flag &= ~CU_SMOOTH;
    }
  }
}

void BKE_curve_rect_from_textbox(const Curve *cu, const TextBox *tb, rctf *r_rect)
{
  r_rect->xmin = cu->xof + tb->x;
  r_rect->ymax = cu->yof + tb->y + cu->fsize;

  r_rect->xmax = r_rect->xmin + tb->w;
  r_rect->ymin = r_rect->ymax - tb->h;
}

void BKE_curve_correct_bezpart(const float v1[2], float v2[2], float v3[2], const float v4[2])
{
  float h1[2], h2[2], len1, len2, len, fac;

  /* Calculate handle deltas. */
  h1[0] = v1[0] - v2[0];
  h1[1] = v1[1] - v2[1];

  h2[0] = v4[0] - v3[0];
  h2[1] = v4[1] - v3[1];

  /* Calculate distances:
   * - len  = span of time between keyframes
   * - len1 = length of handle of start key
   * - len2 = length of handle of end key
   */
  len = v4[0] - v1[0];
  len1 = fabsf(h1[0]);
  len2 = fabsf(h2[0]);

  /* If the handles have no length, no need to do any corrections. */
  if ((len1 + len2) == 0.0f) {
    return;
  }

  /* the two handles cross over each other, so force them
   * apart using the proportion they overlap
   */
  if ((len1 + len2) > len) {
    fac = len / (len1 + len2);

    v2[0] = (v1[0] - fac * h1[0]);
    v2[1] = (v1[1] - fac * h1[1]);

    v3[0] = (v4[0] - fac * h2[0]);
    v3[1] = (v4[1] - fac * h2[1]);
  }
}

std::optional<int> Curve::material_index_max() const
{
  if (this->nurb.is_empty()) {
    return std::nullopt;
  }
  int max_index = 0;
  for (const Nurb &nurb : this->nurb) {
    max_index = std::max<int>(max_index, nurb.mat_nr);
  }
  return clamp_i(max_index, 0, MAXMAT);
}

/* **** Depsgraph evaluation **** */

void BKE_curve_eval_geometry(Depsgraph *depsgraph, Curve *curve)
{
  DEG_debug_print_eval(depsgraph, __func__, curve->id.name, curve);
  BKE_curve_texspace_calc(curve);
  if (DEG_is_active(depsgraph)) {
    Curve *curve_orig = DEG_get_original(curve);
    if (curve->texspace_flag & CU_TEXSPACE_FLAG_AUTO_EVALUATED) {
      curve_orig->texspace_flag |= CU_TEXSPACE_FLAG_AUTO_EVALUATED;
      copy_v3_v3(curve_orig->texspace_location, curve->texspace_location);
      copy_v3_v3(curve_orig->texspace_size, curve->texspace_size);
    }
  }
}

/* Draw Engine */

void (*BKE_curve_batch_cache_dirty_tag_cb)(Curve *cu, int mode) = nullptr;
void (*BKE_curve_batch_cache_free_cb)(Curve *cu) = nullptr;

void BKE_curve_batch_cache_dirty_tag(Curve *cu, int mode)
{
  if (cu->batch_cache) {
    BKE_curve_batch_cache_dirty_tag_cb(cu, mode);
  }
}
void BKE_curve_batch_cache_free(Curve *cu)
{
  if (cu->batch_cache) {
    BKE_curve_batch_cache_free_cb(cu);
  }
}

}  // namespace blender
