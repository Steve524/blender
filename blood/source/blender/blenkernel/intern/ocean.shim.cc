/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ocean.blood`. */

#include <cmath>
#include <cstring>

#include "MEM_guardedalloc.h"

#include "DNA_modifier_types.h"
#include "DNA_scene_types.h"

#include "BLI_path_utils.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"
#include "BLI_utildefines.hh"

#include "BKE_image.hh"
#include "BKE_image_format.hh"
#include "BKE_image_save.hh"
#include "BKE_ocean.h"
#include "ocean_intern.h"

#include "../ocean_view.hh"
#include "ocean_sea.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "RE_texture.h"

namespace blender {

#ifdef WITH_OCEANSIM

/* Ocean code */

using BloodComplex = blender_ocean_Complex;
using BloodSample = blender_ocean_Sample;
static_assert(sizeof(BloodComplex) == sizeof(fftw_complex));

static BloodComplex *blood_complex(fftw_complex *data)
{
  return reinterpret_cast<BloodComplex *>(data);
}

static BloodSample *blood_sample(OceanResult *ocr)
{
  return reinterpret_cast<BloodSample *>(ocr);
}

/* Number of values in the grids for FFTW's complex input. */
static size_t ocean_half_size(const Ocean *o)
{
  return size_t(o->_M) * (1 + size_t(o->_N) / 2);
}

static size_t ocean_full_size(const Ocean *o)
{
  return size_t(o->_M) * size_t(o->_N);
}

/* What #BKE_ocean_add makes. Sampling happens for every vertex, so Blood's view of the grids is
 * kept instead of filled in for every sample. */
struct BloodOcean : public Ocean {
  blender_ocean_Grids grids;
};

static const blender_ocean_Grids &ocean_grids(const Ocean *o)
{
  return static_cast<const BloodOcean *>(o)->grids;
}

/* Call this when the grids, their size or `_N_y` changed. */
static void ocean_grids_update(Ocean *o)
{
  blender_ocean_Grids &grids = static_cast<BloodOcean *>(o)->grids;
  grids.m = o->_M;
  grids.n = o->_N;
  grids.normal_y = float(o->_N_y);
  grids.has_height = o->_do_disp_y != 0;
  grids.has_chop = o->_do_chop != 0;
  grids.has_normals = o->_do_normals != 0;
  grids.has_jacobian = o->_do_jacobian != 0;
  grids.disp_x = uint64_t(o->_disp_x);
  grids.disp_y = uint64_t(o->_disp_y);
  grids.disp_z = uint64_t(o->_disp_z);
  grids.normal_x = uint64_t(o->_N_x);
  grids.normal_z = uint64_t(o->_N_z);
  grids.jxx = uint64_t(o->_Jxx);
  grids.jzz = uint64_t(o->_Jzz);
  grids.jxz = uint64_t(o->_Jxz);
}

void ocean_read_grids(Ocean *oc, FunctionRef<void(const blender_ocean_Grids &grids)> fn)
{
  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_READ);
  fn(ocean_grids(oc));
  BLI_rw_mutex_unlock(&oc->oceanmutex);
}

float BKE_ocean_jminus_to_foam(float jminus, float coverage)
{
  return bld_ocean_jminus_to_foam(jminus, coverage);
}

void BKE_ocean_eval_uv(Ocean *oc, OceanResult *ocr, float u, float v)
{
  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_READ);
  bld_ocean_eval_uv(&ocean_grids(oc), blood_sample(ocr), u, v);
  BLI_rw_mutex_unlock(&oc->oceanmutex);
}

void BKE_ocean_eval_uv_catrom(Ocean *oc, OceanResult *ocr, float u, float v)
{
  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_READ);
  bld_ocean_eval_uv_catrom(&ocean_grids(oc), blood_sample(ocr), u, v);
  BLI_rw_mutex_unlock(&oc->oceanmutex);
}

void BKE_ocean_eval_xz(Ocean *oc, OceanResult *ocr, float x, float z)
{
  BKE_ocean_eval_uv(oc, ocr, x / oc->_Lx, z / oc->_Lz);
}

void BKE_ocean_eval_xz_catrom(Ocean *oc, OceanResult *ocr, float x, float z)
{
  BKE_ocean_eval_uv_catrom(oc, ocr, x / oc->_Lx, z / oc->_Lz);
}

void BKE_ocean_eval_ij(Ocean *oc, OceanResult *ocr, int i, int j)
{
  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_READ);
  bld_ocean_eval_ij(&ocean_grids(oc), blood_sample(ocr), i, j);
  BLI_rw_mutex_unlock(&oc->oceanmutex);
}

struct OceanSimulateData {
  Ocean *o;
  float t;
  float scale;
  float chop_amount;
};

static void ocean_compute_htilda(void *__restrict userdata,
                                 const int i,
                                 const TaskParallelTLS *__restrict /*tls*/)
{
  OceanSimulateData *osd = static_cast<OceanSimulateData *>(userdata);
  const Ocean *o = osd->o;
  const size_t len = 1 + size_t(o->_N) / 2;
  const size_t half = size_t(i) * len;
  const size_t full = size_t(i) * size_t(o->_N);
  bld_ocean_waves_at(o->_depth,
                     osd->t,
                     osd->scale,
                     o->_k + half,
                     len,
                     blood_complex(o->_h0 + full),
                     len,
                     blood_complex(o->_h0_minus + full),
                     len,
                     blood_complex(o->_htilda + half),
                     len,
                     blood_complex(o->_fft_in + half),
                     len);
}

/* What to compute from the waves. Must match the constants in `ocean.blood`. */
enum OceanDerive {
  OCEAN_DISP_X = 0,
  OCEAN_DISP_Z = 1,
  OCEAN_JACOBIAN_XX = 2,
  OCEAN_JACOBIAN_ZZ = 3,
  OCEAN_JACOBIAN_XZ = 4,
  OCEAN_NORMAL_X = 5,
  OCEAN_NORMAL_Z = 6,
};

/* Fill `fft_in`, then run the plan on it. */
static void ocean_derive(TaskPool *__restrict pool,
                         const OceanDerive what,
                         fftw_complex *fft_in,
                         const fftw_plan plan)
{
  OceanSimulateData *osd = static_cast<OceanSimulateData *>(BLI_task_pool_user_data(pool));
  const Ocean *o = osd->o;
  const size_t half = ocean_half_size(o);
  bld_ocean_derive(what,
                   osd->scale,
                   osd->chop_amount,
                   o->_kx,
                   size_t(o->_M),
                   o->_kz,
                   size_t(o->_N),
                   o->_k,
                   half,
                   blood_complex(o->_htilda),
                   half,
                   blood_complex(fft_in),
                   half);
  fftw_execute(plan);
}

static const Ocean *ocean_from_pool(TaskPool *__restrict pool)
{
  return static_cast<OceanSimulateData *>(BLI_task_pool_user_data(pool))->o;
}

static void ocean_compute_displacement_y(TaskPool *__restrict pool, void * /*taskdata*/)
{
  fftw_execute(ocean_from_pool(pool)->_disp_y_plan);
}

static void ocean_compute_displacement_x(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_DISP_X, o->_fft_in_x, o->_disp_x_plan);
}

static void ocean_compute_displacement_z(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_DISP_Z, o->_fft_in_z, o->_disp_z_plan);
}

static void ocean_compute_jacobian_jxx(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_JACOBIAN_XX, o->_fft_in_jxx, o->_Jxx_plan);
  bld_ocean_add_one(o->_Jxx, ocean_full_size(o));
}

static void ocean_compute_jacobian_jzz(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_JACOBIAN_ZZ, o->_fft_in_jzz, o->_Jzz_plan);
  bld_ocean_add_one(o->_Jzz, ocean_full_size(o));
}

static void ocean_compute_jacobian_jxz(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_JACOBIAN_XZ, o->_fft_in_jxz, o->_Jxz_plan);
}

static void ocean_compute_normal_x(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_NORMAL_X, o->_fft_in_nx, o->_N_x_plan);
}

static void ocean_compute_normal_z(TaskPool *__restrict pool, void * /*taskdata*/)
{
  const Ocean *o = ocean_from_pool(pool);
  ocean_derive(pool, OCEAN_NORMAL_Z, o->_fft_in_nz, o->_N_z_plan);
}

bool BKE_ocean_is_valid(const Ocean *o)
{
  return o->_k != nullptr;
}

void BKE_ocean_simulate(Ocean *o, float t, float scale, float chop_amount)
{
  TaskPool *pool;

  OceanSimulateData osd;

  scale *= o->normalize_factor;

  osd.o = o;
  osd.t = t;
  osd.scale = scale;
  osd.chop_amount = chop_amount;

  pool = BLI_task_pool_create(&osd, TASK_PRIORITY_HIGH);

  BLI_rw_mutex_lock(&o->oceanmutex, THREAD_LOCK_WRITE);

  /* Note about multi-threading here: we have to run a first set of computations (htilda one)
   * before we can run all others, since they all depend on it.
   * So we make a first parallelized forloop run for htilda,
   * and then pack all other computations into a set of parallel tasks.
   * This is not optimal in all cases,
   * but remains reasonably simple and should be OK most of the time. */

  /* compute a new htilda */
  TaskParallelSettings settings;
  BLI_parallel_range_settings_defaults(&settings);
  settings.use_threading = (o->_M > 16);
  BLI_task_parallel_range(0, o->_M, &osd, ocean_compute_htilda, &settings);

  if (o->_do_disp_y) {
    BLI_task_pool_push(pool, ocean_compute_displacement_y, nullptr, false, nullptr);
  }

  if (o->_do_chop) {
    BLI_task_pool_push(pool, ocean_compute_displacement_x, nullptr, false, nullptr);
    BLI_task_pool_push(pool, ocean_compute_displacement_z, nullptr, false, nullptr);
  }

  if (o->_do_jacobian) {
    BLI_task_pool_push(pool, ocean_compute_jacobian_jxx, nullptr, false, nullptr);
    BLI_task_pool_push(pool, ocean_compute_jacobian_jzz, nullptr, false, nullptr);
    BLI_task_pool_push(pool, ocean_compute_jacobian_jxz, nullptr, false, nullptr);
  }

  if (o->_do_normals) {
    BLI_task_pool_push(pool, ocean_compute_normal_x, nullptr, false, nullptr);
    BLI_task_pool_push(pool, ocean_compute_normal_z, nullptr, false, nullptr);
    o->_N_y = 1.0f / scale;
  }

  BLI_task_pool_work_and_wait(pool);

  ocean_grids_update(o);
  BLI_rw_mutex_unlock(&o->oceanmutex);

  BLI_task_pool_free(pool);
}

static void set_height_normalize_factor(Ocean *oc)
{
  if (!oc->_do_disp_y) {
    return;
  }

  oc->normalize_factor = 1.0;

  BKE_ocean_simulate(oc, 0.0, 1.0, 0);

  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_READ);

  const float factor = bld_ocean_normalize_factor(oc->_disp_y, ocean_full_size(oc));

  BLI_rw_mutex_unlock(&oc->oceanmutex);

  oc->normalize_factor = factor;
}

Ocean *BKE_ocean_add()
{
  Ocean *oc = MEM_new_zeroed<BloodOcean>("ocean sim data");

  BLI_rw_mutex_init(&oc->oceanmutex);

  return oc;
}

bool BKE_ocean_ensure(OceanModifierData *omd, const int resolution)
{
  if (omd->ocean) {
    /* Check that the ocean has the same resolution than we want now. */
    if (omd->ocean->_M == resolution * resolution) {
      return false;
    }

    BKE_ocean_free(omd->ocean);
  }

  omd->ocean = BKE_ocean_add();
  BKE_ocean_init_from_modifier(omd->ocean, omd, resolution);
  return true;
}

bool BKE_ocean_init_from_modifier(Ocean *ocean, OceanModifierData const *omd, const int resolution)
{
  short do_heightfield, do_chop, do_normals, do_jacobian, do_spray;

  do_heightfield = true;
  do_chop = (omd->chop_amount > 0);
  do_normals = (omd->flag & MOD_OCEAN_GENERATE_NORMALS);
  do_jacobian = (omd->flag & MOD_OCEAN_GENERATE_FOAM);
  do_spray = do_jacobian && (omd->flag & MOD_OCEAN_GENERATE_SPRAY);

  BKE_ocean_free_data(ocean);

  return BKE_ocean_init(ocean,
                        resolution * resolution,
                        resolution * resolution,
                        omd->spatial_size,
                        omd->spatial_size,
                        omd->wind_velocity,
                        omd->smallest_wave,
                        1.0,
                        omd->wave_direction,
                        omd->damp,
                        omd->wave_alignment,
                        omd->depth,
                        omd->time,
                        omd->spectrum,
                        omd->fetch_jonswap,
                        omd->sharpen_peak_jonswap,
                        do_heightfield,
                        do_chop,
                        do_spray,
                        do_normals,
                        do_jacobian,
                        omd->seed);
}

bool BKE_ocean_init(Ocean *o,
                    int M,
                    int N,
                    float Lx,
                    float Lz,
                    float V,
                    float l,
                    float A,
                    float w,
                    float damp,
                    float alignment,
                    float depth,
                    float time,
                    int spectrum,
                    float fetch_jonswap,
                    float sharpen_peak_jonswap,
                    short do_height_field,
                    short do_chop,
                    short do_spray,
                    short do_normals,
                    short do_jacobian,
                    int seed)
{
  BLI_rw_mutex_lock(&o->oceanmutex, THREAD_LOCK_WRITE);

  o->_M = M;
  o->_N = N;
  o->_V = V;
  o->_l = l;
  o->_A = A;
  o->_w = w;
  o->_damp_reflections = 1.0f - damp;
  o->_wind_alignment = alignment * 10.0f;
  o->_depth = depth;
  o->_Lx = Lx;
  o->_Lz = Lz;
  o->_wx = cos(w);
  o->_wz = -sin(w);        /* wave direction */
  o->_L = V * V / GRAVITY; /* largest wave for a given velocity V */
  o->time = time;

  /* Spectrum to use. */
  o->_spectrum = spectrum;

  /* Common JONSWAP parameters. */
  o->_fetch_jonswap = fetch_jonswap;
  o->_sharpen_peak_jonswap = sharpen_peak_jonswap * 10.0f;

  /* NOTE: most modifiers don't account for failure to allocate.
   * In this case however a large resolution can easily perform large allocations that fail,
   * support early exiting in this case. */
  if ((o->_k = MEM_new_array_uninitialized<float>(size_t(M) * (1 + size_t(N) / 2), "ocean_k")) &&
      (o->_h0 = MEM_new_array_uninitialized<fftw_complex>(size_t(M) * size_t(N), "ocean_h0")) &&
      (o->_h0_minus = MEM_new_array_uninitialized<fftw_complex>(size_t(M) * size_t(N),
                                                                "ocean_h0_minus")) &&
      (o->_kx = MEM_new_array_uninitialized<float>(size_t(o->_M), "ocean_kx")) &&
      (o->_kz = MEM_new_array_uninitialized<float>(size_t(o->_N), "ocean_kz")))
  {
    /* Success. */
  }
  else {
    MEM_SAFE_DELETE(o->_k);
    MEM_SAFE_DELETE(o->_h0);
    MEM_SAFE_DELETE(o->_h0_minus);
    MEM_SAFE_DELETE(o->_kx);
    MEM_SAFE_DELETE(o->_kz);

    BLI_rw_mutex_unlock(&o->oceanmutex);
    return false;
  }

  o->_do_disp_y = do_height_field;
  o->_do_normals = do_normals;
  o->_do_spray = do_spray;
  o->_do_chop = do_chop;
  o->_do_jacobian = do_jacobian;

  /* make this robust in the face of erroneous usage */
  if (o->_Lx == 0.0f) {
    o->_Lx = 0.001f;
  }

  if (o->_Lz == 0.0f) {
    o->_Lz = 0.001f;
  }

  bld_ocean_init_frequencies(o->_Lx, o->_kx, size_t(o->_M));
  bld_ocean_init_frequencies(o->_Lz, o->_kz, size_t(o->_N));
  bld_ocean_init_lengths(o->_kx, size_t(o->_M), o->_kz, size_t(o->_N), o->_k, ocean_half_size(o));

  /* Every value has its own random seed, so rows don't depend on each other. */
  const blender_ocean_spectrum_Sea sea = ocean_sea(o);
  threading::parallel_for(IndexRange(o->_M), 4, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const size_t len = size_t(o->_N);
      bld_ocean_init_waves(&sea,
                           o->_spectrum,
                           seed,
                           o->_kx[i],
                           o->_kz,
                           len,
                           blood_complex(o->_h0 + size_t(i) * len),
                           len,
                           blood_complex(o->_h0_minus + size_t(i) * len),
                           len);
    }
  });

  o->_fft_in = MEM_new_array_uninitialized<fftw_complex>(size_t(o->_M) * (1 + size_t(o->_N) / 2),
                                                         "ocean_fft_in");
  o->_htilda = MEM_new_array_uninitialized<fftw_complex>(size_t(o->_M) * (1 + size_t(o->_N) / 2),
                                                         "ocean_htilda");

  BLI_thread_lock(LOCK_FFTW);

  if (o->_do_disp_y) {
    o->_disp_y = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N),
                                                     "ocean_disp_y");
    o->_disp_y_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in, o->_disp_y, FFTW_ESTIMATE);
  }

  if (o->_do_normals) {
    o->_fft_in_nx = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_nx");
    o->_fft_in_nz = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_nz");

    o->_N_x = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N), "ocean_N_x");
    // o->_N_y = (float *) fftwf_malloc(o->_M * o->_N * sizeof(float)); /* (MEM01) */
    o->_N_z = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N), "ocean_N_z");

    o->_N_x_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_nx, o->_N_x, FFTW_ESTIMATE);
    o->_N_z_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_nz, o->_N_z, FFTW_ESTIMATE);
  }

  if (o->_do_chop) {
    o->_fft_in_x = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_x");
    o->_fft_in_z = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_z");

    o->_disp_x = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N),
                                                     "ocean_disp_x");
    o->_disp_z = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N),
                                                     "ocean_disp_z");

    o->_disp_x_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_x, o->_disp_x, FFTW_ESTIMATE);
    o->_disp_z_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_z, o->_disp_z, FFTW_ESTIMATE);
  }
  if (o->_do_jacobian) {
    o->_fft_in_jxx = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_jxx");
    o->_fft_in_jzz = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_jzz");
    o->_fft_in_jxz = MEM_new_array_uninitialized<fftw_complex>(
        size_t(o->_M) * (1 + size_t(o->_N) / 2), "ocean_fft_in_jxz");

    o->_Jxx = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N), "ocean_Jxx");
    o->_Jzz = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N), "ocean_Jzz");
    o->_Jxz = MEM_new_array_uninitialized<double>(size_t(o->_M) * size_t(o->_N), "ocean_Jxz");

    o->_Jxx_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_jxx, o->_Jxx, FFTW_ESTIMATE);
    o->_Jzz_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_jzz, o->_Jzz, FFTW_ESTIMATE);
    o->_Jxz_plan = fftw_plan_dft_c2r_2d(o->_M, o->_N, o->_fft_in_jxz, o->_Jxz, FFTW_ESTIMATE);
  }

  BLI_thread_unlock(LOCK_FFTW);

  ocean_grids_update(o);
  BLI_rw_mutex_unlock(&o->oceanmutex);

  set_height_normalize_factor(o);

  return true;
}

void BKE_ocean_free_data(Ocean *oc)
{
  if (!oc) {
    return;
  }

  BLI_rw_mutex_lock(&oc->oceanmutex, THREAD_LOCK_WRITE);

  BLI_thread_lock(LOCK_FFTW);

  if (oc->_do_disp_y) {
    fftw_destroy_plan(oc->_disp_y_plan);
    MEM_delete(oc->_disp_y);
  }

  if (oc->_do_normals) {
    MEM_delete(oc->_fft_in_nx);
    MEM_delete(oc->_fft_in_nz);
    fftw_destroy_plan(oc->_N_x_plan);
    fftw_destroy_plan(oc->_N_z_plan);
    MEM_delete(oc->_N_x);
    // fftwf_free(oc->_N_y); /* (MEM01) */
    MEM_delete(oc->_N_z);
  }

  if (oc->_do_chop) {
    MEM_delete(oc->_fft_in_x);
    MEM_delete(oc->_fft_in_z);
    fftw_destroy_plan(oc->_disp_x_plan);
    fftw_destroy_plan(oc->_disp_z_plan);
    MEM_delete(oc->_disp_x);
    MEM_delete(oc->_disp_z);
  }

  if (oc->_do_jacobian) {
    MEM_delete(oc->_fft_in_jxx);
    MEM_delete(oc->_fft_in_jzz);
    MEM_delete(oc->_fft_in_jxz);
    fftw_destroy_plan(oc->_Jxx_plan);
    fftw_destroy_plan(oc->_Jzz_plan);
    fftw_destroy_plan(oc->_Jxz_plan);
    MEM_delete(oc->_Jxx);
    MEM_delete(oc->_Jzz);
    MEM_delete(oc->_Jxz);
  }

  BLI_thread_unlock(LOCK_FFTW);

  if (oc->_fft_in) {
    MEM_delete(oc->_fft_in);
  }

  /* check that ocean data has been initialized */
  if (oc->_htilda) {
    MEM_delete(oc->_htilda);
    MEM_delete(oc->_k);
    MEM_delete(oc->_h0);
    MEM_delete(oc->_h0_minus);
    MEM_delete(oc->_kx);
    MEM_delete(oc->_kz);
  }

  BLI_rw_mutex_unlock(&oc->oceanmutex);
}

void BKE_ocean_free(Ocean *oc)
{
  if (!oc) {
    return;
  }

  BKE_ocean_free_data(oc);
  BLI_rw_mutex_end(&oc->oceanmutex);

  MEM_delete(static_cast<BloodOcean *>(oc));
}

/* ********* Baking/Caching ********* */

#  define CACHE_TYPE_DISPLACE 1
#  define CACHE_TYPE_FOAM 2
#  define CACHE_TYPE_NORMAL 3
#  define CACHE_TYPE_SPRAY 4
#  define CACHE_TYPE_SPRAY_INVERSE 5

static void cache_filepath(
    char *filepath, const char *dirname, const char *relbase, int frame, int type)
{
  char cachepath[FILE_MAX];
  const char *filename;

  switch (type) {
    case CACHE_TYPE_FOAM:
      filename = "foam_";
      break;
    case CACHE_TYPE_NORMAL:
      filename = "normal_";
      break;
    case CACHE_TYPE_SPRAY:
      filename = "spray_";
      break;
    case CACHE_TYPE_SPRAY_INVERSE:
      filename = "spray_inverse_";
      break;
    case CACHE_TYPE_DISPLACE:
    default:
      filename = "disp_";
      break;
  }

  BLI_path_join(cachepath, dirname, filename);

  const Vector<bke::path_templates::Error> errors = BKE_image_path_from_imtype(
      filepath, cachepath, relbase, nullptr, frame, R_IMF_IMTYPE_OPENEXR, true, true, "");
  BLI_assert_msg(errors.is_empty(),
                 "Path parsing errors should only occur when a variable map is provided.");
  UNUSED_VARS_NDEBUG(errors);
}

void BKE_ocean_free_cache(OceanCache *och)
{
  int i, f = 0;

  if (!och) {
    return;
  }

  if (och->ibufs_disp) {
    for (i = och->start, f = 0; i <= och->end; i++, f++) {
      if (och->ibufs_disp[f]) {
        IMB_freeImBuf(och->ibufs_disp[f]);
      }
    }
    MEM_delete(och->ibufs_disp);
  }

  if (och->ibufs_foam) {
    for (i = och->start, f = 0; i <= och->end; i++, f++) {
      if (och->ibufs_foam[f]) {
        IMB_freeImBuf(och->ibufs_foam[f]);
      }
    }
    MEM_delete(och->ibufs_foam);
  }

  if (och->ibufs_spray) {
    for (i = och->start, f = 0; i <= och->end; i++, f++) {
      if (och->ibufs_spray[f]) {
        IMB_freeImBuf(och->ibufs_spray[f]);
      }
    }
    MEM_delete(och->ibufs_spray);
  }

  if (och->ibufs_spray_inverse) {
    for (i = och->start, f = 0; i <= och->end; i++, f++) {
      if (och->ibufs_spray_inverse[f]) {
        IMB_freeImBuf(och->ibufs_spray_inverse[f]);
      }
    }
    MEM_delete(och->ibufs_spray_inverse);
  }

  if (och->ibufs_norm) {
    for (i = och->start, f = 0; i <= och->end; i++, f++) {
      if (och->ibufs_norm[f]) {
        IMB_freeImBuf(och->ibufs_norm[f]);
      }
    }
    MEM_delete(och->ibufs_norm);
  }

  if (och->time) {
    MEM_delete(och->time);
  }
  MEM_delete(och);
}

static blender_ocean_Image ocean_cache_image(const ImBuf *ibuf)
{
  blender_ocean_Image image = {};
  if (ibuf) {
    image.data = uint64_t(ibuf->float_data());
    image.width = ibuf->x;
    image.height = ibuf->y;
  }
  return image;
}

blender_ocean_Frame ocean_cache_frame(const OceanCache *och, const int f)
{
  blender_ocean_Frame frame = {};
  frame.disp = ocean_cache_image(och->ibufs_disp[f]);
  frame.foam = ocean_cache_image(och->ibufs_foam[f]);
  frame.spray = ocean_cache_image(och->ibufs_spray[f]);
  frame.spray_inverse = ocean_cache_image(och->ibufs_spray_inverse[f]);
  frame.normal = ocean_cache_image(och->ibufs_norm[f]);
  return frame;
}

void BKE_ocean_cache_eval_uv(OceanCache *och, OceanResult *ocr, int f, float u, float v)
{
  const blender_ocean_Frame frame = ocean_cache_frame(och, f);
  bld_ocean_cache_eval_uv(&frame, blood_sample(ocr), och->resolution_x, och->resolution_y, u, v);
}

void BKE_ocean_cache_eval_ij(OceanCache *och, OceanResult *ocr, int f, int i, int j)
{
  const blender_ocean_Frame frame = ocean_cache_frame(och, f);
  bld_ocean_cache_eval_ij(&frame, blood_sample(ocr), och->resolution_x, och->resolution_y, i, j);
}

OceanCache *BKE_ocean_init_cache(const char *bakepath,
                                 const char *relbase,
                                 int start,
                                 int end,
                                 float wave_scale,
                                 float chop_amount,
                                 float foam_coverage,
                                 float foam_fade,
                                 int resolution)
{
  OceanCache *och = MEM_new_zeroed<OceanCache>("ocean cache data");

  och->bakepath = bakepath;
  och->relbase = relbase;

  och->start = start;
  och->end = end;
  och->duration = (end - start) + 1;
  och->wave_scale = wave_scale;
  och->chop_amount = chop_amount;
  och->foam_coverage = foam_coverage;
  och->foam_fade = foam_fade;
  och->resolution_x = resolution * resolution;
  och->resolution_y = resolution * resolution;

  och->ibufs_disp = MEM_new_array_zeroed<ImBuf *>(och->duration,
                                                  "displacement imbuf pointer array");
  och->ibufs_foam = MEM_new_array_zeroed<ImBuf *>(och->duration, "foam imbuf pointer array");
  och->ibufs_spray = MEM_new_array_zeroed<ImBuf *>(och->duration, "spray imbuf pointer array");
  och->ibufs_spray_inverse = MEM_new_array_zeroed<ImBuf *>(och->duration,
                                                           "spray_inverse imbuf pointer array");
  och->ibufs_norm = MEM_new_array_zeroed<ImBuf *>(och->duration, "normal imbuf pointer array");

  och->time = nullptr;

  return och;
}

void BKE_ocean_simulate_cache(OceanCache *och, int frame)
{
  char filepath[FILE_MAX];

  /* ibufs array is zero based, but filenames are based on frame numbers */
  /* still need to clamp frame numbers to valid range of images on disk though */
  CLAMP(frame, och->start, och->end);
  const int f = frame - och->start; /* shift to 0 based */

  /* if image is already loaded in mem, return */
  if (och->ibufs_disp[f] != nullptr) {
    return;
  }

  /* Use default color spaces since we know for sure cache
   * files were saved with default settings too. */

  cache_filepath(filepath, och->bakepath, och->relbase, frame, CACHE_TYPE_DISPLACE);
  och->ibufs_disp[f] = IMB_load_image_from_filepath(filepath, ImBufFlags::Zero);

  cache_filepath(filepath, och->bakepath, och->relbase, frame, CACHE_TYPE_FOAM);
  och->ibufs_foam[f] = IMB_load_image_from_filepath(filepath, ImBufFlags::Zero);

  cache_filepath(filepath, och->bakepath, och->relbase, frame, CACHE_TYPE_SPRAY);
  och->ibufs_spray[f] = IMB_load_image_from_filepath(filepath, ImBufFlags::Zero);

  cache_filepath(filepath, och->bakepath, och->relbase, frame, CACHE_TYPE_SPRAY_INVERSE);
  och->ibufs_spray_inverse[f] = IMB_load_image_from_filepath(filepath, ImBufFlags::Zero);

  cache_filepath(filepath, och->bakepath, och->relbase, frame, CACHE_TYPE_NORMAL);
  och->ibufs_norm[f] = IMB_load_image_from_filepath(filepath, ImBufFlags::Zero);
}

void BKE_ocean_bake(Ocean *o,
                    OceanCache *och,
                    void (*update_cb)(void *, float progress, int *cancel),
                    void *update_cb_data)
{
  ImageFormatData imf = {};

  int f, i = 0, cancel = 0;
  float progress;

  ImBuf *ibuf_foam, *ibuf_disp, *ibuf_normal, *ibuf_spray, *ibuf_spray_inverse;
  float *prev_foam;
  int res_x = och->resolution_x;
  int res_y = och->resolution_y;
  char filepath[FILE_MAX];

  if (!o) {
    return;
  }

  if (o->_do_jacobian) {
    prev_foam = MEM_new_array_zeroed<float>(size_t(res_x) * size_t(res_y),
                                            "previous frame foam bake data");
  }
  else {
    prev_foam = nullptr;
  }

  /* setup image format */
  imf.imtype = R_IMF_IMTYPE_OPENEXR;
  imf.depth = R_IMF_CHAN_DEPTH_16;
  imf.exr_codec = R_IMF_EXR_CODEC_ZIP;

  for (f = och->start, i = 0; f <= och->end; f++, i++) {

    /* create a new imbuf to store image for this frame */
    ibuf_foam = IMB_allocImBuf(res_x, res_y, ImBufFlags::FloatData);
    ibuf_disp = IMB_allocImBuf(res_x, res_y, ImBufFlags::FloatData);
    ibuf_normal = IMB_allocImBuf(res_x, res_y, ImBufFlags::FloatData);
    ibuf_spray = IMB_allocImBuf(res_x, res_y, ImBufFlags::FloatData);
    ibuf_spray_inverse = IMB_allocImBuf(res_x, res_y, ImBufFlags::FloatData);

    BKE_ocean_simulate(o, och->time[i], och->wave_scale, och->chop_amount);

    /* add new foam */
    float *ibuf_disp_data = ibuf_disp->float_data_for_write();
    float *ibuf_foam_data = ibuf_foam->float_data_for_write();
    float *ibuf_spray_data = ibuf_spray->float_data_for_write();
    float *ibuf_spray_inverse_data = ibuf_spray_inverse->float_data_for_write();
    float *ibuf_normal_data = ibuf_normal->float_data_for_write();
    BLI_rw_mutex_lock(&o->oceanmutex, THREAD_LOCK_READ);
    const blender_ocean_Grids &grids = ocean_grids(o);
    const size_t row_len = size_t(res_x) * 4;
    threading::parallel_for(IndexRange(res_y), 16, [&](const IndexRange range) {
      for (const int64_t y : range) {
        const size_t offset = size_t(y) * row_len;
        const size_t foam_len = o->_do_jacobian ? row_len : 0;
        const size_t spray_len = o->_do_jacobian && o->_do_spray ? row_len : 0;
        bld_ocean_bake_row(&grids,
                           int(y),
                           i == 0,
                           och->foam_coverage,
                           och->foam_fade,
                           prev_foam ? prev_foam + size_t(y) * size_t(res_x) : nullptr,
                           prev_foam ? size_t(res_x) : 0,
                           ibuf_disp_data + offset,
                           row_len,
                           ibuf_foam_data + offset,
                           foam_len,
                           ibuf_spray_data + offset,
                           spray_len,
                           ibuf_spray_inverse_data + offset,
                           spray_len,
                           ibuf_normal_data + offset,
                           o->_do_normals ? row_len : 0);
      }
    });
    BLI_rw_mutex_unlock(&o->oceanmutex);

    /* write the images */
    cache_filepath(filepath, och->bakepath, och->relbase, f, CACHE_TYPE_DISPLACE);
    if (false == BKE_imbuf_write(ibuf_disp, filepath, &imf)) {
      printf("Cannot save Displacement File Output to %s\n", filepath);
    }

    if (o->_do_jacobian) {
      cache_filepath(filepath, och->bakepath, och->relbase, f, CACHE_TYPE_FOAM);
      if (false == BKE_imbuf_write(ibuf_foam, filepath, &imf)) {
        printf("Cannot save Foam File Output to %s\n", filepath);
      }

      if (o->_do_spray) {
        cache_filepath(filepath, och->bakepath, och->relbase, f, CACHE_TYPE_SPRAY);
        if (false == BKE_imbuf_write(ibuf_spray, filepath, &imf)) {
          printf("Cannot save Spray File Output to %s\n", filepath);
        }

        cache_filepath(filepath, och->bakepath, och->relbase, f, CACHE_TYPE_SPRAY_INVERSE);
        if (false == BKE_imbuf_write(ibuf_spray_inverse, filepath, &imf)) {
          printf("Cannot save Spray Inverse File Output to %s\n", filepath);
        }
      }
    }

    if (o->_do_normals) {
      cache_filepath(filepath, och->bakepath, och->relbase, f, CACHE_TYPE_NORMAL);
      if (false == BKE_imbuf_write(ibuf_normal, filepath, &imf)) {
        printf("Cannot save Normal File Output to %s\n", filepath);
      }
    }

    IMB_freeImBuf(ibuf_disp);
    IMB_freeImBuf(ibuf_foam);
    IMB_freeImBuf(ibuf_normal);
    IMB_freeImBuf(ibuf_spray);
    IMB_freeImBuf(ibuf_spray_inverse);

    progress = (f - och->start) / float(och->duration);

    update_cb(update_cb_data, progress, &cancel);

    if (cancel) {
      if (prev_foam) {
        MEM_delete(prev_foam);
      }
      return;
    }
  }

  if (prev_foam) {
    MEM_delete(prev_foam);
  }
  och->baked = 1;
}

#else /* WITH_OCEANSIM */

float BKE_ocean_jminus_to_foam(float /*jminus*/, float /*coverage*/)
{
  return 0.0f;
}

void BKE_ocean_eval_uv(Ocean * /*oc*/, OceanResult * /*ocr*/, float /*u*/, float /*v*/) {}

/* use catmullrom interpolation rather than linear */
void BKE_ocean_eval_uv_catrom(Ocean * /*oc*/, OceanResult * /*ocr*/, float /*u*/, float /*v*/) {}

void BKE_ocean_eval_xz(Ocean * /*oc*/, OceanResult * /*ocr*/, float /*x*/, float /*z*/) {}

void BKE_ocean_eval_xz_catrom(Ocean * /*oc*/, OceanResult * /*ocr*/, float /*x*/, float /*z*/) {}

void BKE_ocean_eval_ij(Ocean * /*oc*/, OceanResult * /*ocr*/, int /*i*/, int /*j*/) {}

void BKE_ocean_simulate(Ocean * /*o*/, float /*t*/, float /*scale*/, float /*chop_amount*/) {}

Ocean *BKE_ocean_add()
{
  Ocean *oc = MEM_new_zeroed<Ocean>("ocean sim data");

  return oc;
}

bool BKE_ocean_init(Ocean * /*o*/,
                    int /*M*/,
                    int /*N*/,
                    float /*Lx*/,
                    float /*Lz*/,
                    float /*V*/,
                    float /*l*/,
                    float /*A*/,
                    float /*w*/,
                    float /*damp*/,
                    float /*alignment*/,
                    float /*depth*/,
                    float /*time*/,
                    int /*spectrum*/,
                    float /*fetch_jonswap*/,
                    float /*sharpen_peak_jonswap*/,
                    short /*do_height_field*/,
                    short /*do_chop*/,
                    short /*do_spray*/,
                    short /*do_normals*/,
                    short /*do_jacobian*/,
                    int /*seed*/)
{
  return false;
}

void BKE_ocean_free_data(Ocean * /*oc*/) {}

void BKE_ocean_free(Ocean *oc)
{
  if (!oc) {
    return;
  }
  MEM_delete(oc);
}

/* ********* Baking/Caching ********* */

void BKE_ocean_free_cache(OceanCache *och)
{
  if (!och) {
    return;
  }

  MEM_delete(och);
}

void BKE_ocean_cache_eval_uv(
    OceanCache * /*och*/, OceanResult * /*ocr*/, int /*f*/, float /*u*/, float /*v*/)
{
}

void BKE_ocean_cache_eval_ij(
    OceanCache * /*och*/, OceanResult * /*ocr*/, int /*f*/, int /*i*/, int /*j*/)
{
}

OceanCache *BKE_ocean_init_cache(const char * /*bakepath*/,
                                 const char * /*relbase*/,
                                 int /*start*/,
                                 int /*end*/,
                                 float /*wave_scale*/,
                                 float /*chop_amount*/,
                                 float /*foam_coverage*/,
                                 float /*foam_fade*/,
                                 int /*resolution*/)
{
  OceanCache *och = MEM_new_zeroed<OceanCache>("ocean cache data");

  return och;
}

void BKE_ocean_simulate_cache(OceanCache * /*och*/, int /*frame*/) {}

void BKE_ocean_bake(Ocean * /*o*/,
                    OceanCache * /*och*/,
                    void (*update_cb)(void *, float progress, int *cancel),
                    void * /*update_cb_data*/)
{
  /* unused */
  (void)update_cb;
}

bool BKE_ocean_init_from_modifier(Ocean * /*ocean*/,
                                  OceanModifierData const * /*omd*/,
                                  int /*resolution*/)
{
  return true;
}

#endif /* WITH_OCEANSIM */

void BKE_ocean_free_modifier_cache(OceanModifierData *omd)
{
  BKE_ocean_free_cache(omd->oceancache);
  omd->oceancache = nullptr;
  omd->cached = false;
}

}  // namespace blender
