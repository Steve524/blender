/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `math_boolean.blood`.
 *
 * The rational versions stay here, because they are arithmetic on GMP's C++ types.
 *
 * The first check of each robust predicate stays here too. It is all that most calls need, and it
 * is cheaper than a call into Blood: without it, a Delaunay triangulation takes 30 to 50% longer.
 */

#include "BLI_compiler_compat.hh"
#include "BLI_math_boolean.hh"
#include "BLI_math_mpq.hh"
#include "BLI_math_vector_types.hh"

#include "blender_blood.h"

namespace blender {

#ifdef WITH_GMP
int orient2d(const mpq2 &a, const mpq2 &b, const mpq2 &c)
{
  mpq_class detleft = (a[0] - c[0]) * (b[1] - c[1]);
  mpq_class detright = (a[1] - c[1]) * (b[0] - c[0]);
  mpq_class det = detleft - detright;
  return sgn(det);
}

int incircle(const mpq2 &a, const mpq2 &b, const mpq2 &c, const mpq2 &d)
{
  mpq_class adx = a[0] - d[0];
  mpq_class bdx = b[0] - d[0];
  mpq_class cdx = c[0] - d[0];
  mpq_class ady = a[1] - d[1];
  mpq_class bdy = b[1] - d[1];
  mpq_class cdy = c[1] - d[1];

  mpq_class bdxcdy = bdx * cdy;
  mpq_class cdxbdy = cdx * bdy;
  mpq_class alift = adx * adx + ady * ady;

  mpq_class cdxady = cdx * ady;
  mpq_class adxcdy = adx * cdy;
  mpq_class blift = bdx * bdx + bdy * bdy;

  mpq_class adxbdy = adx * bdy;
  mpq_class bdxady = bdx * ady;
  mpq_class clift = cdx * cdx + cdy * cdy;

  mpq_class det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) +
                  clift * (adxbdy - bdxady);
  return sgn(det);
}

int orient3d(const mpq3 &a, const mpq3 &b, const mpq3 &c, const mpq3 &d)
{
  mpq_class adx = a[0] - d[0];
  mpq_class bdx = b[0] - d[0];
  mpq_class cdx = c[0] - d[0];
  mpq_class ady = a[1] - d[1];
  mpq_class bdy = b[1] - d[1];
  mpq_class cdy = c[1] - d[1];
  mpq_class adz = a[2] - d[2];
  mpq_class bdz = b[2] - d[2];
  mpq_class cdz = c[2] - d[2];

  mpq_class bdxcdy = bdx * cdy;
  mpq_class cdxbdy = cdx * bdy;

  mpq_class cdxady = cdx * ady;
  mpq_class adxcdy = adx * cdy;

  mpq_class adxbdy = adx * bdy;
  mpq_class bdxady = bdx * ady;

  mpq_class det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
  return sgn(det);
}
#endif /* WITH_GMP */

static_assert(sizeof(double2) == sizeof(blender_math_boolean_Vec2));
static_assert(sizeof(double3) == sizeof(blender_math_boolean_Vec3));

static const blender_math_boolean_Vec2 *ptr(const double2 &v)
{
  return reinterpret_cast<const blender_math_boolean_Vec2 *>(&v);
}

static const blender_math_boolean_Vec3 *ptr(const double3 &v)
{
  return reinterpret_cast<const blender_math_boolean_Vec3 *>(&v);
}

/* -------------------------------------------------------------------- */
/** \name First Checks
 *
 * From Jonathan Shewchuk's `predicates.c`, see `math_boolean.blood`. If the rounding error may
 * have changed the sign, Blood continues with exact arithmetic.
 * \{ */

/** 2^-53, bounds the relative round-off error. */
static constexpr double epsilon = 1.1102230246251565e-16;

static int sgn(const double x)
{
  return (x > 0) ? 1 : ((x < 0) ? -1 : 0);
}

static double absolute(const double x)
{
  return (x >= 0.0) ? x : -x;
}

int orient2d(const double2 &a, const double2 &b, const double2 &c)
{
  constexpr double error_bound = (3.0 + 16.0 * epsilon) * epsilon;
  const double detleft = (a.x - c.x) * (b.y - c.y);
  const double detright = (a.y - c.y) * (b.x - c.x);
  const double det = detleft - detright;

  double detsum;
  if (detleft > 0.0) {
    if (detright <= 0.0) {
      return sgn(det);
    }
    detsum = detleft + detright;
  }
  else if (detleft < 0.0) {
    if (detright >= 0.0) {
      return sgn(det);
    }
    detsum = -detleft - detright;
  }
  else {
    return sgn(det);
  }

  const double errbound = error_bound * detsum;
  if ((det >= errbound) || (-det >= errbound)) {
    return sgn(det);
  }

  return bld_math_boolean_orient2d_adapt(ptr(a), ptr(b), ptr(c), detsum);
}

int orient3d(const double3 &a, const double3 &b, const double3 &c, const double3 &d)
{
  constexpr double error_bound = (7.0 + 56.0 * epsilon) * epsilon;
  const double adx = a.x - d.x;
  const double bdx = b.x - d.x;
  const double cdx = c.x - d.x;
  const double ady = a.y - d.y;
  const double bdy = b.y - d.y;
  const double cdy = c.y - d.y;
  const double adz = a.z - d.z;
  const double bdz = b.z - d.z;
  const double cdz = c.z - d.z;

  const double bdxcdy = bdx * cdy;
  const double cdxbdy = cdx * bdy;

  const double cdxady = cdx * ady;
  const double adxcdy = adx * cdy;

  const double adxbdy = adx * bdy;
  const double bdxady = bdx * ady;

  const double det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);

  const double permanent = (absolute(bdxcdy) + absolute(cdxbdy)) * absolute(adz) +
                           (absolute(cdxady) + absolute(adxcdy)) * absolute(bdz) +
                           (absolute(adxbdy) + absolute(bdxady)) * absolute(cdz);
  const double errbound = error_bound * permanent;
  if ((det > errbound) || (-det > errbound)) {
    return sgn(det);
  }

  return bld_math_boolean_orient3d_adapt(ptr(a), ptr(b), ptr(c), ptr(d), permanent);
}

/** Separate so that the memory costs nothing when the first check is enough. */
BLI_NOINLINE static int incircle_adapt(
    const double2 &a, const double2 &b, const double2 &c, const double2 &d, const double permanent)
{
  double fin1[1152];
  double fin2[1152];
  return bld_math_boolean_incircle_adapt(
      ptr(a), ptr(b), ptr(c), ptr(d), permanent, fin1, 1152, fin2, 1152);
}

int incircle(const double2 &a, const double2 &b, const double2 &c, const double2 &d)
{
  constexpr double error_bound = (10.0 + 96.0 * epsilon) * epsilon;
  const double adx = a.x - d.x;
  const double bdx = b.x - d.x;
  const double cdx = c.x - d.x;
  const double ady = a.y - d.y;
  const double bdy = b.y - d.y;
  const double cdy = c.y - d.y;

  const double bdxcdy = bdx * cdy;
  const double cdxbdy = cdx * bdy;
  const double alift = adx * adx + ady * ady;

  const double cdxady = cdx * ady;
  const double adxcdy = adx * cdy;
  const double blift = bdx * bdx + bdy * bdy;

  const double adxbdy = adx * bdy;
  const double bdxady = bdx * ady;
  const double clift = cdx * cdx + cdy * cdy;

  const double det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) +
                     clift * (adxbdy - bdxady);

  const double permanent = (absolute(bdxcdy) + absolute(cdxbdy)) * alift +
                           (absolute(cdxady) + absolute(adxcdy)) * blift +
                           (absolute(adxbdy) + absolute(bdxady)) * clift;
  const double errbound = error_bound * permanent;
  if ((det > errbound) || (-det > errbound)) {
    return sgn(det);
  }

  return incircle_adapt(a, b, c, d, permanent);
}

int insphere(
    const double3 &a, const double3 &b, const double3 &c, const double3 &d, const double3 &e)
{
  constexpr double error_bound = (16.0 + 224.0 * epsilon) * epsilon;
  const double aex = a.x - e.x;
  const double bex = b.x - e.x;
  const double cex = c.x - e.x;
  const double dex = d.x - e.x;
  const double aey = a.y - e.y;
  const double bey = b.y - e.y;
  const double cey = c.y - e.y;
  const double dey = d.y - e.y;
  const double aez = a.z - e.z;
  const double bez = b.z - e.z;
  const double cez = c.z - e.z;
  const double dez = d.z - e.z;

  const double aexbey = aex * bey;
  const double bexaey = bex * aey;
  const double ab = aexbey - bexaey;
  const double bexcey = bex * cey;
  const double cexbey = cex * bey;
  const double bc = bexcey - cexbey;
  const double cexdey = cex * dey;
  const double dexcey = dex * cey;
  const double cd = cexdey - dexcey;
  const double dexaey = dex * aey;
  const double aexdey = aex * dey;
  const double da = dexaey - aexdey;

  const double aexcey = aex * cey;
  const double cexaey = cex * aey;
  const double ac = aexcey - cexaey;
  const double bexdey = bex * dey;
  const double dexbey = dex * bey;
  const double bd = bexdey - dexbey;

  const double abc = aez * bc - bez * ac + cez * ab;
  const double bcd = bez * cd - cez * bd + dez * bc;
  const double cda = cez * da + dez * ac + aez * cd;
  const double dab = dez * ab + aez * bd + bez * da;

  const double alift = aex * aex + aey * aey + aez * aez;
  const double blift = bex * bex + bey * bey + bez * bez;
  const double clift = cex * cex + cey * cey + cez * cez;
  const double dlift = dex * dex + dey * dey + dez * dez;

  const double det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

  const double aezplus = absolute(aez);
  const double bezplus = absolute(bez);
  const double cezplus = absolute(cez);
  const double dezplus = absolute(dez);
  const double aexbeyplus = absolute(aexbey);
  const double bexaeyplus = absolute(bexaey);
  const double bexceyplus = absolute(bexcey);
  const double cexbeyplus = absolute(cexbey);
  const double cexdeyplus = absolute(cexdey);
  const double dexceyplus = absolute(dexcey);
  const double dexaeyplus = absolute(dexaey);
  const double aexdeyplus = absolute(aexdey);
  const double aexceyplus = absolute(aexcey);
  const double cexaeyplus = absolute(cexaey);
  const double bexdeyplus = absolute(bexdey);
  const double dexbeyplus = absolute(dexbey);
  const double permanent =
      ((cexdeyplus + dexceyplus) * bezplus + (dexbeyplus + bexdeyplus) * cezplus +
       (bexceyplus + cexbeyplus) * dezplus) *
          alift +
      ((dexaeyplus + aexdeyplus) * cezplus + (aexceyplus + cexaeyplus) * dezplus +
       (cexdeyplus + dexceyplus) * aezplus) *
          blift +
      ((aexbeyplus + bexaeyplus) * dezplus + (bexdeyplus + dexbeyplus) * aezplus +
       (dexaeyplus + aexdeyplus) * bezplus) *
          clift +
      ((bexceyplus + cexbeyplus) * aezplus + (cexaeyplus + aexceyplus) * bezplus +
       (aexbeyplus + bexaeyplus) * cezplus) *
          dlift;
  const double errbound = error_bound * permanent;
  if ((det > errbound) || (-det > errbound)) {
    return sgn(det);
  }

  return bld_math_boolean_insphere_adapt(ptr(a), ptr(b), ptr(c), ptr(d), ptr(e), permanent);
}

/** \} */

int orient2d_fast(const double2 &a, const double2 &b, const double2 &c)
{
  return bld_math_boolean_orient2d_fast(ptr(a), ptr(b), ptr(c));
}

int incircle_fast(const double2 &a, const double2 &b, const double2 &c, const double2 &d)
{
  return bld_math_boolean_incircle_fast(ptr(a), ptr(b), ptr(c), ptr(d));
}

int orient3d_fast(const double3 &a, const double3 &b, const double3 &c, const double3 &d)
{
  return bld_math_boolean_orient3d_fast(ptr(a), ptr(b), ptr(c), ptr(d));
}

int insphere_fast(
    const double3 &a, const double3 &b, const double3 &c, const double3 &d, const double3 &e)
{
  return bld_math_boolean_insphere_fast(ptr(a), ptr(b), ptr(c), ptr(d), ptr(e));
}

}  // namespace blender
