/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels are in apic.blood. This has the functions that call them, and the Python interface.
 */

#include "../kernel_shim.hh"

#include "grid.h"
#include "particle.h"

#include <atomic>

namespace Manta {

/** Says which particles were left out, if anyone wants to know. */
static void print_skipped(const int skipped,
                          const BasicParticleSystem &p,
                          const MACGrid &vg,
                          const ParticleDataImpl<int> *ptype,
                          const int exclude,
                          const int boundaryWidth,
                          const char *problem)
{
  if (skipped == 0 || gDebugLevel < 1) {
    return;
  }
  for (IndexInt idx = 0; idx < p.size(); idx++) {
    if (p.isActive(idx) && !(ptype && ((*ptype)[idx] & exclude)) &&
        !vg.isInBounds(p.getPos(idx), boundaryWidth))
    {
      debMsg("Skipping particle at index " << idx << ". Is out of bounds and cannot " << problem,
             1);
    }
  }
}

static void knApicMapLinearVec3ToMACGrid(const BasicParticleSystem &p,
                                         MACGrid &mg,
                                         MACGrid &vg,
                                         const ParticleDataImpl<Vec3> &vp,
                                         const ParticleDataImpl<Vec3> &cpx,
                                         const ParticleDataImpl<Vec3> &cpy,
                                         const ParticleDataImpl<Vec3> &cpz,
                                         const ParticleDataImpl<int> *ptype,
                                         const int exclude,
                                         const int boundaryWidth)
{
  debMsg("Executing kernel knApicMapLinearVec3ToMACGrid ", 3);
  const blender_manta_Size size = blood_size(vg);
  const int skipped = bld_apic_particles_to_mac(&size,
                                                PARTICLES(p),
                                                GRID(mg),
                                                GRID(vg),
                                                VALUES(vp),
                                                VALUES(cpx),
                                                VALUES(cpy),
                                                VALUES(cpz),
                                                VALUES_OR_NONE(ptype),
                                                exclude,
                                                boundaryWidth);
  print_skipped(skipped, p, vg, ptype, exclude, boundaryWidth, "be applied to grid.");
}

void apicMapPartsToMAC(const FlagGrid &flags,
                       MACGrid &vel,
                       const BasicParticleSystem &parts,
                       const ParticleDataImpl<Vec3> &partVel,
                       const ParticleDataImpl<Vec3> &cpx,
                       const ParticleDataImpl<Vec3> &cpy,
                       const ParticleDataImpl<Vec3> &cpz,
                       MACGrid *mass = nullptr,
                       const ParticleDataImpl<int> *ptype = nullptr,
                       const int exclude = 0,
                       const int boundaryWidth = 0)
{
  // affine map: let's assume that the particle mass is constant, 1.0
  MACGrid tmpmass(vel.getParent());

  tmpmass.clear();
  vel.clear();

  knApicMapLinearVec3ToMACGrid(
      parts, tmpmass, vel, partVel, cpx, cpy, cpz, ptype, exclude, boundaryWidth);
  tmpmass.stomp(VECTOR_EPSILON);
  vel.safeDivide(tmpmass);

  if (mass)
    (*mass).swap(tmpmass);
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "apicMapPartsToMAC", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const BasicParticleSystem &parts = *_args.getPtr<BasicParticleSystem>("parts", 2, &_lock);
      const ParticleDataImpl<Vec3> &partVel = *_args.getPtr<ParticleDataImpl<Vec3>>(
          "partVel", 3, &_lock);
      const ParticleDataImpl<Vec3> &cpx = *_args.getPtr<ParticleDataImpl<Vec3>>("cpx", 4, &_lock);
      const ParticleDataImpl<Vec3> &cpy = *_args.getPtr<ParticleDataImpl<Vec3>>("cpy", 5, &_lock);
      const ParticleDataImpl<Vec3> &cpz = *_args.getPtr<ParticleDataImpl<Vec3>>("cpz", 6, &_lock);
      MACGrid *mass = _args.getPtrOpt<MACGrid>("mass", 7, nullptr, &_lock);
      const ParticleDataImpl<int> *ptype = _args.getPtrOpt<ParticleDataImpl<int>>(
          "ptype", 8, nullptr, &_lock);
      const int exclude = _args.getOpt<int>("exclude", 9, 0, &_lock);
      const int boundaryWidth = _args.getOpt<int>("boundaryWidth", 10, 0, &_lock);
      _retval = getPyNone();
      apicMapPartsToMAC(
          flags, vel, parts, partVel, cpx, cpy, cpz, mass, ptype, exclude, boundaryWidth);
      _args.check();
    }
    pbFinalizePlugin(parent, "apicMapPartsToMAC", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("apicMapPartsToMAC", e.what());
    return 0;
  }
}
static const Pb::Register _RP_apicMapPartsToMAC("", "apicMapPartsToMAC", _W_0);
extern "C" {
void PbRegister_apicMapPartsToMAC()
{
  KEEP_UNUSED(_RP_apicMapPartsToMAC);
}
}

static void knApicMapLinearMACGridToVec3(ParticleDataImpl<Vec3> &vp,
                                         ParticleDataImpl<Vec3> &cpx,
                                         ParticleDataImpl<Vec3> &cpy,
                                         ParticleDataImpl<Vec3> &cpz,
                                         const BasicParticleSystem &p,
                                         const MACGrid &vg,
                                         const ParticleDataImpl<int> *ptype,
                                         const int exclude,
                                         const int boundaryWidth)
{
  const blender_manta_Size size = blood_size(vg);
  std::atomic<int> skipped = 0;
  NumberKernel(
      "knApicMapLinearMACGridToVec3", vp.size(), [&](const size_t begin, const size_t num) {
        skipped += bld_apic_mac_to_particles(&size,
                                             begin,
                                             num,
                                             VALUES(vp),
                                             VALUES(cpx),
                                             VALUES(cpy),
                                             VALUES(cpz),
                                             PARTICLES(p),
                                             GRID(vg),
                                             VALUES_OR_NONE(ptype),
                                             exclude,
                                             boundaryWidth);
      });
  print_skipped(skipped, p, vg, ptype, exclude, boundaryWidth, "get value from grid.");
}

void apicMapMACGridToParts(ParticleDataImpl<Vec3> &partVel,
                           ParticleDataImpl<Vec3> &cpx,
                           ParticleDataImpl<Vec3> &cpy,
                           ParticleDataImpl<Vec3> &cpz,
                           const BasicParticleSystem &parts,
                           const MACGrid &vel,
                           const FlagGrid &flags,
                           const ParticleDataImpl<int> *ptype = nullptr,
                           const int exclude = 0,
                           const int boundaryWidth = 0)
{
  knApicMapLinearMACGridToVec3(partVel, cpx, cpy, cpz, parts, vel, ptype, exclude, boundaryWidth);
}
static PyObject *_W_1(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "apicMapMACGridToParts", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      ParticleDataImpl<Vec3> &partVel = *_args.getPtr<ParticleDataImpl<Vec3>>(
          "partVel", 0, &_lock);
      ParticleDataImpl<Vec3> &cpx = *_args.getPtr<ParticleDataImpl<Vec3>>("cpx", 1, &_lock);
      ParticleDataImpl<Vec3> &cpy = *_args.getPtr<ParticleDataImpl<Vec3>>("cpy", 2, &_lock);
      ParticleDataImpl<Vec3> &cpz = *_args.getPtr<ParticleDataImpl<Vec3>>("cpz", 3, &_lock);
      const BasicParticleSystem &parts = *_args.getPtr<BasicParticleSystem>("parts", 4, &_lock);
      const MACGrid &vel = *_args.getPtr<MACGrid>("vel", 5, &_lock);
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 6, &_lock);
      const ParticleDataImpl<int> *ptype = _args.getPtrOpt<ParticleDataImpl<int>>(
          "ptype", 7, nullptr, &_lock);
      const int exclude = _args.getOpt<int>("exclude", 8, 0, &_lock);
      const int boundaryWidth = _args.getOpt<int>("boundaryWidth", 9, 0, &_lock);
      _retval = getPyNone();
      apicMapMACGridToParts(
          partVel, cpx, cpy, cpz, parts, vel, flags, ptype, exclude, boundaryWidth);
      _args.check();
    }
    pbFinalizePlugin(parent, "apicMapMACGridToParts", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("apicMapMACGridToParts", e.what());
    return 0;
  }
}
static const Pb::Register _RP_apicMapMACGridToParts("", "apicMapMACGridToParts", _W_1);
extern "C" {
void PbRegister_apicMapMACGridToParts()
{
  KEEP_UNUSED(_RP_apicMapMACGridToParts);
}
}

}  // namespace Manta
