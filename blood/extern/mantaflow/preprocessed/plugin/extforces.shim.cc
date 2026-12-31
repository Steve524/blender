/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels are in extforces.blood. This has the functions that call them, and the Python
 * interface.
 */

#include "../kernel_shim.hh"

#include "commonkernels.h"
#include "grid.h"
#include "particle.h"
#include "vectorbase.h"

using namespace std;

namespace Manta {

//! add constant force between fl/fl and fl/em cells
static void KnApplyForceField(const FlagGrid &flags,
                              MACGrid &vel,
                              const Grid<Vec3> &force,
                              const Grid<Real> *include,
                              bool additive,
                              bool isMAC)
{
  CellKernel("KnApplyForceField", flags, 1, [&](const blender_manta_Range &r) {
    bld_extforces_apply_field(&r,
                              GRID(flags),
                              GRID(vel),
                              GRID_UNLESS_SAME(force, vel),
                              GRID_OR_NONE(include),
                              additive,
                              isMAC);
  });
}

//! add constant force between fl/fl and fl/em cells
static void KnApplyForce(
    const FlagGrid &flags, MACGrid &vel, Vec3 force, const Grid<Real> *exclude, bool additive)
{
  CellKernel("KnApplyForce", flags, 1, [&](const blender_manta_Range &r) {
    const blender_manta_Vec3 value = blood_vec(force);
    bld_extforces_apply(&r, GRID(flags), GRID(vel), &value, GRID_OR_NONE(exclude), additive);
  });
}

//! add gravity forces to all fluid cells, optionally  adapts to different grid sizes automatically
void addGravity(const FlagGrid &flags,
                MACGrid &vel,
                Vec3 gravity,
                const Grid<Real> *exclude = nullptr,
                bool scale = true)
{
  float gridScale = (scale) ? flags.getDx() : 1;
  Vec3 f = gravity * flags.getParent()->getDt() / gridScale;
  KnApplyForce(flags, vel, f, exclude, true);
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "addGravity", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      Vec3 gravity = _args.get<Vec3>("gravity", 2, &_lock);
      const Grid<Real> *exclude = _args.getPtrOpt<Grid<Real>>("exclude", 3, nullptr, &_lock);
      bool scale = _args.getOpt<bool>("scale", 4, true, &_lock);
      _retval = getPyNone();
      addGravity(flags, vel, gravity, exclude, scale);
      _args.check();
    }
    pbFinalizePlugin(parent, "addGravity", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("addGravity", e.what());
    return 0;
  }
}
static const Pb::Register _RP_addGravity("", "addGravity", _W_0);
extern "C" {
void PbRegister_addGravity()
{
  KEEP_UNUSED(_RP_addGravity);
}
}

//! Deprecated: use addGravity(scale=false) instead
void addGravityNoScale(const FlagGrid &flags,
                       MACGrid &vel,
                       const Vec3 &gravity,
                       const Grid<Real> *exclude = nullptr)
{
  addGravity(flags, vel, gravity, exclude, false);
}
static PyObject *_W_1(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "addGravityNoScale", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const Vec3 &gravity = _args.get<Vec3>("gravity", 2, &_lock);
      const Grid<Real> *exclude = _args.getPtrOpt<Grid<Real>>("exclude", 3, nullptr, &_lock);
      _retval = getPyNone();
      addGravityNoScale(flags, vel, gravity, exclude);
      _args.check();
    }
    pbFinalizePlugin(parent, "addGravityNoScale", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("addGravityNoScale", e.what());
    return 0;
  }
}
static const Pb::Register _RP_addGravityNoScale("", "addGravityNoScale", _W_1);
extern "C" {
void PbRegister_addGravityNoScale()
{
  KEEP_UNUSED(_RP_addGravityNoScale);
}
}

//! kernel to add Buoyancy force
static void KnAddBuoyancy(const FlagGrid &flags,
                          const Grid<Real> &factor,
                          MACGrid &vel,
                          Vec3 strength)
{
  CellKernel("KnAddBuoyancy", flags, 1, [&](const blender_manta_Range &r) {
    const blender_manta_Vec3 value = blood_vec(strength);
    bld_extforces_buoyancy(&r, GRID(flags), GRID(factor), GRID(vel), &value);
  });
}

//! add Buoyancy force based on factor (e.g. smoke density), optionally adapts to different grid
//! sizes automatically
void addBuoyancy(const FlagGrid &flags,
                 const Grid<Real> &density,
                 MACGrid &vel,
                 Vec3 gravity,
                 Real coefficient = 1.,
                 bool scale = true)
{
  float gridScale = (scale) ? flags.getDx() : 1;
  Vec3 f = -gravity * flags.getParent()->getDt() / gridScale * coefficient;
  KnAddBuoyancy(flags, density, vel, f);
}
static PyObject *_W_2(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "addBuoyancy", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      const Grid<Real> &density = *_args.getPtr<Grid<Real>>("density", 1, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 2, &_lock);
      Vec3 gravity = _args.get<Vec3>("gravity", 3, &_lock);
      Real coefficient = _args.getOpt<Real>("coefficient", 4, 1., &_lock);
      bool scale = _args.getOpt<bool>("scale", 5, true, &_lock);
      _retval = getPyNone();
      addBuoyancy(flags, density, vel, gravity, coefficient, scale);
      _args.check();
    }
    pbFinalizePlugin(parent, "addBuoyancy", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("addBuoyancy", e.what());
    return 0;
  }
}
static const Pb::Register _RP_addBuoyancy("", "addBuoyancy", _W_2);
extern "C" {
void PbRegister_addBuoyancy()
{
  KEEP_UNUSED(_RP_addBuoyancy);
}
}

// inflow / outflow boundaries

//! helper to parse openbounds string [xXyYzZ] , convert to vec3
inline void convertDescToVec(const string &desc, Vector3D<bool> &lo, Vector3D<bool> &up)
{
  for (size_t i = 0; i < desc.size(); i++) {
    if (desc[i] == 'x')
      lo.x = true;
    else if (desc[i] == 'y')
      lo.y = true;
    else if (desc[i] == 'z')
      lo.z = true;
    else if (desc[i] == 'X')
      up.x = true;
    else if (desc[i] == 'Y')
      up.y = true;
    else if (desc[i] == 'Z')
      up.z = true;
    else
      errMsg("invalid character in boundary description string. Only [xyzXYZ] allowed.");
  }
}

//! add empty and outflow flag to cells of open boundaries
void setOpenBound(FlagGrid &flags,
                  int bWidth,
                  string openBound = "",
                  int type = FlagGrid::TypeOutflow | FlagGrid::TypeEmpty)
{
  if (openBound == "")
    return;
  Vector3D<bool> lo, up;
  convertDescToVec(openBound, lo, up);

  const blender_manta_extforces_Sides open = {lo.x, lo.y, lo.z, up.x, up.y, up.z};
  const blender_manta_Size size = blood_size(flags);
  bld_extforces_open_sides(&size, GRID(flags), bWidth, &open, type);
}
static PyObject *_W_3(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "setOpenBound", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      int bWidth = _args.get<int>("bWidth", 1, &_lock);
      string openBound = _args.getOpt<string>("openBound", 2, "", &_lock);
      int type = _args.getOpt<int>("type", 3, FlagGrid::TypeOutflow | FlagGrid::TypeEmpty, &_lock);
      _retval = getPyNone();
      setOpenBound(flags, bWidth, openBound, type);
      _args.check();
    }
    pbFinalizePlugin(parent, "setOpenBound", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("setOpenBound", e.what());
    return 0;
  }
}
static const Pb::Register _RP_setOpenBound("", "setOpenBound", _W_3);
extern "C" {
void PbRegister_setOpenBound()
{
  KEEP_UNUSED(_RP_setOpenBound);
}
}

//! delete fluid and ensure empty flag in outflow cells, delete particles and density and set phi
//! to 0.5
void resetOutflow(FlagGrid &flags,
                  Grid<Real> *phi = nullptr,
                  BasicParticleSystem *parts = nullptr,
                  Grid<Real> *real = nullptr,
                  Grid<int> *index = nullptr,
                  ParticleIndexSystem *indexSys = nullptr)
{
  // check if phi and parts -> pindex and gpi already created -> access particles from cell index,
  // avoid extra looping over particles
  if (parts && (!index || !indexSys)) {
    if (phi)
      debMsg(
          "resetOpenBound for phi and particles, but missing index and indexSys for enhanced "
          "particle access!",
          1);
    for (int idx = 0; idx < (int)parts->size(); idx++)
      if (parts->isActive(idx) && flags.isInBounds(parts->getPos(idx)) &&
          flags.isOutflow(parts->getPos(idx)))
        parts->kill(idx);
  }
  if (parts && index && indexSys) {
    FOR_IJK(flags)
    {
      if (flags.isOutflow(i, j, k)) {
        // the particles in a cell i,j,k are particles[index(i,j,k)] to particles[index(i+1,j,k)-1]
        int isysIdxS = index->index(i, j, k);
        int pStart = (*index)(isysIdxS), pEnd = 0;
        if (flags.isInBounds(isysIdxS + 1))
          pEnd = (*index)(isysIdxS + 1);
        else
          pEnd = indexSys->size();
        // now loop over particles in cell
        for (int p = pStart; p < pEnd; ++p) {
          int psrc = (*indexSys)[p].sourceIndex;
          if (parts->isActive(psrc) && flags.isInBounds(parts->getPos(psrc)))
            parts->kill(psrc);
        }
      }
    }
  }
  // if both are the same grid, the second value stays
  Grid<Real> *other_phi = is_same_grid(phi, real) ? nullptr : phi;
  bld_extforces_reset_outflow(GRID(flags), GRID_OR_NONE(other_phi), GRID_OR_NONE(real));
  if (parts)
    parts->doCompress();
}
static PyObject *_W_4(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "resetOutflow", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Real> *phi = _args.getPtrOpt<Grid<Real>>("phi", 1, nullptr, &_lock);
      BasicParticleSystem *parts = _args.getPtrOpt<BasicParticleSystem>(
          "parts", 2, nullptr, &_lock);
      Grid<Real> *real = _args.getPtrOpt<Grid<Real>>("real", 3, nullptr, &_lock);
      Grid<int> *index = _args.getPtrOpt<Grid<int>>("index", 4, nullptr, &_lock);
      ParticleIndexSystem *indexSys = _args.getPtrOpt<ParticleIndexSystem>(
          "indexSys", 5, nullptr, &_lock);
      _retval = getPyNone();
      resetOutflow(flags, phi, parts, real, index, indexSys);
      _args.check();
    }
    pbFinalizePlugin(parent, "resetOutflow", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("resetOutflow", e.what());
    return 0;
  }
}
static const Pb::Register _RP_resetOutflow("", "resetOutflow", _W_4);
extern "C" {
void PbRegister_resetOutflow()
{
  KEEP_UNUSED(_RP_resetOutflow);
}
}

//! enforce a constant inflow/outflow at the grid boundaries
static void KnSetInflow(MACGrid &vel, int dim, int p0, const Vec3 &val)
{
  CellKernel("KnSetInflow", vel, 0, [&](const blender_manta_Range &r) {
    const blender_manta_Vec3 value = blood_vec(val);
    bld_extforces_set_inflow(&r, GRID(vel), dim, p0, &value);
  });
}

//! enforce a constant inflow/outflow at the grid boundaries
void setInflowBcs(MACGrid &vel, string dir, Vec3 value)
{
  for (size_t i = 0; i < dir.size(); i++) {
    if (dir[i] >= 'x' && dir[i] <= 'z') {
      int dim = dir[i] - 'x';
      KnSetInflow(vel, dim, 0, value);
    }
    else if (dir[i] >= 'X' && dir[i] <= 'Z') {
      int dim = dir[i] - 'X';
      KnSetInflow(vel, dim, vel.getSize()[dim] - 1, value);
    }
    else
      errMsg("invalid character in direction string. Only [xyzXYZ] allowed.");
  }
}
static PyObject *_W_5(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "setInflowBcs", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 0, &_lock);
      string dir = _args.get<string>("dir", 1, &_lock);
      Vec3 value = _args.get<Vec3>("value", 2, &_lock);
      _retval = getPyNone();
      setInflowBcs(vel, dir, value);
      _args.check();
    }
    pbFinalizePlugin(parent, "setInflowBcs", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("setInflowBcs", e.what());
    return 0;
  }
}
static const Pb::Register _RP_setInflowBcs("", "setInflowBcs", _W_5);
extern "C" {
void PbRegister_setInflowBcs()
{
  KEEP_UNUSED(_RP_setInflowBcs);
}
}

// set obstacle boundary conditions

//! set no-stick wall boundary condition between ob/fl and ob/ob cells
static void KnSetWallBcs(const FlagGrid &flags, MACGrid &vel, const MACGrid *obvel)
{
  const SeparateGrid<Vec3> walls(obvel, &vel);
  CellKernel("KnSetWallBcs", flags, 0, [&](const blender_manta_Range &r) {
    bld_extforces_set_walls(&r, GRID(flags), GRID(vel), GRID_OR_NONE(walls.get()));
  });
}

//! set wall BCs for fill fraction mode, note - only needs obstacle SDF

static void KnSetWallBcsFrac(const FlagGrid &flags,
                             const MACGrid &vel,
                             MACGrid &velTarget,
                             const Grid<Real> *phiObs)
{
  CellKernel("KnSetWallBcsFrac", flags, 0, [&](const blender_manta_Range &r) {
    bld_extforces_set_walls_smooth(&r, GRID(flags), GRID(vel), GRID(velTarget), GRID(*phiObs));
  });
}

//! set zero normal velocity boundary condition on walls
// (optionally with second order accuracy using the obstacle SDF , fractions grid currently not
// needed)
void setWallBcs(const FlagGrid &flags,
                MACGrid &vel,
                const MACGrid *obvel = nullptr,
                const MACGrid *fractions = nullptr,
                const Grid<Real> *phiObs = nullptr,
                int boundaryWidth = 0)
{
  if (!phiObs || !fractions) {
    KnSetWallBcs(flags, vel, obvel);
  }
  else {
    MACGrid tmpvel(vel.getParent());
    KnSetWallBcsFrac(flags, vel, tmpvel, phiObs);
    vel.swap(tmpvel);
  }
}
static PyObject *_W_6(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "setWallBcs", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const MACGrid *obvel = _args.getPtrOpt<MACGrid>("obvel", 2, nullptr, &_lock);
      const MACGrid *fractions = _args.getPtrOpt<MACGrid>("fractions", 3, nullptr, &_lock);
      const Grid<Real> *phiObs = _args.getPtrOpt<Grid<Real>>("phiObs", 4, nullptr, &_lock);
      int boundaryWidth = _args.getOpt<int>("boundaryWidth", 5, 0, &_lock);
      _retval = getPyNone();
      setWallBcs(flags, vel, obvel, fractions, phiObs, boundaryWidth);
      _args.check();
    }
    pbFinalizePlugin(parent, "setWallBcs", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("setWallBcs", e.what());
    return 0;
  }
}
static const Pb::Register _RP_setWallBcs("", "setWallBcs", _W_6);
extern "C" {
void PbRegister_setWallBcs()
{
  KEEP_UNUSED(_RP_setWallBcs);
}
}

//! add Forces between fl/fl and fl/em cells (interpolate cell centered forces to MAC grid)
static void KnAddForceIfLower(const FlagGrid &flags, MACGrid &vel, const Grid<Vec3> &force)
{
  CellKernel("KnAddForceIfLower", flags, 1, [&](const blender_manta_Range &r) {
    bld_extforces_add_if_lower(&r, GRID(flags), GRID(vel), GRID_UNLESS_SAME(force, vel));
  });
}

// Initial velocity for smoke
void setInitialVelocity(const FlagGrid &flags, MACGrid &vel, const Grid<Vec3> &invel)
{
  KnAddForceIfLower(flags, vel, invel);
}
static PyObject *_W_7(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "setInitialVelocity", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const Grid<Vec3> &invel = *_args.getPtr<Grid<Vec3>>("invel", 2, &_lock);
      _retval = getPyNone();
      setInitialVelocity(flags, vel, invel);
      _args.check();
    }
    pbFinalizePlugin(parent, "setInitialVelocity", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("setInitialVelocity", e.what());
    return 0;
  }
}
static const Pb::Register _RP_setInitialVelocity("", "setInitialVelocity", _W_7);
extern "C" {
void PbRegister_setInitialVelocity()
{
  KEEP_UNUSED(_RP_setInitialVelocity);
}
}

//! Kernel: gradient norm operator
static void KnConfForce(Grid<Vec3> &force,
                        const Grid<Real> &grid,
                        const Grid<Vec3> &curl,
                        Real str,
                        const Grid<Real> *strGrid)
{
  CellKernel("KnConfForce", force, 1, [&](const blender_manta_Range &r) {
    bld_extforces_confinement(&r, GRID(force), GRID(grid), GRID(curl), str, GRID_OR_NONE(strGrid));
  });
}

void vorticityConfinement(MACGrid &vel,
                          const FlagGrid &flags,
                          Real strength = 0,
                          const Grid<Real> *strengthCell = nullptr)
{
  Grid<Vec3> velCenter(flags.getParent()), curl(flags.getParent()), force(flags.getParent());
  Grid<Real> norm(flags.getParent());

  GetCentered(velCenter, vel);
  CurlOp(velCenter, curl);
  GridNorm(norm, curl);
  KnConfForce(force, norm, curl, strength, strengthCell);
  KnApplyForceField(flags, vel, force, nullptr, true, false);
}
static PyObject *_W_8(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "vorticityConfinement", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 0, &_lock);
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 1, &_lock);
      Real strength = _args.getOpt<Real>("strength", 2, 0, &_lock);
      const Grid<Real> *strengthCell = _args.getPtrOpt<Grid<Real>>(
          "strengthCell", 3, nullptr, &_lock);
      _retval = getPyNone();
      vorticityConfinement(vel, flags, strength, strengthCell);
      _args.check();
    }
    pbFinalizePlugin(parent, "vorticityConfinement", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("vorticityConfinement", e.what());
    return 0;
  }
}
static const Pb::Register _RP_vorticityConfinement("", "vorticityConfinement", _W_8);
extern "C" {
void PbRegister_vorticityConfinement()
{
  KEEP_UNUSED(_RP_vorticityConfinement);
}
}

void addForceField(const FlagGrid &flags,
                   MACGrid &vel,
                   const Grid<Vec3> &force,
                   const Grid<Real> *region = nullptr,
                   bool isMAC = false)
{
  KnApplyForceField(flags, vel, force, region, true, isMAC);
}
static PyObject *_W_9(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "addForceField", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const Grid<Vec3> &force = *_args.getPtr<Grid<Vec3>>("force", 2, &_lock);
      const Grid<Real> *region = _args.getPtrOpt<Grid<Real>>("region", 3, nullptr, &_lock);
      bool isMAC = _args.getOpt<bool>("isMAC", 4, false, &_lock);
      _retval = getPyNone();
      addForceField(flags, vel, force, region, isMAC);
      _args.check();
    }
    pbFinalizePlugin(parent, "addForceField", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("addForceField", e.what());
    return 0;
  }
}
static const Pb::Register _RP_addForceField("", "addForceField", _W_9);
extern "C" {
void PbRegister_addForceField()
{
  KEEP_UNUSED(_RP_addForceField);
}
}

void setForceField(const FlagGrid &flags,
                   MACGrid &vel,
                   const Grid<Vec3> &force,
                   const Grid<Real> *region = nullptr,
                   bool isMAC = false)
{
  KnApplyForceField(flags, vel, force, region, false, isMAC);
}
static PyObject *_W_10(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "setForceField", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      const Grid<Vec3> &force = *_args.getPtr<Grid<Vec3>>("force", 2, &_lock);
      const Grid<Real> *region = _args.getPtrOpt<Grid<Real>>("region", 3, nullptr, &_lock);
      bool isMAC = _args.getOpt<bool>("isMAC", 4, false, &_lock);
      _retval = getPyNone();
      setForceField(flags, vel, force, region, isMAC);
      _args.check();
    }
    pbFinalizePlugin(parent, "setForceField", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("setForceField", e.what());
    return 0;
  }
}
static const Pb::Register _RP_setForceField("", "setForceField", _W_10);
extern "C" {
void PbRegister_setForceField()
{
  KEEP_UNUSED(_RP_setForceField);
}
}

/** The kernel for grids that are used for more than one thing. The order of the steps matters
 * then. */
static void dissolve_shared(const FlagGrid &flags,
                            Grid<Real> &density,
                            Grid<Real> *heat,
                            Grid<Real> *red,
                            Grid<Real> *green,
                            Grid<Real> *blue,
                            bool logFalloff,
                            float dydx,
                            float fac,
                            const size_t begin,
                            const size_t num)
{
  for (size_t i = begin; i < begin + num; i++) {
    if (!flags.isFluid(IndexInt(i)))
      continue;
    if (logFalloff) {
      density[i] *= fac;
      if (heat)
        (*heat)[i] *= fac;
      if (red) {
        (*red)[i] *= fac;
        (*green)[i] *= fac;
        (*blue)[i] *= fac;
      }
      continue;
    }
    const float d = density[i];
    density[i] -= dydx;
    if (density[i] < 0.0f)
      density[i] = 0.0f;
    if (heat) {
      if (fabs((*heat)[i]) < dydx)
        (*heat)[i] = 0.0f;
      else if ((*heat)[i] > 0.0f)
        (*heat)[i] -= dydx;
      else if ((*heat)[i] < 0.0f)
        (*heat)[i] += dydx;
    }
    if (red && notZero(d)) {
      (*red)[i] *= (density[i] / d);
      (*green)[i] *= (density[i] / d);
      (*blue)[i] *= (density[i] / d);
    }
  }
}

static void KnDissolveSmoke(const FlagGrid &flags,
                            Grid<Real> &density,
                            Grid<Real> *heat,
                            Grid<Real> *red,
                            Grid<Real> *green,
                            Grid<Real> *blue,
                            bool logFalloff,
                            float dydx,
                            float fac)
{
  const bool is_shared = has_same_grid({&density, heat, red, green, blue});
  IndexKernel("KnDissolveSmoke", flags, [&](const size_t begin, const size_t num) {
    if (is_shared) {
      dissolve_shared(flags, density, heat, red, green, blue, logFalloff, dydx, fac, begin, num);
      return;
    }
    bld_extforces_dissolve(PART(flags),
                           PART(density),
                           PART_OR_NONE(heat),
                           PART_OR_NONE(red),
                           PART_OR_NONE(green),
                           PART_OR_NONE(blue),
                           logFalloff,
                           dydx,
                           fac);
  });
}

void dissolveSmoke(const FlagGrid &flags,
                   Grid<Real> &density,
                   Grid<Real> *heat = nullptr,
                   Grid<Real> *red = nullptr,
                   Grid<Real> *green = nullptr,
                   Grid<Real> *blue = nullptr,
                   int speed = 5,
                   bool logFalloff = true,
                   const float dissolveScale = 1.0)
{
  const float dydx = dissolveScale / (float)speed;  // max density (1.0) * scale / speed = dydx
  const float fac = 1.0f - dydx;
  KnDissolveSmoke(flags, density, heat, red, green, blue, logFalloff, dydx, fac);
}
static PyObject *_W_11(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "dissolveSmoke", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Real> &density = *_args.getPtr<Grid<Real>>("density", 1, &_lock);
      Grid<Real> *heat = _args.getPtrOpt<Grid<Real>>("heat", 2, nullptr, &_lock);
      Grid<Real> *red = _args.getPtrOpt<Grid<Real>>("red", 3, nullptr, &_lock);
      Grid<Real> *green = _args.getPtrOpt<Grid<Real>>("green", 4, nullptr, &_lock);
      Grid<Real> *blue = _args.getPtrOpt<Grid<Real>>("blue", 5, nullptr, &_lock);
      int speed = _args.getOpt<int>("speed", 6, 5, &_lock);
      bool logFalloff = _args.getOpt<bool>("logFalloff", 7, true, &_lock);
      const float dissolveScale = _args.getOpt<float>("dissolveScale", 8, 1.0, &_lock);
      _retval = getPyNone();
      dissolveSmoke(flags, density, heat, red, green, blue, speed, logFalloff, dissolveScale);
      _args.check();
    }
    pbFinalizePlugin(parent, "dissolveSmoke", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("dissolveSmoke", e.what());
    return 0;
  }
}
static const Pb::Register _RP_dissolveSmoke("", "dissolveSmoke", _W_11);
extern "C" {
void PbRegister_dissolveSmoke()
{
  KEEP_UNUSED(_RP_dissolveSmoke);
}
}

}  // namespace Manta
