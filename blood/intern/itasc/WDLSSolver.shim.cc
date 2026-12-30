/* SPDX-FileCopyrightText: 2009 Ruben Smits
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later */

/* C++ side of `WDLSSolver.blood`. Allocates the matrices and does the Eigen parts. */

#include <algorithm>

#include "WDLSSolver.hpp"
#include "kdl/utilities/svd_eigen_HH.hpp"

#include "blender_blood.h"

namespace iTaSC {

WDLSSolver::WDLSSolver() : m_lambda(0.5), m_epsilon(0.1), m_qmax(50.0), m_ns(0), m_transpose(false)
{
}

WDLSSolver::~WDLSSolver() {}

bool WDLSSolver::init(unsigned int nq, unsigned int nc, const std::vector<bool> & /*gc*/)
{
  m_ns = std::min(nc, nq);
  m_transpose = nq > nc;
  m_AWq = e_zero_matrix(nc, nq);
  m_WyAWq = e_zero_matrix(nc, nq);
  m_WyAWqt = e_zero_matrix(nq, nc);
  m_S = e_zero_vector(std::max(nc, nq));
  m_Wy_ydot = e_zero_vector(nc);
  m_temp = e_zero_vector(m_ns);
  m_U = e_zero_matrix(nc, m_ns);
  m_V = e_zero_matrix(nq, m_ns);
  m_WqV = e_zero_matrix(nq, m_ns);
  return true;
}

bool WDLSSolver::solve(const e_matrix &A,
                       const e_vector &Wy,
                       const e_vector &ydot,
                       const e_matrix &Wq,
                       e_vector &qdot,
                       e_scalar &nlcoef)
{
  m_AWq.noalias() = A * Wq;
  bld_WDLSSolver_weigh(Wy.data(),
                       Wy.size(),
                       m_AWq.data(),
                       m_AWq.size(),
                       ydot.data(),
                       ydot.size(),
                       m_WyAWq.data(),
                       m_WyAWq.size(),
                       m_Wy_ydot.data(),
                       m_Wy_ydot.size());

  int ret;
  if (m_transpose) {
    m_WyAWqt = m_WyAWq.transpose();
    ret = KDL::svd_eigen_HH(m_WyAWqt, m_V, m_S, m_U, m_temp);
  }
  else {
    ret = KDL::svd_eigen_HH(m_WyAWq, m_U, m_S, m_V, m_temp);
  }
  if (ret < 0) {
    return false;
  }
  m_WqV.noalias() = Wq * m_V;

  const itasc_wdls_Settings settings = {m_qmax, m_lambda, m_epsilon, KDL::epsilon};
  nlcoef = bld_WDLSSolver_joint_velocities(&settings,
                                           m_S.data(),
                                           m_ns,
                                           m_U.data(),
                                           m_U.size(),
                                           m_Wy_ydot.data(),
                                           m_Wy_ydot.size(),
                                           m_WqV.data(),
                                           m_WqV.size(),
                                           qdot.data(),
                                           qdot.size());
  return true;
}

}  // namespace iTaSC
