/* SPDX-FileCopyrightText: 2009 Ruben Smits
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later */

/* C++ side of `WSDLSSolver.blood`. Allocates the matrices and does the Eigen parts. */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "WSDLSSolver.hpp"
#include "kdl/utilities/svd_eigen_HH.hpp"

#include "blender_blood.h"

namespace iTaSC {

WSDLSSolver::WSDLSSolver() : m_qmax(50.0), m_ns(0), m_nc(0), m_nq(0), m_transpose(false) {}

WSDLSSolver::~WSDLSSolver() {}

bool WSDLSSolver::init(unsigned int _nq, unsigned int _nc, const std::vector<bool> &gc)
{
  if (_nc == 0 || _nq == 0 || gc.size() != _nc) {
    return false;
  }
  m_nc = _nc;
  m_nq = _nq;
  m_ns = std::min(m_nc, m_nq);
  m_ytask = gc;
  m_transpose = m_nq > m_nc;
  m_AWq = e_zero_matrix(m_nc, m_nq);
  m_WyAWq = e_zero_matrix(m_nc, m_nq);
  m_WyAWqt = e_zero_matrix(m_nq, m_nc);
  m_S = e_zero_vector(std::max(m_nc, m_nq));
  m_Wy_ydot = e_zero_vector(m_nc);
  m_temp = e_zero_vector(m_ns);
  m_U = e_zero_matrix(m_nc, m_ns);
  m_V = e_zero_matrix(m_nq, m_ns);
  m_WqV = e_zero_matrix(m_nq, m_ns);
  return true;
}

bool WSDLSSolver::solve(const e_matrix &A,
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

  const std::vector<uint8_t> tasks(m_ytask.begin(), m_ytask.end());
  nlcoef = bld_WSDLSSolver_joint_velocities(m_qmax,
                                            KDL::epsilon,
                                            tasks.data(),
                                            tasks.size(),
                                            m_WyAWq.data(),
                                            m_WyAWq.size(),
                                            m_S.data(),
                                            m_ns,
                                            m_U.data(),
                                            m_U.size(),
                                            m_V.data(),
                                            m_V.size(),
                                            m_Wy_ydot.data(),
                                            m_Wy_ydot.size(),
                                            m_WqV.data(),
                                            m_WqV.size(),
                                            /* Not needed any more, use as scratch space. */
                                            m_WyAWqt.data(),
                                            m_nq,
                                            qdot.data(),
                                            qdot.size());
  return true;
}

}  // namespace iTaSC
