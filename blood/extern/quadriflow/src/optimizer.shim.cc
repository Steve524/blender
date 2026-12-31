/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `optimizer.blood`. Has what is done by Eigen and the flow solvers. */

#include "optimizer.hpp"

#include <Eigen/Sparse>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <queue>
#include <unordered_map>

#include "config.hpp"
#include "field-math.hpp"
#include "flow.hpp"
#include "parametrizer.hpp"

#include "blender_blood.h"

namespace qflow {

#ifndef EIGEN_MPL2_ONLY
template<class T>
using LinearSolver = Eigen::SimplicialLLT<T>;
#else
template<class T>
using LinearSolver = Eigen::SparseLU<T>;
#endif

Optimizer::Optimizer() {}

/** The links of all vertices behind each other, and where those of each vertex start. */
struct FlatLinks {
    std::vector<blender_qflow_Link> links;
    std::vector<uint32_t> offsets;

    FlatLinks(const AdjacentMatrix& adj) {
        size_t num = 0;
        for (auto& i : adj) num += i.size();
        links.reserve(num);
        offsets.reserve(adj.size() + 1);
        offsets.push_back(0);
        for (auto& i : adj) {
            for (auto& link : i) links.push_back({link.id, link.weight});
            offsets.push_back(uint32_t(links.size()));
        }
    }
};

static std::vector<int> flatten(const std::vector<std::vector<int>>& phases) {
    std::vector<int> r;
    for (auto& p : phases) r.insert(r.end(), p.begin(), p.end());
    return r;
}

static const double (*vectors(const MatrixXd& m))[3] {
    return reinterpret_cast<const double(*)[3]>(m.data());
}

static double (*vectors(MatrixXd& m))[3] {
    return reinterpret_cast<double(*)[3]>(m.data());
}

static const double (*pairs(const MatrixXd& m))[2] {
    return reinterpret_cast<const double(*)[2]>(m.data());
}

static const int (*pairs(const MatrixXi& m))[2] {
    return reinterpret_cast<const int(*)[2]>(m.data());
}

void Optimizer::optimize_orientations(Hierarchy& mRes) {
    for (int level = mRes.mN.size() - 1; level >= 0; --level) {
        const FlatLinks adj(mRes.mAdj[level]);
        const std::vector<int> order = flatten(mRes.mPhases[level]);
        const MatrixXd& N = mRes.mN[level];
        const MatrixXd& CQ = mRes.mCQ[level];
        const VectorXd& CQw = mRes.mCQw[level];
        MatrixXd& Q = mRes.mQ[level];
        bld_qflow_orientations(vectors(N), N.cols(), adj.links.data(), adj.links.size(), adj.offsets.data(),
                               adj.offsets.size(), order.data(), order.size(), vectors(CQ), CQ.cols(),
                               CQw.data(), CQw.size(), vectors(Q), Q.cols());
        if (level > 0) {
            const MatrixXi& toUpper = mRes.mToUpper[level - 1];
            const MatrixXd& finer = mRes.mN[level - 1];
            bld_qflow_orientations_down(vectors(std::as_const(Q)), Q.cols(), pairs(toUpper), toUpper.cols(),
                                        vectors(finer), finer.cols(), vectors(mRes.mQ[level - 1]),
                                        mRes.mQ[level - 1].cols());
        }
    }
    for (int l = 0; l < mRes.mN.size() - 1; ++l) {
        const MatrixXi& toUpper = mRes.mToUpper[l];
        const MatrixXd &N = mRes.mN[l], &N_next = mRes.mN[l + 1], &Q = mRes.mQ[l];
        bld_qflow_orientations_up(vectors(Q), Q.cols(), vectors(N), N.cols(), pairs(toUpper), toUpper.cols(),
                                  vectors(N_next), N_next.cols(), vectors(mRes.mQ[l + 1]),
                                  mRes.mQ[l + 1].cols());
    }
}

void Optimizer::optimize_scale(Hierarchy& mRes, VectorXd& rho, int adaptive) {
    const MatrixXd& N = mRes.mN[0];
    MatrixXd& Q = mRes.mQ[0];
    MatrixXd& V = mRes.mV[0];
    MatrixXd& S = mRes.mS[0];
    MatrixXd& K = mRes.mK[0];
    MatrixXi& F = mRes.mF;

    if (adaptive) {
        std::vector<Eigen::Triplet<double>> lhsTriplets;

        lhsTriplets.reserve(F.cols() * 6);
        for (int i = 0; i < V.cols(); ++i) {
            for (int j = 0; j < 2; ++j) {
                S(j, i) = 1.0;
                double sc1 = std::max(0.75 * S(j, i), rho[i] * 1.0 / mRes.mScale);
                S(j, i) = std::min(S(j, i), sc1);
            }
        }

        std::vector<std::map<int, double>> entries(V.cols() * 2);
        double lambda = 1;
        for (int i = 0; i < entries.size(); ++i) {
            entries[i][i] = lambda;
        }
        for (int i = 0; i < F.cols(); ++i) {
            for (int j = 0; j < 3; ++j) {
                int v1 = F(j, i);
                int v2 = F((j + 1) % 3, i);
                Vector3d diff = V.col(v2) - V.col(v1);
                Vector3d q_1 = Q.col(v1);
                Vector3d q_2 = Q.col(v2);
                Vector3d n_1 = N.col(v1);
                Vector3d n_2 = N.col(v2);
                Vector3d q_1_y = n_1.cross(q_1);
                auto index = compat_orientation_extrinsic_index_4(q_1, n_1, q_2, n_2);
                int v1_x = v1 * 2, v1_y = v1 * 2 + 1, v2_x = v2 * 2, v2_y = v2 * 2 + 1;

                double dx = diff.dot(q_1);
                double dy = diff.dot(q_1_y);

                double kx_g = K(0, v1);
                double ky_g = K(1, v1);

                if (index.first % 2 != index.second % 2) {
                    std::swap(v2_x, v2_y);
                }
                double scale_x = (fmin(fmax(1 + kx_g * dy, 0.3), 3));
                double scale_y = (fmin(fmax(1 + ky_g * dx, 0.3), 3));
                //                (v2_x - scale_x * v1_x)^2 = 0
                // x^2 - 2s xy + s^2 y^2
                entries[v2_x][v2_x] += 1;
                entries[v1_x][v1_x] += scale_x * scale_x;
                entries[v2_y][v2_y] += 1;
                entries[v1_y][v1_y] += scale_y * scale_y;
                auto it = entries[v1_x].find(v2_x);
                if (it == entries[v1_x].end()) {
                    entries[v1_x][v2_x] = -scale_x;
                    entries[v2_x][v1_x] = -scale_x;
                    entries[v1_y][v2_y] = -scale_y;
                    entries[v2_y][v1_y] = -scale_y;
                } else {
                    it->second -= scale_x;
                    entries[v2_x][v1_x] -= scale_x;
                    entries[v1_y][v2_y] -= scale_y;
                    entries[v2_y][v1_y] -= scale_y;
                }
            }
        }

        Eigen::SparseMatrix<double> A(V.cols() * 2, V.cols() * 2);
        VectorXd rhs(V.cols() * 2);
        rhs.setZero();
        for (int i = 0; i < entries.size(); ++i) {
            rhs(i) = lambda * S(i % 2, i / 2);
            for (auto& rec : entries[i]) {
                lhsTriplets.push_back(Eigen::Triplet<double>(i, rec.first, rec.second));
            }
        }
        A.setFromTriplets(lhsTriplets.begin(), lhsTriplets.end());
        LinearSolver<Eigen::SparseMatrix<double>> solver;
        solver.analyzePattern(A);

        solver.factorize(A);

        VectorXd result = solver.solve(rhs);

        double total_area = 0;
        for (int i = 0; i < V.cols(); ++i) {
            S(0, i) = (result(i * 2));
            S(1, i) = (result(i * 2 + 1));
            total_area += S(0, i) * S(1, i);
        }
        total_area = sqrt(V.cols() / total_area);
        for (int i = 0; i < V.cols(); ++i) {
            //            S(0, i) *= total_area;
            //            S(1, i) *= total_area;
        }
    } else {
        for (int i = 0; i < V.cols(); ++i) {
            S(0, i) = 1;
            S(1, i) = 1;
        }
    }

    for (int l = 0; l < mRes.mS.size() - 1; ++l) {
        const MatrixXd& S = mRes.mS[l];
        MatrixXd& S_next = mRes.mS[l + 1];
        auto& toUpper = mRes.mToUpper[l];
        for (int i = 0; i < toUpper.cols(); ++i) {
            Vector2i upper = toUpper.col(i);
            Vector2d q0 = S.col(upper[0]);

            if (upper[1] != -1) {
                q0 = (q0 + S.col(upper[1])) * 0.5;
            }
            S_next.col(i) = q0;
        }
    }
}

void Optimizer::optimize_positions(Hierarchy& mRes, int with_scale) {
    for (int level = mRes.mAdj.size() - 1; level >= 0; --level) {
        const FlatLinks adj(mRes.mAdj[level]);
        const std::vector<int> order = flatten(mRes.mPhases[level]);
        const MatrixXd &N = mRes.mN[level], &Q = mRes.mQ[level], &V = mRes.mV[level], &S = mRes.mS[level];
        const MatrixXd &CQ = mRes.mCQ[level], &CO = mRes.mCO[level];
        const VectorXd& COw = mRes.mCOw[level];
        MatrixXd& O = mRes.mO[level];
        bld_qflow_positions(vectors(V), V.cols(), vectors(N), N.cols(), vectors(Q), Q.cols(), pairs(S),
                            with_scale ? S.cols() : 0, mRes.mScale, adj.links.data(), adj.links.size(),
                            adj.offsets.data(), adj.offsets.size(), order.data(), order.size(), vectors(CO),
                            CO.cols(), vectors(CQ), CQ.cols(), COw.data(), COw.size(), vectors(O), O.cols());
        if (level > 0) {
            const MatrixXi& toUpper = mRes.mToUpper[level - 1];
            const MatrixXd &finerN = mRes.mN[level - 1], &finerV = mRes.mV[level - 1];
            bld_qflow_positions_down(vectors(std::as_const(O)), O.cols(), pairs(toUpper), toUpper.cols(),
                                     vectors(finerN), finerN.cols(), vectors(finerV), finerV.cols(),
                                     vectors(mRes.mO[level - 1]), mRes.mO[level - 1].cols());
        }
    }
}

/** The directions of sharp vertices, and the points. Sorted by vertex. */
struct FlatConstraints {
    std::vector<int> vertices;
    std::vector<Vector3d> points, directions;

    FlatConstraints(const std::map<int, std::pair<Vector3d, Vector3d>>& constraints) {
        for (auto& c : constraints) {
            vertices.push_back(c.first);
            points.push_back(c.second.first);
            directions.push_back(c.second.second);
        }
    }
};

static const double (*vectors(const std::vector<Vector3d>& v))[3] {
    static_assert(sizeof(Vector3d) == sizeof(double[3]));
    return reinterpret_cast<const double(*)[3]>(v.data());
}

static const int (*pairs(const std::vector<DEdge>& v))[2] {
    static_assert(sizeof(DEdge) == sizeof(int[2]));
    return reinterpret_cast<const int(*)[2]>(v.data());
}

static const int (*pairs(const std::vector<Vector2i>& v))[2] {
    return reinterpret_cast<const int(*)[2]>(v.data());
}

static int (*pairs(std::vector<Vector2i>& v))[2] {
    return reinterpret_cast<int(*)[2]>(v.data());
}

static const int (*triples(const std::vector<Vector3i>& v))[3] {
    return reinterpret_cast<const int(*)[3]>(v.data());
}

/* `Solver.solve` in `optimizer.blood`. With `is_final`, unknowns without equations keep their value. */
template <bool is_final>
static void solve_equations(uint64_t /*userdata*/, const uint32_t* rows, size_t rows_num,
                            const int* columns, size_t columns_num, const double* values,
                            size_t /*values_num*/, const double* b, size_t b_num, const double* x,
                            size_t /*x_num*/, const int* is_fixed, size_t /*is_fixed_num*/,
                            double* result, size_t /*result_num*/) {
    const int size = int(rows_num) - 1;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(columns_num);
    VectorXd rhs(size);
    const bool any_fixed = std::any_of(is_fixed, is_fixed + b_num, [](int f) { return f != 0; });
    for (int i = 0; i < size; ++i) {
        rhs(i) = b[i];
        if (is_fixed[i] || rows[i] == rows[i + 1]) {
            if (is_fixed[i] || is_final) rhs(i) = x[i];
            triplets.push_back(Eigen::Triplet<double>(i, i, 1));
        } else if (!any_fixed) {
            for (uint32_t k = rows[i]; k < rows[i + 1]; ++k) {
                triplets.push_back(Eigen::Triplet<double>(i, columns[k], values[k]));
            }
        } else {
            /* The order of this map decides how the sum gets rounded. */
            std::unordered_map<int, double> row;
            for (uint32_t k = rows[i]; k < rows[i + 1]; ++k) row[columns[k]] = values[k];
            bool is_empty = true;
            for (auto& rec : row) {
                if (is_fixed[rec.first]) {
                    rhs(i) -= rec.second * x[rec.first];
                } else {
                    triplets.push_back(Eigen::Triplet<double>(i, rec.first, rec.second));
                    is_empty = false;
                }
            }
            if (is_empty && !is_final) triplets.push_back(Eigen::Triplet<double>(i, i, 1));
        }
    }
    if (!is_final) {
        const bool has_nan =
            rhs.hasNaN() || std::any_of(triplets.begin(), triplets.end(),
                                        [](auto& t) { return std::isnan(t.value()); });
        if (has_nan) {
            printf("Equation has nan!\n");
            exit(0);
        }
    }
    Eigen::SparseMatrix<double> A(size, size);
    A.setFromTriplets(triplets.begin(), triplets.end());
    LinearSolver<Eigen::SparseMatrix<double>> solver;
    solver.analyzePattern(A);
    solver.factorize(A);
    const VectorXd x_new = solver.solve(rhs);
    std::copy_n(x_new.data(), size, result);
}

void Optimizer::optimize_positions_dynamic(
    MatrixXi& F, MatrixXd& V, MatrixXd& N, MatrixXd& Q, std::vector<std::vector<int>>& Vset,
    std::vector<Vector3d>& O_compact, std::vector<Vector4i>& F_compact,
    std::vector<int>& V2E_compact, std::vector<int>& E2E_compact, double mScale,
    std::vector<Vector3d>& diffs, std::vector<int>& diff_count,
    std::map<std::pair<int, int>, int>& o2e, std::vector<int>& sharp_o,
    std::map<int, std::pair<Vector3d, Vector3d>>& compact_sharp_constraints, int with_scale) {
    if (O_compact.empty() || diff_count.empty()) return;
    std::vector<uint32_t> members_start = {0};
    for (auto& set : Vset) members_start.push_back(members_start.back() + uint32_t(set.size()));
    const std::vector<int> members = flatten(Vset);
    std::vector<blender_qflow_QuadEdge> quad_edges;
    quad_edges.reserve(o2e.size());
    for (auto& e : o2e) quad_edges.push_back({e.first.first, e.first.second, e.second});
    const FlatConstraints sharp(compact_sharp_constraints);
    const size_t num = O_compact.size();
    bld_qflow_positions_dynamic(
        reinterpret_cast<const int(*)[3]>(F.data()), F.cols(), vectors(std::as_const(V)), V.cols(),
        vectors(std::as_const(N)), N.cols(), vectors(std::as_const(Q)), Q.cols(), members.data(),
        members.size(), members_start.data(), members_start.size(),
        reinterpret_cast<const int(*)[4]>(F_compact.data()), F_compact.size(), V2E_compact.data(),
        V2E_compact.size(), E2E_compact.data(), E2E_compact.size(), vectors(diffs), diffs.size(),
        diff_count.data(), diff_count.size(), quad_edges.data(), quad_edges.size(), sharp_o.data(),
        sharp_o.size(), sharp.vertices.data(), sharp.vertices.size(), vectors(sharp.points),
        sharp.points.size(), vectors(sharp.directions), sharp.directions.size(),
        uint64_t(solve_equations<true>), 0, reinterpret_cast<double(*)[3]>(O_compact.data()), num);
}

void Optimizer::optimize_positions_sharp(
    Hierarchy& mRes, std::vector<DEdge>& edge_values, std::vector<Vector2i>& edge_diff,
    std::vector<int>& sharp_edges, std::set<int>& sharp_vertices,
    std::map<int, std::pair<Vector3d, Vector3d>>& sharp_constraints, int with_scale) {
    auto& V = mRes.mV[0];
    auto& F = mRes.mF;
    auto& Q = mRes.mQ[0];
    auto& N = mRes.mN[0];
    auto& O = mRes.mO[0];
    auto& S = mRes.mS[0];

    DisajointTree tree(V.cols());
    for (int i = 0; i < edge_diff.size(); ++i) {
        if (edge_diff[i].array().abs().sum() == 0) {
            tree.Merge(edge_values[i].x, edge_values[i].y);
        }
    }
    tree.BuildCompactParent();
    std::map<int, int> compact_sharp_indices;
    std::set<DEdge> compact_sharp_edges;
    for (int i = 0; i < sharp_edges.size(); ++i) {
        if (sharp_edges[i] == 1) {
            int v1 = tree.Index(F(i % 3, i / 3));
            int v2 = tree.Index(F((i + 1) % 3, i / 3));
            compact_sharp_edges.insert(DEdge(v1, v2));
        }
    }
    for (auto& v : sharp_vertices) {
        int p = tree.Index(v);
        if (compact_sharp_indices.count(p) == 0) {
            int s = compact_sharp_indices.size();
            compact_sharp_indices[p] = s;
        }
    }
    std::map<int, std::set<int>> sharp_vertices_links;
    std::set<DEdge> sharp_dedges;
    for (int i = 0; i < sharp_edges.size(); ++i) {
        if (sharp_edges[i]) {
            int v1 = F(i % 3, i / 3);
            int v2 = F((i + 1) % 3, i / 3);
            if (sharp_vertices_links.count(v1) == 0) sharp_vertices_links[v1] = std::set<int>();
            sharp_vertices_links[v1].insert(v2);
            sharp_dedges.insert(DEdge(v1, v2));
        }
    }
    std::vector<std::vector<int>> sharp_to_original_indices(compact_sharp_indices.size());
    for (auto& v : sharp_vertices_links) {
        if (v.second.size() == 2) continue;
        int p = tree.Index(v.first);
        sharp_to_original_indices[compact_sharp_indices[p]].push_back(v.first);
    }
    for (auto& v : sharp_vertices_links) {
        if (v.second.size() != 2) continue;
        int p = tree.Index(v.first);
        sharp_to_original_indices[compact_sharp_indices[p]].push_back(v.first);
    }

    for (int i = 0; i < V.cols(); ++i) {
        if (sharp_vertices.count(i)) continue;
        int p = tree.Index(i);
        if (compact_sharp_indices.count(p))
            sharp_to_original_indices[compact_sharp_indices[p]].push_back(i);
    }

    int num = sharp_to_original_indices.size();
    std::vector<std::set<int>> links(sharp_to_original_indices.size());
    for (int e = 0; e < edge_diff.size(); ++e) {
        int v1 = edge_values[e].x;
        int v2 = edge_values[e].y;
        int p1 = tree.Index(v1);
        int p2 = tree.Index(v2);
        if (p1 == p2 || compact_sharp_edges.count(DEdge(p1, p2)) == 0) continue;
        p1 = compact_sharp_indices[p1];
        p2 = compact_sharp_indices[p2];

        links[p1].insert(p2);
        links[p2].insert(p1);
    }

    std::vector<int> hash(links.size(), 0);
    for (int i = 0; i < num; ++i) {
        if (hash[i] == 1) continue;
        if (links[i].size() == 2) {
            std::vector<int> q;
            q.push_back(i);
            hash[i] = 1;
            int v = i;
            int prev_v = -1;
            bool is_loop = false;
            while (links[v].size() == 2) {
                int next_v = -1;
                for (auto nv : links[v])
                    if (nv != prev_v) next_v = nv;
                if (hash[next_v]) {
                    is_loop = true;
                    break;
                }
                if (links[next_v].size() == 2) hash[next_v] = true;
                q.push_back(next_v);
                prev_v = v;
                v = next_v;
            }
            if (!is_loop && q.size() >= 2) {
                std::vector<int> q1;
                int v = i;
                int prev_v = q[1];
                while (links[v].size() == 2) {
                    int next_v = -1;
                    for (auto nv : links[v])
                        if (nv != prev_v) next_v = nv;
                    if (hash[next_v]) {
                        is_loop = true;
                        break;
                    }
                    if (links[next_v].size() == 2) hash[next_v] = true;
                    q1.push_back(next_v);
                    prev_v = v;
                    v = next_v;
                }
                std::reverse(q1.begin(), q1.end());
                q1.insert(q1.end(), q.begin(), q.end());
                std::swap(q1, q);
            }
            if (q.size() < 3) continue;
            if (is_loop) q.push_back(q.front());
            double len = 0, scale = 0;
            std::vector<Vector3d> o(q.size()), new_o(q.size());
            std::vector<double> sc(q.size());

            for (int i = 0; i < q.size() - 1; ++i) {
                int v1 = q[i];
                int v2 = q[i + 1];
                auto it = links[v1].find(v2);
                if (it == links[v1].end()) {
                    printf("Non exist!\n");
                    exit(0);
                }
            }

            for (int i = 0; i < q.size(); ++i) {
                if (sharp_to_original_indices[q[i]].size() == 0) {
                  continue;
                }
                o[i] = O.col(sharp_to_original_indices[q[i]][0]);
                Vector3d qx = Q.col(sharp_to_original_indices[q[i]][0]);
                Vector3d qy = Vector3d(N.col(sharp_to_original_indices[q[i]][0])).cross(qx);
                int fst = sharp_to_original_indices[q[1]][0];
                Vector3d dis = (i == 0) ? (Vector3d(O.col(fst)) - o[i]) : o[i] - o[i - 1];
                if (with_scale)
                    sc[i] = (abs(qx.dot(dis)) > abs(qy.dot(dis)))
                                ? S(0, sharp_to_original_indices[q[i]][0])
                                : S(1, sharp_to_original_indices[q[i]][0]);
                else
                    sc[i] = 1;
                new_o[i] = o[i];
            }

            if (is_loop) {
                for (int i = 0; i < q.size(); ++i) {
                    Vector3d dir =
                        (o[(i + 1) % q.size()] - o[(i + q.size() - 1) % q.size()]).normalized();
                    for (auto& ind : sharp_to_original_indices[q[i]]) {
                        sharp_constraints[ind] = std::make_pair(o[i], dir);
                    }
                }
            } else {
                for (int i = 0; i < q.size(); ++i) {
                    Vector3d dir(0, 0, 0);
                    if (i != 0 && i + 1 != q.size())
                        dir = (o[i + 1] - o[i - 1]).normalized();
                    else if (links[q[i]].size() == 1) {
                        if (i == 0)
                            dir = (o[i + 1] - o[i]).normalized();
                        else
                            dir = (o[i] - o[i - 1]).normalized();
                    }
                    for (auto& ind : sharp_to_original_indices[q[i]]) {
                        sharp_constraints[ind] = std::make_pair(o[i], dir);
                    }
                }
            }

            for (int i = 0; i < q.size() - 1; ++i) {
                len += (o[i + 1] - o[i]).norm();
                scale += sc[i];
            }

            int next_m = q.size() - 1;

            double left_norm = len * sc[0] / scale;
            int current_v = 0;
            double current_norm = (o[1] - o[0]).norm();
            for (int i = 1; i < next_m; ++i) {
                while (left_norm >= current_norm) {
                    left_norm -= current_norm;
                    current_v += 1;
                    current_norm = (o[current_v + 1] - o[current_v]).norm();
                }
                new_o[i] =
                    (o[current_v + 1] * left_norm + o[current_v] * (current_norm - left_norm)) /
                    current_norm;
                o[current_v] = new_o[i];
                current_norm -= left_norm;
                left_norm = len * sc[current_v] / scale;
            }

            for (int i = 0; i < q.size(); ++i) {
                for (auto v : sharp_to_original_indices[q[i]]) {
                    O.col(v) = new_o[i];
                }
            }

        }
    }
}

void Optimizer::optimize_positions_fixed(
    Hierarchy& mRes, std::vector<DEdge>& edge_values, std::vector<Vector2i>& edge_diff,
    std::set<int>& sharp_vertices, std::map<int, std::pair<Vector3d, Vector3d>>& sharp_constraints,
    int with_scale) {
    MatrixXd &V = mRes.mV[0], &O = mRes.mO[0];
    const MatrixXd &Q = mRes.mQ[0], &N = mRes.mN[0], &S = mRes.mS[0];
    const std::vector<int> sharp(sharp_vertices.begin(), sharp_vertices.end());
    const FlatConstraints constraints(sharp_constraints);
    bld_qflow_positions_fixed(pairs(edge_values), edge_values.size(), pairs(std::as_const(edge_diff)),
                              edge_diff.size(), vectors(V), V.cols(), vectors(N), N.cols(), vectors(Q),
                              Q.cols(), pairs(S), with_scale ? S.cols() : 0, mRes.mScale, sharp.data(),
                              sharp.size(), constraints.vertices.data(), constraints.vertices.size(),
                              vectors(constraints.directions), constraints.directions.size(),
                              uint64_t(solve_equations<false>), 0, vectors(O), O.cols());
}

void Optimizer::optimize_integer_constraints(Hierarchy& mRes, std::map<int, int>& singularities,
                                             bool use_minimum_cost_flow) {
    int edge_capacity = 2;
    bool fullFlow = false;
    for (int level = mRes.mToUpperEdges.size(); level >= 0; --level) {
        std::vector<Vector2i>& EdgeDiff = mRes.mEdgeDiff[level];
        const std::vector<Vector3i>&FQ = mRes.mFQ[level], &F2E = mRes.mF2E[level];
        const std::vector<int>& allow = mRes.mAllowChanges[level];
        int iter = 0;
        while (!fullFlow) {
            std::vector<blender_qflow_Arc> arcs(2 * EdgeDiff.size() + 2 * F2E.size());
            int supply = 0;
            arcs.resize(bld_qflow_arcs(triples(FQ), FQ.size(), triples(F2E), F2E.size(),
                                       pairs(std::as_const(EdgeDiff)), EdgeDiff.size(), allow.data(),
                                       allow.size(), edge_capacity, &supply, arcs.data(), arcs.size()));

            std::unique_ptr<MaxFlowHelper> solver = nullptr;
            if (use_minimum_cost_flow && level == mRes.mToUpperEdges.size()) {
                lprintf("network simplex MCF is used\n");
                solver = std::make_unique<NetworkSimplexFlowHelper>();
            } else if (supply < 20) {
                solver = std::make_unique<ECMaxFlowHelper>();
            } else {
                solver = std::make_unique<BoykovMaxFlowHelper>();
            }
#ifdef WITH_GUROBI
            if (use_minimum_cost_flow && level == mRes.mToUpperEdges.size()) {
                solver = std::make_unique<GurobiFlowHelper>();
            }
#endif
            solver->resize(F2E.size() * 2 + 2, arcs.size());
            for (auto& a : arcs) solver->addEdge(a.from, a.to, a.capacity, a.back, a.variable);
            int flow_count = solver->compute();
            solver->applyTo(EdgeDiff);

            lprintf("flow_count = %d, supply = %d\n", flow_count, supply);
            if (flow_count == supply) fullFlow = true;
            if (level != 0 || fullFlow) break;
            edge_capacity += 1;
            iter++;
            if (iter == 10) {
                /* Probably won't converge. */
                break;
            }
            lprintf("Not full flow, edge_capacity += 1\n");
        }

        if (level != 0) {
            std::vector<Vector2i>& finer = mRes.mEdgeDiff[level - 1];
            const std::vector<int>& toUpper = mRes.mToUpperEdges[level - 1];
            const std::vector<int>& orients = mRes.mToUpperOrients[level - 1];
            bld_qflow_lengths_down(pairs(std::as_const(EdgeDiff)), EdgeDiff.size(), toUpper.data(),
                                   toUpper.size(), orients.data(), orients.size(), true, pairs(finer),
                                   finer.size());
        }
    }
}

} // namespace qflow
