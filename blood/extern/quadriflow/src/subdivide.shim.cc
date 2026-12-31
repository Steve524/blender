/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `subdivide.blood`. */

#include "subdivide.hpp"

#include <cstdio>
#include <vector>

#include "field-math.hpp"

#include "blender_blood.h"
#include "qflow_blood.hh"

namespace qflow {

/** Where the results go. Null for what a function does not have. */
struct Output {
    MatrixXi& F;
    MatrixXd& V;
    VectorXi &V2E, &E2E, &boundary, &nonmanifold;
    VectorXd* rho;
    MatrixXd *N, *Q, *O, *S;
    std::vector<Vector2i>* edge_diff;
    std::vector<DEdge>* edge_values;
    std::vector<Vector3i> *face_edgeOrients, *face_edgeIds;
    std::vector<int>* sharp_edges;
};

template <typename M, typename T>
static void copy(M& r, const T* data, size_t rows, size_t cols) {
    r = Eigen::Map<const M>(data, rows, cols);
}

static void copy(VectorXi& r, const int* data, size_t num) { r = Eigen::Map<const VectorXi>(data, num); }

template <typename T, typename U>
static void copy(std::vector<T>& r, const U* data, size_t num) {
    static_assert(sizeof(T) == sizeof(U));
    r.assign(reinterpret_cast<const T*>(data), reinterpret_cast<const T*>(data) + num);
}

/* `Meshes.surface` in `subdivide.blood`. `userdata` is an `Output`, here and below. */
static void write_surface(uint64_t userdata, const int (*faces)[3], size_t faces_num, const double (*v)[3],
                          size_t v_num, const double* values, size_t values_num, const int* first_edge,
                          size_t first_edge_num, const int* opposite, size_t opposite_num,
                          const int* boundary, size_t boundary_num, const int* non_manifold,
                          size_t non_manifold_num) {
    Output& r = *reinterpret_cast<Output*>(userdata);
    copy(r.F, &faces[0][0], 3, faces_num);
    copy(r.V, &v[0][0], 3, v_num);
    copy(r.V2E, first_edge, first_edge_num);
    copy(r.E2E, opposite, opposite_num);
    copy(r.boundary, boundary, boundary_num);
    copy(r.nonmanifold, non_manifold, non_manifold_num);
    if (r.rho) *r.rho = Eigen::Map<const VectorXd>(values, values_num);
}

static void write_fields(uint64_t userdata, const double (*n)[3], size_t n_num, const double (*q)[3],
                         size_t q_num, const double (*o)[3], size_t o_num, const double (*sizes)[2],
                         size_t sizes_num) {
    Output& r = *reinterpret_cast<Output*>(userdata);
    copy(*r.N, &n[0][0], 3, n_num);
    copy(*r.Q, &q[0][0], 3, q_num);
    copy(*r.O, &o[0][0], 3, o_num);
    if (r.S) copy(*r.S, &sizes[0][0], 2, sizes_num);
}

static void write_grid(uint64_t userdata, const int (*lengths)[2], size_t lengths_num,
                       const int (*ends)[2], size_t ends_num, const int (*turns)[3], size_t turns_num,
                       const int (*face_edges)[3], size_t face_edges_num, const int* is_sharp,
                       size_t is_sharp_num) {
    Output& r = *reinterpret_cast<Output*>(userdata);
    copy(*r.edge_diff, lengths, lengths_num);
    copy(*r.edge_values, ends, ends_num);
    copy(*r.face_edgeOrients, turns, turns_num);
    copy(*r.face_edgeIds, face_edges, face_edges_num);
    copy(*r.sharp_edges, is_sharp, is_sharp_num);
}

static const int (*triples(const MatrixXi& m))[3] { return reinterpret_cast<const int(*)[3]>(m.data()); }

void subdivide(MatrixXi& F, MatrixXd& V, VectorXd& rho, VectorXi& V2E, VectorXi& E2E, VectorXi& boundary,
               VectorXi& nonmanifold, double maxLength) {
    Output output{F, V, V2E, E2E, boundary, nonmanifold, &rho};
    bld_qflow_subdivide(triples(F), F.cols(), vectors(std::as_const(V)), V.cols(), rho.data(), rho.size(),
                        V2E.data(), V2E.size(), E2E.data(), E2E.size(), boundary.data(), boundary.size(),
                        nonmanifold.data(), nonmanifold.size(), maxLength, uint64_t(write_surface),
                        uint64_t(&output));
}

bool subdivide_edgeDiff(MatrixXi& F, MatrixXd& V, MatrixXd& N, MatrixXd& Q, MatrixXd& O, MatrixXd* S,
                        VectorXi& V2E, VectorXi& E2E, VectorXi& boundary, VectorXi& nonmanifold,
                        std::vector<Vector2i>& edge_diff, std::vector<DEdge>& edge_values,
                        std::vector<Vector3i>& face_edgeOrients, std::vector<Vector3i>& face_edgeIds,
                        std::vector<int>& sharp_edges, std::map<int, int>& singularities, int max_len) {
    Output output{F,  V,  V2E, E2E, boundary,   nonmanifold,  nullptr,           &N,            &Q,
                  &O, S,  &edge_diff, &edge_values, &face_edgeOrients, &face_edgeIds, &sharp_edges};
    const int result = bld_qflow_subdivide_grid(
        triples(F), F.cols(), vectors(std::as_const(V)), V.cols(), vectors(std::as_const(N)), N.cols(),
        vectors(std::as_const(Q)), Q.cols(), vectors(std::as_const(O)), O.cols(),
        S ? pairs(std::as_const(*S)) : nullptr, S ? S->cols() : 0, V2E.data(), V2E.size(), E2E.data(),
        E2E.size(), boundary.data(), boundary.size(), nonmanifold.data(), nonmanifold.size(),
        pairs(std::as_const(edge_diff)), edge_diff.size(), pairs(edge_values), edge_values.size(),
        triples(std::as_const(face_edgeOrients)), face_edgeOrients.size(),
        triples(std::as_const(face_edgeIds)), face_edgeIds.size(), sharp_edges.data(), sharp_edges.size(),
        max_len, uint64_t(write_surface), uint64_t(write_fields), uint64_t(write_grid), uint64_t(&output));
    if (result == 1) fprintf(stderr, "wrong init!\n");
    if (result == 2) fprintf(stderr, "wrong...\n");
    return result == 0;
}

} // namespace qflow
