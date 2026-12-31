/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `hierarchy.blood`. Has the levels, and what runs another program. */

#include "hierarchy.hpp"

#include <algorithm>
#include <cassert>
#include <deque>
#include <queue>

#include "config.hpp"
#include "field-math.hpp"
#include "localsat.hpp"

#include "blender_blood.h"
#include "qflow_blood.hh"

namespace qflow {

Hierarchy::Hierarchy() {
    mAdj.resize(MAX_DEPTH + 1);
    mV.resize(MAX_DEPTH + 1);
    mN.resize(MAX_DEPTH + 1);
    mA.resize(MAX_DEPTH + 1);
    mPhases.resize(MAX_DEPTH + 1);
    mToLower.resize(MAX_DEPTH);
    mToUpper.resize(MAX_DEPTH);
    rng_seed = 0;

    mCQ.reserve(MAX_DEPTH + 1);
    mCQw.reserve(MAX_DEPTH + 1);
    mCO.reserve(MAX_DEPTH + 1);
    mCOw.reserve(MAX_DEPTH + 1);
}

void Hierarchy::Initialize(double scale, int with_scale) {
    this->with_scale = with_scale;
    generate_graph_coloring_deterministic(mAdj[0], mV[0].cols(), mPhases[0]);

    for (int i = 0; i < MAX_DEPTH; ++i) {
        DownsampleGraph(mAdj[i], mV[i], mN[i], mA[i], mV[i + 1], mN[i + 1], mA[i + 1], mToUpper[i],
                        mToLower[i], mAdj[i + 1]);
        generate_graph_coloring_deterministic(mAdj[i + 1], mV[i + 1].cols(), mPhases[i + 1]);
        if (mV[i + 1].cols() == 1) {
            mAdj.resize(i + 2);
            mV.resize(i + 2);
            mN.resize(i + 2);
            mA.resize(i + 2);
            mToUpper.resize(i + 1);
            mToLower.resize(i + 1);
            break;
        }
    }
    mQ.resize(mV.size());
    mO.resize(mV.size());
    mS.resize(mV.size());
    mK.resize(mV.size());

    mCO.resize(mV.size());
    mCOw.resize(mV.size());
    mCQ.resize(mV.size());
    mCQw.resize(mV.size());

    // Set random seed
    srand(rng_seed);

    mScale = scale;
    std::vector<double> random;
    for (int i = 0; i < mV.size(); ++i) {
        const int num = mN[i].cols();
        mQ[i].resize(3, num);
        mO[i].resize(3, num);
        mS[i].resize(2, num);
        mK[i].resize(2, num);
        random.resize(size_t(num) * 3);
        // rand() is not thread safe!
        for (double& r : random) r = double(rand()) / RAND_MAX;
        bld_qflow_random_fields(vectors(std::as_const(mV[i])), num, vectors(std::as_const(mN[i])), num,
                                reinterpret_cast<const double(*)[3]>(random.data()), num, scale,
                                vectors(mQ[i]), num, vectors(mO[i]), num);
        if (with_scale) {
            mS[i].setOnes();
            mK[i].setZero();
        }
    }
}

void Hierarchy::generate_graph_coloring_deterministic(const AdjacentMatrix& adj, int size,
                                                      std::vector<std::vector<int>>& phases) {
    const FlatLinks flat(adj);
    std::vector<int> color(size);
    const size_t num = bld_qflow_colors(flat.links.data(), flat.links.size(), flat.offsets.data(),
                                        flat.offsets.size(), color.data(), color.size());
    phases.clear();
    phases.resize(num);
    for (int i = 0; i < size; ++i) phases[color[i]].push_back(i);
}

/** Where the results of `DownsampleGraph` go. */
struct SurfaceLevel {
    MatrixXd &V, &N;
    VectorXd& A;
    MatrixXi& to_upper;
    AdjacentMatrix& adj;
};

/* `Levels.surface` in `hierarchy.blood`. `userdata` is a `SurfaceLevel`. */
static void write_surface(uint64_t userdata, const double (*v)[3], size_t num, const double (*n)[3],
                          size_t /*n_num*/, const double* area, size_t /*area_num*/,
                          const int (*to_upper)[2], size_t /*to_upper_num*/, const Link* links,
                          size_t /*links_num*/, const uint32_t* offsets, size_t /*offsets_num*/) {
    SurfaceLevel& level = *reinterpret_cast<SurfaceLevel*>(userdata);
    level.V = Eigen::Map<const MatrixXd>(&v[0][0], 3, num);
    level.N = Eigen::Map<const MatrixXd>(&n[0][0], 3, num);
    level.A = Eigen::Map<const VectorXd>(area, num);
    level.to_upper = Eigen::Map<const MatrixXi>(&to_upper[0][0], 2, num);
    level.adj.resize(num);
    for (size_t i = 0; i < num; ++i) level.adj[i].assign(links + offsets[i], links + offsets[i + 1]);
}

void Hierarchy::DownsampleGraph(const AdjacentMatrix adj, const MatrixXd& V, const MatrixXd& N,
                                const VectorXd& A, MatrixXd& V_p, MatrixXd& N_p, VectorXd& A_p,
                                MatrixXi& to_upper, VectorXi& to_lower, AdjacentMatrix& adj_p) {
    static_assert(sizeof(Link) == sizeof(blender_qflow_Link) &&
                  offsetof(Link, weight) == offsetof(blender_qflow_Link, weight));
    const FlatLinks flat(adj);
    SurfaceLevel level{V_p, N_p, A_p, to_upper, adj_p};
    to_lower.resize(V.cols());
    bld_qflow_coarser(vectors(V), V.cols(), vectors(N), N.cols(), A.data(), A.size(), flat.links.data(),
                      flat.links.size(), flat.offsets.data(), flat.offsets.size(), to_lower.data(),
                      to_lower.size(), uint64_t(write_surface), uint64_t(&level));
}

void Hierarchy::SaveToFile(FILE* fp) {
    Save(fp, mScale);
    Save(fp, mF);
    Save(fp, mE2E);
    Save(fp, mAdj);
    Save(fp, mV);
    Save(fp, mN);
    Save(fp, mA);
    Save(fp, mToLower);
    Save(fp, mToUpper);
    Save(fp, mQ);
    Save(fp, mO);
    Save(fp, mS);
    Save(fp, mK);
    Save(fp, this->mPhases);
}

void Hierarchy::LoadFromFile(FILE* fp) {
    Read(fp, mScale);
    Read(fp, mF);
    Read(fp, mE2E);
    Read(fp, mAdj);
    Read(fp, mV);
    Read(fp, mN);
    Read(fp, mA);
    Read(fp, mToLower);
    Read(fp, mToUpper);
    Read(fp, mQ);
    Read(fp, mO);
    Read(fp, mS);
    Read(fp, mK);
    Read(fp, this->mPhases);
}

void Hierarchy::UpdateGraphValue(std::vector<Vector3i>& FQ, std::vector<Vector3i>& F2E,
                                 std::vector<Vector2i>& edge_diff) {
    FQ = std::move(mFQ[0]);
    F2E = std::move(mF2E[0]);
    edge_diff = std::move(mEdgeDiff[0]);
}

/** Where the results of `bld_qflow_coarser_edges` go. */
struct EdgeLevel {
    std::vector<Vector3i> &FQ, &F2E;
    std::vector<Vector2i> &E2F, &EdgeDiff;
    std::vector<int> &Allow, &Sing, &to_upper, &to_upper_orients;
    std::vector<int> to_upper_faces;
};

template <typename T, typename U>
static void copy(std::vector<T>& r, const U* data, size_t num) {
    static_assert(sizeof(T) == sizeof(U));
    r.assign(reinterpret_cast<const T*>(data), reinterpret_cast<const T*>(data) + num);
}

/* `Levels.edges` in `hierarchy.blood`. `userdata` is an `EdgeLevel`. */
static void write_edges(uint64_t userdata, const int (*turns)[3], size_t turns_num,
                        const int (*face_edges)[3], size_t face_edges_num, const int (*edge_faces)[2],
                        size_t edge_faces_num, const int (*lengths)[2], size_t lengths_num,
                        const int* can_change, size_t can_change_num, const int* singular,
                        size_t singular_num, const int* to_upper, size_t to_upper_num,
                        const int* upper_turns, size_t upper_turns_num, const int* upper_faces,
                        size_t upper_faces_num) {
    EdgeLevel& level = *reinterpret_cast<EdgeLevel*>(userdata);
    copy(level.FQ, turns, turns_num);
    copy(level.F2E, face_edges, face_edges_num);
    copy(level.E2F, edge_faces, edge_faces_num);
    copy(level.EdgeDiff, lengths, lengths_num);
    copy(level.Allow, can_change, can_change_num);
    copy(level.Sing, singular, singular_num);
    copy(level.to_upper, to_upper, to_upper_num);
    copy(level.to_upper_orients, upper_turns, upper_turns_num);
    copy(level.to_upper_faces, upper_faces, upper_faces_num);
}

void Hierarchy::DownsampleEdgeGraph(std::vector<Vector3i>& FQ, std::vector<Vector3i>& F2E,
                                    std::vector<Vector2i>& edge_diff,
                                    std::vector<int>& allow_changes, int level) {
    int levels = (level == -1) ? 100 : level;
    mFQ.resize(levels);
    mF2E.resize(levels);
    mE2F.resize(levels);
    mEdgeDiff.resize(levels);
    mAllowChanges.resize(levels);
    mSing.resize(levels);
    mToUpperEdges.resize(levels - 1);
    mToUpperOrients.resize(levels - 1);

    mE2F[0].resize(edge_diff.size());
    bld_qflow_edge_faces(triples(std::as_const(F2E)), F2E.size(), pairs(mE2F[0]), mE2F[0].size());
    mSing[0].resize(F2E.size());
    mSing[0].resize(bld_qflow_find_singular(triples(std::as_const(FQ)), FQ.size(),
                                            triples(std::as_const(F2E)), F2E.size(),
                                            pairs(std::as_const(edge_diff)), edge_diff.size(),
                                            mSing[0].data(), mSing[0].size()));
    mAllowChanges[0] = allow_changes;
    mFQ[0] = std::move(FQ);
    mF2E[0] = std::move(F2E);
    mEdgeDiff[0] = std::move(edge_diff);
    for (int l = 0; l < levels - 1; ++l) {
        EdgeLevel coarser{mFQ[l + 1],           mF2E[l + 1],  mE2F[l + 1],      mEdgeDiff[l + 1],
                          mAllowChanges[l + 1], mSing[l + 1], mToUpperEdges[l], mToUpperOrients[l],
                          {}};
        if (!bld_qflow_coarser_edges(
                triples(std::as_const(mFQ[l])), mFQ[l].size(), triples(std::as_const(mF2E[l])),
                mF2E[l].size(), pairs(std::as_const(mE2F[l])), mE2F[l].size(),
                pairs(std::as_const(mEdgeDiff[l])), mEdgeDiff[l].size(), mAllowChanges[l].data(),
                mAllowChanges[l].size(), mSing[l].data(), mSing[l].size(), uint64_t(write_edges),
                uint64_t(&coarser))) {
            printf("Unsatisfied !!!...\n");
            exit(0);
        }
        mToUpperFaces.push_back(std::move(coarser.to_upper_faces));
        if (mEdgeDiff[l + 1].size() == mEdgeDiff[l].size()) {
            levels = l + 1;
            break;
        }
    }

    mFQ.resize(levels);
    mF2E.resize(levels);
    mAllowChanges.resize(levels);
    mE2F.resize(levels);
    mEdgeDiff.resize(levels);
    mSing.resize(levels);
    mToUpperEdges.resize(levels - 1);
    mToUpperOrients.resize(levels - 1);
}

int Hierarchy::FixFlipSat(int depth, int threshold) {
    if (system("which minisat > /dev/null 2>&1")) {
        printf("minisat not found, \"-sat\" will not be used!\n");
        return 0;
    }
    if (system("which timeout > /dev/null 2>&1")) {
        printf("timeout not found, \"-sat\" will not be used!\n");
        return 0;
    }

    auto& F2E = mF2E[depth];
    auto& E2F = mE2F[depth];
    auto& FQ = mFQ[depth];
    auto& EdgeDiff = mEdgeDiff[depth];
    auto& AllowChanges = mAllowChanges[depth];

    // build E2E
    std::vector<int> E2E(F2E.size() * 3, -1);
    for (int i = 0; i < E2F.size(); ++i) {
        int f1 = E2F[i][0];
        int f2 = E2F[i][1];
        int t1 = 0;
        int t2 = 2;
        if (f1 != -1) while (F2E[f1][t1] != i) t1 += 1;
        if (f2 != -1) while (F2E[f2][t2] != i) t2 -= 1;
        t1 += f1 * 3;
        t2 += f2 * 3;
        if (f1 != -1) E2E[t1] = (f2 == -1) ? -1 : t2;
        if (f2 != -1) E2E[t2] = (f1 == -1) ? -1 : t1;
    }

    auto IntegerArea = [&](int f) {
        Vector2i diff1 = rshift90(EdgeDiff[F2E[f][0]], FQ[f][0]);
        Vector2i diff2 = rshift90(EdgeDiff[F2E[f][1]], FQ[f][1]);
        return diff1[0] * diff2[1] - diff1[1] * diff2[0];
    };

    std::deque<std::pair<int, int>> Q;
    std::vector<bool> mark_dedges(F2E.size() * 3, false);
    for (int f = 0; f < F2E.size(); ++f) {
        if (IntegerArea(f) < 0) {
            for (int j = 0; j < 3; ++j) {
                if (mark_dedges[f * 3 + j]) continue;
                Q.push_back(std::make_pair(f * 3 + j, 0));
                mark_dedges[f * 3 + j] = true;
            }
        }
    }

    int mark_count = 0;
    while (!Q.empty()) {
        int e0 = Q.front().first;
        int depth = Q.front().second;
        Q.pop_front();
        mark_count++;

        int e = e0, e1;
        do {
            e1 = E2E[e];
            if (e1 == -1) break;
            int length = EdgeDiff[F2E[e1 / 3][e1 % 3]].array().abs().sum();
            if (length == 0 && !mark_dedges[e1]) {
                mark_dedges[e1] = true;
                Q.push_front(std::make_pair(e1, depth));
            }
            e = (e1 / 3) * 3 + (e1 + 1) % 3;
            mark_dedges[e] = true;
        } while (e != e0);
        if (e1 == -1) {
            do {
                e1 = E2E[e];
                if (e1 == -1) break;
                int length = EdgeDiff[F2E[e1 / 3][e1 % 3]].array().abs().sum();
                if (length == 0 && !mark_dedges[e1]) {
                    mark_dedges[e1] = true;
                    Q.push_front(std::make_pair(e1, depth));
                }
                e = (e1 / 3) * 3 + (e1 + 2) % 3;
                mark_dedges[e] = true;
            } while (e != e0);
        }

        do {
            e1 = E2E[e];
            if (e1 == -1) break;
            int length = EdgeDiff[F2E[e1 / 3][e1 % 3]].array().abs().sum();
            if (length > 0 && depth + length <= threshold && !mark_dedges[e1]) {
                mark_dedges[e1] = true;
                Q.push_back(std::make_pair(e1, depth + length));
            }
            e = e1 / 3 * 3 + (e1 + 1) % 3;
            mark_dedges[e] = true;
        } while (e != e0);
        if (e1 == -1) {
            do {
                e1 = E2E[e];
                if (e1 == -1) break;
                int length = EdgeDiff[F2E[e1 / 3][e1 % 3]].array().abs().sum();
                if (length > 0 && depth + length <= threshold && !mark_dedges[e1]) {
                    mark_dedges[e1] = true;
                    Q.push_back(std::make_pair(e1, depth + length));
                }
                e = e1 / 3 * 3 + (e1 + 2) % 3;
                mark_dedges[e] = true;
            } while (e != e0);
        }
    }
    lprintf("[FlipH] Depth %2d: marked = %d\n", depth, mark_count);

    std::vector<bool> flexible(EdgeDiff.size(), false);
    for (int i = 0; i < F2E.size(); ++i) {
        for (int j = 0; j < 3; ++j) {
            int dedge = i * 3 + j;
            int edgeid = F2E[i][j];
            if (mark_dedges[dedge]) {
                flexible[edgeid] = true;
            }
        }
    }
    for (int i = 0; i < flexible.size(); ++i) {
        if (E2F[i][0] == E2F[i][1]) flexible[i] = false;
        if (AllowChanges[i] == 0) flexible[i] = false;
    }

    // Reindexing and solve
    int num_group = 0;
    std::vector<int> groups(EdgeDiff.size(), -1);
    std::vector<int> indices(EdgeDiff.size(), -1);
    for (int i = 0; i < EdgeDiff.size(); ++i) {
        if (groups[i] == -1 && flexible[i]) {
            // group it
            std::queue<int> q;
            q.push(i);
            groups[i] = num_group;
            while (!q.empty()) {
                int e = q.front();
                q.pop();
                int f[] = {E2F[e][0], E2F[e][1]};
                for (int j = 0; j < 2; ++j) {
                    if (f[j] == -1) continue;
                    for (int k = 0; k < 3; ++k) {
                        int e1 = F2E[f[j]][k];
                        if (flexible[e1] && groups[e1] == -1) {
                            groups[e1] = num_group;
                            q.push(e1);
                        }
                    }
                }
            }
            num_group += 1;
        }
    }

    std::vector<int> num_edges(num_group);
    std::vector<int> num_flips(num_group);
    std::vector<std::vector<int>> values(num_group);
    std::vector<std::vector<Vector3i>> variable_eq(num_group);
    std::vector<std::vector<Vector3i>> constant_eq(num_group);
    std::vector<std::vector<Vector4i>> variable_ge(num_group);
    std::vector<std::vector<Vector2i>> constant_ge(num_group);
    for (int i = 0; i < groups.size(); ++i) {
        if (groups[i] != -1) {
            indices[i] = num_edges[groups[i]]++;
            values[groups[i]].push_back(EdgeDiff[i][0]);
            values[groups[i]].push_back(EdgeDiff[i][1]);
        }
    }
    std::vector<int> num_edges_flexible = num_edges;
    std::map<std::pair<int, int>, int> fixed_variables;
    for (int i = 0; i < F2E.size(); ++i) {
        Vector2i var[3];
        Vector2i cst[3];
        int gind = 0;
        while (gind < 3 && groups[F2E[i][gind]] == -1) gind += 1;
        if (gind == 3) continue;
        int group = groups[F2E[i][gind]];
        int ind[3] = {-1, -1, -1};
        for (int j = 0; j < 3; ++j) {
            int g = groups[F2E[i][j]];
            if (g != group) {
                if (g == -1) {
                    auto key = std::make_pair(F2E[i][j], group);
                    auto it = fixed_variables.find(key);
                    if (it == fixed_variables.end()) {
                        ind[j] = num_edges[group];
                        values[group].push_back(EdgeDiff[F2E[i][j]][0]);
                        values[group].push_back(EdgeDiff[F2E[i][j]][1]);
                        fixed_variables[key] = num_edges[group]++;
                    } else {
                        ind[j] = it->second;
                    }
                }
            } else {
                ind[j] = indices[F2E[i][j]];
            }
        }
        for (int j = 0; j < 3; ++j) assert(ind[j] != -1);
        for (int j = 0; j < 3; ++j) {
            var[j] = rshift90(Vector2i(ind[j] * 2 + 1, ind[j] * 2 + 2), FQ[i][j]);
            cst[j] = var[j].array().sign();
            var[j] = var[j].array().abs() - 1;
        }

        num_flips[group] += IntegerArea(i) < 0;
        variable_eq[group].push_back(Vector3i(var[0][0], var[1][0], var[2][0]));
        constant_eq[group].push_back(Vector3i(cst[0][0], cst[1][0], cst[2][0]));
        variable_eq[group].push_back(Vector3i(var[0][1], var[1][1], var[2][1]));
        constant_eq[group].push_back(Vector3i(cst[0][1], cst[1][1], cst[2][1]));

        variable_ge[group].push_back(Vector4i(var[0][0], var[1][1], var[0][1], var[1][0]));
        constant_ge[group].push_back(Vector2i(cst[0][0] * cst[1][1], cst[0][1] * cst[1][0]));
    }
    int flip_before = 0, flip_after = 0;
    for (int i = 0; i < F2E.size(); ++i) {
        int area = IntegerArea(i);
        if (area < 0) flip_before++;
    }

    for (int i = 0; i < num_group; ++i) {
        std::vector<bool> flexible(values[i].size(), true);
        for (int j = num_edges_flexible[i] * 2; j < flexible.size(); ++j) {
            flexible[j] = false;
        }
        SolveSatProblem(values[i].size(), values[i], flexible, variable_eq[i], constant_eq[i],
                        variable_ge[i], constant_ge[i]);
    }

    for (int i = 0; i < EdgeDiff.size(); ++i) {
        int group = groups[i];
        if (group == -1) continue;
        EdgeDiff[i][0] = values[group][2 * indices[i] + 0];
        EdgeDiff[i][1] = values[group][2 * indices[i] + 1];
    }
    for (int i = 0; i < F2E.size(); ++i) {
        Vector2i diff(0, 0);
        for (int j = 0; j < 3; ++j) {
            diff += rshift90(EdgeDiff[F2E[i][j]], FQ[i][j]);
        }
        assert(diff == Vector2i::Zero());

        int area = IntegerArea(i);
        if (area < 0) flip_after++;
    }

    lprintf("[FlipH] FlipArea, Before: %d After %d\n", flip_before, flip_after);
    return flip_after;
}

void Hierarchy::PushDownwardFlip(int depth) {
    auto& EdgeDiff = mEdgeDiff[depth];
    auto& nEdgeDiff = mEdgeDiff[depth - 1];
    auto& toUpper = mToUpperEdges[depth - 1];
    auto& toUpperOrients = mToUpperOrients[depth - 1];
    auto& toUpperFaces = mToUpperFaces[depth - 1];
    for (int i = 0; i < toUpper.size(); ++i) {
        if (toUpper[i] >= 0) {
            int orient = (4 - toUpperOrients[i]) % 4;
            nEdgeDiff[i] = rshift90(EdgeDiff[toUpper[i]], orient);
        } else {
            nEdgeDiff[i] = Vector2i(0, 0);
        }
    }
    auto& nF2E = mF2E[depth - 1];
    auto& nFQ = mFQ[depth - 1];
    for (int i = 0; i < nF2E.size(); ++i) {
        Vector2i diff(0, 0);
        for (int j = 0; j < 3; ++j) {
            diff += rshift90(nEdgeDiff[nF2E[i][j]], nFQ[i][j]);
        }
        if (diff != Vector2i::Zero()) {
            printf("Fail!!!!!!! %d\n", i);
            for (int j = 0; j < 3; ++j) {
                Vector2i d = rshift90(nEdgeDiff[nF2E[i][j]], nFQ[i][j]);
                printf("<%d %d %d>\n", nF2E[i][j], nFQ[i][j], toUpperOrients[nF2E[i][j]]);
                printf("%d %d\n", d[0], d[1]);
                printf("%d -> %d\n", nF2E[i][j], toUpper[nF2E[i][j]]);
            }
            printf("%d -> %d\n", i, toUpperFaces[i]);
            exit(1);
        }
    }
}

void Hierarchy::FixFlip() {
    const int l = mF2E.size() - 1;
    if (bld_qflow_fix_flips(triples(std::as_const(mFQ[l])), mFQ[l].size(),
                            triples(std::as_const(mF2E[l])), mF2E[l].size(),
                            pairs(std::as_const(mE2F[l])), mE2F[l].size(), mAllowChanges[l].data(),
                            mAllowChanges[l].size(), pairs(mEdgeDiff[l]), mEdgeDiff[l].size())) {
        Hierarchy flip_hierarchy;
        flip_hierarchy.DownsampleEdgeGraph(mFQ.back(), mF2E.back(), mEdgeDiff.back(),
                                           mAllowChanges.back(), -1);
        flip_hierarchy.FixFlip();
        flip_hierarchy.UpdateGraphValue(mFQ.back(), mF2E.back(), mEdgeDiff.back());
    }
    PropagateEdge();
}

void Hierarchy::PropagateEdge() {
    for (int level = mToUpperEdges.size(); level > 0; --level) {
        const std::vector<int>&to_upper = mToUpperEdges[level - 1], &orients = mToUpperOrients[level - 1];
        const std::vector<int>& faces = mToUpperFaces[level - 1];
        bld_qflow_lengths_down(pairs(std::as_const(mEdgeDiff[level])), mEdgeDiff[level].size(),
                               to_upper.data(), to_upper.size(), orients.data(), orients.size(), false,
                               pairs(mEdgeDiff[level - 1]), mEdgeDiff[level - 1].size());
        bld_qflow_turns_down(triples(std::as_const(mFQ[level])), mFQ[level].size(), faces.data(),
                             faces.size(), orients.data(), orients.size(),
                             triples(std::as_const(mF2E[level - 1])), mF2E[level - 1].size(),
                             triples(mFQ[level - 1]), mFQ[level - 1].size());
    }
}

void Hierarchy::clearConstraints() {
    int levels = mV.size();
    if (levels == 0) return;
    for (int i = 0; i < levels; ++i) {
        int size = mV[i].cols();
        mCQ[i].resize(3, size);
        mCO[i].resize(3, size);
        mCQw[i].resize(size);
        mCOw[i].resize(size);
        mCQw[i].setZero();
        mCOw[i].setZero();
    }
}

void Hierarchy::propagateConstraints() {
    for (int l = 0; l + 1 < mV.size(); ++l) {
        const MatrixXd &V = mV[l], &N = mN[l], &V_next = mV[l + 1], &N_next = mN[l + 1];
        const MatrixXd &CQ = mCQ[l], &CO = mCO[l];
        const MatrixXi& to_upper = mToUpper[l];
        const size_t num = V.cols(), next_num = V_next.cols();
        bld_qflow_constraints_up(vectors(V), num, vectors(N), num, vectors(V_next), next_num,
                                 vectors(N_next), next_num, pairs(to_upper), next_num, mScale, vectors(CQ),
                                 num, mCQw[l].data(), num, vectors(CO), num, mCOw[l].data(), num,
                                 vectors(mCQ[l + 1]), next_num, mCQw[l + 1].data(), next_num,
                                 vectors(mCO[l + 1]), next_num, mCOw[l + 1].data(), next_num);
    }
}

} // namespace qflow
