#define ARMA_ALLOW_FAKE_GCC
#include <armadillo>
#include <algorithm>
#include <cmath>
#include <random>

#include "cpu_reference.h"

namespace {

inline float silu(float x) {
  return x / (1.f + std::exp(-x));
}

// Row-major to arma::fmat is column-major; we transpose semantically when
// copying. Keep arma matrices column-major and remember rows = first dim.
arma::fmat from_rowmajor(const std::vector<float>& v, int rows, int cols) {
  arma::fmat m(rows, cols);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) m(i, j) = v[i * cols + j];
  return m;
}

void to_rowmajor(const arma::fmat& m, std::vector<float>& v) {
  int rows = int(m.n_rows), cols = int(m.n_cols);
  v.resize(size_t(rows) * cols);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) v[i * cols + j] = m(i, j);
}

}  // namespace

void MoEReference::init(const MoEConfig& c, unsigned seed) {
  cfg = c;
  std::mt19937 rng(seed);
  std::normal_distribution<float> N(0.f, 1.f);
  auto fill = [&](std::vector<float>& v, size_t n, float scale) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = scale * N(rng);
  };

  // He-ish init scales so values stay O(1) through the MLP.
  fill(X, size_t(cfg.T) * cfg.H, 1.f / std::sqrt(float(cfg.H)));
  fill(Wg, size_t(cfg.H) * cfg.E, 1.f / std::sqrt(float(cfg.H)));
  W1.assign(cfg.E, {});
  W2.assign(cfg.E, {});
  for (int e = 0; e < cfg.E; ++e) {
    fill(W1[e], size_t(cfg.H) * cfg.I, 1.f / std::sqrt(float(cfg.H)));
    fill(W2[e], size_t(cfg.I) * cfg.H, 1.f / std::sqrt(float(cfg.I)));
  }
  expert_ids.assign(size_t(cfg.T) * cfg.K, -1);
  gate_weights.assign(size_t(cfg.T) * cfg.K, 0.f);
  Y.assign(size_t(cfg.T) * cfg.H, 0.f);
}

void MoEReference::compute_forward() {
  const int T = cfg.T, H = cfg.H, I = cfg.I, E = cfg.E, K = cfg.K;

  // Router logits S = X @ Wg : T x E
  arma::fmat Xm = from_rowmajor(X, T, H);
  arma::fmat Wgm = from_rowmajor(Wg, H, E);
  arma::fmat S = Xm * Wgm;  // T x E

  // Softmax + top-K per row
  for (int t = 0; t < T; ++t) {
    arma::fvec row = S.row(t).t();
    float m = row.max();
    arma::fvec ex = arma::exp(row - m);
    float s = arma::sum(ex);
    arma::fvec p = ex / s;

    // top-K indices
    arma::uvec idx = arma::sort_index(p, "descend");
    float renorm = 0.f;
    for (int k = 0; k < K; ++k) renorm += p(idx(k));
    for (int k = 0; k < K; ++k) {
      expert_ids[t * K + k] = int(idx(k));
      gate_weights[t * K + k] = p(idx(k)) / renorm;
    }
  }

  // For each expert build the per-expert input rows.
  std::vector<std::vector<int>> e_rows(E);   // global token id
  std::vector<std::vector<int>> e_slot(E);   // which of the K slots
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K; ++k) {
      int e = expert_ids[t * K + k];
      e_rows[e].push_back(t);
      e_slot[e].push_back(k);
    }
  }

  // Y accumulator
  arma::fmat Ym(T, H, arma::fill::zeros);

  for (int e = 0; e < E; ++e) {
    int Me = int(e_rows[e].size());
    if (Me == 0) continue;
    arma::fmat Xe(Me, H);
    for (int r = 0; r < Me; ++r) Xe.row(r) = Xm.row(e_rows[e][r]);

    arma::fmat W1m = from_rowmajor(W1[e], H, I);
    arma::fmat W2m = from_rowmajor(W2[e], I, H);

    arma::fmat H1 = Xe * W1m;     // Me x I
    H1.transform([](float v) { return silu(v); });
    arma::fmat Ye = H1 * W2m;     // Me x H

    for (int r = 0; r < Me; ++r) {
      int t = e_rows[e][r];
      int k = e_slot[e][r];
      float w = gate_weights[t * K + k];
      Ym.row(t) += w * Ye.row(r);
    }
  }

  to_rowmajor(Ym, Y);
}
