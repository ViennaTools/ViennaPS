#pragma once

// Definitions of VoxelPMC's member functions for the chemistry modes, which
// are the cascade and the ions, single species, deposition, silane CVD, the
// mechanism mode and the fluorocarbon mode. This header is included at the end
// of psVoxelPMC.hpp, which declares them.

#include "psVoxelPMC.hpp"

namespace viennaps {

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::sputterCovered(const std::array<int, D> &rat, NumericType E, NumericType cosT, NumericType atomsPerCell) {
  const NumericType Ysp = yieldSputter(E, cosT);
  const int nsp = drawCount(Ysp / (ionWeight_ * atomsPerCell));
  if (nsp <= 0)
    return;
  size_t *keepTally = removalTally_;
  const int keepOnly = ionOnly_;
  removalTally_ = &remSp;
  ionOnly_ = -1;
  atomsOwed += nsp * p_.rho * cellVolume();
  for (int c = 0; c < nsp; ++c)
    if (!removeNearby(rat, damageRadius(Ysp / ionWeight_))) {
      nIonShort += static_cast<size_t>(nsp - c);
      break;
    }
  ionOnly_ = keepOnly;
  removalTally_ = keepTally;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::addCellAt(const std::array<int, D> &at, int grownOn) {
  // a frozen surface (PMC_FLUXONLY) grows no cell either: removeCellAt keeps
  // every cell, and without this check the products of the mechanism-mode
  // steps would still fly and deposit (about 60000 cells on a frozen trench
  // in 50 s)
  if (freeze_)
    return;
  const int id = lattice_->cellId(at);
  if (id < 0)
    return;
  (*fill_)[id] = NumericType(1);
  touchFill(at);
  state_[id] = Bare;
  if (gpuTrackStates_)
    gpuStateDirty_.push_back(static_cast<unsigned>(id));
  (*material_)[id] =
      filmMaterial_ >= 0
          ? filmMaterial_
          : (grownOn >= 0 && !isMask(grownOn) ? (*material_)[grownOn]
                                              : static_cast<int>(Material::Si));
  mClear(id);   // mechanism mode: a new cell carries no adsorbate
  lastAdded_ = at;
  ++depositedCells_;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::cvdSet(int id, std::uint8_t s) {
  state_[id] = s;
  if (gpuTrackStates_)
    gpuStateDirty_.push_back(static_cast<unsigned>(id));
  const bool occ = (s == Silyl || s == Hydrogenated);
  if (occ && cvdPos_[id] < 0) {
    cvdPos_[id] = static_cast<int>(cvdList_.size());
    cvdList_.push_back(id);
  } else if (!occ && cvdPos_[id] >= 0) {
    const int p = cvdPos_[id], b = cvdList_.back();
    cvdList_[p] = b;
    cvdPos_[b] = p;
    cvdList_.pop_back();
    cvdPos_[id] = -1;
  }
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::cvdNeighbour(const std::array<int, D> &at, std::array<int, D> &out, bool freeOnly, int reach) {
  const int w = 2 * reach + 1;
  int span = 1;
  for (int d = 0; d < D; ++d) span *= w;
  int seen = 0;
  // With mirrored sides an offset can lead back to the cell itself, its
  // mirror image in a slab a few cells deep. That is no neighbour. Taken as
  // one, SiH4 would put SiH3* and its H* on one cell and lose the atom (6 %
  // of the growth in a slab four cells deep).
  const int self = lattice_->cellId(at);
  for (int s = 0; s < span; ++s) {
    std::array<int, D> nb = at;
    int rem = s;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % w - reach;
      nb[d] += o;
      if (o) same = false;
      rem /= w;
    }
    if (same) continue;
    const int id = lattice_->cellId(nb);
    if (id < 0 || id == self || !cells_.solid(id) || isMask(id) || !cells_.exposed(nb)) continue;
    if (freeOnly && state_[id] != Bare) continue;
    ++seen;
    if (uni() * seen < NumericType(1)) out = nb;
  }
  return seen > 0;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::cvdSolidAt(std::array<int, D> idx) const {
  const auto &dims = lattice_->dims();
  for (int d = 0; d < D - 1; ++d) {
    if (idx[d] < 0) idx[d] = -1 - idx[d];
    else if (idx[d] >= dims[d]) idx[d] = 2 * dims[d] - 1 - idx[d];
  }
  if (idx[D - 1] < 0) return true;
  if (idx[D - 1] >= dims[D - 1]) return false;
  return cells_.solid(lattice_->cellId(idx));
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::cvdGrowTarget(const std::array<int, D> &at, std::array<int, D> &out) {
  const int R = std::max(1, static_cast<int>(std::ceil(cvdRelaxSphere_))),
            w = 2 * R + 1;
  const NumericType reach2 = cvdRelaxSphere_ * cvdRelaxSphere_ + NumericType(1e-9);
  int span = 1, span3 = 1;
  for (int d = 0; d < D; ++d) {
    span *= w;
    span3 *= 3;
  }
  int best = -1, ties = 0;
  for (int t = 0; t < span; ++t) {
    std::array<int, D> g = at;
    int rem = t;
    int dist2 = 0;
    for (int d = 0; d < D; ++d) {
      const int off = rem % w - R;
      g[d] += off;
      dist2 += off * off;
      rem /= w;
    }
    if (NumericType(dist2) > reach2) continue;
    const int gid = lattice_->cellId(g);
    if (gid < 0 || cells_.solid(gid)) continue;
    bool face = false;
    for (int d = 0; d < D && !face; ++d)
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        auto f = g;
        f[d] += sgn;
        const int fid = lattice_->cellId(f);
        if (fid >= 0 && cells_.solid(fid) && !isMask(fid)) {
          face = true;
          break;
        }
      }
    if (!face || depBarred(g)) continue;
    int c = 0;
    for (int s = 0; s < span3; ++s) {
      std::array<int, D> nb = g;
      int r2 = s;
      bool same = true;
      for (int d = 0; d < D; ++d) {
        const int o = r2 % 3 - 1;
        nb[d] += o;
        if (o) same = false;
        r2 /= 3;
      }
      if (!same && cvdSolidAt(nb)) ++c;
    }
    if (c > best) {
      best = c;
      ties = 1;
      out = g;
    } else if (c == best && uni() * ++ties < NumericType(1)) {
      out = g;
    }
  }
  return best >= 0;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::growSiteOpen(const std::array<int, D> &g) const {
  const int gid = lattice_->cellId(g);
  if (gid < 0 || cells_.solid(gid) || depBarred(g))
    return false;
  for (int d = 0; d < D; ++d)
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      auto f = g;
      f[d] += sgn;
      const int fid = lattice_->cellId(f);
      if (fid >= 0 && cells_.solid(fid) && !isMask(fid))
        return true;
    }
  return false;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::depBarred(const std::array<int, D> &g) const {
  if (depStepRx_ < 0)
    return false;
  const auto &R = mt_.reactions[static_cast<size_t>(depStepRx_)];
  for (int d = 0; d < D; ++d)
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      auto f = g;
      f[d] += sgn;
      const int fid = lattice_->cellId(f);
      if (fid >= 0 && cells_.solid(fid) && mK(R, (*material_)[fid]) <= NumericType(0))
        return true;
    }
  return false;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::cvdBury(const std::array<int, D> &t) {
  for (int d = 0; d < D; ++d)
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      auto nb = t;
      nb[d] += sgn;
      const int nid = lattice_->cellId(nb);
      if (nid < 0 || !cells_.solid(nid) || cvdPos_[nid] < 0 || cells_.exposed(nb))
        continue;
      const std::uint8_t s = state_[nid];
      cvdSet(nid, Bare);
      std::array<int, D> to{};
      bool moved = false;
      for (int r = 1; r <= 3 && !moved; ++r)
        moved = cvdNeighbour(nb, to, true, r);
      if (moved) {
        cvdSet(lattice_->cellId(to), s);
        ++nCvdMoved;
      } else {
        ++nCvdLost;
      }
    }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::cvdThermal(NumericType dt) {
  const NumericType nu = p_.sigma0 * cellFace();
  std::vector<int> work;
  auto collect = [&](std::uint8_t s) {
    work.clear();
    for (int id : cvdList_)
      if (state_[id] == s) work.push_back(id);
    std::shuffle(work.begin(), work.end(), rng_);
  };
  // R2, SiH3* -> Si + H* + H2. The silicon atom joins the film along the
  // local normal. The hydrogen stays on the surface: on the new cell when
  // one grows, on the same cell while the atom is still banked.
  collect(Silyl);
  for (int id : work) {
    if (state_[id] != Silyl) continue;
    const auto at = cellIdx_[id];
    if (!(uni() < 1 - std::exp(-nu * cvdK1_ * dt)))
      continue;
    ++nCvdGrow;
    cvdSet(id, Bare);
    viennaray::CellHit<NumericType, D> h;
    h.cellId = id;
    h.index = at;
    const auto n = interaction_.normalAt(at);
    std::array<NumericType, D> dir{};
    for (int d = 0; d < D; ++d) dir[d] = -n[d];
    const size_t before = depositedCells_;
    depositAt(h, dir);
    if (depositedCells_ > before) {
      ++nCvdGrowCell;
      cvdSet(lattice_->cellId(lastAdded_), Hydrogenated);
      cvdBury(lastAdded_);
    } else {
      cvdSet(id, Hydrogenated);
    }
  }
  // H* MIXING, cvdMix_ hops per R3 attempt to a free exposed neighbour.
  collect(Hydrogenated);
  for (int id : work) {
    if (state_[id] != Hydrogenated) continue;
    std::poisson_distribution<int> pois(static_cast<double>(
        cvdMix_ * nu * cvdK2_ * dt));
    const int n = pois(rng_);
    int cur = id;
    for (int k = 0; k < n; ++k) {
      std::array<int, D> to{};
      if (!cvdNeighbour(cellIdx_[cur], to)) break;
      const int tid = lattice_->cellId(to);
      if (state_[tid] != Bare) {
        ++nCvdHopBlocked;
        continue;
      }
      cvdSet(cur, Bare);
      cvdSet(tid, Hydrogenated);
      cur = tid;
      ++nCvdHop;
    }
  }
  // R3, 2H* -> H2 + 2*. Each H* cell fires at nu*k2 and takes a random
  // exposed neighbour with it if that one carries H* too. Firing and being
  // taken each happen at nu*k2*theta_H, so a site loses H* at
  // 2*k2*theta_H^2, the rate law with its two sites.
  collect(Hydrogenated);
  for (int id : work) {
    if (state_[id] != Hydrogenated) continue;
    const auto at = cellIdx_[id];
    if (!(uni() < 1 - std::exp(-nu * cvdK2_ * dt)))
      continue;
    std::array<int, D> to{};
    if (!cvdNeighbour(at, to) ||
        state_[lattice_->cellId(to)] != Hydrogenated) {
      ++nCvdR3Miss;
      continue;
    }
    cvdSet(id, Bare);
    cvdSet(lattice_->cellId(to), Bare);
    ++nCvdH2;
  }
}

template <class NumericType, int D>
std::array<int, D> VoxelPMC<NumericType, D>::relaxTarget(const std::array<int, D> &t) const {
  if (!depRelax_) return t;
  auto best = t;
  int bestN = cells_.neighbours(t);
  int span = 1;
  for (int d = 0; d < D; ++d) span *= 3;
  for (int s = 0; s < span; ++s) {
    std::array<int, D> nb = t;
    int rem = s;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % 3 - 1;
      nb[d] += o;
      if (o) same = false;
      rem /= 3;
    }
    if (same) continue;
    const int nid = lattice_->cellId(nb);
    if (nid < 0 || cells_.solid(nid)) continue;
    const int c = cells_.neighbours(nb);
    if (c > bestN) { bestN = c; best = nb; }
  }
  return bestN > 0 ? best : t;   // never strand it in open gas
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::depositAt(const viennaray::CellHit<NumericType, D> &h, const std::array<NumericType, D> &dir, const std::array<int, D> *grow) {
  ++nDepStick;
  std::array<int, D> t = h.index;
  // CVD places the atom by coordination within cvdRelaxSphere_ (cvdGrowTarget),
  // and so does generic deposition with depCoordPlace_
  bool cvdPlaced = false;
  if (cvd_ || depCoordPlace_) {
    if (grow && growSiteOpen(*grow)) {
      t = *grow;
      cvdPlaced = true;
    } else {
      cvdPlaced = cvdGrowTarget(h.index, t);
    }
  }
  bool placed = cvdPlaced;
  // ALONG THE NORMAL, not along the ray. The face a ray crossed is the
  // growth direction only for a ray arriving head on; a cosine-distributed
  // neutral at 60 degrees hands its atoms to a cell BESIDE the surface. With
  // a sticking probability of 0.005 the few molecules that do stick then
  // scatter their cells over a wide band instead of stacking: measured on
  // the fluorocarbon blanket, 8.5 filled cells per column spread over a span
  // of 17.6, a packing of 0.48. A film that porous has no thickness for
  // anything to depend on.
  if (depNormal_ && !placed) {
    const auto n = interaction_.normalAt(h.index);
    NumericType best = -std::numeric_limits<NumericType>::max();
    for (int d = 0; d < D; ++d)
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        auto nb = h.index;
        nb[d] += sgn;
        const int nid = lattice_->cellId(nb);
        if (nid < 0 || cells_.solid(nid))
          continue;
        const NumericType dot = n[d] * static_cast<NumericType>(sgn);
        if (dot > best) { best = dot; t = nb; placed = true; }
      }
  }
  if (placed) {
    // the normal picked a gas neighbour already
  } else if (h.enteredAxis >= 0 && h.enteredAxis < D) {
    t[h.enteredAxis] += h.enteredSign;
  } else {
    const auto n = interaction_.normalAt(h.index);
    int axis = 0;
    NumericType best = 0;
    for (int d = 0; d < D; ++d)
      if (std::abs(n[d]) > best) {
        best = std::abs(n[d]);
        axis = d;
      }
    t[axis] += n[axis] > 0 ? 1 : -1;
  }
  if (!cvdPlaced)
    t = relaxTarget(t);
  int tid = lattice_->cellId(t);
  // The face the ray crossed is not always open: a hit accepted after a
  // pass-through, or one taken on a cell tucked behind a ledge, can be
  // entered through a face whose neighbour is already solid. Take the
  // cell's own gas neighbours instead, the one facing back along the ray
  // first, and only give up when the cell has none at all.
  if (tid < 0 || cells_.solid(tid)) {
    int best = -1;
    NumericType bestDot = -std::numeric_limits<NumericType>::max();
    for (int d = 0; d < D; ++d)
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        auto nb = h.index;
        nb[d] += sgn;
        const int nid = lattice_->cellId(nb);
        if (nid < 0 || cells_.solid(nid))
          continue;
        const NumericType dot = -dir[d] * static_cast<NumericType>(sgn);
        if (dot > bestDot) { bestDot = dot; best = nid; t = nb; }
      }
    if (best < 0) {
      ++nDepFail;
      return false;
    }
    tid = best;
  }
  // the fallbacks above (no site by coordination) take a gas neighbour of the
  // struck cell, which can lie against a barred material: then nowhere
  if (depBarred(t)) {
    ++nDepFail;
    return false;
  }
  if (depCredit_[tid] <= NumericType(0) && h.cellId >= 0) {
    depCredit_[tid] = depCredit_[h.cellId];   // the layer below hands over
    depCredit_[h.cellId] = 0;
  }
  // SWEEP UP what the moving surface left behind. A gas cell that was a
  // growth target and never quite filled keeps its fraction for ever: the
  // hand-over above only reaches the cell that was HIT, so every abandoned
  // target strands its credit. Without the sweep, a blanket holds 581
  // carbons that way against 463 standing in the film itself. Collecting from
  // the immediate neighbourhood moves it to the live front; nothing is
  // created, only relocated.
  {
    int span = 1;
    for (int d = 0; d < D; ++d) span *= 3;
    for (int sIdx = 0; sIdx < span; ++sIdx) {
      std::array<int, D> nb = t;
      int rem = sIdx;
      bool same = true;
      for (int d = 0; d < D; ++d) {
        const int o = rem % 3 - 1;
        nb[d] += o;
        if (o) same = false;
        rem /= 3;
      }
      if (same) continue;
      const int nid = lattice_->cellId(nb);
      // With mirrored sides a neighbour can be the mirror image of tid
      // itself, whose credit is tid's own. Adding it and zeroing it would
      // lose the credit, for example in a 3D slab four cells deep.
      if (nid < 0 || nid == tid || cells_.solid(nid) || depCredit_[nid] <= NumericType(0))
        continue;
      depCredit_[tid] += depCredit_[nid];
      depCredit_[nid] = 0;
    }
  }
  const NumericType atomsPerCell =
      (depRho_ > 0 ? depRho_ : p_.rho) * cellVolume();
  depCredit_[tid] += depAtoms_;
  // ONE cell per arrival, however much credit the sweep brought. Spending a
  // surplus immediately would place cells in a line outward along the
  // normal and grow a spike in place of a film, lowering the packing from
  // 0.48 to 0.39. The surplus is safe where it is. The sweep collects it
  // again at whichever neighbouring cell the next molecule lands on, so it
  // materialises where the surface actually is when that molecule arrives.
  // At one atom per cell (dx = rho^(-1/3)) the grid spacing as given is
  // rounded: 50.2 nm^-3 x 0.271081^3 = 1.0000022 atoms, so without a
  // tolerance one atom would never fill a cell in 3D. A cell within 1e-4 of
  // full counts as full.
  if (depCredit_[tid] >= atomsPerCell * (NumericType(1) - NumericType(1e-4))) {
    depCredit_[tid] -= atomsPerCell;
    addCellAt(t, h.cellId);
  }
  return true;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::clearSwept(std::uint8_t from, NumericType sites, const std::array<int, D> &centre) {
  if (sites <= 0)
    return;
  // The cascade covers an AREA of surface, sites/sigma0. Rounding that to a
  // whole-cell radius fails when it is smaller than a cell. Y_p/M
  // corresponds to 0.51 nm^2, and a 3x3 box sweeps ~3 nm^2, which would
  // clear ten times too much oxygen. So take the box, measure the surface
  // area actually inside it, and clear each candidate with probability
  // area_wanted/area_inside. The expected number cleared is then
  // sites*theta_from, independent of how the radius rounds.
  const NumericType want = sites / p_.sigma0;          // nm^(D-1)
  const int R = std::max(1, static_cast<int>(
                                std::ceil(cascadeRadius(sites))));
  const auto &dims = lattice_->dims();
  std::array<int, D> lo{}, hi{}, at{};
  for (int d = 0; d < D; ++d) {
    lo[d] = std::max(0, centre[d] - R);
    hi[d] = std::min(dims[d] - 1, centre[d] + R);
    at[d] = lo[d];
  }
  NumericType inside = 0;
  size_t surfInBox = 0;         ///< surface cells counted in the same walk
  std::vector<int> cand;
  if (cellIsWall_.size() != fill_->size()) cellIsWall_.assign(fill_->size(), 0);
  const NumericType cellA = cellFace();
  while (true) {
    const int id = lattice_->cellId(at);
    if (id >= 0 && cells_.solid(id) && isSurface(at)) {
      inside += cellA;
      ++surfInBox;
      if (state_[id] == from) {
        cand.push_back(id);
        cellIsWall_[id] = cells_.wall(at) ? 1 : 0;
      }
    }
    int d = 0;
    for (; d < D; ++d) {
      if (++at[d] <= hi[d]) break;
      at[d] = lo[d];
    }
    if (d == D) break;
  }
  if (inside <= 0)
    return;
  const NumericType p = std::min(NumericType(1), want / inside);
  if (from == Fluorinated) {
    // surfInBox comes from the walk above, on exactly the same predicate,
    // so no second traversal of the box is needed on every ion-enhanced
    // event.
    sweptWantF += double(p) * double(cand.size());
    if (surfInBox)
      sweptSiteF +=
          double(sites) * double(cand.size()) / double(surfInBox);
  }
  const bool impactOnWall = cells_.wall(centre);
  for (int id : cand)
    if (uni() < p) {
      if (from == Oxidised) {
        ++nClearO;
        if (ionHasReflected_) ++nClearORefl; else ++nClearODirect;
        if (cellIsWall_[id]) {
          ++nClearOWall;
          if (impactOnWall) ++nClearOWallDirect;
        } else
          ++nClearOFloor;
      } else
        ++nClearF;
      state_[id] = Bare;
    }
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::yieldSputter(NumericType E, NumericType cosT) const {
  NumericType f;
  if (spAngLaw_ == 1) {
    const NumericType c = std::min(NumericType(1), std::max(NumericType(0), cosT));
    f = std::max(NumericType(0),
                 ((((NumericType(-81.70) * c + NumericType(224.03)) * c -
                    NumericType(208.19)) * c + NumericType(67.569)) * c -
                  NumericType(0.711)) * c - NumericType(0.0242));
  } else {
    const NumericType s2 = std::max(NumericType(0), 1 - cosT * cosT);
    f = std::max(NumericType(0), (1 + p_.B_sp * s2) * cosT);
  }
  return p_.A_sp * std::max(NumericType(0), std::sqrt(E) - std::sqrt(p_.Eth_sp)) * f;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::fIE(NumericType cosT) const {
  if (ieAngLaw_ != 1)
    return fIon(cosT);
  const NumericType t =
      std::acos(std::min(NumericType(1), std::max(NumericType(-1), cosT))) *
      NumericType(180) / NumericType(M_PI);
  if (t <= NumericType(25))
    return 1;
  return std::max(NumericType(0), (90 - t) / 65 - (t - 25) * (t - 90) / 5000);
}

template <class NumericType, int D>
size_t VoxelPMC<NumericType, D>::oxideLoss(NumericType rate, NumericType dt) {
  const NumericType p = 1 - std::exp(-rate * dt);
  const auto &flats = surface_.exposedFlats();
  const long long n = static_cast<long long>(flats.size());
  const std::uint64_t pass = ++timedPass_;
  size_t fired = 0;
#pragma omp parallel for schedule(static) reduction(+ : fired) if (n >= 16384)
  for (long long k = 0; k < n; ++k) {
    const int id = lattice_->cellIdAt(flats[static_cast<size_t>(k)]);
    if (id < 0 || state_[id] != Oxidised)
      continue;
    if (static_cast<NumericType>(viennacore::keyedUniform(
            seed_, pass, static_cast<std::uint64_t>(id))) < p) {
      state_[id] = Bare;
      ++fired;
    }
  }
  return fired;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::mechThermal(NumericType dt) {
  const auto &rx = mt_.thermalRx;
  const auto &flats = surface_.exposedFlats();
  const long long n = static_cast<long long>(flats.size());
  const int nt = static_cast<int>(rx.size());
  if (n == 0 || nt == 0)
    return;
  const std::uint64_t pass = ++timedPass_;
  // events per cell and step, at most 255 in one step of dt
  std::vector<std::uint8_t> events(static_cast<size_t>(n) * nt, 0);
  bool any = false;
#pragma omp parallel for schedule(static) reduction(|| : any) if (n * nt >= 16384)
  for (long long k = 0; k < n; ++k) {
    const int id = lattice_->cellIdAt(flats[static_cast<size_t>(k)]);
    if (id < 0)
      continue;
    const int mat = (*material_)[id];
    for (int j = 0; j < nt; ++j) {
      const auto &R = mt_.reactions[static_cast<size_t>(rx[j])];
      const double mean = static_cast<double>(mNu_ * mK(R, mat) * mCovPart(R, id) * dt);
      if (!(mean > 0))
        continue;
      // the Poisson count with this mean, by inversion of one number
      const double u = static_cast<double>(static_cast<NumericType>(viennacore::keyedUniform(
          seed_ ^ (0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(j + 1)), pass,
          static_cast<std::uint64_t>(id))));
      double pk = std::exp(-mean), cdf = pk;
      int c = 0;
      while (u > cdf && c < 255) {
        ++c;
        pk *= mean / c;
        cdf += pk;
      }
      if (c > 0) {
        events[static_cast<size_t>(k) * nt + j] = static_cast<std::uint8_t>(c);
        any = true;
      }
    }
  }
  if (!any)
    return;
  for (long long k = 0; k < n; ++k)
    for (int j = 0; j < nt; ++j) {
      const int c = events[static_cast<size_t>(k) * nt + j];
      for (int e = 0; e < c; ++e) {
        // the cell may have gone or changed with the events before
        const auto at = lattice_->coordOf(flats[static_cast<size_t>(k)]);
        const int id = lattice_->cellId(at);
        if (id < 0 || !cells_.solid(id) || isMask(id))
          break;
        viennaray::CellHit<NumericType, D> h;
        if (!thermalHit(id, at, h))
          break;
        std::array<NumericType, D> dir{};
        for (int d = 0; d < D; ++d)
          dir[d] = -h.normal[d];
        if (!mFire(rx[j], h, dir, false, 1, thermalProducts_))
          break;
        ++nMechThermal;
      }
    }
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::thermalHit(int id, const std::array<int, D> &at, viennaray::CellHit<NumericType, D> &h) {
  const auto na = interaction_.interfaceNormalAt(at, std::max(1, emitR_));
  int axis = -1, sign = 0;
  NumericType best = -std::numeric_limits<NumericType>::max();
  for (int d = 0; d < D; ++d)
    for (int sg = -1; sg <= 1; sg += 2) {
      auto nb = at;
      nb[d] += sg;
      const int nid = lattice_->cellId(nb);
      if (nid < 0 || cells_.solid(nid))
        continue;
      const NumericType dot = sg * na[d];
      if (dot > best) {
        best = dot;
        axis = d;
        sign = sg;
      }
    }
  if (axis < 0)
    return false;
  h.cellId = id;
  h.index = at;
  h.distance = 0;
  h.enteredAxis = axis;
  h.enteredSign = sign;
  // the centre of the face lies in the cell's box stretched along its normal:
  // a start inside the cell, moved out by the clear restart (reemitFrom)
  h.inside = true;
  const auto &lo = lattice_->minCorner();
  const NumericType dx = delta();
  for (int d = 0; d < 3; ++d) {
    h.point[d] = 0;
    h.normal[d] = 0;
  }
  for (int d = 0; d < D; ++d)
    h.point[d] = lo[d] + (at[d] + NumericType(0.5)) * dx;
  h.point[axis] += NumericType(0.5) * sign * dx;
  h.normal[axis] = static_cast<NumericType>(sign);
  return true;
}

template <class NumericType, int D>
auto VoxelPMC<NumericType, D>::mechanismTablesOf(const ChemicalMechanism<NumericType> &mech, const std::vector<int> &cellMaterials, const std::map<std::string, NumericType> &radiiNm) -> MechTables {
  MechTables t;
  t.coverages = mech.coverageNames;
  t.sitesPerNm2 = mech.siteDensity * NumericType(1e-14);   // cm^-2 -> nm^-2
  if (!mech.coverageNames.empty() && t.sitesPerNm2 <= NumericType(0))
    Logger::getInstance()
        .addError("VoxelPMC::mechanismTablesOf: the mechanism gives no site density")
        .print();
  std::set<int> mats(cellMaterials.begin(), cellMaterials.end());
  mats.erase((int)Material::GAS);
  mats.insert((int)Material::Polymer);
  auto gasName = [](const std::string &label) {
    const std::string suf = "_flux";
    return label.size() > suf.size() &&
                   label.compare(label.size() - suf.size(), suf.size(), suf) == 0
               ? label.substr(0, label.size() - suf.size())
               : label;
  };
  // the traced neutrals, in the mechanism's order
  std::vector<int> tableOf(mech.gas.size(), -1);
  for (size_t g = 0; g < mech.gas.size(); ++g) {
    const auto &gs = mech.gas[g];
    if (!gs.traced || gs.isIonChannel) continue;
    MechGas mg;
    mg.name = gasName(gs.label);
    mg.flux = gs.sourceFlux;
    if (auto it = radiiNm.find(mg.name); it != radiiNm.end()) mg.radiusNm = it->second;
    tableOf[g] = static_cast<int>(t.gases.size());
    t.gases.push_back(mg);
  }
  // the ion yield channels
  std::vector<int> yieldOf(mech.gas.size(), -1);
  for (size_t y = 0; y < mech.ionYields.size(); ++y) {
    const auto &iy = mech.ionYields[y];
    MechYield my;
    my.A = iy.A; my.Eth = iy.Eth; my.B = iy.B;
    my.enhanced = iy.enhanced; my.law = iy.angularLaw;
    for (const int m : mats) {
      const auto mat = MaterialMap::mapToMaterial(m);
      my.mat.emplace_back(m, iy.materialA.get(mat), iy.materialEth.get(mat));
    }
    yieldOf[iy.gasIndex] = static_cast<int>(y);
    t.yields.push_back(my);
    if (mech.gas[iy.gasIndex].sourceFlux > t.ionFlux)
      t.ionFlux = mech.gas[iy.gasIndex].sourceFlux;
  }
  // the steps
  const auto k0 = mech.rateConstants();
  std::map<int, std::vector<NumericType>> kOf;
  for (const int m : mats) kOf[m] = mech.rateConstantsFor(MaterialMap::mapToMaterial(m));
  t.solids.clear();
  for (const auto &s : mech.solids) {
    t.solids.push_back(s.name);
    t.rhoPerNm3.push_back(s.rho * NumericType(10));   // 1e22 /cm3 -> /nm3
  }
  if (t.solids.empty()) { t.solids.push_back("solid"); t.rhoPerNm3.push_back(mech.rhoSolid * NumericType(10)); }
  for (size_t j = 0; j < mech.reactions.size(); ++j) {
    const auto &r = mech.reactions[j];
    MechReaction mr;
    mr.eq = r.equation;
    for (const auto &f : r.gasFactors) {
      if (yieldOf[f.index] >= 0) mr.yield = yieldOf[f.index];
      else if (tableOf[f.index] >= 0) mr.gas = tableOf[f.index];
    }
    // a step that consumes no traced gas and no ion is thermal: it fires with
    // time on the exposed cells (VoxelPMC::mechThermal)
    mr.k = k0[j];
    for (const int m : mats) mr.kMat.emplace_back(m, kOf[m][j]);
    for (const auto &f : r.coverageFactors) mr.cov.emplace_back(f.index, f.exponent);
    mr.freeExp = r.freeSiteExponent.empty() ? 0 : r.freeSiteExponent[0];
    for (const NumericType n : r.nu) mr.nu.push_back(static_cast<int>(std::lround(n)));
    mr.solid.assign(t.solids.size(), NumericType(0));
    if (r.solidAtoms != NumericType(0)) {
      const int si = std::max(0, std::min<int>(r.solidIndex, (int)t.solids.size() - 1));
      mr.solid[si] = r.solidAtoms;
      if (r.solidAtoms > NumericType(0)) t.filmSolid = si;
    }
    // the traced gases the step releases, launched as products from the
    // reacting cell so that etch products can redeposit
    {
      const auto arrow = r.equation.find("->");
      if (arrow != std::string::npos) {
        std::stringstream rhs(r.equation.substr(arrow + 2));
        std::string term;
        while (std::getline(rhs, term, '+')) {
          const auto b = term.find_first_not_of(" \t");
          const auto e = term.find_last_not_of(" \t");
          if (b == std::string::npos) continue;
          term = term.substr(b, e - b + 1);
          size_t q = 0;
          while (q < term.size() && std::isdigit(static_cast<unsigned char>(term[q]))) ++q;
          const int mult = q > 0 ? std::atoi(term.substr(0, q).c_str()) : 1;
          const std::string name = term.substr(q);
          for (size_t g = 0; g < t.gases.size(); ++g)
            if (t.gases[g].name == name)
              for (int m = 0; m < mult; ++m) mr.emit.push_back(static_cast<int>(g));
        }
      }
    }
    const int idx = static_cast<int>(t.reactions.size());
    t.reactions.push_back(mr);
    if (mr.yield >= 0) t.ionRx.push_back(idx);
    else if (mr.gas >= 0) t.gases[mr.gas].rx.push_back(idx);
    else t.thermalRx.push_back(idx);
  }
  t.bulkSolid = 0;
  if (t.filmSolid >= 0 && t.solids.size() > 1)
    t.bulkSolid = t.filmSolid == 0 ? 1 : 0;
  t.filmMaterial = (int)Material::Polymer;
  // a deposit of the mechanism's only solid is the substrate itself (the
  // redeposited silicon of Guo et al. 2024, Table 2): its cells take the
  // material they grow on, silicon on the mask
  if (t.filmSolid >= 0 && t.solids.size() == 1) t.filmMaterial = -1;
  const auto &is = mech.ionSource;
  t.meanEnergy = is.meanEnergy; t.sigmaEnergy = is.sigmaEnergy;
  t.ionExponent = is.exponent;
  t.thetaRMin = is.thetaRMin; t.thetaRMax = is.thetaRMax;
  t.minAngle = is.minAngle; t.inflectAngle = is.inflectAngle; t.n_l = is.n_l;
  return t;
}

template <class NumericType, int D>
std::vector<size_t> VoxelPMC<NumericType, D>::mechanismInventory() const {
  std::vector<size_t> s(3 * std::max(mNC_, 1), 0);
  if (!mech_) return s;
  const size_t sites = lattice_->sites();
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    const int id = lattice_->cellId(idx);
    if (id < 0) continue;
    const int where = !cells_.solid(id) ? 2 : (cells_.exposed(idx) ? 0 : 1);
    for (int i = 0; i < mNC_; ++i)
      s[size_t(where) * mNC_ + i] += mCount(id, i);
  }
  return s;
}

template <class NumericType, int D>
std::vector<NumericType> VoxelPMC<NumericType, D>::mechanismSurfaceCoverage() const {
  std::vector<NumericType> s(mNC_ + 2, 0);
  if (!mech_) return s;
  const size_t sites = lattice_->sites();
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    const int id = lattice_->cellId(idx);
    if (id < 0 || !cells_.solid(id) || isMask(id) || !cells_.exposed(idx)) continue;
    if (mt_.filmSolid >= 0 && (*material_)[id] == mt_.filmMaterial) {
      s[mNC_ + 1] += 1;
      continue;
    }
    for (int i = 0; i < mNC_; ++i) s[i] += NumericType(mCount(id, i)) / mC_;
    s[mNC_] += 1;
  }
  if (s[mNC_] > 0)
    for (int i = 0; i < mNC_; ++i) s[i] /= s[mNC_];
  return s;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::casFCommit(int sid, const std::array<int, D> &site) {
  const bool topSite = cells_.gasAbove(site);
  ++(topSite ? nFbondTop : nFbondSide);
  if (nF_[sid] >= cascadeTop_) {
    ++(topSite ? nSiF4Top : nSiF4Side);
    ++nCasAdv[cascadeTop_];
    removalTally_ = &remTh;
    if (removeAtoms(site, p_.rho * cellVolume())) ++nCasDesorb;
  } else {
    ++nCasAdv[nF_[sid]];
    ++nF_[sid];
    state_[sid] = Fluorinated;
  }
  ++nAdsF;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::simpleCommit(const viennaray::CellHit<NumericType, D> &h, int bounce) {
  removalTally_ = &remTh;
  const std::size_t failBefore = nRemoveFail;
  const bool removed = removeAtoms(h.index, simpleAtoms_);
  const bool blocked = (nRemoveFail != failBefore);
  if (!removed && blocked)
    return false;
  if (removed) { if (bounce == 0) ++nRem0; else ++nRemB; }
  return true;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::cascadeIonImpact(const viennaray::CellHit<NumericType, D> &h, NumericType E, NumericType cosT, const std::array<int, D> *picked) {
  const int id = h.cellId;
  const NumericType atomsPerCell = p_.rho * cellVolume();
  // ONE IDENTITY, ONE YIELD. Belen weights his three yields by
  // theta_F and theta_O; here those are not probabilities, they
  // are what the cell IS, so the identity selects the yield and
  // the ion takes the cell whatever step it had. Nothing is
  // stripped off a neighbour. There is no step to reduce and no
  // site to clear, so the cascade sweep has no counterpart.
  //
  // The yield scaling is EXACTLY the one of the flag model, Y/ionWeight_
  // per super-particle, so that turning the cascade on changes the
  // chemistry while the ion dose stays the same.
  // Ion hop. The ion reacts on a cell of its collision cascade, with the
  // same neighbourhood and weights as the neutrals. That cell's state sets
  // the channel, and the cell is what goes.
  std::array<int, D> rat{};
  if (picked && hopCandidate(*picked)) {
    rat = *picked;
  } else {
    const auto vp = viewPoint(h);
    rat = hopSite(h.index, &vp);
  }
  const int rid = lattice_->cellId(rat);
  if (rid != id) ++nIonHop; else ++nIonHopStay;
  const bool isOx = state_[rid] == Oxidised;
  const bool isF = state_[rid] == Fluorinated;
  const NumericType Y = isOx ? yieldClearO(E, cosT)
                       : isF ? yieldEnhanced(E, cosT) * ieStepFactor(rid)
                             : yieldSputter(E, cosT);
  if (isOx)     ++nCasIonO;
  else if (isF) ++nCasIonF;
  else          ++nCasIonSi;
  removalTally_ = isOx ? &remOx : isF ? &remIE : &remSp;
  const int want = drawCount(Y / (ionWeight_ * atomsPerCell));
  // EACH CHANNEL TAKES ITS OWN SPECIES ONLY, as the reactions
  // say: Ar + SiF_k + Si -> SiF_x(g) removes fluorinated Si,
  // Ar + SiO + Si -> O + Si_s removes SiO, Ar + Si -> Si_s
  // removes bare Si. The cell the ion hit goes first; further
  // cells the yield asks for come only from exposed cells of
  // the SAME identity in the footprint, and when there are
  // none the rest is not taken. Picking any exposed cell would let
  // an ion-enhanced event remove bare Si and SiO and leave the
  // fluorinated cell it hit to finish its cascade as SiF4.
  atomsOwed += want * p_.rho * cellVolume();
  if (want > 0) {
    // sputtering (a bare site) takes silicon in every state
    // beyond the site itself, the other channels only their
    // own species
    ionOnly_ = sputterAll_ && !isOx && !isF
                   ? -1
                   : static_cast<int>(state_[rid]);
    removeCellAt(rat);
    ++nIonHitTaken;
    if (removalTally_ == &remIE)      { ++dxIE[0]; ++nDxIE; }
    else if (removalTally_ == &remSp) { ++dxSp[0]; ++nDxSp; }
    for (int c = 1; c < want; ++c)
      if (!removeNearby(rat, damageRadius(Y / ionWeight_))) {
        nIonShort += static_cast<size_t>(want - c);
        break;
      }
    ionOnly_ = -1;
  }
  if (sputterAll_ && (isOx || isF))
    sputterCovered(rat, E, cosT, atomsPerCell);
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::flatIonImpact(const viennaray::CellHit<NumericType, D> &h, NumericType E, NumericType cosT, int bounce) {
  const int id = h.cellId;
  const NumericType atomsPerCell = p_.rho * cellVolume();
  const NumericType Ysp = yieldSputter(E, cosT);
  removalTally_ = &remSp;
  // The footprint belongs to what THIS super-particle removes,
  // Ysp/M atoms. Passing the full yield of a whole cascade, Ysp, would
  // scatter a sixteenth of the material (M = 16) over the footprint of
  // all of it, 5.9 cells instead of 2.3 at 100 eV.
  // ONE SUPER-PARTICLE CARRIES 1/ionWeight_ OF THE YIELD. The flux is
  // launched at fluxIon*ionWeight_, so the whole-cell path must divide
  // exactly as the fractional path does, or the dose scales with the
  // weight. Without that division, at the same physical dose:
  //     sputter        80 cells at weight 1   1322 at weight 16  (16.5x)
  //     ion-enhanced 2034 cells at weight 1  20134 at weight 16   (9.9x)
  // Ion-enhanced removal then scales sub-linearly only because
  // removeNearby runs out of eligible cells, which caps the damage
  // without conserving dose, and that saturation makes a weight sweep
  // look converged.
  //
  // THE TEST IS THAT REMOVAL IS WEIGHT-INDEPENDENT. A super-particle
  // count is a variance choice and must not move the mean. Check it by
  // sweeping ionWeight and comparing the removal.
  const NumericType Rsp = damageRadius(Ysp / ionWeight_);
  removeCells(h.index, drawCount(Ysp / (ionWeight_ * atomsPerCell)), Rsp);

  if (uni() < fFrac(id)) {
    ++nIonsOnF;
    {
      if (reflRem.empty()) {
        reflRem.assign(lattice_->dims()[0], 0);
        directRem.assign(lattice_->dims()[0], 0);
      }
      const double y = yieldEnhanced(E, cosT);
      const int q = std::min(8, (int)(std::acos(std::min(
          NumericType(1), cosT)) * 180.0 / M_PI / 10.0));
      const int hx = lattice_->canonical(h.index)[0];
      if (bounce > 0) { ++reflRem[hx]; reflY += y; ++reflAng[q]; }
      else            { ++directRem[hx]; directY += y; }
    }
    { const int q = std::min(8, (int)(std::acos(std::min(NumericType(1),
                    cosT)) * 180.0 / M_PI / 10.0));
      ++angRem[q]; }
    removalTally_ = &remIE;
    const NumericType Y = yieldEnhanced(E, cosT);
    const NumericType R = damageRadius(Y / ionWeight_);
    removeCells(h.index, drawCount(Y / (ionWeight_ * atomsPerCell)), R);
    // NOTE: the sweep is done once per ion below, since it must not be
    // conditioned on this cell being F as well.
  }
  // the cascade sweeps the surface it covers, whatever it landed on.
  // nClearF is counted inside clearSwept, per cell actually cleared.
  // Counting the EXPECTED site count here as well would report more F*
  // destroyed than was ever created.
  {
    const NumericType sF = 2 * yieldEnhanced(E, cosT) / ionWeight_;
    clearSwept(Fluorinated, sF, h.index);
    clearSwept(Oxidised, yieldClearO(E, cosT) / ionWeight_, h.index);
  }
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::mCovPart(const MechReaction &r, int id) const {
  NumericType v = 1;
  for (const auto &ce : r.cov) {
    const NumericType t = NumericType(mCount(id, ce.first)) / mC_;
    for (int k = 0; k < ce.second; ++k) v *= t;
  }
  if (r.freeExp > 0) {
    const NumericType f = mFree(id);
    for (int k = 0; k < r.freeExp; ++k) v *= f;
  }
  return v;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::mYield(const MechYield &y, int mat, NumericType E, NumericType cosT) const {
  NumericType A = y.A, Eth = y.Eth;
  for (const auto &m : y.mat)
    if (std::get<0>(m) == mat) { A = std::get<1>(m); Eth = std::get<2>(m); }
  if (A <= 0) return 0;
  const NumericType c = std::min(NumericType(1), std::max(NumericType(0), cosT));
  const NumericType angle = std::acos(c);
  NumericType f;   // the level set's four forms (ChemicalIon::surfaceCollision)
  if (y.law == 1 && y.enhanced) {
    const NumericType t = angle * NumericType(180) / NumericType(M_PI);
    f = t <= NumericType(25)
            ? NumericType(1)
            : std::max((90 - t) / 65 - (t - 25) * (t - 90) / 5000, NumericType(0));
  } else if (y.law == 1) {
    f = std::max(((((NumericType(-81.70) * c + NumericType(224.03)) * c -
                    NumericType(208.19)) * c + NumericType(67.569)) * c -
                  NumericType(0.711)) * c - NumericType(0.0242),
                 NumericType(0));
  } else if (y.enhanced) {
    f = c < NumericType(0.5)
            ? std::max(NumericType(3) - NumericType(6) * angle / NumericType(M_PI),
                       NumericType(0))
            : NumericType(1);
  } else {
    f = std::max((NumericType(1) + y.B * (NumericType(1) - c * c)) * c,
                 NumericType(0));
  }
  return A * std::max(std::sqrt(E) - std::sqrt(Eth), NumericType(0)) * f;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::mMixAround(const std::array<int, D> &at, int uid) {
  const int mat = (*material_)[uid];
  int grp[27];
  int ng = 0;
  grp[ng++] = uid;
  int span = 1;
  for (int d = 0; d < D; ++d) span *= 3;
  for (int s = 0; s < span; ++s) {
    std::array<int, D> nb = at;
    int rem = s;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % 3 - 1;
      nb[d] += o;
      if (o) same = false;
      rem /= 3;
    }
    if (same) continue;
    const int bid = lattice_->cellId(nb);
    if (bid < 0 || !cells_.solid(bid) || isMask(bid) || (*material_)[bid] != mat ||
        !cells_.exposed(nb))
      continue;
    bool dup = false;   // a mirror image of a cell already in the group
    for (int c = 0; c < ng; ++c) dup = dup || grp[c] == bid;
    if (!dup) grp[ng++] = bid;
  }
  if (ng < 2) return;
  int total[64] = {};
  const int nc = std::min(mNC_, 64);
  for (int c = 0; c < ng; ++c)
    for (int i = 0; i < nc; ++i) {
      total[i] += mCount(grp[c], i);
      mcount_[size_t(grp[c]) * mNC_ + i] = 0;
    }
  int used[27] = {};
  for (int i = 0; i < nc; ++i) {
    const int base = total[i] / ng;
    for (int c = 0; c < ng; ++c) {
      const int put = std::min(base, mC_ - used[c]);
      mcount_[size_t(grp[c]) * mNC_ + i] = static_cast<std::uint8_t>(put);
      used[c] += put;
      total[i] -= put;
    }
  }
  for (int i = 0; i < nc; ++i)
    for (; total[i] > 0; --total[i]) {
      int pick = -1, seen = 0;
      for (int c = 0; c < ng; ++c)
        if (used[c] < mC_ && uni() * ++seen < NumericType(1)) pick = c;
      if (pick < 0) { nMechLostAdsorbate += total[i]; break; }
      mcount_[size_t(grp[pick]) * mNC_ + i] =
          static_cast<std::uint8_t>(mCount(grp[pick], i) + 1);
      ++used[pick];
    }
  for (int c = 0; c < ng; ++c)
    mNote(grp[c]);
  ++nMechMixed;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::mFire(int r, const viennaray::CellHit<NumericType, D> &h, const std::array<NumericType, D> &dir, bool byIon, NumericType split, bool products) {
  const auto &R = mt_.reactions[r];
  const auto at = lattice_->canonical(h.index);
  const int id = lattice_->cellId(at);
  if (id < 0 || !cells_.solid(id)) return false;
  // ONE UNIT IN `split` SUB-EVENTS. A unit that fills more than one cell is
  // carried by split sub-events, a gas's sub-particles or an ion step's
  // events, each of which adds or takes ONE cell with probability (cells per
  // unit) / split. A film unit of 2.28 cells, for example, is carried by
  // three particles with probability 2.28/3 each, and the removal is split
  // the same way. The step's adsorbate changes belong to the unit, so they
  // happen with probability 1/split.
  const bool full = split <= NumericType(1) || uni() * split < NumericType(1);
  const int sid = mSolidOf(id);
  bool removes = false, deposits = false;
  for (size_t s = 0; s < R.solid.size(); ++s) {
    if (R.solid[s] > 0) deposits = true;
    if (R.solid[s] < 0) {
      if (sid != static_cast<int>(s)) {
        ++nMechNoSolid;
        return false;
      }
      removes = true;
    }
  }
  // the products' start, taken on the surface as it is before the step
  // changes it: in the gas beside the reacting cell, cosine about its normal
  // (the re-emission of a reflected neutral)
  std::array<NumericType, D> eo{}, ed = dir;
  bool eok = false;
  const bool launch = full && products && !R.emit.empty();
  if (launch) {
    const bool faceHere = isMask(h.cellId);
    eok = reemitFrom(h, eo, ed, faceHere, faceHere,
                     faceHere ? -1 : emitR_,
                     faceHere ? NumericType(-1) : emitOff_, true);
  }
  if (!full) {
    // only the deposition, below
  } else if (deposits) {
    // A DEPOSIT IS A NEW CELL. The site state the step produces belongs to
    // the cell it grows (below), and the cell it lands on keeps its own. For
    // the film (no coverage change) the two are the same.
  } else if (!removes) {
    // the counts must allow it: an adsorbate consumed has to be there, a
    // site taken has to be free
    int used = 0;
    for (int i = 0; i < mNC_; ++i) {
      const int n = mCount(id, i) + R.nu[i];
      if (n < 0 || n > mC_) return false;
      used += n;
    }
    if (used > mC_) return false;
    for (int i = 0; i < mNC_; ++i)
      mcount_[size_t(id) * mNC_ + i] =
          static_cast<std::uint8_t>(mCount(id, i) + R.nu[i]);
    mNote(id);
  }
  for (size_t s = 0; s < R.solid.size(); ++s) {
    const NumericType a = R.solid[s];
    if (a < 0) {
      // whole cells of this solid, a mean of |a| / (units one cell holds)
      // per unit, shared over the split sub-events: one cell each when the
      // split matches; the reacting cell first, any rest from its
      // neighbours of the same material (removeNearby's footprint)
      NumericType cells = -a / mUnitsPerCell_[s] / std::max(split, NumericType(1));
      if (std::abs(cells - std::round(cells)) < NumericType(1e-4))
        cells = std::round(cells);
      const int k = drawCount(cells);
      if (k <= 0) continue;
      const int mat = (*material_)[id];
      removalTally_ = !byIon ? &remTh : (R.cov.empty() ? &remSp : &remIE);
      atomsOwed += k * p_.rho * cellVolume();
      // THE STEP CONSUMES ITS STOICHIOMETRY, and the rest of the cell's
      // adsorbate stays. The level set's site balance changes a coverage only
      // by the step's nu: Cl_ion + 4Cl* + Si -> SiCl4 takes four Cl* and no
      // O*. Taking every adsorbate with the cell would renew the O* on each
      // removal, about every 0.1 s per surface cell on a blanket under a
      // chlorine mechanism with oxygen, which keeps theta_O near 0.05 against
      // the mechanism's 0.25 and etches 17 % faster. What the step does not
      // consume stays on the surface and goes to a cell the removal uncovers.
      std::vector<int> left(mNC_, 0);
      int nLeft = 0;
      for (int i = 0; i < mNC_; ++i) {
        // a sub-event that does not carry the unit's stoichiometry consumes
        // nothing
        left[i] = full ? std::max(0, mCount(id, i) + R.nu[i]) : mCount(id, i);
        nLeft += left[i];
      }
      std::array<bool, 2 * D> wasExp{};
      if (mNC_ > 0) {
        int q = 0;
        for (int d = 0; d < D; ++d)
          for (int sg = -1; sg <= 1; sg += 2) {
            auto nb = at; nb[d] += sg;
            wasExp[q++] = cells_.exposed(nb);
          }
      }
      removeCellAt(at);
      ++nMechRemovedCells;
      if (nLeft > 0) {
        // the receivers: the solid face neighbours of the same material,
        // those the removal uncovered first (in random order), then the
        // rest. Each leftover adsorbate goes to the first with a free site.
        // Where none has one, it takes the site of a randomly chosen
        // adsorbate of the first receiver, which leaves, so the loss falls
        // on what is most abundant there. Dropping the leftover when the
        // receiver is full would lose 2946 adsorbates per 10 nm of a blanket
        // under a chlorine mechanism with oxygen, nearly all O*, since the
        // step has consumed the cell's Cl*.
        // Receivers in three tiers, each in random order: the face
        // neighbours the removal uncovered, the other face neighbours, and
        // the exposed edge and corner neighbours of the 3^D neighbourhood
        // (all solid, not mask, of the removed cell's material).
        int rcv[27];
        int tier[27];
        int nr = 0;
        {
          int q = 0;
          for (int d = 0; d < D; ++d)
            for (int sg = -1; sg <= 1; sg += 2, ++q) {
              auto nb = at; nb[d] += sg;
              const int bid = lattice_->cellId(nb);
              if (bid < 0 || !cells_.solid(bid) || isMask(bid) || (*material_)[bid] != mat)
                continue;
              bool dup = false;   // a mirror image of a cell already listed
              for (int c = 0; c < nr; ++c) dup = dup || rcv[c] == bid;
              if (dup) continue;
              rcv[nr] = bid; tier[nr] = wasExp[q] ? 1 : 0; ++nr;
            }
          int span = 1;
          for (int d = 0; d < D; ++d) span *= 3;
          for (int s = 0; s < span; ++s) {
            std::array<int, D> nb = at;
            int rem = s, nz = 0;
            for (int d = 0; d < D; ++d) {
              const int o = rem % 3 - 1;
              nb[d] += o; nz += o != 0;
              rem /= 3;
            }
            if (nz < 2) continue;            // the face neighbours are in already
            const int bid = lattice_->cellId(nb);
            if (bid < 0 || !cells_.solid(bid) || isMask(bid) || (*material_)[bid] != mat ||
                !cells_.exposed(nb))
              continue;
            bool dup = false;
            for (int c = 0; c < nr; ++c) dup = dup || rcv[c] == bid;
            if (dup) continue;
            rcv[nr] = bid; tier[nr] = 2; ++nr;
          }
          // shuffle, then a stable sort by tier
          for (int c = nr - 1; c > 0; --c) {
            const int j = static_cast<int>(uni() * (c + 1)) % (c + 1);
            std::swap(rcv[c], rcv[j]); std::swap(tier[c], tier[j]);
          }
          for (int c = 1; c < nr; ++c)
            for (int e = c; e > 0 && tier[e - 1] > tier[e]; --e) {
              std::swap(rcv[e], rcv[e - 1]); std::swap(tier[e], tier[e - 1]);
            }
        }
        if (nr == 0) {
          nMechLostAdsorbate += nLeft;
        } else {
          for (int i = 0; i < mNC_; ++i)
            for (int a = 0; a < left[i]; ++a) {
              int to = -1;
              for (int c = 0; c < nr && to < 0; ++c) {
                int used = 0;
                for (int j = 0; j < mNC_; ++j) used += mCount(rcv[c], j);
                if (used < mC_) to = rcv[c];
              }
              if (to < 0) {
                // no free site anywhere: displace one adsorbate of the
                // first receiver, of its most abundant species (ties drawn
                // at random), which changes its composition least
                to = rcv[0];
                int best = -1, bestN = 0, ties = 0;
                for (int j = 0; j < mNC_; ++j) {
                  const int n = mCount(to, j);
                  if (n > bestN) { bestN = n; best = j; ties = 1; }
                  else if (n == bestN && n > 0 && uni() * ++ties < 1) best = j;
                }
                if (best >= 0) {
                  mcount_[size_t(to) * mNC_ + best] =
                      static_cast<std::uint8_t>(mCount(to, best) - 1);
                  ++nMechOverflow;
                }
              }
              mcount_[size_t(to) * mNC_ + i] =
                  static_cast<std::uint8_t>(mCount(to, i) + 1);
              mNote(to);
              ++nMechHandedDown;
            }
        }
      }
      // ION MIXING OF THE UNCOVERED SURFACE. Under 200 eV ions the top
      // nanometre is mixed (Guo, Bai and Sawin, J. Vac. Sci. Technol. A 27,
      // 388 (2009)), so an atom carries the adsorbate of its surroundings
      // before it is uncovered, as the level set's coverage, a field moving
      // with the surface, has it. Each cell that the removal by an ion
      // uncovers therefore shares one composition with the exposed cells of
      // its material around it (3^D neighbourhood); with shareIonsOnly_ false
      // every removal does. The adsorbates are moved, never created.
      if (mNC_ > 0 && (byIon || !shareIonsOnly_)) {
        int q = 0;
        for (int d = 0; d < D; ++d)
          for (int sg = -1; sg <= 1; sg += 2, ++q) {
            if (wasExp[q]) continue;
            auto nb = at; nb[d] += sg;
            const int uid = lattice_->cellId(nb);
            if (uid < 0 || !cells_.solid(uid) || isMask(uid) || (*material_)[uid] != mat)
              continue;
            mMixAround(nb, uid);
          }
      }
      onlyMaterial_ = mat;
      const NumericType rad =
          std::cbrt(NumericType(3) * cells / (4 * NumericType(M_PI)));
      for (int c = 1; c < k; ++c) {
        if (!removeNearby(at, rad, true)) { ++nRemoveFail; break; }
        ++nMechRemovedCells;
      }
      onlyMaterial_ = -1;
    } else if (a > 0) {
      if (static_cast<int>(s) != mt_.filmSolid) continue;  // only the film grows
      // ONE CELL PER PLACEMENT: a unit fills a / (units per cell) cells, so
      // each of the mult sub-particles places one cell with probability
      // a / (units per cell) / mult (drawCount: whole cells, mean exact)
      const int n = drawCount(a / mUnitsPerCell_[s] / std::max(split, NumericType(1)));
      auto hs = h;
      hs.index = at;
      hs.cellId = id;
      depStepRx_ = r;   // depBarred: never against a material this step cannot act on
      for (int c = 0; c < n; ++c) {
        const auto grown = depositedCells_;
        if (!depositAt(hs, dir)) continue;
        ++nMechDeposits;
        // the new cell carries the state the step gives the site, e.g. a
        // redeposited SiCl is a silicon cell in the state SiCl
        if (full && depositedCells_ > grown) {
          const int nid = lattice_->cellId(lattice_->canonical(lastAdded_));
          if (nid >= 0) {
            for (int i = 0; i < mNC_; ++i)
              if (R.nu[i] > 0)
                mcount_[size_t(nid) * mNC_ + i] =
                    static_cast<std::uint8_t>(std::min(R.nu[i], mC_));
            mNote(nid);
          }
        }
      }
      depStepRx_ = -1;
    }
  }
  if (eok)
    for (const int g : R.emit) {
      mEmit_.push_back(MechEmit{g, eo, ed});
      ++nMechEmitted;
    }
  else if (launch)
    nMechEmitNoStart += R.emit.size();
  ++nMechRx_[r];
  return true;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::mNeutralHit(const viennaray::CellHit<NumericType, D> &h, const std::array<NumericType, D> &dir) {
  auto hs = h;
  if (!isMask(h.cellId)) {
    const auto vp = viewPoint(h);
    hs.index = hopSite(h.index, &vp);
  }
  hs.index = lattice_->canonical(hs.index);
  hs.cellId = lattice_->cellId(hs.index);
  const int sid = hs.cellId;
  if (sid < 0 || mGasNow_ < 0) return false;
  const int mat = (*material_)[sid];
  const NumericType u = uni();
  NumericType acc = 0;
  for (const int r : mt_.gases[mGasNow_].rx) {
    const auto &R = mt_.reactions[r];
    const NumericType p = mK(R, mat) * mCovPart(R, sid);
    acc += p;
    if (u < acc) {
      if (tlRecord_) {
        // the parallel phase: the decision is recorded, parApply fires it
        ParEvent ev;
        ev.r = r;
        ev.gas = mGasNow_;
        ev.mult = mt_.gases[mGasNow_].mult;
        ev.pRec = p;
        ev.h = h;
        ev.site = hs.index;
        ev.dir = dir;
        parPush(ev);
        return true;
      }
      if (mFire(r, hs, dir, false, mt_.gases[mGasNow_].mult)) {
        ++nMechNeutralReact;
        return true;
      }
      break;
    }
  }
  ++nMechNeutralReflect;   // a plain counter, racy in the parallel phase
  return false;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::mIonHit(const viennaray::CellHit<NumericType, D> &h, const std::array<NumericType, D> &dir, NumericType E, NumericType cosT) {
  if (tlRecord_) {
    // the parallel phase: the impact is recorded; parApply runs this
    // function on it, hop, yields and draws included, on the cell as it is
    // by then
    ParEvent ev;
    ev.ion = true;
    ev.h = h;
    ev.dir = dir;
    ev.E = E;
    ev.cosT = cosT;
    parPush(ev);
    return;
  }
  auto hs = h;
  if (!isMask(h.cellId)) {
    const auto vp = viewPoint(h);
    hs.index = hopSite(h.index, &vp);
  }
  hs.index = lattice_->canonical(hs.index);
  hs.cellId = lattice_->cellId(hs.index);
  const int rid = hs.cellId;
  if (rid < 0) return;
  const int mat = (*material_)[rid];
  int want[64] = {};
  const size_t n = std::min<size_t>(mt_.ionRx.size(), 64);
  NumericType split[64];
  for (size_t j = 0; j < n; ++j) {
    const auto &R = mt_.reactions[mt_.ionRx[j]];
    const NumericType Y = mYield(mt_.yields[R.yield], mat, E, cosT) *
                          mK(R, mat) * mCovPart(R, rid);
    // a step whose unit is more than one cell fires once per CELL: split
    // times the unit events, each taking one cell (mFire)
    split[j] = std::max(NumericType(1), R.cells);
    want[j] = Y > 0 ? drawCount(Y / ionWeight_ * split[j]) : 0;
  }
  for (size_t j = 0; j < n; ++j)
    for (int e = 0; e < want[j]; ++e)
      if (mFire(mt_.ionRx[j], hs, dir, true, split[j]))
        ++nMechIonEvents;
}

template <class NumericType, int D>
std::array<size_t, 3> VoxelPMC<NumericType, D>::cvdCensus() const {
  std::array<size_t, 3> c{0, 0, 0};
  for (size_t id = 0; id < cellIdx_.size(); ++id) {
    if (!cells_.solid(static_cast<int>(id)) || isMask(static_cast<int>(id)) ||
        !cells_.exposed(cellIdx_[id]))
      continue;
    if (state_[id] == Silyl) ++c[1];
    else if (state_[id] == Hydrogenated) ++c[2];
    else ++c[0];
  }
  return c;
}

template <class NumericType, int D>
std::vector<size_t> VoxelPMC<NumericType, D>::cascadeCensus() const {
  std::vector<size_t> c(static_cast<size_t>(cascadeTop_) + 2, 0);
  const auto &dims = lattice_->dims();
  size_t n = 1;
  for (int d = 0; d < D; ++d) n *= static_cast<size_t>(dims[d]);
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < n; ++flat) {
    idx = lattice_->coordOf(flat);
    if (!isSurface(idx)) continue;
    const int id = lattice_->cellId(idx);
    if (id < 0) continue;
    if (state_[id] == Oxidised) ++c.back();
    else ++c[nF_[id] <= cascadeTop_ ? nF_[id] : cascadeTop_];
  }
  return c;
}

template <class NumericType, int D>
std::array<NumericType, 2> VoxelPMC<NumericType, D>::coverages() const {
  const size_t sites = lattice_->sites();
  size_t nF = 0, nO = 0, n = 0;
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    if (!isSurface(idx))
      continue;
    const int id = lattice_->cellId(idx);
    ++n;
    if (cascade_) {
      // theta_F's counterpart is the top step, the silicon already carrying a
      // full complement of fluorine and about to leave, rather than the mean
      // bond count. See the sweep in step(): n4 reproduces Belen's theta_F.
      if (nF_[id] >= cascadeTop_) ++nF;
      else if (state_[id] == Oxidised) ++nO;
    } else {
      if (state_[id] == Fluorinated) ++nF;
      else if (state_[id] == Oxidised) ++nO;
    }
  }
  surfCellCount_ = n;          // what coverages() actually divided by
  if (!n)
    return {0, 0};
  return {static_cast<NumericType>(nF) / static_cast<NumericType>(n),
          static_cast<NumericType>(nO) / static_cast<NumericType>(n)};
}

template <class NumericType, int D>
double VoxelPMC<NumericType, D>::polymerCarbons() const {
  const double perCell =
      double(depRho_ > 0 ? depRho_ : p_.rho) * double(cellVolume());
  const auto &dims = lattice_->dims();
  size_t sites = 1;
  for (int d = 0; d < D; ++d) sites *= size_t(dims[d]);
  double held = 0;
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    size_t rem = flat;
    for (int d = 0; d < D; ++d) {
      idx[d] = int(rem % size_t(dims[d]));
      rem /= size_t(dims[d]);
    }
    const int id = lattice_->cellId(idx);
    if (id < 0) continue;
    // A cell that has just flipped keeps whatever credit was left over, and
    // hands it on when the next layer grows on it, so that credit is still
    // in the system wherever the cell now is.
    if (depCredit_.size() == fill_->size())
      held += double(depCredit_[id]);
    if (isPolymer(id))
      held += (remCredit_.size() == fill_->size() && remCredit_[id] > 0)
                  ? double(remCredit_[id]) : perCell;
  }
  return held;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::polymerMonolayers() const {
  const auto &dims = lattice_->dims();
  const size_t sites = lattice_->sites();
  size_t cells = 0, columns = 1;
  for (int d = 0; d < D - 1; ++d) columns *= static_cast<size_t>(dims[d]);
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    if (isPolymer(lattice_->cellId(idx))) ++cells;
  }
  return static_cast<NumericType>(cells) / static_cast<NumericType>(columns) *
         delta() / fc_.monolayer;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::removeAtomsAt(std::array<int, D> cell, const std::array<NumericType, D> &dir, NumericType atoms, NumericType rho, bool polymer) {
  if (remCredit_.size() != fill_->size())
    remCredit_.assign(fill_->size(), NumericType(0));
  const NumericType perCell = rho * cellVolume();
  NumericType owed = atoms;
  for (int guard = 0; guard < 8 && owed > NumericType(0); ++guard) {
    const int id = lattice_->cellId(cell);
    if (id < 0 || !cells_.solid(id) || isMask(id))
      break;
    if (polymer ? !isPolymer(id) : !isOxide(id))
      break;
    if (remCredit_[id] <= NumericType(0))
      remCredit_[id] = perCell;              // a cell that is still whole
    const NumericType take = std::min(owed, remCredit_[id]);
    remCredit_[id] -= take;
    owed -= take;
    if (remCredit_[id] > NumericType(1e-12))
      break;                                  // partly eaten, still standing
    removeCellAt(cell);
    remCredit_[id] = 0;
    if (owed <= NumericType(0))
      break;
    // carry the rest into the next cell along the ray
    const auto &mn = lattice_->minCorner();
    std::array<NumericType, D> pt{};
    for (int d = 0; d < D; ++d)
      pt[d] = mn[d] + (cell[d] + NumericType(0.5)) * delta();
    cell = viennaray::StepMarch<NumericType, D>(mn, delta(), pt, dir, delta())
               .advance();
  }
  return atoms - owed;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::removeOutermostPolymer(const std::array<int, D> &entry, const std::array<NumericType, D> &dir) {
  if (!isPolymer(lattice_->cellId(entry)))
    return false;
  // inward is ALONG the ray, so any carry goes to +dir
  const NumericType took =
      removeAtomsAt(entry, dir, NumericType(1), fc_.rhoPoly, true);
  polyAtomsRemoved += double(took);      // what was taken, not what was asked
  return took > NumericType(0);
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::reachesWafer(const std::array<int, D> &entry, const std::array<NumericType, D> &dir, NumericType range, std::array<int, D> &wafer) {
  const NumericType depth =
      -range * std::log(std::max(uni(), NumericType(1e-12)));
  NumericType travelled = 0;
  auto q = entry;
  std::array<NumericType, D> pt{};
  const auto &mn = lattice_->minCorner();
  for (int d = 0; d < D; ++d)
    pt[d] = mn[d] + (q[d] + NumericType(0.5)) * delta();
  viennaray::StepMarch<NumericType, D> march(mn, delta(), pt, dir, delta());
  for (int k = 0; k < 256; ++k) {
    const int qid = lattice_->cellId(q);
    if (qid < 0 || isMask(qid)) return false;
    if (isWafer(qid)) { wafer = q; return true; }
    if (isPolymer(qid)) {
      travelled += delta();
      if (travelled > depth) return false;   // it stopped in the film
    }
    q = march.advance();
  }
  return false;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::collapsePolymerInto(std::array<int, D> hole, const std::array<NumericType, D> &dir) {
  const auto &mn = lattice_->minCorner();
  for (int k = 0; k < 256; ++k) {
    std::array<NumericType, D> pt{};
    for (int d = 0; d < D; ++d)
      pt[d] = mn[d] + (hole[d] + NumericType(0.5)) * delta();
    // one cell back along the ray
    const auto src =
        viennaray::StepMarch<NumericType, D>(mn, delta(), pt, dir, -delta())
            .advance();
    if (src == hole) return;
    const int sid = lattice_->cellId(src);
    const int hid = lattice_->cellId(hole);
    if (sid < 0 || hid < 0 || !isPolymer(sid)) return;
    (*fill_)[hid] = NumericType(1);
    touchFill(hole);
    (*material_)[hid] = static_cast<int>(Material::Polymer);
    state_[hid] = state_[sid];
    if (remCredit_.size() == fill_->size()) {
      remCredit_[hid] = remCredit_[sid];
      remCredit_[sid] = 0;
    }
    (*fill_)[sid] = NumericType(0);
    touchFill(src);
    state_[sid] = Bare;
    hole = src;                     // the vacancy moved out by one
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::etchWaferAt(const std::array<int, D> &cell, const std::array<NumericType, D> &dir) {
  const int id = lattice_->cellId(cell);
  if (!isWafer(id)) return;
  ++nOxEvents;
  oxAtomsRemoved += 1.0;
  state_[id] = Bare;                    // a fresh SiO2_s / Si_s site
  const size_t before = removedCells_;
  const NumericType took =
      removeAtomsAt(cell, dir, NumericType(1), waferRho(id), false);
  oxAtomsRemoved += double(took) - 1.0;   // correct the optimistic tally
  if (removedCells_ > before)
    collapsePolymerInto(cell, dir);
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::fluorinateWafer(const std::array<int, D> &cell, const std::array<NumericType, D> &dir) {
  const int id = lattice_->cellId(cell);
  if (!isWafer(id)) return false;
  switch (state_[id]) {
  case SiF2CO2:
    if (uni() < fc_.pFluor2) { state_[id] = SiF3; return true; }
    return false;
  case SiFCO2:
    if (uni() < fc_.pFluor2) { state_[id] = SiF2; return true; }
    return false;
  case SiF1:
    if (uni() < fc_.pFluor1) { state_[id] = SiF2; return true; }
    return false;
  case SiF2:
    if (uni() < fc_.pFluor2) { state_[id] = SiF3; return true; }
    return false;
  case SiF3:
    if (uni() < fc_.pFluor2) { ++nSiF; etchWaferAt(cell, dir); return true; }
    return false;
  case Bare:
    // F + Si_s -> SiF_s exists only on the silicon substrate
    if (isSubstrate(id) && uni() < fc_.pFluor1) { state_[id] = SiF1; return true; }
    return false;
  default:
    return false;
  }
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::ionOnWafer(const std::array<int, D> &cell, const std::array<NumericType, D> &dir, NumericType E, bool crossedPolymer, const std::array<int, D> &filmEntry) {
  const int id = lattice_->cellId(cell);
  if (!isWafer(id)) return false;
  switch (state_[id]) {
  case SiF2CO2:
    if (uni() < pIonE(fc_.pDissociate, E)) { state_[id] = SiF2; return true; }
    return false;
  case SiFCO2:
    if (uni() < pIonE(fc_.pDissociate, E)) { state_[id] = SiF1; return true; }
    return false;
  case SiF1: case SiF2: case SiF3:
    if (uni() < pIonE(fc_.pChemSputter, E)) {
      ++nSiIon; etchWaferAt(cell, dir); return true;
    }
    return false;
  case Bare:
    // needs the polymer: it is the carbon that carries the oxygen away
    if (crossedPolymer && uni() < pIonE(fc_.pPolyWafer, E)) {
      ++nSiPolyWafer;
      etchWaferAt(cell, dir);
      if (removeOutermostPolymer(filmEntry, dir))
        ++nPolyWafer;                            // and one P with it
      return true;
    }
    return false;
  default:
    return false;
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::stepFluorocarbon(NumericType dt) {
  const auto &dims = lattice_->dims();
  NumericType area = 1;
  for (int d = 0; d < D - 1; ++d)
    area *= delta() * static_cast<NumericType>(dims[d]);
  area *= depth();   // 2D: the trench length the run stands for
  prepareBand();
  auto count = [&](NumericType flux) {
    std::poisson_distribution<long long> pois(static_cast<double>(
        std::max(NumericType(0), flux * p_.sigma0 * area * dt)));
    return pois(rng_);
  };
  std::array<NumericType, D> o{}, dir{};

  // ---- polymerising neutrals. CF2 and CF carry one carbon and can also
  // chemisorb on bare wafer as SiF2CO2_s / SiFCO2_s; C2F3 and C2F4 carry
  // two and only polymerise.
  auto polymerising = [&](NumericType flux, int carbons,
                          std::uint8_t passivateTo) {
    if (flux <= 0) return;
    tracer_.launch(count(flux), [&](long long) {
      sampleRay(p_.cosinePowerNeutral, o, dir);
      ++nLaunch;
      auto h = traceReflective(o, dir);
      if (!h.hit())
        return;
      SideCounts sideCounts;
      tracer_.fly(
          h, o, dir, rngT(), sideReflect_, sideFold_, kMaxSideBounce,
          &sideCounts, true,
          [&](Hit &, std::array<NumericType, D> &,
              std::array<NumericType, D> &, int bounce) -> Flight {
        const int hid = h.cellId;
        bool consumed = false;
        if (isPolymer(hid)) {
          // TWO INDEPENDENT FATES, drawn separately. Chemisorbing on the
          // wafer through the film is Table I's CF_x + SiO2_s step and
          // carries ITS OWN probability, 0.0085. Nesting it inside the
          // film-sticking draw would gate it at 0.005 and under-supply the
          // interface by a factor of 1.7.
          if (fc_.fullTable && passivateTo != Bare &&
              uni() < fc_.pPassivate) {
            auto w = h.index;
            if (reachesWafer(h.index, dir, fc_.neutralRange, w) &&
                state_[lattice_->cellId(w)] == Bare) {
              state_[lattice_->cellId(w)] = passivateTo;
              ++nOxPassivate;
              consumed = true;
            }
          }
          if (!consumed) {
            const NumericType ps =
                state_[hid] == Activated ? fc_.stickAct : fc_.stickPoly;
            if (uni() < ps) {
              if (state_[hid] == Activated) state_[hid] = Bare; // site spent
              depAtoms_ = static_cast<NumericType>(carbons);
              if (depositAt(h, dir)) ++nPolyGrown;
              consumed = true;
            }
          }
        } else if (isWafer(hid)) {
          // two independent channels on the wafer: build film, or
          // chemisorb onto a bare site as the carbonyl complex
          if (uni() < fc_.stickOx) {
            depAtoms_ = static_cast<NumericType>(carbons);
            if (depositAt(h, dir)) ++nPolyGrown;
            consumed = true;
          } else if (fc_.fullTable && passivateTo != Bare &&
                     state_[hid] == Bare && uni() < fc_.pPassivate) {
            state_[hid] = passivateTo;
            ++nOxPassivate;
            consumed = true;
          }
        }
        if (consumed) return Flight::Stop;
        if (bounce >= kMaxBounce) return Flight::Stop;
        ++nBounce;
        if (!reemitFrom(h, o, dir)) return Flight::Stop;
            return Flight::Trace;
          },
          [&](Hit &, std::array<NumericType, D> &,
              std::array<NumericType, D> &) -> bool {
            return h.hit() && cells_.exposed(h.index);
          });
      addSideCounts(sideCounts);
    });
  };
  if (fc_.fullTable) {
    polymerising(fc_.fluxCF2, 1, SiF2CO2);
    polymerising(fc_.fluxCF, 1, SiFCO2);
    polymerising(fc_.fluxC2F3, 2, Bare);
    polymerising(fc_.fluxC2F4, 2, Bare);
  } else {
    polymerising(fc_.fluxPoly, 1, Bare);
  }
  depAtoms_ = 1;

  // ---- F: a BULK etchant of the polymer, and the wafer's passivating agent
  const NumericType pFcell = fc_.pFPoly * delta() / fc_.monolayer;
  tracer_.launch(count(fc_.fluxF), [&](long long) {
    sampleRay(p_.cosinePowerNeutral, o, dir);
    ++nLaunch;
    auto h = traceReflective(o, dir);
    if (!h.hit())
      return;
    SideCounts sideCounts;
    tracer_.fly(
        h, o, dir, rngT(), sideReflect_, sideFold_, kMaxSideBounce,
        &sideCounts, true,
        [&](Hit &, std::array<NumericType, D> &,
            std::array<NumericType, D> &, int bounce) -> Flight {
      bool done = false;
      auto q = h.index;
      std::array<NumericType, D> pt{};
      for (int d = 0; d < D; ++d) pt[d] = h.point[d];
      viennaray::StepMarch<NumericType, D> march(lattice_->minCorner(),
                                                 delta(), pt, dir, delta());
      // A BULK process depends on how much film is there and is independent
      // of the path through it. Rolling the dice cell by cell along the ray
      // would make the rate a function of the representation's porosity. At
      // a packing of 0.55 such a walk stops in voids and the term comes out
      // 3.7 times short of Gamma_F * p * [P]. Count the film in this column,
      // then react once against that thickness.
      int cells = 0;
      for (int k = 0; k < 256; ++k) {
        const int qid = lattice_->cellId(q);
        if (qid < 0 || isOxide(qid) || isMask(qid))
          break;                       // reached the wafer
        if (isPolymer(qid)) ++cells;
        q = march.advance();
      }
      if (cells > 0 &&
          uni() < NumericType(1) -
                      std::pow(NumericType(1) - pFcell, cells)) {
        // the film thins from its OUTER surface, which is where this
        // particle crossed into it
        if (removeOutermostPolymer(h.index, dir)) ++nPolyFEtch;
        done = true;
      }
      if (!done) {
        // the wafer cell the walk ended on, or the cell that was hit
        auto w = q;
        if (!isWafer(lattice_->cellId(w))) w = h.index;
        if (fc_.fullTable)
          done = fluorinateWafer(w, dir);
        else if (isOxide(lattice_->cellId(w)) &&
                 state_[lattice_->cellId(w)] == Bare &&
                 uni() < fc_.pPassivate) {
          state_[lattice_->cellId(w)] = Passivated;
          ++nOxPassivate;
          done = true;
        }
      }
      if (done) return Flight::Stop;
      if (bounce >= kMaxBounce) return Flight::Stop;
      ++nBounce;
      if (!reemitFrom(h, o, dir)) return Flight::Stop;
          return Flight::Trace;
        },
        [&](Hit &, std::array<NumericType, D> &,
            std::array<NumericType, D> &) -> bool {
          return h.hit() && cells_.exposed(h.index);
        });
    addSideCounts(sideCounts);
  });

  // ---- ions. Directional, and they are NOT re-emitted: what matters is
  // how deep they get, not where they go next.
  std::normal_distribution<double> energy(fc_.meanEnergy, fc_.sigmaEnergy);
  const NumericType ionFlux =
      fc_.fullTable ? fc_.fluxCF3p + fc_.fluxCF2p + fc_.fluxC2F4p +
                          fc_.fluxC2F5p + fc_.fluxArp
                    : fc_.fluxIon;
  tracer_.launch(count(ionFlux), [&](long long) {
    sampleRay(p_.cosinePowerIon, o, dir, true);
    ++nIons;
    const NumericType E =
        std::max(NumericType(0), static_cast<NumericType>(energy(rng_)));
    auto h = traceReflective(o, dir);
    if (!h.hit()) return;
    // How far it gets through the film, drawn from its energy. This one
    // number stands in for Eq. (5): a thicker stack simply stops more ions.
    const NumericType range =
        -fc_.rangePerEv * E * std::log(std::max(uni(), NumericType(1e-12)));
    NumericType travelled = 0;
    bool crossedPolymer = false;
    auto q = h.index;
    std::array<NumericType, D> pt{};
    for (int d = 0; d < D; ++d) pt[d] = h.point[d];
    viennaray::StepMarch<NumericType, D> march(lattice_->minCorner(),
                                               delta(), pt, dir, delta());
    int gap = 0;
    for (int k = 0; k < 512; ++k) {
      const int qid = lattice_->cellId(q);
      if (qid < 0) break;
      if (isPolymer(qid)) {
        gap = 0;
        crossedPolymer = true;
        if (travelled + delta() > range) {      // it stops in this cell
          ++nIonStopped;
          if (uni() < pIonE(fc_.pSputterP, E)) {
            // "limited to the top layer of the polymer" (Table I, note e)
            if (removeOutermostPolymer(h.index, dir)) ++nPolySputter;
          } else if (uni() < kActE(E)) {
            state_[qid] = Activated;
            ++nPolyAct;
          }
          break;
        }
        travelled += delta();
        q = march.advance();
        continue;
      }
      if (isWafer(qid)) {
        ++nIonThrough;
        if (fc_.fullTable) {
          ionOnWafer(q, dir, E, crossedPolymer, h.index);
        } else {
          const bool chem = state_[qid] == Passivated &&
                            uni() < pIonE(fc_.pChemSputter, E);
          const bool poly = !chem && crossedPolymer &&
                            uni() < pIonE(fc_.pPolyWafer, E);
          if (chem || poly) {
            ++nOxEvents;
            oxAtomsRemoved += 1.0;
            removeAtomsAt(q, dir, NumericType(1), fc_.rhoOxide, false);
          }
        }
        break;
      }
      if (isMask(qid))
        break;
      // gas: a void inside the film costs no range, but a real run of it
      // means the ion has left the film
      if (crossedPolymer && ++gap <= kVoidRun) {
        q = march.advance();
        continue;
      }
      break;
    }
  });
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setMechanism(const MechTables &t) {
  mt_ = t;
  mech_ = true;
  setCascade(false);
  mNC_ = static_cast<int>(t.coverages.size());
  const NumericType sites = t.sitesPerNm2 * cellFace();
  mNu_ = sites;
  mC_ = std::max(1, static_cast<int>(std::lround(sites)));
  if (mNC_ > 0 && std::abs(sites - mC_) > NumericType(0.05) * mC_) {
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "VoxelPMC mechanism mode: %.3f sites per cell face is not a "
                  "whole number at this grid; using %d",
                  (double)sites, mC_);
    VIENNACORE_LOG_WARNING(std::string(msg));
  }
  mcount_.assign(fill_->size() * static_cast<size_t>(std::max(mNC_, 1)), 0);
  mUnitsPerCell_.clear();
  for (const NumericType r : t.rhoPerNm3)
    mUnitsPerCell_.push_back(r * cellVolume());
  nMechRx_.assign(t.reactions.size(), 0);
  // the ion source and its reflection are the mechanism's
  p_.fluxIon = t.ionFlux;
  p_.meanEnergy = t.meanEnergy;
  p_.sigmaEnergy = t.sigmaEnergy;
  p_.cosinePowerIon = t.ionExponent;
  p_.thetaRMin = t.thetaRMin;
  p_.thetaRMax = t.thetaRMax;
  p_.minAngle = t.minAngle;
  p_.inflectAngle = t.inflectAngle;
  p_.n_l = t.n_l;
  // a reflected ion is followed while it can still react somewhere: the
  // lowest threshold of any ion step on any material (minEth of the ion loop)
  NumericType eth = std::numeric_limits<NumericType>::max();
  for (const auto &y : t.yields) {
    if (y.A > 0) eth = std::min(eth, y.Eth);
    for (const auto &m : y.mat)
      if (std::get<1>(m) > 0) eth = std::min(eth, std::get<2>(m));
  }
  if (eth == std::numeric_limits<NumericType>::max()) eth = 0;
  p_.Eth_p = p_.Eth_sp = p_.Eth_ie = eth;
  // the film grows through the deposition machinery of the silane CVD
  // (the voxelDeposit example): one cell per arrival, the rest
  // of a unit held as credit that later arrivals nearby spend, each new
  // cell placed by coordination in the empty cell within the CVD reach
  // (cvdGrowTarget; PMC_CVDRADIUS / PMC_CVDRELAX as in voxelDeposit). In
  // units of its own solid and as its own material.
  if (t.filmSolid >= 0) {
    filmMaterial_ = t.filmMaterial;
    depRho_ = t.rhoPerNm3[t.filmSolid];
    depAtoms_ = depRho_ * cellVolume();  // one placement = exactly one cell
    depCoordPlace_ = true;
    depCredit_.assign(fill_->size(), NumericType(0));  // nothing carried
  }
  // A DEPOSITING GAS IS SPLIT: a molecule whose unit of solid fills depCells
  // cells is traced as mult = ceil(depCells) particles, each placing one cell
  // with probability depCells / mult, the same splitting as the ions' 48
  // sub-particles. One cell per placement, no credit carried, no clumps.
  // Removal is split the same way. A step that takes more than one cell per
  // unit, such as the film's sputtering with 2.28 cells, takes ONE cell per
  // event, and its ions fire that many times more events (mIonHit). A gas's
  // sub-particles take one cell each with probability cells / mult.
  for (auto &R : mt_.reactions) {
    R.cells = 0;
    for (size_t s = 0; s < R.solid.size() && s < mUnitsPerCell_.size(); ++s)
      if (R.solid[s] != 0) {
        NumericType c = std::abs(R.solid[s]) / mUnitsPerCell_[s];
        if (std::abs(c - std::round(c)) < NumericType(1e-4)) c = std::round(c);
        R.cells = std::max(R.cells, c);
      }
  }
  for (auto &g : mt_.gases) {
    g.mult = 1;
    g.depCells = 0;   // the cells per unit of its steps, deposition or removal
    for (const int r : g.rx)
      g.depCells = std::max(g.depCells, mt_.reactions[r].cells);
    if (g.depCells > NumericType(1))
      g.mult = std::max(1, static_cast<int>(std::ceil(g.depCells - NumericType(1e-6))));
  }
  // F and O are not species of a mechanism: their radii fall back to the
  // particle size, so the BVH stays padded for one cell, the size the
  // products and every gas without a radius trace with
  radiusFnm_ = radiusOnm_ = NumericType(-1);
  tracer_.setParticleRadius(paddingRadius());
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setDeposition(bool on) {
  deposit_ = on;
  if (!on)
    return;
  depCredit_.assign(fill_->size(), NumericType(0));
  // Seed the accumulator on the cells that are ALREADY surface, uniformly
  // on [0, atomsPerCell). Starting every one at zero makes the first layer
  // wait for a whole cell's worth of atoms before any of it appears, and
  // the hand-over carries that lag through every layer after it, so the
  // film stays half a cell thin for the whole run. Seeding at the
  // stationary distribution pays the offset once, at t = 0.
  //
  // depRho_, NOT p_.rho: this accumulator is filled and emptied in units of
  // the DEPOSITED solid. Seeding it from the substrate's density puts up to
  // 4.5 carbons on a cell that flips at 1.5, so the two ends of one ledger
  // disagree by three.
  const NumericType atomsPerCell =
      (depRho_ > 0 ? depRho_ : p_.rho) * cellVolume();
  const size_t sites = lattice_->sites();
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    const int id = lattice_->cellId(idx);
    if (id >= 0 && cells_.solid(id) && cells_.exposed(idx))
      depCredit_[id] = uni() * atomsPerCell;
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setFluorocarbon(bool on, const FCParameters &f) {
  fluorocarbon_ = on;
  if (!on) return;
  fc_ = f;
  filmMaterial_ = static_cast<int>(Material::Polymer);
  depRho_ = fc_.rhoPoly;
  depAtoms_ = 1;                 // one carbon per stuck CF2 or CF
  depNormal_ = true;             // stack the film, do not scatter it
  depRelax_ = true;              // and let it settle, or it grows columnar
  setDeposition(true);           // sizes and seeds the growth accumulator
  deposit_ = false;              // ... but the generic growth path stays off
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setCVD(bool on, NumericType s, NumericType k1, NumericType k2) {
  cvd_ = on;
  if (!on) return;
  cvdStick_ = s;
  cvdK1_ = k1;
  cvdK2_ = k2;
  cellIdx_.assign(fill_->size(), std::array<int, D>{});
  const size_t sites = lattice_->sites();
  std::array<int, D> idx{};
  for (size_t flat = 0; flat < sites; ++flat) {
    idx = lattice_->coordOf(flat);
    const int id = lattice_->cellId(idx);
    if (id >= 0)
      cellIdx_[id] = idx;
  }
  cvdList_.clear();
  cvdPos_.assign(fill_->size(), -1);
  depNormal_ = true;             // the film grows along the local normal
  setDeposition(true);           // sizes and seeds the growth accumulator
  deposit_ = false;              // ... but the generic growth path stays off
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setCascade(bool on) {
  cascade_ = on;
  // nO_ is unused by the cascade, which represents oxidation by the Oxidised
  // state and keeps no count. The cell-relocation paths still move nF_ and
  // nO_ together, so nO_ must exist or those writes run off the end.
  if (on) { nF_.assign(state_.size(), 0); nO_.assign(state_.size(), 0); }
  else { nF_.clear(); nO_.clear(); }
}

} // namespace viennaps
