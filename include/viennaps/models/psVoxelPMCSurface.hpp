#pragma once

// psVoxelPMCSurface.hpp holds the definitions of VoxelPMC's member functions
// for the bookkeeping of the surface, which are the removal of cells, the
// settling of detached cells, the band and the normals. psVoxelPMC.hpp
// declares them and includes this file at its end.

#include "psVoxelPMC.hpp"

namespace viennaps {

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::prepareBand() {
#ifdef VIENNACORE_COMPILE_GPU
  if (gpuUsable())
    gpuFollowWrites();
  else if (useGPU_ && !gpuFallbackNoted_) {
    // the GPU is on, but none of the run's batches can go there. The warning
    // is printed once.
    gpuFallbackNoted_ = true;
    VIENNACORE_LOG_WARNING("VoxelPMC: the GPU is on, but every batch runs on "
                           "the CPU threads: " + gpuFallbackReason());
  }
#endif
  interaction_.prepare();
  tracer_.prepare(interaction_.band());
#ifdef VIENNACORE_COMPILE_GPU
  if (gpuUsable())
    gpuPrepare();
#endif
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::removeNearby(const std::array<int, D> &idx, NumericType radiusCells, bool spillToNeighbours) {
  // The SPONTANEOUS channel reacts at one site and must take its silicon
  // from that site. Sampling a 3x3 ball instead lets a cell that fired on
  // the floor near the corner remove a cell sideways under the mask, so
  // material leaves from places that never reacted. Measured: the PMC
  // etches laterally 2.3-3.9x more than its own sidewall theta_F allows,
  // and the excess GROWS with depth as more of the corner neighbourhood
  // becomes wall rather than floor. The level set closes exactly (0.129
  // predicted, 0.09 measured) because its rate is evaluated at the point.
  // spillToNeighbours is the one case the local rule cannot cover. When a
  // cell holds less than one silicon atom (rho*dx^D < 1, i.e. dx < 0.141 nm
  // here), a single reaction owes more than one cell, and the extra cells
  // have nowhere to come from but the immediate neighbours, which form the
  // atom's own footprint rather than a sampling ball. Without it removeNearby
  // fails on every cell past the first and the dose is silently lost: a
  // blanket at dx = 0.1 spent 50.2 % of the atoms it asked for and etched
  // 9.2 nm where both other arms give 20.0.
  const bool local = removalTally_ == &remTh && !spillToNeighbours;
  const int R = local ? 0
                      : std::max(1, static_cast<int>(std::lround(radiusCells)));
  const NumericType R2 = local ? NumericType(0)
                               : std::max(NumericType(1),
                                          radiusCells * radiusCells);
  const auto &dims = lattice_->dims();
  std::array<int, D> lo{}, hi{}, at{}, pick{};
  for (int d = 0; d < D; ++d) {
    lo[d] = std::max(0, idx[d] - R);
    hi[d] = std::min(dims[d] - 1, idx[d] + R);
    at[d] = lo[d];
  }
  // Sample the cell to take UNIFORMLY. Biasing the choice toward protruding
  // cells does damp the front's roughness, but it facets the profile on the
  // lattice stencil, so an isotropic chemical etch stops producing a circular
  // arc.
  int seen = 0;
  while (true) {
    NumericType r2 = 0;
    for (int d = 0; d < D; ++d) {
      const NumericType q = static_cast<NumericType>(at[d] - idx[d]);
      r2 += q * q;
    }
    if (r2 <= R2) {
      const int id = lattice_->cellId(at);
      // An OXIDISED cell is passivated: it carries no F*, so the spontaneous
      // channel 4F* + Si -> SiF4 cannot consume it. In the continuum this comes
      // for free because R3's rate is k_sigma*theta_F evaluated at the point,
      // and an oxidised patch has theta_F ~ 0 and does not etch. Here the
      // firing is local but the REMOVAL is delocalised over the 3x3 box and
      // sampled uniformly, so without this rule a passivated neighbour is
      // eaten by chemistry it takes no part in. In a measurement 248 of 448
      // adsorbed O died that way, against 0 lost to surface renewal, and the
      // sidewall was undercut.
      // R4, ion + 2F* + Si -> SiF2, is also first order in theta_F, so it
      // cannot consume an oxidised cell either, and it is the dominant
      // channel (3759 of 5090 removals). Only R5, ion + Si -> Si_s, has no
      // coverage term: physical sputtering ejects oxidised material too.
      const bool chemical =
          removalTally_ == &remTh || removalTally_ == &remIE;
      // NOT UNDER THE CASCADE. There, an SiO cell is protected by the
      // chemistry itself (fluorine reflects off it, so it never fluorinates
      // and never desorbs), and the one channel that is meant to clear it,
      // yieldClearO, tallies as remIE. Blocking remIE on an oxidised cell
      // would make oxide permanent and every O* immortal.
      const bool passivated = !cascade_ &&
          id >= 0 && state_[id] == Oxidised && chemical;
      const bool eligible = id >= 0 && cells_.solid(id) && !isMask(id) &&
                            cells_.exposed(at) && !passivated &&
                            (onlyMaterial_ < 0 || (*material_)[id] == onlyMaterial_) &&
                            (ionOnly_ < 0 || static_cast<int>(state_[id]) == ionOnly_);
      if (eligible) {
        ++seen;
        if (uni() * seen < NumericType(1))
          pick = at;                       // reservoir sample of size 1
      }
    }
    int d = 0;
    for (; d < D; ++d) {
      if (++at[d] <= hi[d])
        break;
      at[d] = lo[d];
    }
    if (d == D)
      break;
  }
  if (seen == 0)
    return false;
  { const int dx = std::abs(pick[0] - idx[0]);
    const int b = std::min(11, dx);
    if (removalTally_ == &remTh)      { ++dxTh[b]; sumDxTh += dx; ++nDxTh; }
    else if (removalTally_ == &remIE) { ++dxIE[b]; sumDxIE += dx; ++nDxIE; }
    else if (removalTally_ == &remSp) { ++dxSp[b]; sumDxSp += dx; ++nDxSp; } }
  removeCellAt(pick);
  return true;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::settleOrphan(const std::array<int, D> &at) {
  const int id = lattice_->cellId(at);
  if (id < 0 || !cells_.solid(id) || isMask(id))
    return false;
  if (cells_.faceNeighbours(at) > 0)
    return false;                       // still attached by a face
  std::array<int, D> best{};
  bool found = false, foundBare = false;
  NumericType bestD2 = 0;
  int bestSup = -1, bestRank = -1;
  // Keep widening while no BARE-supported site has been seen: a site one
  // shell further out that rests on fresh silicon beats a near one that
  // rests on the protected cluster we are trying not to feed.
  for (int r = 1; r <= settleRadius_ && !foundBare; ++r) {
    int span = 1;
    for (int d = 0; d < D; ++d) span *= (2 * r + 1);
    for (int t = 0; t < span; ++t) {
      std::array<int, D> nb = at;
      int rem = t, cheb = 0;
      for (int d = 0; d < D; ++d) {
        const int o = rem % (2 * r + 1) - r;
        nb[d] += o;
        cheb = std::max(cheb, std::abs(o));
        rem /= (2 * r + 1);
      }
      if (cheb != r) continue;          // this shell only, nearest first
      const int nid = lattice_->cellId(nb);
      if (nid < 0 || cells_.solid(nid)) continue;
      const int sup = cells_.faceNeighbours(nb);
      if (sup <= 0) continue;           // that site is unsupported too
      int supBare = 0;
      for (int d = 0; d < D; ++d)
        for (int sg = -1; sg <= 1; sg += 2) {
          auto q = nb; q[d] += sg;
          const int qid = lattice_->cellId(q);
          if (qid >= 0 && cells_.solid(qid) && !isMask(qid) && state_[qid] == Bare)
            ++supBare;
        }
      const int rank = supBare > 0 ? 1 : 0;
      NumericType d2 = 0;
      for (int d = 0; d < D; ++d) {
        const NumericType q = static_cast<NumericType>(nb[d] - at[d]);
        d2 += q * q;
      }
      if (!found || rank > bestRank ||
          (rank == bestRank &&
           (d2 < bestD2 - NumericType(1e-9) ||
            (d2 < bestD2 + NumericType(1e-9) && sup > bestSup)))) {
        found = true; best = nb; bestD2 = d2; bestSup = sup; bestRank = rank;
        if (rank > 0) { foundBare = true; ++nSettleOntoBare; }
      }
    }
  }
  if (!found) { ++nSettleFail; return false; }
  const int bid = lattice_->cellId(best);
  (*fill_)[bid] = (*fill_)[id];
  touchFill(best);
  state_[bid] = state_[id];
  if (cascade_) { nF_[bid] = nF_[id]; nO_[bid] = nO_[id]; }
  // The cell takes its material along, in the mechanism mode also its
  // adsorbates. Otherwise a settled cell would read the target site's old
  // label (gas where nothing had stood), and a film cell would become
  // silicon, while the per-material constants need the right label.
  (*material_)[bid] = (*material_)[id];
  if (mech_) {
    mCopy(id, bid);
    mClear(id);
  }
  (*fill_)[id] = NumericType(0);
  touchFill(at);
  state_[id] = Bare;
  if (cascade_) { nF_[id] = 0; nO_[id] = 0; }
  ++nSettled;
  return true;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::settleOnto(const std::array<int, D> &at) {
  const int id = lattice_->cellId(at);
  if (id < 0 || !cells_.solid(id) || isMask(id)) return false;
  std::array<int, D> best{};
  bool found = false, foundBare = false;
  NumericType bestD2 = 0; int bestSup = -1, bestRank = -1;
  for (int r = 1; r <= clusterRadius_ && !foundBare; ++r) {
    int span = 1;
    for (int d = 0; d < D; ++d) span *= (2 * r + 1);
    for (int t = 0; t < span; ++t) {
      std::array<int, D> nb = at;
      int rem = t, cheb = 0;
      for (int d = 0; d < D; ++d) {
        const int o = rem % (2 * r + 1) - r;
        nb[d] += o; cheb = std::max(cheb, std::abs(o)); rem /= (2 * r + 1);
      }
      if (cheb != r) continue;
      const int nid = lattice_->cellId(nb);
      if (nid < 0 || cells_.solid(nid)) continue;
      int sup = 0, supBare = 0;
      for (int d = 0; d < D; ++d)
        for (int sg = -1; sg <= 1; sg += 2) {
          auto q = nb; q[d] += sg;
          const int qid = lattice_->cellId(q);
          if (qid >= 0 && cells_.solid(qid) && surface_.attached(qid)) {
            ++sup;
            if (!isMask(qid) && state_[qid] == Bare) ++supBare;
          }
        }
      if (sup <= 0) continue;
      const int rank = supBare > 0 ? 1 : 0;
      NumericType d2 = 0;
      for (int d = 0; d < D; ++d) {
        const NumericType u = static_cast<NumericType>(nb[d] - at[d]);
        d2 += u * u;
      }
      if (!found || rank > bestRank ||
          (rank == bestRank &&
           (d2 < bestD2 - NumericType(1e-9) ||
            (d2 < bestD2 + NumericType(1e-9) && sup > bestSup)))) {
        found = true; best = nb; bestD2 = d2; bestSup = sup; bestRank = rank;
        if (rank > 0) { foundBare = true; ++nSettleOntoBare; }
      }
    }
  }
  if (!found) { ++nSettleFail; return false; }
  const int bid = lattice_->cellId(best);
  (*fill_)[bid] = (*fill_)[id];
  touchFill(best);
  state_[bid] = state_[id];
  if (cascade_) { nF_[bid] = nF_[id]; nO_[bid] = nO_[id]; }
  // The cell takes its material along, in the mechanism mode also its
  // adsorbates. Otherwise a settled cell would read the target site's old
  // label (gas where nothing had stood), and a film cell would become
  // silicon, while the per-material constants need the right label.
  (*material_)[bid] = (*material_)[id];
  if (mech_) {
    mCopy(id, bid);
    mClear(id);
  }
  (*fill_)[id] = NumericType(0);
  touchFill(at);
  state_[id] = Bare;
  if (cascade_) { nF_[id] = 0; nO_[id] = 0; }
  surface_.markAttached(bid);
  ++nSettled;
  return true;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::settleDetached() {
  if (freeze_) return;
  StepClock settleClock{tSettle};
  if (!surfSynced_) {
    StepClock syncClock{tSettleSync};
    syncSurface();
  }
  surfSynced_ = false;
  surface_.settleDetached(
      [&](const std::array<int, D> &at) { return settleOnto(at); });
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::syncSurface() {
  // the cells whose solid() changed since the last call: each touched again
  // (stamp and report), the surface lists follow them; started from
  // scratch, every cached ion normal is checked again
  if (surface_.sync(!freeze_,
                    [&](const std::array<int, D> &a) { touchFill(a); }))
    interaction_.resetEpochs();
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::removeCellAt(const std::array<int, D> &atIn) {
  if (freeze_) return;
  // In 3D the lateral sides mirror, so a neighbour across a side arrives
  // here as its mirror image (x index -1, -2, ...). cellId maps it to the
  // real cell, and the per-column histograms need the same mapping, since the
  // raw index would overrun histRem/histTh. Identity in 2D.
  const std::array<int, D> at_ = lattice_->canonical(atIn);
  if (removalTally_) ++(*removalTally_);
  if (removalTally_ == &remIE && !histRem.empty()) ++histRem[at_[0]];
  if (removalTally_ == &remTh && !histTh.empty()) ++histTh[at_[0]];
  std::array<int, D> at = at_;
  // Which neighbours are ALREADY surface, before this cell goes. One that
  // is keeps its adsorbate: taking a cell does not scrub the fluorine off
  // the surface around it. Only a neighbour that was buried is newly
  // uncovered, and that one is fresh silicon.
  const std::uint8_t carried = state_[lattice_->cellId(at)] ;
  if (carried == Oxidised) {
    ++nOLostRemoved;
    if (removalTally_ == &remTh)      ++nORemTh;
    else if (removalTally_ == &remIE) ++nORemIE;
    else if (removalTally_ == &remSp) ++nORemSp;
  }
  // ...and the same for FLUORINE.
  //
  // The stoichiometry is otherwise exact. R3 takes 4 F* per Si and a cell holds
  // rho*dx^D = 0.502 Si, so removing a cell costs 2.008 F*. A firing credits
  // nu/4 = 0.25 atoms against 0.502 per cell, i.e. 2.008 firings and 2.008 F*
  // cleared per cell. Any F* riding on the cell that removeNearby DELETES is
  // therefore fluorine lost OUTSIDE that balance. An F* budget of adsorbed,
  // ion-cleared and thermal firings without a removal term would balance
  // `created vs destroyed` while ignoring it.
  //
  // It is also asymmetric. The passivation rule of removeNearby keeps O*
  // cells out of the R3/R4 candidate pool; nothing keeps F* out. So chemical removals are drawn
  // from a pool with oxygen excluded and land preferentially on F* and bare
  // cells. This oversamples the remainder by 1/(1-theta_O), and the excess
  // falls on fluorine alone. That is the sign of the measured sidewall gap
  // (20 nm trench: theta_F 0.075 against the level set's 0.452, while
  // theta_O agrees).
  if (carried == Fluorinated) {
    ++nFLostRemoved;
    if (removalTally_ == &remTh)      ++nFRemTh;
    else if (removalTally_ == &remIE) ++nFRemIE;
    else if (removalTally_ == &remSp) ++nFRemSp;
    else                              ++nFRemOther;   // prune, etc.
  }
  std::array<bool, 2 * D> wasExposed{};
  int q = 0;
  for (int d = 0; d < D; ++d)
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      auto nb = at;
      nb[d] += sgn;
      wasExposed[q++] = cells_.exposed(nb);
    }
  const int id = lattice_->cellId(at);
  (*fill_)[id] = NumericType(0);
  touchFill(at);
  state_[id] = Bare;
  if (cascade_) { nF_[id] = 0; nO_[id] = 0; }
  mClear(id);   // mechanism mode: the adsorbates leave with the cell
  ++removedCells_;
  q = 0;
  for (int d = 0; d < D; ++d)
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      auto nb = at;
      nb[d] += sgn;
      const int bid = lattice_->cellId(nb);
      if (bid >= 0 && cells_.solid(bid) && !isMask(bid) && !wasExposed[q]) {
        // SURFACE RENEWAL.
        //
        // A departing silicon takes its adsorbate with it and uncovers
        // fresh, unreacted silicon, so the newly exposed site is bare. The
        // effect is real, and the continuum's coverage equation omits it
        // entirely (its steady state is A/(A+S), measured 0.8077 against
        // the PMC's frozen 0.8042).
        //
        // NO HAND-DOWN. The volatile product leaves the surface and takes
        // the adsorbate with it. SiF4 does not pass its fluorine back to
        // the silicon behind it, and neither does SiF2. The cell uncovered
        // by a removal is fresh, unreacted silicon in EVERY channel.
        //
        // Handing it down instead lets the front manufacture its own
        // adsorbate: a removal fluorinates the cell below, which reacts, is
        // removed, and hands down again, needing no adsorption at all.
        // Measured on the blanket: 519771 reactions from 1809 adsorptions,
        // theta_F 0.82, the wafer etched away entirely.
        if (state_[bid] == Oxidised)
          ++nOLostReset;
        state_[bid] = Bare;
        if (cascade_) { nF_[bid] = 0; nO_[bid] = 0; }
        // mechanism mode: no reset of the uncovered cell's adsorbates. In
        // this mode only cells that were surface once ever carry adsorbates
        // (steps act on exposed cells, and the hand-down and the settle move
        // them between surface cells), so a genuinely fresh cell is already
        // empty. A reset would only wipe a cell that had been surface and was
        // covered for a while, by a film cell on top whose sputtering
        // uncovered it, or with a side opened by an etched neighbour while
        // film sat on top. On a blanket with the chemistry of Guo et al.
        // (2024) and oxidation, such a reset held theta_O at 0.09-0.12
        // against the mechanism's 0.25.
        ++nBareReset;
      }
      ++q;
    }
  // Taking this cell can leave a neighbour with no solid face neighbour of
  // its own, floating or holding on at a corner. Settle it back onto the
  // surface instead of leaving it there for the island prune to delete.
  int span = 1;
  for (int d = 0; d < D; ++d) span *= 3;
  for (int t = 0; t < span; ++t) {
    std::array<int, D> nb = at;
    int rem = t;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % 3 - 1;
      nb[d] += o;
      if (o) same = false;
      rem /= 3;
    }
    if (same) continue;
    settleOrphan(nb);
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::removeCells(const std::array<int, D> &idx, int count, NumericType radiusCells) {
  // Count the atoms asked for here too. This path takes whole cells
  // without going through removeAtoms, and without this line the count
  // would miss the silicon that the ion and sputter channels remove.
  atomsOwed += count * p_.rho * cellVolume();
  for (int c = 0; c < count; ++c)
    removeNearby(idx, radiusCells);
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::removeAtoms(const std::array<int, D> &idx, NumericType atoms, NumericType radiusCells) {
  if (atoms <= NumericType(0))
    return false;
  const NumericType atomsPerCell = p_.rho * cellVolume();
  atomsOwed += atoms;
  const int k = drawCount(atoms / atomsPerCell);
  bool any = false;
  for (int i = 0; i < k; ++i) {
    // the reacting cell first; anything still owed spills to the
    // neighbours, because the atom is larger than the cell
    if (!removeNearby(idx, radiusCells, i > 0)) {
      ++nRemoveFail;
      break;
    }
    any = true;
  }
  return any;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::fillNormalZ(std::vector<NumericType> &nz) {
  // the surface cells, the exposed cells that are not mask, as listed by the
  // surface of the cell set (viennacs::CellSurface), synced first as at the
  // step's timed pass
  if (!surfSynced_) {
    syncSurface();
    surfSynced_ = true;
  }
  prepareBand();
  nz.assign(fill_->size(), NumericType(-1));
  const auto &flats = surface_.exposedFlats();
  const long long n = static_cast<long long>(flats.size());
  const auto w0 = std::chrono::steady_clock::now();
  const double lazy0 = interaction_.lazyNormalSeconds();
  double busy = 0;
#pragma omp parallel reduction(+ : busy)
  {
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp for schedule(dynamic, 256) nowait
    for (long long k = 0; k < n; ++k) {
      const size_t flat = flats[static_cast<size_t>(k)];
      const int id = lattice_->cellIdAt(flat);
      if (id < 0 || !cells_.solid(id))
        continue;
      const auto nn = interaction_.normalAt(lattice_->coordOf(flat));
      NumericType l = 0;
      for (int d = 0; d < D; ++d) l += nn[d] * nn[d];
      if (l > NumericType(1e-12))
        nz[id] = std::abs(nn[D - 1]) / std::sqrt(l);
    }
    busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  const double lazy = interaction_.lazyNormalSeconds() - lazy0;
  if (lazy > 0) {
    tParLazyThreads += lazy;
    tParLazyWall += busy > 0 ? wall * std::min(1.0, lazy / busy) : 0.0;
  }
}

} // namespace viennaps
