#pragma once

// psVoxelPMCTransport.hpp holds the definitions of VoxelPMC's member functions
// for the steps and the flights of the particles, which are the step, the
// delivery, the tracing, the re-emission, the parallel batches and the carried
// flights. psVoxelPMC.hpp declares them and includes this file at its end.

#include "psVoxelPMC.hpp"

namespace viennaps {

template <class NumericType, int D>
std::array<int, D> VoxelPMC<NumericType, D>::hopSite(const std::array<int, D> &at, const std::array<NumericType, D> *from) {
  std::array<int, D> best = at;
  int seen = 0;
  NumericType wsum = 0;
  const int R = fHopR_, w = 2 * R + 1;
  int span = 1;
  for (int d = 0; d < D; ++d) span *= w;
  for (int t = 0; t < span; ++t) {
    std::array<int, D> nb = at;
    int rem = t;
    for (int d = 0; d < D; ++d) { nb[d] += rem % w - R; rem /= w; }
    const int id = lattice_->cellId(nb);
    if (id < 0 || !cells_.solid(id) || isMask(id) || !cells_.exposed(nb)) continue;
    if (from && nb != at && !visibleFrom(*from, nb)) {
      ++nHopHidden;
      continue;
    }
    if (hopW_[0] > NumericType(0)) {
      // WEIGHTED by distance from the landing cell (Chebyshev), renormalised
      // over the exposed cells actually present
      int cheb = 0;
      for (int d = 0; d < D; ++d) cheb = std::max(cheb, std::abs(nb[d] - at[d]));
      const NumericType wgt = cheb < 3 ? hopW_[cheb] : NumericType(0);
      if (wgt <= NumericType(0)) continue;
      wsum += wgt;
      if (uni() * wsum < wgt) best = nb;
      continue;
    }
    ++seen;
    if (uni() * seen < NumericType(1)) best = nb;
  }
  return best;
}

template <class NumericType, int D>
std::array<NumericType, D> VoxelPMC<NumericType, D>::viewPoint(const viennaray::CellHit<NumericType, D> &h) const {
  const auto n = unitNormal(h);
  std::array<NumericType, D> p{};
  for (int d = 0; d < D; ++d)
    p[d] = h.point[d] + NumericType(0.25) * delta() * n[d];
  return p;
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::visibleFrom(const std::array<NumericType, D> &p, const std::array<int, D> &nb) const {
  const auto &lo = lattice_->minCorner();
  const NumericType dx = delta();
  bool found = false;
  NumericType bestDot = -std::numeric_limits<NumericType>::max();
  std::array<NumericType, D> target{};
  for (int d = 0; d < D; ++d)
    for (int s = -1; s <= 1; s += 2) {
      auto g = nb;
      g[d] += s;
      const int gid = lattice_->cellId(g);
      if (gid < 0 || cells_.solid(gid))
        continue; // not an exposed face
      std::array<NumericType, D> f{};
      for (int k = 0; k < D; ++k)
        f[k] = lo[k] + dx * (static_cast<NumericType>(nb[k]) + NumericType(0.5));
      f[d] += NumericType(s) * dx * NumericType(0.75); // face + a quarter cell
      const NumericType dot = NumericType(s) * (p[d] - f[d]);
      if (dot > bestDot) {
        bestDot = dot;
        target = f;
        found = true;
      }
    }
  return found &&
         tracer_.lineOfSight(p, target,
                             [&](int id) { return cells_.solid(id); });
}

template <class NumericType, int D>
viennaray::CellHit<NumericType, D> VoxelPMC<NumericType, D>::traceReflective(std::array<NumericType, D> &o, std::array<NumericType, D> &dir) {
  typename viennaray::ReflectiveSides<NumericType, D>::Counts c;
  const auto h = tracer_.trace(o, dir, rngT(), sideReflect_, sideFold_,
                               kMaxSideBounce, &c);
  nSideMirror += c.mirrors;
  nSideFold += c.sideFolds;
  nOriginFold += c.originFolds;
  return h;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::reflectedEnergy(NumericType E, NumericType incAngle) {
  const NumericType inflect = p_.inflectAngle * NumericType(M_PI) / 180;
  const NumericType A = 1 / (1 + p_.n_l * (NumericType(M_PI_2) / inflect - 1));
  const NumericType peak =
      incAngle >= inflect
          ? 1 - (1 - A) * (NumericType(M_PI_2) - incAngle) /
                    (NumericType(M_PI_2) - inflect)
          : A * std::pow(incAngle / inflect, p_.n_l);
  std::normal_distribution<NumericType> dist(peak * E, NumericType(0.1) * E);
  NumericType out = dist(rngT());
  for (int i = 0; i < 64 && (out < 0 || out > E); ++i)
    out = dist(rngT());
  return std::min(std::max(out, NumericType(0)), E);
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::reemitFrom(const viennaray::CellHit<NumericType, D> &h, std::array<NumericType, D> &origin, std::array<NumericType, D> &direction, bool atContact, bool faceNormal, int avgR, NumericType offCells, bool neutral) {
  // The clear restart (emitClear_). A neutral of finite size never restarts
  // overlapping a cell (TraceCell::overlaps, pushOut).
  const bool clearOn =
      neutral && emitClear_ && tracer_.queryRadius() > NumericType(0);
  // a hit with no face (h.inside, the trace found the centre in a stretched
  // box), the same test as PmcbHit::noFace in the GPU's pmcbReemit. A test
  // for distance zero would also catch a face met at once.
  if (clearOn && h.inside) {
    std::array<NumericType, D> hp{};
    for (int d = 0; d < D; ++d)
      hp[d] = h.point[d];
    if (tracer_.overlaps(hp)) {
      // it met the cell while it overlapped it (its centre started in a
      // stretched box): out of every cell by the shortest step along an
      // axis, leaving about that step's direction
      std::array<NumericType, D> o{};
      int ax = 0, sg = 1;
      if (!tracer_.pushOut(hp, clearPush_ * delta(), clearCells_, o, ax, sg)) {
        ++nClearDrop;
        return false;
      }
      Vec3D<NumericType> nPush{0, 0, 0};
      nPush[ax] = static_cast<NumericType>(sg);
      const auto pushDir =
          viennaray::ReflectionDiffuse<NumericType, D>(nPush, reflT());
      for (int d = 0; d < D; ++d) {
        origin[d] = o[d];
        direction[d] = pushDir[d];
      }
      ++nClearPush;
      return true;
    }
  }
  std::array<NumericType, D> n3{}, nd{};
  bool averaged = false;
  if (!faceNormal && avgR > 0) {
    // emitR_: the interface average over avgR cells, where the faces there
    // do not cancel
    const auto na = interaction_.interfaceNormalAt(h.index, avgR);
    if (na[0] != 0 || na[1] != 0 || na[2] != 0) {
      for (int d = 0; d < D; ++d) n3[d] = na[d];
      averaged = true;
    }
  }
  if (averaged) {
  } else if ((faceNormal || avgR == 0) && h.enteredAxis >= 0 &&
             h.enteredAxis < D) {
    // the outward normal of the face the particle came in through. Cosine
    // emission about every true face keeps a frozen trench in equilibrium
    // at s = 0 (the source flux on every surface); the estimator's normal
    // tilts the emission at real corners.
    n3[h.enteredAxis] = static_cast<NumericType>(h.enteredSign);
  } else {
    NumericType len = 0;
    for (int d = 0; d < D; ++d) len += h.normal[d] * h.normal[d];
    len = len > 0 ? std::sqrt(len) : NumericType(1);
    for (int d = 0; d < D; ++d) n3[d] = h.normal[d] / len;
  }
  if (clearOn && !h.inside && h.enteredAxis >= 0 && h.enteredAxis < D &&
      n3[h.enteredAxis] * static_cast<NumericType>(h.enteredSign) <
          NumericType(0)) {
    // the emission normal points into the face the neutral touched, so the
    // restart along it would overlap the cell: that face's normal instead
    for (int d = 0; d < D; ++d)
      n3[d] = NumericType(0);
    n3[h.enteredAxis] = static_cast<NumericType>(h.enteredSign);
    ++nClearFace;
  }
  // Cosine-weighted about the normal, taken from VIENNARAY ITSELF rather
  // than reimplemented here. The level set's ChemicalParticle re-emits with
  // exactly this call, so the two arms cannot drift apart.
  //
  // A hand-made "uniform point on the unit CIRCLE plus the normal" is
  // cosine-weighted in 3D with a sphere, but with a circle in 2D it is
  // UNIFORM IN ANGLE, with a mean emission of 45.0 deg against Lambert's
  // 32.7, a flat 0.167 in every 15 deg bin, and 2.5x too many rays beyond
  // 75 deg. Grazing emission off a vertical sidewall then runs straight
  // down the trench, which measured as F flux 12 % high on the floor and
  // 6 % low on the wall, while O (which sticks on first contact and never
  // re-emits) matched exactly.
  Vec3D<NumericType> normal3{0, 0, 0};
  for (int d = 0; d < D; ++d)
    normal3[d] = n3[d];
  const auto newDir =
      viennaray::ReflectionDiffuse<NumericType, D>(normal3, reflT());
  for (int d = 0; d < D; ++d)
    nd[d] = newDir[d];
  // out of the material along the steepest axis of the normal
  const auto walk = tracer_.walkOut(h, n3);
  const int axis = walk.axis, clear = walk.clear;
  const bool escaped = walk.escaped;
  // a restart in contact with a cell (within clearCheck_ cells beyond the
  // radius) moved out by the shortest step along an axis, its direction kept
  const auto settle = [&]() -> bool {
    if (!clearOn || !tracer_.overlaps(origin, clearCheck_ * delta()))
      return true;
    std::array<NumericType, D> o{};
    int ax = 0, sg = 1;
    if (!tracer_.pushOut(origin, clearPush_ * delta(), clearCells_, o, ax,
                         sg)) {
      ++nClearRestartDrop;
      return false;
    }
    origin = o;
    ++nClearRestart;
    return true;
  };
  if (neutral && escaped && clear > 1) {
    ++nEmitJump;
    if (axis < 3)
      ++nEmitJumpAxis[static_cast<size_t>(axis)];
  }
  if (!escaped) {
    if (neutral) {
      if (axis < 3)
        ++nEmitNoGasAxis[static_cast<size_t>(axis)];
      if (h.enteredAxis >= 0 && h.enteredAxis < 3)
        ++nEmitNoGasEntered[static_cast<size_t>(h.enteredAxis)];
      const NumericType below = -h.point[D - 1] / NumericType(50);
      const size_t bin =
          below <= NumericType(0)
              ? 0
              : std::min<size_t>(static_cast<size_t>(below),
                                 nEmitNoGasDepth.size() - 1);
      ++nEmitNoGasDepth[bin];
    }
    if (!neutral)
      return false;   // still inside the material: drop the particle
    // restart in the gas cell the neutral came from, at the contact,
    // cosine-distributed about the face it entered through
    if (!tracer_.restartAtContact(h, reflT(), origin, direction)) {
      ++nEmitFallbackFail;
      return false;
    }
    ++nEmitFallback;
    return settle();
  }
  // atContact: restart where the particle met the surface, in the gas cell
  // it came from, as the level set's ChemicalIon restarts at its hit point;
  // otherwise one cell further out. At a concave corner the extra cell moves
  // every mask-reflected ion off the column beside the mask. offCells >= 0
  // (emitOff_): that many cells beyond the contact instead.
  // The step off the contact is a thousandth of a cell, and a hundredth with
  // the clear restart. A restart a thousandth of a cell along a normal whose
  // component along the touched face's normal is c lies 1e-3 c cells off the
  // touched box, for c near 0.1 within the float's resolution of the
  // settle's margin (clearCheck_, 1e-4 cells), where the CPU and the GPU can
  // settle differently.
  // At a hundredth, a component of the averaged normal other than zero (at
  // least 0.026 over the 27 cells of emitR_ 1) puts the restart at least
  // 2.6e-4 cells off the box, clear of the margin; a component of zero keeps
  // it on the box, within the margin. pmcbReemit takes the same step.
  const NumericType step = clearOn ? NumericType(1e-2) : NumericType(1e-3);
  const NumericType out =
      offCells >= NumericType(0)
          ? static_cast<NumericType>(clear - 1) + offCells + step
          : static_cast<NumericType>(atContact ? clear - 1 : clear) + step;
  tracer_.placeAlong(h, n3, out, origin);
  for (int d = 0; d < D; ++d)
    direction[d] = nd[d];
  ++nReemitCell;
  // with the clear restart a restart within the settle's margin of a face of
  // a cell with no material lies in that cell (TraceCell::emptyAt with a
  // margin). Without the margin a restart on a cell-face plane would take
  // this test by the row round-off puts it in, which differs between the
  // CPU's double and the GPU's float. The settle then moves it out.
  const NumericType gasMargin =
      clearOn ? clearCheck_ * delta() : NumericType(0);
  if (neutral && !tracer_.emptyAt(origin, gasMargin)) {
    // the restart lies in a solid cell: restart at the contact instead
    ++nEmitOriginSolid;
    if (clear > 1)
      ++nEmitOriginSolidJump;
    if (!tracer_.restartAtContact(h, reflT(), origin, direction)) {
      ++nEmitSolidFail;
      return false;
    }
    ++nEmitFallbackSolid;
    return settle();
  }
  return settle();
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::placeOutside(const viennaray::CellHit<NumericType, D> &h, std::array<NumericType, D> &origin) {
  std::array<NumericType, D> dummy{};
  return reemitFrom(h, origin, dummy, true);
}

template <class NumericType, int D>
std::array<NumericType, D> VoxelPMC<NumericType, D>::unitNormal(const viennaray::CellHit<NumericType, D> &h) const {
  std::array<NumericType, D> n{};
  NumericType len = 0;
  for (int d = 0; d < D; ++d) len += h.normal[d] * h.normal[d];
  len = len > 0 ? std::sqrt(len) : NumericType(1);
  for (int d = 0; d < D; ++d) n[d] = h.normal[d] / len;
  return n;
}

template <class NumericType, int D>
NumericType VoxelPMC<NumericType, D>::paddingRadius() const {
  NumericType r = std::max(radiusF(), radiusO());
  // mechanism mode: every gas traces with its own radius (MechGas)
  for (const auto &g : mt_.gases)
    r = std::max(r, g.radiusNm >= NumericType(0) ? g.radiusNm
                                                 : particleSize_ * delta());
  return r;
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::sizeHitTally() {
  const size_t n = fill_->size();
  if (hitO_.size() != n) hitO_.assign(n, 0);
  if (hitF_.size() != n) hitF_.assign(n, 0);
  if (hitIon_.size() != n) hitIon_.assign(n, 0);
  if (hitIonY_.size() != n) hitIonY_.assign(n, 0.0);
  if (hitIonNz_.size() != n) hitIonNz_.assign(n, 0.0);
  if (hitIonCos_.size() != n) hitIonCos_.assign(n, 0.0);
  if (hitIonCos2_.size() != n) hitIonCos2_.assign(n, 0.0);
  if (hitIonYsp_.size() != n) hitIonYsp_.assign(n, 0.0);
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parRecord(std::uint8_t kind, const viennaray::CellHit<NumericType, D> &h, const std::array<NumericType, D> &dir, const std::array<int, D> &site, NumericType pRec, const std::array<int, D> &mate, int bounce) {
  ParEvent ev;
  ev.kind = kind;
  ev.gas = mGasNow_;
  ev.h = h;
  ev.dir = dir;
  ev.site = site;
  ev.pRec = pRec;
  ev.mate = mate;
  ev.bounce = bounce;
  parPush(ev);
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parCarry(const std::array<NumericType, D> &o, const std::array<NumericType, D> &d, const std::array<int, D> &left, int decisions, int species) {
  Carry c;
  c.m = MechEmit{mGasNow_, o, d};
  c.m.left = left;
  c.m.reemitted = true;
  c.m.bounce0 = decisions;
  c.species = species;
  c.part = tlIndex_;
  tlBuf_->carry.push_back(c);
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parCollectCarry() {
  const size_t base = carry_.size();
  for (auto &b : parBuf_) {
    carry_.insert(carry_.end(), b.carry.begin(), b.carry.end());
    b.carry.clear();
  }
  if (carry_.size() == base)
    return;
  nCarried += carry_.size() - base;
  std::stable_sort(carry_.begin() + static_cast<std::ptrdiff_t>(base), carry_.end(),
                   [](const Carry &a, const Carry &b) { return a.part < b.part; });
}

template <class NumericType, int D>
template <class F>
void VoxelPMC<NumericType, D>::parRun(long long count, F &&fn) {
  if (count <= 0) return;
  ++nParBatches;
  const auto w0 = std::chrono::steady_clock::now();
  const double lazy0 = interaction_.lazyNormalSeconds();
  std::atomic<double> busy{0.0};
  const int T = static_cast<int>(parBuf_.size());
  std::vector<std::chrono::steady_clock::time_point> t0(static_cast<size_t>(T));
  // the particles on the threads as they become free, at least four at a
  // time, each with its own stream under the batch's key from the run's
  // generator (viennaray::launchParticles)
  const std::uint64_t key = rng_();
  viennaray::launchParticles(
      count, T, key, 4, false,
      [&](int tid) {
        tlBuf_ = &parBuf_[static_cast<size_t>(tid)];
        tlRecord_ = true;
        t0[static_cast<size_t>(tid)] = std::chrono::steady_clock::now();
      },
      [&](long long i, int, viennacore::PhiloxRNG &rng) {
        tlPart_ = &rng;
        tlIndex_ = i;
        fn(i);
        tlPart_ = nullptr;
      },
      [&](int tid) {
        busy.fetch_add(std::chrono::duration<double>(
                           std::chrono::steady_clock::now() -
                           t0[static_cast<size_t>(tid)])
                           .count(),
                       std::memory_order_relaxed);
        tlRecord_ = false;
        tlBuf_ = nullptr;
      });
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  tParTrace += wall;
  tParBusy += busy.load(std::memory_order_relaxed);
  tParThreadWall += wall * T;
  const double lazy = interaction_.lazyNormalSeconds() - lazy0;
  if (lazy > 0) {
    tParLazyThreads += lazy;
    const double b = busy.load(std::memory_order_relaxed);
    tParLazyWall += b > 0 ? wall * std::min(1.0, lazy / b) : 0.0;
  }
  if (carryK_ > 0)
    parCollectCarry();
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parApply() {
  StepClock clock{tParApply};
  size_t tot = 0;
  for (auto &b : parBuf_) {
    for (auto &f : b.fit)
      interaction_.storeAvgNormal(f.first, std::move(f.second));
    b.fit.clear();
    tot += b.ev.size();
  }
  std::vector<ParEvent> all;
  all.reserve(tot);
  for (auto &b : parBuf_) {
    all.insert(all.end(), b.ev.begin(), b.ev.end());
    b.ev.clear();
  }
  // in the order of their particles, whichever thread traced them, so the
  // shuffle gives the same order for any number of threads
  std::stable_sort(all.begin(), all.end(),
                   [](const ParEvent &a, const ParEvent &b) {
                     return a.part < b.part;
                   });
  std::shuffle(all.begin(), all.end(), rng_);
  nParEvents += all.size();
  for (const auto &e : all) {
    if (e.kind == kMech) {
      if (e.ion)
        mIonHit(e.h, e.dir, e.E, e.cosT);
      else
        parApplyMech(e);
    } else if (e.kind == kIon) {
      ionHasReflected_ = e.bounce > 0;
      if (cascade_)
        cascadeIonImpact(e.h, e.E, e.cosT, e.picked ? &e.site : nullptr);
      else
        flatIonImpact(e.h, e.E, e.cosT, e.bounce);
    } else if (!parApplyNeutral(e)) {
      parReflect(e);
    }
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parApplyMech(const ParEvent &e) {
  const auto site = lattice_->canonical(e.site);
  const int sid = lattice_->cellId(site);
  bool ok = sid >= 0 && cells_.solid(sid);
  if (ok && e.pRec > NumericType(0)) {
    const auto &R = mt_.reactions[static_cast<size_t>(e.r)];
    const NumericType pNow = mK(R, (*material_)[sid]) * mCovPart(R, sid);
    if (pNow < e.pRec && uni() * e.pRec >= pNow)
      ok = false;
  }
  if (ok) {
    auto hs = e.h;
    hs.index = site;
    hs.cellId = sid;
    ok = mFire(e.r, hs, e.dir, false, e.mult);
    if (ok) ++nMechNeutralReact;
  }
  if (ok) return;
  ++nMechNeutralReflect;
  parReflect(e);
}

template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::parApplyNeutral(const ParEvent &e) {
  switch (e.kind) {
  case kCasO: {
    const int sid = lattice_->cellId(e.site);
    if (sid < 0 || !cells_.solid(sid) || isMask(sid) || state_[sid] != Bare)
      return false;
    casOCommit(sid, e.site);
    return true;
  }
  case kCasF: {
    const int sid = lattice_->cellId(e.site);
    if (sid < 0 || !cells_.solid(sid) || isMask(sid) || state_[sid] == Oxidised)
      return false;
    // the step's probability now, thinned from the one drawn
    const NumericType pNow = cascadeP_[std::min<int>(nF_[sid], cascadeTop_)];
    if (pNow < e.pRec && uni() * e.pRec >= pNow)
      return false;
    casFCommit(sid, e.site);
    return true;
  }
  case kDeposit: {
    auto hs = e.h;
    hs.index = e.site;
    hs.cellId = lattice_->cellId(e.site);
    bool moved = false;
    if (hs.cellId < 0 || !cells_.solid(hs.cellId) || !cells_.exposed(e.site)) {
      // buried by a deposit applied before it: the spreading picks again
      // on the surface as it is now, and so does the growth site
      const auto vp = viewPoint(e.h);
      hs.index = hopSite(e.h.index, &vp);
      hs.cellId = lattice_->cellId(hs.index);
      moved = true;
    }
    depositAt(hs, e.dir, e.picked && !moved ? &e.mate : nullptr);
    return true;
  }
  case kCvd: {
    const int sid = lattice_->cellId(e.site), mid = lattice_->cellId(e.mate);
    if (sid < 0 || mid < 0 || !cells_.solid(sid) || !cells_.solid(mid) ||
        state_[sid] != Bare || state_[mid] != Bare)
      return false;
    cvdCommit(sid, mid);
    return true;
  }
  case kSimple:
    if (!simpleCommit(e.h, e.bounce)) {
      ++nPassRemoved;
      parFlyOn(e);
    }
    return true;
  case kSimpleRemove: {
    const int hid = lattice_->cellId(e.h.index);
    if (hid >= 0 && cells_.solid(hid))
      simpleRemoveCommit(e.h, e.bounce);
    else
      parFlyOn(e);
    return true;
  }
  default:
    return true;
  }
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::parReflect(const ParEvent &e) {
  ++nParRejected;
  std::array<NumericType, D> o{}, d = e.dir;
  const int hid = lattice_->cellId(lattice_->canonical(e.h.index));
  if (hid >= 0 && cells_.solid(hid)) {
    const bool faceHere = isMask(hid);
    if (!reemitFrom(e.h, o, d, faceHere, faceHere,
                    faceHere ? -1 : emitR_,
                    faceHere ? NumericType(-1) : emitOff_, true))
      return;
    MechEmit m{e.gas, o, d};
    m.left = e.h.index;
    m.reemitted = true;
    mEmit_.push_back(m);
    return;
  }
  ++nParGone;
  for (int k = 0; k < D; ++k)
    o[k] = e.h.point[k] - e.dir[k] * NumericType(0.5) * delta();
  mEmit_.push_back(MechEmit{e.gas, o, d});
}

template <class NumericType, int D>
template <class NF>
void VoxelPMC<NumericType, D>::parDrain(NF &neutralPath) {
  if (mEmit_.empty()) return;
  const int gasNow = mGasNow_;
  while (!mEmit_.empty()) {
    std::vector<MechEmit> q;
    q.swap(mEmit_);
    if (mech_)
      std::stable_sort(q.begin(), q.end(),
                       [](const MechEmit &a, const MechEmit &b) { return a.gas < b.gas; });
    size_t i0 = 0;
    while (i0 < q.size()) {
      size_t i1 = mech_ ? i0 : q.size();
      if (mech_) {
        while (i1 < q.size() && q[i1].gas == q[i0].gas) ++i1;
        mGasNow_ = q[i0].gas;
        tracer_.setQueryRadius(mRadiusOf(mGasNow_));
      }
#ifdef VIENNACORE_COMPILE_GPU
      // Drains on the GPU. A group of at least gpuDrainMin_ particles is
      // launched from their points; smaller ones stay on the CPU threads,
      // where a launch costs more than the group.
      if (static_cast<long long>(i1 - i0) >= gpuDrainMin_ && gpuDrainReady()) {
        std::vector<Carry> st(i1 - i0);
        const int species = mech_ ? mGasNow_ : static_cast<int>(deliverState_);
        for (size_t k = i0; k < i1; ++k) {
          st[k - i0].m = q[k];
          st[k - i0].species = species;
        }
        gpuBatchRun(0, NumericType(0), st, species, false, true);
        i0 = i1;
        continue;
      }
#endif
      parRun(static_cast<long long>(i1 - i0), [&](long long k) {
        const auto &m = q[i0 + static_cast<size_t>(k)];
        auto o = m.o;
        auto d = m.d;
        const auto h = traceReflective(o, d);
        if (!h.hit() || !cells_.exposed(h.index)) {
          ++nMechEmitLost;
          return;
        }
        neutralPath(h, o, d, m.reemitted ? &m.left : nullptr, m.bounce0);
      });
      i0 = i1;
    }
    parApply();
  }
  if (mech_) {
    mGasNow_ = gasNow;
    tracer_.setQueryRadius(mRadiusOf(gasNow));
  }
}

template <class NumericType, int D>
template <class NF, class IF>
void VoxelPMC<NumericType, D>::parDeliver(long long n, NumericType power, bool ion, NF &neutralPath, IF &ionPath, int species) {
  parSetup();
  std::vector<Carry> car;
  if (!ion && !carryIn_.empty()) {
    const auto it = std::stable_partition(
        carryIn_.begin(), carryIn_.end(),
        [&](const Carry &c) { return c.species != species; });
    car.assign(it, carryIn_.end());
    carryIn_.erase(it, carryIn_.end());
    (finishing_ ? nCarryFinished : nCarryResumed) += car.size();
  }
  const long long nc = static_cast<long long>(car.size());
#ifdef VIENNACORE_COMPILE_GPU
  if (gpuBatchReady(ion))
    gpuBatchRun(n, power, car, species, ion); // the batch on the GPU, the same events
  else
#endif
  parRun(n + nc, [&](long long i) {
    if (i >= n) {
      // a carried flight: its next segment from where it was re-emitted,
      // then the re-hit rule against the cell it left, as in its batch
      const auto &m = car[static_cast<size_t>(i - n)].m;
      auto o = m.o;
      auto d = m.d;
      const auto h = traceReflective(o, d);
      if (!h.hit() || !cells_.exposed(h.index)) {
        if (h.hit())
          ++nNeutInside;
        ++nEscape;
        return;
      }
      neutralPath(h, o, d, &m.left, m.bounce0);
      return;
    }
    std::array<NumericType, D> origin{}, direction{};
    sampleRay(power, origin, direction, ion);
    if (!ion) ++nLaunch;
    const auto hit = traceReflective(origin, direction);
    if (!hit.hit())
      return;
    if (!ion)
      neutralPath(hit, origin, direction);
    else
      ionPath(hit, origin, direction);
  });
  parApply();
  parDrain(neutralPath);
}

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::step(NumericType dt) {
  StepClock stepClock{tStep};
  bindTracer();
  surfSynced_ = false;
  if (hitTally_)
    sizeHitTally();
  if (fluorocarbon_) {
    stepFluorocarbon(dt);
    return;
  }
  // PMC_CARRY: the flights carried over the last step go on in this step's
  // batches of their species; any its step did not resume stay in flight
  if (!carry_.empty() || !carryIn_.empty()) {
    carryPeak = std::max(carryPeak, carry_.size());
    if (!carryIn_.empty()) {
      nCarryLeft += carryIn_.size();
      carry_.insert(carry_.begin(), carryIn_.begin(), carryIn_.end());
      carryIn_.clear();
    }
    carryIn_.swap(carry_);
  }
  const auto &dims = lattice_->dims();
  NumericType area = 1;
  for (int d = 0; d < D - 1; ++d)
    area *= delta() * static_cast<NumericType>(dims[d]);
  area *= depth();   // 2D: the trench length the run stands for
  {
    StepClock prepareClock{tPrepare};
    // normals on demand in the interaction: stale normals are computed on
    // their first read, from the fills of the last prepare(), so the values
    // are those of the eager update. The threads of the parallel batches
    // share them, and the GPU's batches read their normals on the host as
    // well.
    interaction_.setLazyNormals(true);
    prepareBand();
  }

  auto deliver = [&](NumericType flux, NumericType power, bool ion,
                     std::uint8_t adsorbState, NumericType stick) {
    // J is quoted per site, so the areal flux is J*sigma0
    const NumericType expected =
        flux * p_.sigma0 * area * dt;
    std::poisson_distribution<long long> pois(
        static_cast<double>(std::max(NumericType(0), expected)));
    // finishFlights(): only the carried flights, no new particles
    const long long n = finishing_ ? 0 : pois(rng_);
    // THE NEUTRAL'S PATH from its first exposed hit: react, or re-emit and
    // fly on. It is a lambda so that a product launched from the surface
    // (mEmit_) takes exactly the same path as a neutral from the source.
    // bounce0: the decisions of a carried flight before this
    // step (PMC_CARRY), which count towards kMaxBounce.
    auto neutralPath = [&](const viennaray::CellHit<NumericType, D> &hit,
                           const std::array<NumericType, D> &origin,
                           const std::array<NumericType, D> &direction,
                           const std::array<int, D> *left = nullptr,
                           int bounce0 = 0) {
        auto o = origin, dir = direction;
        auto h = hit;
        bool skipReact = false;      // this hit is a sub-resolution re-hit
        std::array<int, D> prevIdx = hit.index;
        // THE RE-HIT RULE after a re-emission: is h a sub-resolution re-hit
        // of the surface the particle just left (prevIdx)? False when the
        // particle then flew out of the domain or into the bulk.
        auto rehitRule = [&]() -> bool {
          auto classify = [&]() {
            skipReact = false;
            int cheb = 0;
            for (int d = 0; d < D; ++d)
              cheb = std::max(cheb, std::abs(h.index[d] - prevIdx[d]));
            if (cheb <= sameFacetCells_) {
              const auto na = interaction_.fitNormalAt(prevIdx, reflectRadius_);
              const auto nb2 = interaction_.fitNormalAt(h.index, reflectRadius_);
              NumericType la = 0, lb = 0, dot = 0;
              for (int d = 0; d < D; ++d) {
                la += na[d] * na[d]; lb += nb2[d] * nb2[d];
                dot += na[d] * nb2[d];
              }
              if (la > NumericType(1e-12) && lb > NumericType(1e-12)) {
                dot /= std::sqrt(la * lb);
                const NumericType cosLim =
                    std::cos(sameFacetAngle_ * NumericType(M_PI) / 180);
                if (dot >= cosLim) { skipReact = true; ++nSubRes; }
                else                 ++nCornerKeep;
              }
            }
          };
          classify();
          // Re-hit pass. A sub-resolution re-hit is a cell-sized step of the
          // surface the particle just left, which the level set's smooth
          // surface does not have. The particle flies on past the step along
          // its path instead of being re-emitted from it, as long as the
          // point beyond the step is gas.
          for (int pass = 0; skipReact && pass < 8; ++pass) {
            std::array<NumericType, D> o2{};
            tracer_.passThrough(h, dir, o2);
            std::array<int, D> i2{};
            const bool inLattice = lattice_->indexAtPoint(o2, i2);
            if (inLattice && cells_.solid(lattice_->cellId(i2))) {
              ++nRehitPassBlocked;
              break;                      // a thick step: a hit after all
            }
            if (!inLattice && !tracer_.emptyAt(o2)) {
              ++nRehitPassSideSolid;      // across a mirrored side, in solid
              ++nRehitPassBlocked;
              break;
            }
            h = traceReflective(o2, dir);
            ++nRehitPass;
            if (!h.hit() || !cells_.exposed(h.index))
              break;
            classify();
          }
          if (!h.hit() || !cells_.exposed(h.index)) {
            ++nEscape;
            return false;                 // flew out past the step
          }
          prevIdx = h.index;
          return true;
        };
        // a neutral turned back in a parallel batch starts re-emitted from
        // the cell it left (parReflect): the re-hit rule applies as after
        // any re-emission
        if (left) {
          prevIdx = *left;
          if (!rehitRule())
            return;
        }
        // THE FLIGHT (viennaray::TraceCell::fly): at every hit the decision
        // below; a re-emitted neutral is traced on with the sides, and the
        // exposure and the re-hit rule accept its next hit
        SideCounts sideCounts;
        tracer_.fly(
            h, o, dir, rngT(), sideReflect_, sideFold_, kMaxSideBounce,
            &sideCounts, true,
            [&](Hit &, std::array<NumericType, D> &,
                std::array<NumericType, D> &, int bounceHere) -> Flight {
          // the flight's decisions before this one, those of the steps it
          // was carried over included (PMC_CARRY)
          const int bounce = bounce0 + bounceHere;
          const int hid = h.cellId;
          ++nHitN;              // a real surface hit, not a re-emission
          // Per-cell ARRIVAL tally, before sticking or the site test, so it
          // is the flux itself and is directly comparable with the level
          // set's O_flux / F_flux fields.
          if (hitTally_) {
            auto &t = (adsorbState == Oxidised) ? hitO_ : hitF_;
            if (t.size() != fill_->size()) t.assign(fill_->size(), 0);
            if (hid >= 0) ++t[hid];
          }
          if (skipReact) {
            // Same continuum facet, one cell away: the level set would have
            // called this the same point and already spent its one chance.
            // No reaction and no site test. The particle simply travels on.
          } else if (mech_) {
            // MECHANISM MODE: the steps of the mechanism file that consume
            // this gas decide, with the level set's rate law per arrival
            if (mNeutralHit(h, dir))
              return Flight::Stop;                          // consumed
            // otherwise it reflects, handled by the re-emission below
          } else if (deposit_) {
            // stick and be consumed, or reflect. Nothing else happens to
            // the cell that was hit.
            if (uni() < depP_) {
              // TEST (DEP_FROZEN): on a frozen surface the molecule is
              // counted where it sticks, in the O tally (no O flies in a
              // deposition), and nothing grows
              if (freeze_) {
                if (hitTally_ && hid >= 0) {
                  if (hitO_.size() != fill_->size()) hitO_.assign(fill_->size(), 0);
                  ++hitO_[hid];
                }
              } else {
                // The molecule bonds where silane's SiH4 does (R1 below): on
                // a cell picked by the same spreading as an F or O arrival,
                // and the film grows from there.
                auto hs = h;
                const auto vp = viewPoint(h);
                hs.index = hopSite(h.index, &vp);
                hs.cellId = lattice_->cellId(hs.index);
                if (tlRecord_) {
                  // the growth site by coordination is picked here too, on
                  // the surface as it stands during the batch, since a
                  // serial pick at the application takes nearly all of the
                  // applied time
                  std::array<int, D> grow{};
                  const bool picked = depCoordPlace_ && cvdGrowTarget(hs.index, grow);
                  parRecord(kDeposit, h, dir, hs.index, 0, grow);
                  tlBuf_->ev.back().picked = picked;
                } else
                  depositAt(hs, dir);
              }
              return Flight::Stop;
            }
            // otherwise it reflects, handled by the re-emission below
          } else if (cvd_) {
            // R1, SiH4 + 2* -> SiH3* + H*. The molecule sticks with s(T) to
            // a free site that has a free exposed neighbour for its
            // hydrogen: s*theta_free^2 per arrival, the level set's rate law
            // and its reflection at once. The site is chosen by the same
            // spreading as an F or O arrival. Anything else reflects. The
            // sticking draw comes first only because it is cheap; the
            // probability is the same product in any order.
            if (isMask(hid)) {
              ++nMaskReflect;
            } else if (uni() < stick) {
              const auto vp = viewPoint(h);
              const std::array<int, D> site = hopSite(h.index, &vp);
              const int sid = lattice_->cellId(site);
              std::array<int, D> mate{};
              if (state_[sid] != Bare) {
                ++nCvdSiteBusy;
              } else if (!cvdNeighbour(site, mate)) {
                ++nCvdNoMate;
              } else if (state_[lattice_->cellId(mate)] != Bare) {
                ++nCvdMateBusy;
              } else {
                if (tlRecord_)
                  parRecord(kCvd, h, dir, site, 0, mate);
                else
                  cvdCommit(sid, lattice_->cellId(mate));
                return Flight::Stop;                        // consumed
              }
            }
            // otherwise it reflects, handled by the re-emission below
          } else if (cascade_) {
            // ONE ARRIVAL, ONE BOND. The cell's identity decides what can
            // happen to it, so no site test and no nu appear here: the
            // arrival RATE per cell is already areal, because it is a ray
            // count on the cell's own face. Anything that does not bond
            // reflects, by falling through to the re-emission below.
            if (isMask(hid)) {
              ++nMaskReflect;                 // the mask reacts with nothing
            } else if (adsorbState == Oxidised) {
              // O on the hopped site: SiO if that site is bare, else reflect
              const auto vp = viewPoint(h);
              const auto site = hopSite(h.index, &vp);
              const int sid = lattice_->cellId(site);
              if (sid != hid) ++nOHop;
              if (state_[sid] == Bare) {
                ++nOHitBare;
                if (uni() < stick) {
                  if (tlRecord_)
                    parRecord(kCasO, h, dir, site);
                  else
                    casOCommit(sid, site);    // Si + O -> SiO
                  return Flight::Stop;
                }
                ++nStickFail;
              } else {
                ++nOHitOccupied;
              }
            } else {
              ++nFarr;
              // F on the hopped site: reflects if it is SiO, else takes
              // one cascade step with that step's probability.
              const auto vp = viewPoint(h);
              const auto site = hopSite(h.index, &vp);
              const int sid = lattice_->cellId(site);
              if (state_[sid] == Oxidised) {
                ++nCasFonO;                   // F does not touch SiO
              } else {
                const int rk = std::min<int>(nF_[sid], cascadeTop_);
                if (uni() < cascadeP_[rk]) {
                  if (sid != hid) ++nFHop; else ++nFHopStay;
                  if (tlRecord_)
                    parRecord(kCasF, h, dir, site, cascadeP_[rk]);
                  else
                    casFCommit(sid, site);
                  return Flight::Stop;                      // consumed into the bond
                }
                ++nStickFail;
              }
            }
          } else if (adsorbState == Fluorinated) {
            if (simpleStick_ >= 0) {
              // STICKING SEPARATED FROM THE REMOVAL QUANTUM. Above, one
              // number is both: a particle that does not remove a cell
              // reflects, so s and the amount removed cannot be set
              // independently and s = 1 forces a whole cell per arrival.
              // Here the particle is consumed with probability
              // simpleStick_ (at s = 1 it never reflects) and carries
              // off simpleAtoms_ silicon atoms, drawn event-wise over
              // atomsPerCell by removeAtoms. That is sub-cell at coarse dx
              // and several cells at fine dx, mean-exact either way.
              if (uni() < simpleStick_) {
                // simpleReactP_ scales the RATE without touching transport:
                // the particle is consumed either way, it just removes
                // nothing with probability 1 - simpleReactP_. v = p*Gamma/rho.
                if (!isMask(hid) && uni() < simpleReactP_) {
                  if (tlRecord_) {
                    parRecord(kSimple, h, dir, h.index, 0, {}, bounce);
                    return Flight::Stop;
                  }
                  if (!simpleCommit(h, bounce)) {
                    // NOTHING was removed, so this particle has not reacted.
                    // The traced geometry is rebuilt once per step, so the
                    // cell it struck may already have been removed by an
                    // earlier particle in the same step. The cell is then
                    // gone, and the particle must fly on through the gap
                    // and react on whatever is actually behind it. Consuming
                    // it here would delete its dose instead.
                    // Only when nothing at all was removed: a reaction that
                    // took its first cell and failed only on the neighbour
                    // spill HAS reacted, and must not continue.
                    ++nPassRemoved;
                    if (bounce < kMaxBounce) {
                      tracer_.passThrough(h, dir, o);
                      auto nh = traceReflective(o, dir);
                      if (nh.hit() && cells_.exposed(nh.index)) {
                        h = nh;
                        return Flight::Again;
                      }
                    }
                    return Flight::Stop;   // nothing left along the path
                  }
                }
                return Flight::Stop;   // consumed, whether or not it removed anything
              }
              // otherwise it reflects, handled by the re-emission below
            } else if (!isMask(hid) && uni() < simpleRemoveP()) {
              // stick with s0*(1-theta) and be CONSUMED; a stuck F takes a
              // quarter of a silicon atom with it. Reflection is then free:
              // the same probability applies wherever the particle lands
              // next, so multiple hits do not multiply the removal.
              if (tlRecord_) {
                parRecord(kSimpleRemove, h, dir, h.index, 0, {}, bounce);
                return Flight::Stop;
              }
              simpleRemoveCommit(h, bounce);  // remove the cell it hit
              return Flight::Stop;                        // consumed
            }
            // otherwise it reflects, handled by the re-emission below
          }
          if (bounce >= kMaxBounce)
            return Flight::Stop;                        // discarded
          if (bounce + 1 >= kMaxBounce) ++nBounceCap;
          ++nBounce;
          // on mask cells, the contact restart and the emission about the
          // entered face. On all cells the face normal would send particles
          // into the roughness of the evolving silicon (a trench at s = 0.01
          // gained +82 % area with point particles and +16 % with particles
          // of one cell), while the mask does not roughen.
          const bool faceHere = isMask(h.cellId);
          // emitR_ / emitOff_: the radius of the emission normal and the
          // restart distance beyond the contact
          if (!reemitFrom(h, o, dir, faceHere, faceHere,
                          faceHere ? -1 : emitR_,
                          faceHere ? NumericType(-1) : emitOff_, true)) {
            ++nBounceFail;
            return Flight::Stop;                        // could not be placed in gas
          }
          // PMC_CARRY: re-emitted at its carryK_-th decision in this batch,
          // the rest of the flight goes on in the next step's batch, where
          // the re-hit rule takes its next hit against prevIdx, as here
          if (carryK_ > 0 && tlRecord_ && !finishing_ &&
              bounceHere + 1 >= carryK_) {
            parCarry(o, dir, prevIdx, bounce + 1,
                     mech_ ? mGasNow_ : static_cast<int>(adsorbState));
            return Flight::Stop;
          }
          return Flight::Trace;
        },
        [&](Hit &, std::array<NumericType, D> &,
            std::array<NumericType, D> &) -> bool {
          if (!h.hit() || !cells_.exposed(h.index)) {
            if (h.hit())
              ++nNeutInside;              // met a buried cell
            ++nEscape;
            return false;                 // left the domain, or went inside
          }
          return rehitRule();
        });
        addSideCounts(sideCounts);
    };
    // the products the steps fired so far have queued, each traced as a
    // neutral of its own gas and radius from its start beside the cell
    auto drainEmits = [&]() {
      if (mEmit_.empty()) return;
      const int gasNow = mGasNow_;
      while (!mEmit_.empty()) {
        const MechEmit pe = mEmit_.back();
        mEmit_.pop_back();
        mGasNow_ = pe.gas;
        tracer_.setQueryRadius(mRadiusOf(pe.gas));
        auto eo = pe.o, ed = pe.d;
        const auto eh = traceReflective(eo, ed);
        if (!eh.hit() || !cells_.exposed(eh.index)) {
          ++nMechEmitLost;
          continue;
        }
        neutralPath(eh, eo, ed);
      }
      mGasNow_ = gasNow;
      tracer_.setQueryRadius(mRadiusOf(gasNow));
    };
    // THE ION'S PATH from its first hit, a lambda for the parallel
    // transport, which records its impacts
    auto ionPath = [&](const viennaray::CellHit<NumericType, D> &hit,
                       const std::array<NumericType, D> &origin,
                       const std::array<NumericType, D> &direction) {
      // ---- the ion's own path. It deposits at every hit and, above
      // thetaRMin, reflects with a coned-cosine direction and a reduced
      // energy, as in the ionSource model the level-set arm uses. Absorbing
      // every ion on first hit throws away exactly the grazing ones that
      // would have carried their yield onto the floor.
      auto o = origin, dir = direction;
      auto h = hit;
      NumericType E = p_.meanEnergy +
                      p_.sigmaEnergy *
                          std::normal_distribution<NumericType>(0, 1)(rngT());
      E = std::max(NumericType(0), E);
      const NumericType minEth =
          std::min(p_.Eth_p, std::min(p_.Eth_sp, p_.Eth_ie));
      const NumericType tMin = p_.thetaRMin * NumericType(M_PI) / 180;
      const NumericType tMax = p_.thetaRMax * NumericType(M_PI) / 180;

      if (!tlRecord_) ionHasReflected_ = false;
      int nAway = 0;                 // pass-throughs of this ion moving away
      // THE FLIGHT (viennaray::TraceCell::fly): impacts and the reflection
      // at every hit; a reflected ion is traced on with the sides, and its
      // next hit must be exposed
      SideCounts sideCounts;
      tracer_.fly(
          h, o, dir, rngT(), sideReflect_, sideFold_, kMaxSideBounce,
          &sideCounts, true,
          [&](Hit &, std::array<NumericType, D> &,
              std::array<NumericType, D> &, int bounce) -> Flight {
        const int id = h.cellId;
        // The impact normal comes from a 3x3 interface gradient, which on a
        // near-vertical binary-cell wall reports the local STAIRCASE TREAD
        // rather than the wall. A downward ion cannot strike a vertical
        // riser, so it lands on the treads and collects full normal-
        // incidence yield: measured mean |n_z| = 0.82 on sidewall impacts
        // where the wall's own geometric normal is horizontal, and mean
        // yield 40.7 against the floor's 42.3. A smooth wall presents no
        // treads at all, which is the 5.8x excess in sidewall ion yield.
        //
        // Averaging the normal over a radius lets the ion see the wall's
        // macroscopic orientation instead of the cell it happened to hit.
        auto n = unitNormal(h);
        const auto nf = ionFitNormal(h.index);
        NumericType l = 0;
        for (int d = 0; d < D; ++d) l += nf[d] * nf[d];
        if (l > NumericType(0.5)) {
          l = std::sqrt(l);
          for (int d = 0; d < D; ++d) n[d] = nf[d] / l;
        }
        NumericType cosT = 0;
        for (int d = 0; d < D; ++d)
          cosT += -dir[d] * n[d];
        if (cosT <= NumericType(0)) {
          // moving away from the fitted surface: the staircase, travel on
          ++nIonAway;
          if (++nAway > ionAwayCap_) { ++nIonAwayCap; return Flight::Stop; }
          tracer_.passThrough(h, dir, o);
          h = traceReflective(o, dir);
          if (!h.hit() || !cells_.exposed(h.index)) { ++nIonAwayEnd; return Flight::Stop; }
          return Flight::Again;
        }
        cosT = std::min(NumericType(1), std::max(NumericType(0), cosT));
        const NumericType incAngle = std::acos(cosT);

        if (!isMask(id)) {
          // per-hit diagnostics: serial only (they allocate, append and sum
          // into shared arrays); skipped in the parallel phase
          if (!tlRecord_) {
          {  // bin the hit by the local surface angle
            const int q = std::min(8, (int)(std::acos(std::min(NumericType(1),
                          cosT)) * 180.0 / M_PI / 10.0));
            ++angHit[q];
            // is this a wall cell (exposed sideways but not from above)?
            bool up = false, lat = false;
            for (int d = 0; d < D; ++d)
              for (int sg = -1; sg <= 1; sg += 2) {
                auto nb = h.index; nb[d] += sg;
                const int nid = lattice_->cellId(nb);
                if (nid >= 0 && cells_.solid(nid)) continue;
                if (d == D - 1 && sg > 0) up = true; else lat = true;
              }
            const double y = yieldEnhanced(E, cosT);
            if (lat && !up) {
              ++wallHit[q]; wallY[q] += y; ++nWallHits;
              if (q < 2) {                      // < 20 deg on a vertical face
                ++nWallNear;
                const auto ne = interaction_.normalAt(h.index);
                NumericType l2 = 0;
                for (int d = 0; d < D; ++d) l2 += ne[d] * ne[d];
                if (l2 < NumericType(1e-12)) ++nWallNearFace;
                // enteredSign = +1 is the HIGH face (viennaray::TraceCell
                // sets it from direction[axis] > 0 ? -1 : 1, so a DOWNWARD
                // ray entering through the top face reads +1).
                if (h.enteredAxis == D - 1 && h.enteredSign > 0)
                  ++nWallNearTop;
                if (wallTraceLeft > 0 && D == 2) {
                  --wallTraceLeft;
                  char buf[256];
                  std::snprintf(buf, sizeof buf,
                      "      cell (%d,%d)  n=(%.2f,%.2f) inc=%.1f deg  "
                      "enter axis %d sign %d  rows(top..bot): ",
                      h.index[0], h.index[1], (double)n[0], (double)n[1],
                      (double)(incAngle * 180 / M_PI), h.enteredAxis,
                      h.enteredSign);
                  wallTrace += buf;
                  for (int dz = 1; dz >= -1; --dz) {
                    for (int dx = -1; dx <= 1; ++dx) {
                      auto nb = h.index; nb[0] += dx; nb[1] += dz;
                      const int b = lattice_->cellId(nb);
                      wallTrace += (b >= 0 && cells_.solid(b))
                                       ? (isMask(b) ? 'M' : '#') : '.';
                    }
                    wallTrace += dz ? '/' : ' ';
                  }
                  wallTrace += '\n';
                }
              }
            } else { ++floorHit[q]; floorY[q] += y; }
          }
          sumCosIon += cosT; ++nCosIon;
          ++nIons;
          if (hitTally_) {
            if (hitIon_.size() != fill_->size()) hitIon_.assign(fill_->size(), 0);
            if (hitIonY_.size() != fill_->size()) hitIonY_.assign(fill_->size(), 0.0);
            if (hitIonNz_.size() != fill_->size()) hitIonNz_.assign(fill_->size(), 0.0);
            if (hitIonCos_.size() != fill_->size()) hitIonCos_.assign(fill_->size(), 0.0);
            if (hitIonCos2_.size() != fill_->size()) hitIonCos2_.assign(fill_->size(), 0.0);
            if (hitIonYsp_.size() != fill_->size()) hitIonYsp_.assign(fill_->size(), 0.0);
            if (id >= 0) { ++hitIon_[id];
                           hitIonY_[id] += yieldEnhanced(E, cosT);
                           hitIonCos_[id] += cosT;
                           hitIonCos2_[id] += cosT * cosT;
                           hitIonYsp_[id] += yieldSputter(E, cosT);
                           hitIonNz_[id] += std::abs(n[D - 1]); }
          }
          if (histHit.empty()) {
            histHit.assign(lattice_->dims()[0], 0);
            histOnF.assign(lattice_->dims()[0], 0);
            histRem.assign(lattice_->dims()[0], 0);
            histTh.assign(lattice_->dims()[0], 0);
          }
          // canonical x: in 3D a hit index may be a mirror image (removeCellAt)
          const int hx = lattice_->canonical(h.index)[0];
          ++histHit[hx];
          if (uni() < fFrac(id)) ++histOnF[hx];
          }
          if (mech_) {
            // MECHANISM MODE: every ion step of the mechanism file
            mIonHit(h, dir, E, cosT);
          } else if (tlRecord_) {
            // the parallel phase: the impact is recorded, parApply runs it.
            // In the cascade the ion's cell of the collision cascade is
            // picked here, on the surface as it stands during the batch, as
            // the neutrals pick theirs, since a serial pick at the
            // application takes 2/3 of the applied time.
            ParEvent ev;
            ev.kind = kIon;
            ev.h = h;
            ev.dir = dir;
            ev.E = E;
            ev.cosT = cosT;
            ev.bounce = bounce;
            if (cascade_) {
              const auto vp = viewPoint(h);
              ev.site = hopSite(h.index, &vp);
              ev.picked = true;
            }
            parPush(ev);
          } else if (cascade_) {
            cascadeIonImpact(h, E, cosT);
          } else {
            flatIonImpact(h, E, cosT, bounce);
          }
        } else if (mech_) {
          // the mask is never removed, but the steps that only change its
          // adsorbates (oxygen cleared by the ion) run there as in the level
          // set, which keeps the mask's own sticking right
          mIonHit(h, dir, E, cosT);
        }

        if (bounce == 0 && !tlRecord_) ++bounceHist[0];
        // ---- reflect or stop, as ChemicalIon::surfaceReflection on the
        // material. The mask reflects as silicon does, with the same
        // sticking by angle (1 up to thetaRMin, falling linearly to 0 at
        // thetaRMax), the same reflected energy and the same coned direction
        // about the specular one. RustBCA gives 200 eV Cl on Si, Si3N4 and
        // SiO2 the same reflection above 65 deg and almost none near normal
        // incidence. The GPU does the same (pmcbIonCollisionD).
        NumericType sticking = 1;
        if (incAngle > tMin)
          sticking = 1 - std::min(NumericType(1),
                                  std::max(NumericType(0),
                                           (incAngle - tMin) / (tMax - tMin)));
        if (sticking >= 1 || uni() < sticking || bounce >= kMaxBounce)
          return Flight::Stop;
        const NumericType newE = reflectedEnergy(E, incAngle);
        if (newE <= minEth)
          return Flight::Stop;
        E = newE;
        if (!tlRecord_) {
          ionHasReflected_ = true;
          { const int qs = std::min(8, (int)(incAngle * 180.0 / M_PI / 10.0));
            if (cells_.wall(h.index)) ++reflSrcWall[qs]; else ++reflSrcFloor[qs]; }
          if (bounce + 1 < 12) ++bounceHist[bounce + 1];
        }
        // specular direction off the SMOOTHED wall (ionNormR_), the same
        // normal as for the incidence angle, as the level set uses its
        // averaged normal for both
        const auto nd = viennaray::ReflectionConedCosineCell<NumericType, D>(
            dir, n,
            NumericType(M_PI_2) -
                std::min(incAngle, p_.minAngle * NumericType(M_PI) / 180),
            [&] { return uni(); });
        if (!placeOutside(h, o))
          return Flight::Stop;
        dir = nd;
        return Flight::Trace;
      },
      [&](Hit &, std::array<NumericType, D> &,
          std::array<NumericType, D> &) -> bool {
        return h.hit() && cells_.exposed(h.index);
      });
      addSideCounts(sideCounts);
    };
    // the batch in parallel, then stack and resolve (PMC_PARALLEL)
    deliverState_ = adsorbState;
    if (parActive()) {
      parDeliver(n, power, ion, neutralPath, ionPath,
                 mech_ ? mGasNow_ : static_cast<int>(adsorbState));
      return;
    }
    // one after another (viennaray::TraceCell::launch), only with a
    // serial-only tally (parActive)
    std::array<NumericType, D> origin{}, direction{};
    tracer_.launch(n, [&](long long) {
      drainEmits();   // products of the previous ion
      sampleRay(power, origin, direction, ion);
      if (!ion) ++nLaunch;
      auto o0 = origin, d0 = direction;
      const auto hit = traceReflective(o0, d0);
      origin = o0; direction = d0;
      if (!hit.hit())
        return;
      if (!ion) {
        neutralPath(hit, origin, direction);
        drainEmits();
        return;
      }
      ionPath(hit, origin, direction);
    });
    drainEmits();   // products of the last particle
  };

  if (cvd_) {
    // SiH4 rides the neutral channel; R2, the H* hops and R3 fire with time
    {
      StepClock transportClock{tTransport};
      deliver(p_.fluxF, p_.cosinePowerNeutral, false, Silyl, cvdStick_);
    }
    StepClock timedClock{tTimed};
    cvdThermal(dt);
    return;
  }
  if (deposit_) {
    // one precursor species, and nothing that fires with time
    StepClock transportClock{tTransport};
    deliver(p_.fluxF, p_.cosinePowerNeutral, false, Fluorinated, depP_);
    return;
  }
  {
  StepClock transportClock{tTransport};
  if (mech_) {
    // MECHANISM MODE: every traced gas of the mechanism file, each with its
    // own flux and radius, then the ions
    for (size_t g = 0; g < mt_.gases.size(); ++g) {
      const auto &gas = mt_.gases[g];
      tracer_.setQueryRadius(gas.radiusNm >= NumericType(0)
                                      ? gas.radiusNm
                                      : particleSize_ * delta());
      mGasNow_ = static_cast<int>(g);
      deliver(gas.flux * gas.mult, p_.cosinePowerNeutral, false, Fluorinated, 0);
    }
    mGasNow_ = -1;
    tracer_.setQueryRadius(NumericType(0));
    deliver(p_.fluxIon * ionWeight_, p_.cosinePowerIon, true, Bare, 0);
    tracer_.setQueryRadius(paddingRadius());
  } else
  {
    // radiusFnm_ / radiusOnm_: F and O each trace with their own radius;
    // the BVH of this step is padded for the largest
    const bool perSpecies = speciesRadius();
    if (perSpecies)
      tracer_.setQueryRadius(radiusF());
    deliver(p_.fluxF, p_.cosinePowerNeutral, false, Fluorinated, p_.stickF);
    if (perSpecies)
      tracer_.setQueryRadius(radiusO());
    deliver(p_.fluxO, p_.cosinePowerNeutral, false, Oxidised, p_.stickO);
    // ions trace as point particles while F and O keep their size; the BVH
    // of this step stays as built
    tracer_.setQueryRadius(NumericType(0));
    deliver(p_.fluxIon * ionWeight_, p_.cosinePowerIon, true, Bare, 0);
    tracer_.setQueryRadius(paddingRadius());
  }
  }

  if (mech_) {
    // the mechanism's thermal steps, then settle what came loose
    if (!mt_.thermalRx.empty()) {
      StepClock timedClock{tTimed};
      syncSurface();
      mechThermal(dt);
      surfSynced_ = false; // a thermal step may have taken or added cells
    }
    if (!freeze_)
      settleDetached();
    return;
  }

  if (cascade_) {
    // ---- the only event that fires with TIME, not with an arrival: R11.
    //
    // SiO goes back to bare silicon at beta_sigma, which is Belen's O* loss.
    // Only the oxide leaves and no step is reduced. The silicon stays and the
    // cell survives. The fluorine chain has no timed step at all; SiF4
    // leaves on the fourth ARRIVAL, inside the ray loop. A rate constant per
    // site occurs on a cell at nu times it (nu sites per cell face).
    StepClock timedClock{tTimed};
    // The pass changes states, never solid(), so the exposed list of the
    // incremental passes holds exactly the cells the full scan accepts.
    syncSurface();
    surfSynced_ = true; // nothing below changes solid() before settleDetached
    if (incCheck_) surface_.check();
    nCasODesorb += oxideLoss(p_.sigma0 * cellFace() * p_.betaSigma, dt);
    timedClock.stop();
    if (!freeze_)
      settleDetached();
    return;
  }

  // ---- thermal events, per unit TIME: R11, the oxide's loss at beta_sigma
  // per cell in the runs without the cascade (without the sites per cell),
  // on the surface cells as in the cascade. Skipped while no cell was ever
  // set oxidised, since the pass then changes nothing.
  if (oxidisedSeen_) {
    StepClock scanClock{tScan};
    syncSurface();
    surfSynced_ = true; // nothing below changes solid() before settleDetached
    nThermO += oxideLoss(p_.betaSigma, dt);
    scanClock.stop();
  }
  // Clusters that floated free this step: a connectivity property, so it
  // cannot be caught by the per-removal neighbourhood test.
  settleDetached();
}

} // namespace viennaps
