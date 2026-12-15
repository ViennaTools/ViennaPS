#pragma once

// The definitions of VoxelPMC's member functions for the batches traced on
// the GPU and their bookkeeping on the host. Included at the end of
// psVoxelPMC.hpp, which declares them.

#include "psVoxelPMC.hpp"

namespace viennaps {

template <class NumericType, int D>
std::string VoxelPMC<NumericType, D>::gpuProfileReport() const {
#ifdef VIENNACORE_COMPILE_GPU
  if (!gpuProfile_ || !gpuBatch_ || gpuBatch_->profile().particles == 0)
    return "";
  const auto &P = gpuBatch_->profile();
  auto part = [](const viennaray::gpu::CellSetProfile &r, double scale) {
    const double t = r.total > 0 ? static_cast<double>(r.total) : 1.0;
    unsigned long long named = 0;
    for (int k = 0; k < 8; ++k)
      named += r.model[k];
    char b[1024];
    int n = std::snprintf(
        b, sizeof(b),
        "flight %.0f cycles: traversal %.1f %%, collision %.1f %% (", r.total / scale,
        100.0 * r.traverse / t, 100.0 * r.collide / t);
    for (int k = 0; k < 8; ++k)
      n += std::snprintf(b + n, sizeof(b) - n, "%s%s %.1f %%", k ? ", " : "",
                         pmcbProfileName(k), 100.0 * r.model[k] / t);
    n += std::snprintf(b + n, sizeof(b) - n,
                       ", the rest of the collision %.1f %%), set-up and loop %.1f %%; "
                       "part traversals %.1f, side mirrors %.1f, segments %.1f, "
                       "collision calls %.1f; boxes %.1f (not live %.1f, reported %.1f), "
                       "%.1f per part traversal",
                       100.0 * (static_cast<double>(r.collide) - named) / t,
                       100.0 * (static_cast<double>(r.total) - r.traverse - r.collide) / t,
                       r.queries / scale, r.mirrors / scale, r.segments / scale,
                       r.calls / scale, r.boxes / scale, r.boxesDead / scale,
                       r.boxesReported / scale,
                       r.queries > 0 ? static_cast<double>(r.boxes) / r.queries : 0.0);
    return std::string(b);
  };
  const double wait = gpuBatch_->waitSeconds();
  std::string s = "    GPU PROFILE (PMC_GPUPROF, cycles of the GPU's clock): " +
                  std::to_string(P.particles) + " particles in " +
                  std::to_string(P.batches) + " batches\n";
  s += "      per particle: " + part(P.all, static_cast<double>(P.particles)) + "\n";
  s += "      the longest flight per batch: " +
       part(P.longest, static_cast<double>(P.batches)) + "\n";
  char b[256];
  std::snprintf(b, sizeof(b),
                "      the longest flights together: %.3e cycles, the wait for "
                "the GPU %.3f s, so %.0f MHz if they were the whole wait\n",
                static_cast<double>(P.longest.total), wait,
                wait > 0 ? P.longest.total / wait / 1e6 : 0.0);
  s += b;
  return s;
#else
  return "";
#endif
}

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::gpuUsable() const {
  // the decision of neutralPath: the branches of the deposition and of
  // silane come before the cascade's, so the cascade (on by default) does
  // not matter there
  return useGPU_ && (!mech_ || gpuMechFits()) && !(deposit_ && freeze_) &&
         (deposit_ || cvd_ || !cascade_) && !fluorocarbon_ && sideReflect_ &&
         interaction_.normalEstimator() ==
             viennacs::NormalEstimator::InterfaceAverage &&
         interaction_.interfaceRadius() == fitRadius_ && !hitTally_;
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
bool VoxelPMC<NumericType, D>::gpuMechFits() const {
  // the coverage counts take as many words per cell as the species need
  // (gpuMechWords); a step must fit the table's room
  for (const auto &R : mt_.reactions)
    if (R.gas >= 0 && (R.kMat.size() > size_t(VoxelPMCMechStepGPU::kMaxMat) ||
                       R.cov.size() > size_t(VoxelPMCMechStepGPU::kMaxCov)))
      return false;
  return true;
}

template <class NumericType, int D>
std::string VoxelPMC<NumericType, D>::gpuFallbackReason() const {
  // the conditions of gpuUsable, in its order
  if (mech_ && !gpuMechFits())
    return "a step of the mechanism has constants for more than " +
           std::to_string(VoxelPMCMechStepGPU::kMaxMat) +
           " materials or more than " +
           std::to_string(VoxelPMCMechStepGPU::kMaxCov) + " coverage factors";
  if (deposit_ && freeze_)
    return "the deposition runs with a frozen surface";
  if (!deposit_ && !cvd_ && cascade_)
    return "the cascade runs on the CPU threads only";
  if (fluorocarbon_)
    return "the fluorocarbon mode runs on the CPU threads only";
  if (!sideReflect_)
    return "the lateral sides do not reflect";
  if (interaction_.normalEstimator() !=
      viennacs::NormalEstimator::InterfaceAverage)
    return "the normal estimator is not the interface average";
  if (interaction_.interfaceRadius() != fitRadius_)
    return "the interface radius differs from the radius of the plane fits";
  if (hitTally_)
    return "the hit tally is collected on the CPU threads only";
  return "";
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
void VoxelPMC<NumericType, D>::gpuFollowWrites() {
  if (!gpuBatch_ || !gpuBatch_->ready())
    return;
  if (!interaction_.changeTracking()) {
    gpuBatch_->noteAllCells();
    gpuFitAll_ = true;
    return;
  }
  const auto &rep = interaction_.reportedCells();
  if (gpuReported_ < rep.size()) {
    gpuBatch_->noteCells(rep.begin() + static_cast<std::ptrdiff_t>(gpuReported_),
                         rep.end());
    if (gpuFitTable_)
      for (size_t i = gpuReported_; i < rep.size() && !gpuFitAll_; ++i)
        gpuFitNote(rep[i]);
  }
  gpuReported_ = rep.size();
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
void VoxelPMC<NumericType, D>::gpuFitNote(int id) {
  if (id < 0 || static_cast<size_t>(id) >= gpuFitSite_.size() ||
      gpuFitSite_.size() != fill_->size()) {
    gpuFitAll_ = true;
    return;
  }
  const unsigned char solid = cells_.solid(id) ? 1 : 0;
  if (solid == gpuFitSolid_[static_cast<size_t>(id)])
    return;
  gpuFitSolid_[static_cast<size_t>(id)] = solid;
  const int R = gpuFitReach();
  const auto c = lattice_->coordOf(gpuFitSite_[static_cast<size_t>(id)]);
  const auto &dims = lattice_->dims();
  std::array<int, D> lo{}, hi{}, q{};
  for (int d = 0; d < D; ++d) {
    lo[d] = std::max(0, c[d] - R);
    hi[d] = std::min(dims[d] - 1, c[d] + R);
    q[d] = lo[d];
  }
  for (;;) {
    const int j = lattice_->cellIdInside(q);
    if (j >= 0 && gpuFitMark_[static_cast<size_t>(j)] != gpuFitEpoch_) {
      gpuFitMark_[static_cast<size_t>(j)] = gpuFitEpoch_;
      gpuFitDirty_.push_back(static_cast<unsigned int>(j));
    }
    int d = 0;
    for (; d < D; ++d) {
      if (++q[d] <= hi[d])
        break;
      q[d] = lo[d];
    }
    if (d == D)
      break;
  }
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
void VoxelPMC<NumericType, D>::gpuFitPrepare() {
  if (!gpuFitTable_) {
    gpuBatch_->setFitTable(0);
    return;
  }
  const size_t cells = fill_->size();
  if (gpuFitSite_.size() != cells) {
    gpuFitSite_.assign(cells, 0);
    const size_t sites = lattice_->sites();
    for (size_t f = 0; f < sites; ++f) {
      const int id = lattice_->cellIdAt(f);
      if (id >= 0 && static_cast<size_t>(id) < cells)
        gpuFitSite_[static_cast<size_t>(id)] = f;
    }
    gpuFitMark_.assign(cells, 0u);
    gpuFitEpoch_ = 1;
    gpuFitAll_ = true;
  }
  const std::array<double, 7> key = {
      static_cast<double>(reflectRadius_),
      interaction_.segmentedFit() ? 1.0 : 0.0,
      static_cast<double>(interaction_.seedRadius()),
      static_cast<double>(interaction_.segmentTolerance()),
      interaction_.curvatureCap() ? 1.0 : 0.0,
      static_cast<double>(interaction_.curvatureAlpha()),
      static_cast<double>(interaction_.minInterfaceRadius())};
  if (key != gpuFitKey_) {
    gpuFitKey_ = key;
    gpuFitAll_ = true;
  }
  if (gpuFitAll_) {
    // the solid bits the whole table is cleared for
    gpuFitSolid_.resize(cells);
    for (size_t id = 0; id < cells; ++id)
      gpuFitSolid_[id] = cells_.solid(static_cast<int>(id)) ? 1 : 0;
  }
  gpuBatch_->setFitTable(cells);
  // the jobs that fill the cleared entries of the exposed cells, where a
  // re-hit test can read them
  if (gpuFitJobbed_.size() != cells) {
    gpuFitJobbed_.assign(cells, 0);
    gpuFitJobs_.clear();
  }
  auto job = [&](unsigned int id) {
    if (!gpuFitJobsOn_ || gpuFitJobbed_[id] ||
        !cells_.exposed(lattice_->coordOf(gpuFitSite_[static_cast<size_t>(id)])))
      return;
    gpuFitJobbed_[id] = 1;
    gpuFitJobs_.push_back(id);
  };
  if (gpuFitAll_) {
    gpuBatch_->clearAllFits();
    ++nGpuFitClearAll;
    for (size_t id = 0; id < cells; ++id)
      if (cells_.solid(static_cast<int>(id)))
        job(static_cast<unsigned int>(id));
  } else if (!gpuFitDirty_.empty()) {
    gpuBatch_->clearFits(gpuFitDirty_);
    nGpuFitCleared += gpuFitDirty_.size();
    for (const unsigned int id : gpuFitDirty_)
      job(id);
  }
  gpuFitAll_ = false;
  gpuFitDirty_.clear();
  if (++gpuFitEpoch_ == 0) { // the marks wrapped: start them again
    std::fill(gpuFitMark_.begin(), gpuFitMark_.end(), 0u);
    gpuFitEpoch_ = 1;
  }
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
void VoxelPMC<NumericType, D>::gpuPrepare() {
  const auto w0 = std::chrono::steady_clock::now();
  if (!gpuBatch_) {
    gpuBatch_ = std::make_unique<VoxelPMCBatchGPU<NumericType, D>>(
        DeviceContext::createContext());
    gpuBatch_->setProfile(gpuProfile_);
    gpuBatch_->setMirrorStrip(gpuStripRatio_, gpuStripCap_);
    const auto ionAxis = ionSource_.direction(); // setIonTilt
    gpuBatch_->setIonDirection({static_cast<float>(ionAxis[0]),
                                static_cast<float>(ionAxis[1]),
                                static_cast<float>(ionAxis[2])});
    tGpuSetup += std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - w0).count();
  }
  const auto w1 = std::chrono::steady_clock::now();
  if (gpuMaskCells_ != fill_->size()) {
    std::vector<unsigned char> mask(fill_->size(), 0);
    for (size_t id = 0; id < mask.size(); ++id)
      mask[id] = isMask(static_cast<int>(id)) ? 1 : 0;
    gpuBatch_->setMask(mask);
    gpuMaskCells_ = fill_->size();
  }
  if (cvd_ && gpuBareCells_ != state_.size()) {
    // silane: the cells' Bare flags whole, then the changed ones per batch
    std::vector<unsigned char> bare(state_.size(), 0);
    for (size_t id = 0; id < bare.size(); ++id)
      bare[id] = state_[id] == Bare ? 1 : 0;
    gpuBatch_->setBare(bare);
    gpuBareCells_ = state_.size();
    gpuTrackStates_ = true;
    gpuStateDirty_.clear();
  }
  if (mech_ && gpuMechCells_ != fill_->size()) {
    // the mechanism mode: the counts (gpuMechWordsPerCell words per cell) and
    // materials whole, then the changed cells per batch (mNote)
    const size_t W = static_cast<size_t>(gpuMechWordsPerCell());
    std::vector<unsigned int> counts(fill_->size() * W, 0);
    std::vector<int> material(fill_->size(), 0);
    for (size_t id = 0; id < material.size(); ++id) {
      gpuMechWords(static_cast<int>(id), counts.data() + id * W);
      material[id] = (*material_)[id];
    }
    gpuBatch_->setMechCells(counts, material);
    gpuMechCells_ = fill_->size();
    gpuTrackMech_ = true;
    gpuMechDirty_.clear();
  }
  gpuBatch_->prepare(*lattice_, *fill_, interaction_.band(),
                     static_cast<float>(tracer_.particleRadius()), sideFold_,
                     static_cast<unsigned>(kMaxSideBounce));
  gpuReported_ = 0; // the interaction's reports start afresh
  ++nGpuBandUploads;
  tGpuBand += std::chrono::duration<double>(
                  std::chrono::steady_clock::now() - w1).count();
}
#endif

#ifdef VIENNACORE_COMPILE_GPU
template <class NumericType, int D>
void VoxelPMC<NumericType, D>::gpuBatchRun(long long n, NumericType power, const std::vector<Carry> &car, int species, bool ion, bool drain) {
  const long long nc = static_cast<long long>(car.size());
  if (n + nc <= 0)
    return; // as parRun: no batch, no key drawn
  const auto w0 = std::chrono::steady_clock::now();
  auto lap = [t = w0]() mutable {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
  };
  if (!gpuBatch_ || !gpuBatch_->ready())
    throw std::runtime_error("VoxelPMC: a GPU batch before the band reached "
                             "the GPU (prepareBand)");
  // the cells written since the last batch: their live flags, and the
  // entries of the table of fits they reach
  gpuFollowWrites();
  gpuFitPrepare();
  if (gpuTrackStates_ && !gpuStateDirty_.empty()) {
    // silane: the cells whose state changed, their Bare flags
    std::vector<unsigned char> v(gpuStateDirty_.size());
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = state_[gpuStateDirty_[i]] == Bare ? 1 : 0;
    gpuBatch_->noteBare(gpuStateDirty_, v);
    gpuStateDirty_.clear();
  }
  if (mech_) {
    // the mechanism mode: the cells whose counts or material changed, and
    // the steps of the gas traced when it is another than the last batch's
    if (gpuTrackMech_ && !gpuMechDirty_.empty()) {
      const size_t W = static_cast<size_t>(gpuMechWordsPerCell());
      std::vector<unsigned int> w(gpuMechDirty_.size() * W);
      std::vector<int> m(gpuMechDirty_.size());
      for (size_t i = 0; i < m.size(); ++i) {
        gpuMechWords(static_cast<int>(gpuMechDirty_[i]), w.data() + i * W);
        m[i] = (*material_)[gpuMechDirty_[i]];
      }
      gpuBatch_->noteMechCells(gpuMechDirty_, w, m, static_cast<int>(W));
      gpuMechDirty_.clear();
    }
    if (!ion && mGasNow_ != gpuMechGas_) {
      std::vector<VoxelPMCMechStepGPU> steps;
      if (mGasNow_ >= 0)
        for (const int r : mt_.gases[static_cast<size_t>(mGasNow_)].rx) {
          const auto &R = mt_.reactions[static_cast<size_t>(r)];
          VoxelPMCMechStepGPU S;
          S.r = r;
          S.k = static_cast<float>(R.k);
          S.nMat = static_cast<int>(R.kMat.size());
          for (int i = 0; i < S.nMat; ++i) {
            S.matId[i] = R.kMat[static_cast<size_t>(i)].first;
            S.matK[i] = static_cast<float>(R.kMat[static_cast<size_t>(i)].second);
          }
          S.nCov = static_cast<int>(R.cov.size());
          for (int i = 0; i < S.nCov; ++i) {
            S.covIdx[i] = R.cov[static_cast<size_t>(i)].first;
            S.covExp[i] = R.cov[static_cast<size_t>(i)].second;
          }
          S.freeExp = R.freeExp;
          steps.push_back(S);
        }
      gpuBatch_->setMechSteps(steps);
      gpuMechGas_ = mGasNow_;
    }
  }
  {
    // the decisions and the flight, as neutralPath and reemitFrom have them
    auto &g = gpuBatch_->settings();
    g.simpleStick = static_cast<float>(simpleStick_);
    g.simpleReactP = static_cast<float>(simpleReactP_);
    g.simpleRemoveP =
        simpleStick_ < NumericType(0) ? static_cast<float>(simpleRemoveP()) : 0.f;
    g.sameFacetCells = sameFacetCells_;
    g.cosSameFacet = static_cast<float>(
        std::cos(sameFacetAngle_ * NumericType(M_PI) / 180));
    g.reflectRadius = reflectRadius_;
    g.emitR = emitR_;
    g.emitOff = static_cast<float>(emitOff_);
    g.emitClear = emitClear_ ? 1 : 0;
    g.clearCheck = static_cast<float>(clearCheck_);
    g.clearPush = static_cast<float>(clearPush_);
    g.clearCells = static_cast<float>(clearCells_);
    g.normR = interaction_.interfaceRadius();
    g.maxBounce = static_cast<unsigned>(kMaxBounce);
    g.fitSegment = interaction_.segmentedFit() ? 1 : 0;
    g.fitSeedRadius = interaction_.seedRadius();
    g.fitSegmentTol = static_cast<double>(interaction_.segmentTolerance());
    g.fitCurvatureCap = interaction_.curvatureCap() ? 1 : 0;
    g.fitCurvAlpha = static_cast<double>(interaction_.curvatureAlpha());
    g.fitMinRadius = interaction_.minInterfaceRadius();
    // the deposition modes and the mechanism mode
    g.mode = mech_ ? 3 : cvd_ ? 2 : deposit_ ? 1 : 0;
    g.mechNC = mNC_;
    g.mechWords = gpuMechWordsPerCell();
    g.mechC = mC_;
    g.cvdStick = static_cast<float>(cvdStick_);
    g.depositP = static_cast<float>(depP_);
    g.depCoordPlace = depCoordPlace_ ? 1 : 0;
    g.cvdRelaxSphere = static_cast<float>(cvdRelaxSphere_);
    g.hopR = fHopR_;
    for (int k = 0; k < 3; ++k)
      g.hopW[k] = static_cast<float>(hopW_[k]);
    // PMC_CARRY: the segments of a flight per batch, none in finishFlights()
    g.carrySegments = finishing_ ? 0u : static_cast<unsigned>(carryK_);
    // the ions of the mechanism mode (the ion path of step())
    g.ionMeanEnergy = static_cast<float>(p_.meanEnergy);
    g.ionSigmaEnergy = static_cast<float>(p_.sigmaEnergy);
    g.ionMinEth = static_cast<float>(std::min(p_.Eth_p, std::min(p_.Eth_sp, p_.Eth_ie)));
    g.ionTMin = static_cast<float>(p_.thetaRMin * NumericType(M_PI) / 180);
    g.ionTMax = static_cast<float>(p_.thetaRMax * NumericType(M_PI) / 180);
    g.ionMinAngle = static_cast<float>(p_.minAngle * NumericType(M_PI) / 180);
    g.ionInflect = static_cast<float>(p_.inflectAngle * NumericType(M_PI) / 180);
    g.ionNl = static_cast<float>(p_.n_l);
    g.ionNormR = ionNormR_;
    g.ionAwayCap = ionAwayCap_;
  }
  // the carried flights' starts: re-emitted from the cell they left, with
  // their decisions so far (neutralPath with `left` and bounce0); a drain's
  // particles: turned back from the cell they left (mode 4) or
  // without one, a product or a neutral flying on (mode 3), each lost where
  // its first segment meets no exposed cell, as parDrain has them
  gpuStarts_.resize(car.size());
  for (size_t i = 0; i < car.size(); ++i) {
    const auto &m = car[i].m;
    auto &s = gpuStarts_[i];
    s = viennaray::gpu::CellSetStart{};
    for (int d = 0; d < D; ++d) {
      s.pos[d] = static_cast<float>(m.o[d]);
      s.dir[d] = static_cast<float>(m.d[d]);
      s.prev[d] = m.left[d];
    }
    s.mode = drain ? (m.reemitted ? 4u : 3u) : 1u;
    s.bounce = static_cast<unsigned>(m.bounce0);
  }
  // the jobs that fill the table of fits, in a batch of neutrals: a start of
  // mode 5 per cell, after the particles, which keep their streams
  size_t jobs = 0;
  if (!ion && gpuFitTable_ && !gpuFitJobs_.empty()) {
    jobs = gpuFitJobs_.size();
    const size_t base = gpuStarts_.size();
    gpuStarts_.resize(base + jobs);
    for (size_t i = 0; i < jobs; ++i) {
      const unsigned int id = gpuFitJobs_[i];
      const auto c = lattice_->coordOf(gpuFitSite_[static_cast<size_t>(id)]);
      auto &s = gpuStarts_[base + i];
      s = viennaray::gpu::CellSetStart{};
      for (int d = 0; d < D; ++d)
        s.prev[d] = c[d];
      s.mode = 5u;
      gpuFitJobbed_[id] = 0;
    }
    gpuFitJobs_.clear();
    nGpuFitJobs += jobs;
  }
  tGpuFills += lap();
  const std::uint64_t key = rng_();
  const auto before = gpuBatchCtr_;
  // an ion records each of its impacts: room for 32 per ion
  gpuBatch_->traceBatch(static_cast<size_t>(n), key,
                        ion ? VoxelPMCBatchGPU<NumericType, D>::Ion
                            : VoxelPMCBatchGPU<NumericType, D>::Neutral,
                        static_cast<float>(power),
                        static_cast<float>(tracer_.queryRadius()),
                        gpuStarts_, gpuBatchEvents_, gpuBatchCtr_, ion ? 32u : 1u,
                        jobs);
  if (!ion)
    nLaunch += static_cast<size_t>(n);
  // the GPU's counts into the transport's counters
  auto added = [&](int c) {
    return static_cast<size_t>(gpuBatchCtr_[c] - before[c]);
  };
  nHitN += added(pmcbHits);
  nGpuFitRead += added(pmcbFitRead);
  nGpuFitComputed += added(pmcbFitComputed);
  nGpuFitJobComputed += added(pmcbFitJob);
  nBounce += added(pmcbBounces);
  nBounceFail += added(pmcbBounceFail);
  nNeutInside += added(pmcbInside);
  // the CPU counts a buried hit after a re-emission as left too
  nEscape += added(pmcbInside) + added(pmcbEscape);
  nSubRes += added(pmcbSubRes);
  nCornerKeep += added(pmcbCornerKeep);
  nRehitPass += added(pmcbRehitPass);
  nRehitPassBlocked += added(pmcbRehitBlocked);
  nEmitFallback += added(pmcbEmitFallback);
  nEmitFallbackFail += added(pmcbEmitFallbackFail);
  nEmitOriginSolid += added(pmcbEmitOriginSolid);
  nEmitSolidFail += added(pmcbEmitSolidFail);
  nEmitFallbackSolid += added(pmcbEmitOriginSolid) - added(pmcbEmitSolidFail);
  nReemitCell += added(pmcbReemitCell);
  nClearPush += added(pmcbClearPush);
  nClearDrop += added(pmcbClearDrop);
  nClearFace += added(pmcbClearFace);
  nClearRestart += added(pmcbClearRestart);
  nClearRestartDrop += added(pmcbClearRestartDrop);
  for (int a = 0; a < 3; ++a) {
    nEmitJumpAxis[static_cast<size_t>(a)] += added(pmcbEmitJumpAxis0 + a);
    nEmitJump += added(pmcbEmitJumpAxis0 + a);
    nEmitNoGasAxis[static_cast<size_t>(a)] += added(pmcbEmitNoGasAxis0 + a);
    nEmitNoGasEntered[static_cast<size_t>(a)] += added(pmcbEmitNoGasEntered0 + a);
  }
  for (size_t b = 0; b < nEmitNoGasDepth.size(); ++b)
    nEmitNoGasDepth[b] += added(pmcbEmitNoGasDepth0 + static_cast<int>(b));
  nEmitOriginSolidJump += added(pmcbEmitOriginSolidJump);
  nSideMirror += added(pmcbSideMirrors);
  nSideFold += added(pmcbSideFolds);
  nOriginFold += added(pmcbOriginFolds);
  nHopHidden += added(pmcbHopHidden);
  nMaskReflect += added(pmcbMaskReflect);
  nCvdSiteBusy += added(pmcbCvdSiteBusy);
  nCvdNoMate += added(pmcbCvdNoMate);
  nCvdMateBusy += added(pmcbCvdMateBusy);
  nMechNeutralReflect += added(pmcbMechReflect);
  nIonAway += added(pmcbIonAway);
  nIonAwayCap += added(pmcbIonAwayCap);
  nIonAwayEnd += added(pmcbIonAwayEnd);
  nMechEmitLost += added(pmcbStartLost);
  ++nParBatches;
  ++nGpuBatches;
  nGpuBatchParticles += static_cast<size_t>(n + nc);
  if (added(pmcbOverflow) > 0)
    throw std::runtime_error("VoxelPMC: GPU batch lost records (overflow)");
  lap(); // the launch: VoxelPMCBatchGPU's own parts
  // PMC_CARRY: the flights carried on into the next step, out of the
  // records, in the order of their particles (as parCollectCarry)
  {
    const auto it = std::stable_partition(
        gpuBatchEvents_.begin(), gpuBatchEvents_.end(),
        [](const VoxelPMCBatchEventGPU &g) { return g.kind != pmcbCarry; });
    const size_t baseC = carry_.size();
    for (auto r = it; r != gpuBatchEvents_.end(); ++r) {
      Carry c;
      c.m = MechEmit{mGasNow_, {}, {}};
      for (int d = 0; d < D; ++d) {
        c.m.o[d] = static_cast<NumericType>(r->point[d]);
        c.m.d[d] = static_cast<NumericType>(r->dir[d]);
        c.m.left[d] = r->site[d];
      }
      c.m.reemitted = true;
      c.m.bounce0 = r->bounce;
      c.species = species;
      c.part = static_cast<long long>(r->particle);
      carry_.push_back(c);
    }
    gpuBatchEvents_.erase(it, gpuBatchEvents_.end());
    if (carry_.size() > baseC) {
      nCarried += carry_.size() - baseC;
      std::sort(carry_.begin() + static_cast<std::ptrdiff_t>(baseC), carry_.end(),
                [](const Carry &a, const Carry &b) { return a.part < b.part; });
    }
  }
  // The records become events, each record in its own slot and in the
  // records' order, on the batch's threads from 8 records on. The work is the
  // normals at the hit cells, computed on their first read as in the CPU's
  // batches, 1 to 16 us a record against a few us to start the threads.
  // The records are first put in the order of their particles and, within an
  // ion, of its impacts (bounce), whatever order the GPU wrote them in, since
  // parApply orders the events by particle only and keeps the order within
  // one.
  std::sort(gpuBatchEvents_.begin(), gpuBatchEvents_.end(),
            [](const VoxelPMCBatchEventGPU &a, const VoxelPMCBatchEventGPU &b) {
              return a.particle != b.particle ? a.particle < b.particle
                                              : a.bounce < b.bounce;
            });
  auto &buf = parBuf_[0].ev;
  const size_t base = buf.size(), nRec = gpuBatchEvents_.size();
  buf.resize(base + nRec);
  auto convert = [&](size_t i) {
    const auto &g = gpuBatchEvents_[i];
    ParEvent &ev = buf[base + i];
    ev.kind = g.kind == pmcbDeposit        ? kDeposit
              : g.kind == pmcbCvd          ? kCvd
              : g.kind == pmcbMech         ? kMech
              : g.kind == pmcbIon          ? kMech
              : g.kind == pmcbSimpleRemove ? kSimpleRemove
                                           : kSimple;
    ev.gas = mGasNow_;
    ev.part = static_cast<long long>(g.particle);
    ev.bounce = g.bounce;
    const size_t flat = gpuBatch_->flatOf(g.part, g.prim);
    auto &h = ev.h;
    h.index = lattice_->coordOf(flat);
    h.cellId = g.cell;
    h.distance = g.t;
    for (int d = 0; d < D; ++d) {
      h.point[d] = g.point[d];
      ev.dir[d] = g.dir[d];
    }
    h.inside = g.face < 0; // the GPU's hit with no face (PmcbHit::noFace)
    if (g.face >= 0) {
      h.enteredAxis = g.face / 2;
      h.enteredSign = (g.face % 2) ? 1 : -1;
    } else {
      // the origin lay in the cell: the face of the axis the ray travels
      // most steeply against, as TraceCell::firstHit
      int axis = 0;
      NumericType steepest = 0;
      for (int d = 0; d < D; ++d)
        if (std::abs(ev.dir[d]) > steepest) {
          steepest = std::abs(ev.dir[d]);
          axis = d;
        }
      h.enteredAxis = axis;
      h.enteredSign = ev.dir[axis] > 0 ? -1 : 1;
    }
    viennacore::Vec3D<NumericType> faceN{0, 0, 0};
    faceN[h.enteredAxis] = static_cast<NumericType>(h.enteredSign);
    h.normal = interaction_.hitNormal(h.cellId, h.index, faceN);
    ev.site = h.index;
    if (g.kind == pmcbDeposit || g.kind == pmcbCvd) {
      for (int d = 0; d < D; ++d) {
        ev.site[d] = g.site[d];
        ev.mate[d] = g.mate[d];
      }
      ev.picked = g.kind == pmcbDeposit && g.picked != 0;
    } else if (g.kind == pmcbIon) {
      // the mechanism's ion impact (mIonHit): parApply fires its ion steps
      ev.ion = true;
      ev.E = static_cast<NumericType>(g.E);
      ev.cosT = static_cast<NumericType>(g.cosT);
    } else if (g.kind == pmcbMech) {
      // the mechanism's neutral step (mNeutralHit): parApplyMech fires it
      for (int d = 0; d < D; ++d)
        ev.site[d] = g.site[d];
      ev.ion = false;
      ev.r = g.r;
      ev.mult = static_cast<NumericType>(mt_.gases[static_cast<size_t>(mGasNow_)].mult);
      ev.pRec = static_cast<NumericType>(g.pRec);
    }
  };
#ifdef _OPENMP
  if (par_ > 1 && nRec >= 8) {
#pragma omp parallel for num_threads(par_) schedule(static)
    for (long long i = 0; i < static_cast<long long>(nRec); ++i)
      convert(static_cast<size_t>(i));
  } else
#endif
    for (size_t i = 0; i < nRec; ++i)
      convert(i);
  tGpuRecords += lap();
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  tParTrace += wall;
  tGpuBatch += wall;
}
#endif

template <class NumericType, int D>
void VoxelPMC<NumericType, D>::setUseGPU(bool on) {
#ifdef VIENNACORE_COMPILE_GPU
  useGPU_ = on;
  if (on)
    VIENNACORE_LOG_INFO("VoxelPMC: the batches of a single etching species, "
                        "of the depositions, of silane and of the mechanism "
                        "mode with its ions run on the GPU; the cascade and "
                        "the fluorocarbon mode run on the CPU threads");
#else
  if (on)
    VIENNACORE_LOG_WARNING("VoxelPMC: built without GPU support, tracing on "
                           "the CPU");
  useGPU_ = false;
#endif
}

} // namespace viennaps
