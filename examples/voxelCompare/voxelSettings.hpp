// voxelSettings.hpp: the settings every voxel driver reads from the environment,
// so that etching (voxelCompare) and deposition (voxelDeposit) run the same
// level-set and cell-set machinery. Each function reads only its own variables
// and is called where a driver sets up the part concerned.
#pragma once

#include <models/psSurfaceChemistry.hpp>
#include <models/psVoxelPMC.hpp>
#include <process/psProcess.hpp>

#include <csDenseCellSet.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace vsettings {
namespace ps = ::viennaps;
namespace cs = ::viennacs;

/// The mechanism as the level set reads it: LS_COVDIFF.
template <class T> void applyMechanismSettings(ps::ChemicalMechanism<T> &mech) {
  // LS_COVDIFF: surface diffusion of coverages in the level set, e.g.
  // LS_COVDIFF=SiO:10 or SiO:10,SiF:1 (nm^2/s). ViennaPS's SurfaceDiffusion
  // then moves each named coverage along the surface between neighbouring
  // points whose normals agree. The mechanism file sets none.
  if (const char *e = std::getenv("LS_COVDIFF")) {
    std::stringstream list(e);
    std::string item;
    while (std::getline(list, item, ',')) {
      const auto colon = item.find(':');
      if (colon == std::string::npos)
        continue;
      const std::string name = item.substr(0, colon);
      const T value = std::atof(item.substr(colon + 1).c_str());
      bool found = false;
      for (size_t i = 0; i < mech.coverageNames.size(); ++i)
        if (mech.coverageNames[i] == name) {
          mech.diffusionCoefficients[i] = value;
          found = true;
        }
      std::cout << "  [level set: coverage " << name
                << (found ? " diffuses along the surface, D = " : " NOT FOUND, D = ")
                << value << " nm^2/s]\n";
    }
  }
}

/// The level-set process: LS_GPU, LS_RPP, LS_SEED, LS_SMOOTH, LS_PREEQ,
/// LS_DTRATIO, LS_SCHEME, LS_TEMPORAL, LS_INTERVEL. False on an unknown scheme.
template <class T, int D> bool applyLevelSetSettings(ps::Process<T, D> &proc) {
  // LS_GPU=1 traces the level set on the GPU (GPU_TRIANGLE,
  // gpu::SurfaceChemistry, with the averaged ion normal of LS_IONNORM), and
  // LS_RPP sets its rays per point (default 400).
  if (std::getenv("LS_GPU")) {
    proc.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);
    std::cout << "  [level set: GPU transport (GPU_TRIANGLE)]\n";
  } else {
    proc.setFluxEngineType(ps::FluxEngineType::CPU_TRIANGLE);
  }
  ps::RayTracingParameters rt;
  rt.raysPerPoint = 400; rt.useRandomSeeds = false; rt.rngSeed = 1000;
  if (const char *e = std::getenv("LS_RPP")) {
    rt.raysPerPoint = std::atoi(e);
    std::cout << "  [level set: " << rt.raysPerPoint << " rays per point]\n";
  }
  // LS_ION_RAYS and LS_NEUTRAL_RAYS (GPU only, read by gpu::SurfaceChemistry)
  // multiply the rays per point of the ion and of the neutrals.
  for (const char *v : {"LS_ION_RAYS", "LS_NEUTRAL_RAYS"})
    if (const char *e = std::getenv(v))
      std::cout << "  [level set, GPU: " << v << " = " << e
                << ", rays per point of the "
                << (v[3] == 'I' ? "ion" : "neutrals") << " times " << e
                << "]\n";
  // LS_SEED: the level set's own ray seed. Fixing it makes the arm
  // reproducible, and the flux stays noisy. It is still a Monte Carlo flux
  // with 400 rays per point, so it carries a statistical spread of its own
  // that a single seed hides.
  if (const char *e = std::getenv("LS_SEED")) rt.rngSeed = std::atoi(e);
  // LS_SMOOTH=<n>: ViennaPS smoothingNeighbors. The triangle engine averages
  // the element fluxes onto each level-set point over all elements within
  // (n + 1) grid spacings, weighted by the alignment of their normals with
  // the point's; the default n = 1 averages within two grid spacings.
  if (const char *e = std::getenv("LS_SMOOTH")) {
    rt.smoothingNeighbors = std::atoi(e);
    std::cout << "  [level set: fluxes averaged within " << rt.smoothingNeighbors + 1
              << " grid spacings]\n";
  }
  proc.setParameters(rt);
  ps::CoverageParameters cov; cov.tolerance = 1e-6; cov.maxIterations = 40;
  // By default the level set skips the coverage initialisation and starts
  // from a BARE surface, as the cell set does. maxIterations = 0 makes
  // psFluxProcessStrategy's init loop run zero times. Pre-equilibrating
  // asserts the steady state at t = 0. That is safe on a blanket, where
  // tau_O ~ 3 ms against a 105 ms process, but in a feature the fluxes are
  // two to three orders lower, tau grows with 1/flux, and the assertion
  // outlives the whole run. LS_PREEQ=1 turns the level set's coverage
  // initialisation on, for a comparison only. The cell set is never
  // pre-equilibrated.
  if (!std::getenv("LS_PREEQ")) { cov.maxIterations = 0;
    std::cout << "  [level set: no coverage pre-equilibration, starts bare like the cell set]\n"; }
  else
    std::cout << "  [level set: coverages PRE-EQUILIBRATED (LS_PREEQ) -- comparison only]\n";
  proc.setParameters(cov);
  // LS_DTRATIO scales the advection CFL ratio, to check that a transient
  // coverage result is converged in the time step rather than an artefact
  // of taking one backward-Euler step per advection step.
  // LS_SCHEME sets the spatial scheme by its ViennaLS name; the default is
  // ENGQUIST_OSHER_1ST_ORDER. LS_TEMPORAL sets the time scheme by its
  // ViennaLS name (FORWARD_EULER default, RUNGE_KUTTA_2ND_ORDER,
  // RUNGE_KUTTA_3RD_ORDER); LS_INTERVEL=1 recomputes the fluxes and
  // velocities at the intermediate Runge-Kutta stages. All go into one
  // parameter set, since a second setParameters call replaces the first.
  if (std::getenv("LS_DTRATIO") || std::getenv("LS_SCHEME") || std::getenv("LS_TEMPORAL") ||
      std::getenv("LS_INTERVEL")) {
    ps::AdvectionParameters adv;
    if (const char *e = std::getenv("LS_DTRATIO")) {
      adv.timeStepRatio = 0.4999 * std::atof(e);
      std::cout << "  [level set: timeStepRatio x" << e << "]\n";
    }
    if (const char *e = std::getenv("LS_SCHEME")) {
      using SS = ps::SpatialScheme;
      const std::map<std::string, SS> schemes = {
          {"ENGQUIST_OSHER_1ST_ORDER", SS::ENGQUIST_OSHER_1ST_ORDER},
          {"ENGQUIST_OSHER_2ND_ORDER", SS::ENGQUIST_OSHER_2ND_ORDER},
          {"LAX_FRIEDRICHS_1ST_ORDER", SS::LAX_FRIEDRICHS_1ST_ORDER},
          {"LOCAL_LAX_FRIEDRICHS_1ST_ORDER", SS::LOCAL_LAX_FRIEDRICHS_1ST_ORDER},
          {"STENCIL_LOCAL_LAX_FRIEDRICHS_1ST_ORDER", SS::STENCIL_LOCAL_LAX_FRIEDRICHS_1ST_ORDER},
          {"WENO_3RD_ORDER", SS::WENO_3RD_ORDER},
          {"WENO_5TH_ORDER", SS::WENO_5TH_ORDER}};
      const auto it = schemes.find(e);
      if (it == schemes.end()) {
        std::cerr << "LS_SCHEME: unknown scheme " << e << std::endl;
        return false;
      }
      adv.spatialScheme = it->second;
      std::cout << "  [level set: spatial scheme " << e << "]\n";
    }
    if (const char *e = std::getenv("LS_TEMPORAL")) {
      using TS = ps::TemporalScheme;
      const std::map<std::string, TS> temporal = {
          {"FORWARD_EULER", TS::FORWARD_EULER},
          {"RUNGE_KUTTA_2ND_ORDER", TS::RUNGE_KUTTA_2ND_ORDER},
          {"RUNGE_KUTTA_3RD_ORDER", TS::RUNGE_KUTTA_3RD_ORDER}};
      const auto it = temporal.find(e);
      if (it == temporal.end()) {
        std::cerr << "LS_TEMPORAL: unknown scheme " << e << std::endl;
        return false;
      }
      adv.temporalScheme = it->second;
      std::cout << "  [level set: temporal scheme " << e << "]\n";
    }
    if (const char *e = std::getenv("LS_INTERVEL"); e && std::atoi(e) != 0) {
      adv.calculateIntermediateVelocities = true;
      std::cout << "  [level set: velocities recomputed at intermediate stages]\n";
    }
    proc.setParameters(adv);
  }
  return true;
}

/// The cell lattice: mirrored lateral sides in 3D.
template <class T, int D> void applyLatticeSettings(cs::LatticeMap<T, D> &lat) {
  // 3D: the sides mirror in every neighbourhood lookup, as the transport
  // mirrors the rays (LatticeMap::setMirrorLateral). A 2D run keeps the
  // sides as cuts.
  if (D == 3) {
    lat.setMirrorLateral(true);
    std::cout << "  [3D: lateral sides mirrored in the neighbourhood lookups]\n";
  }
}

/// What the cell-set settings need from the driver: the grid spacing.
template <class T> struct CellContext {
  T dx;
};

/// The cell set's settings from the PMC_* switches, PMC_SLICE included, into
/// the parameter struct (VoxelPMCParameters, the one way to set the model up).
/// The drivers add the chemistry, its constants and the seed.
template <class T> void cellParameters(ps::VoxelPMCParameters<T> &p) {
  using Chemistry = typename ps::VoxelPMCParameters<T>::Chemistry;
  // PMC_SLICE=1 (2D, the default): the run is a slice of the 3D
  // lattice one cell thick, counted per dx of trench instead of per nm, so a
  // cell is the cube of the 3D lattice (VoxelPMC::depth). One atom per cell
  // then needs dx = 0.271 nm, as in 3D. PMC_SLICE=0 counts per nm.
  if (const char *e = std::getenv("PMC_SLICE"); e && std::atoi(e) == 0)
    p.slice2D = false;
  // PMC_SIMPLESTICK / PMC_SIMPLEATOMS: the s = 1 view-factor test. Sticking
  // and the removal quantum are set independently, so a particle can be
  // consumed on every hit (s = 1, no reflection) while carrying off only a
  // fraction of a cell. Without this, s and the amount removed are the same
  // number and s = 1 forces one whole cell per arrival.
  if (const char *e = std::getenv("PMC_SIMPLESTICK")) {
    p.chemistry = Chemistry::SingleSpecies;
    p.SingleSpecies.sticking = std::atof(e);
  }
  if (const char *e = std::getenv("PMC_SIMPLEATOMS"))
    p.SingleSpecies.atoms = std::atof(e);
  if (const char *e = std::getenv("PMC_SIMPLEREACT"))
    p.SingleSpecies.reactionProbability = std::atof(e);
  // PMC_INCCHECK=1 compares the incremental passes (band, normal cache, timed
  // SiO loss, detached clusters) with full passes over the whole lattice every
  // step and aborts at the first difference.
  if (const char *e = std::getenv("PMC_INCCHECK"))
    p.Diagnostics.incrementalCheck = std::atoi(e) != 0;
  // PMC_HOPW="w0,w1,w2": per-cell hop weights by distance from the landing
  // cell. DEFAULT 0.30,0.20,0.15; PMC_HOPW=0,0,0 gives the uniform box.
  if (const char *e = std::getenv("PMC_HOPW")) {
    double w0 = 0, w1 = 0, w2 = 0;
    if (std::sscanf(e, "%lf,%lf,%lf", &w0, &w1, &w2) == 3)
      p.hopWeights = {T(w0), T(w1), T(w2)};
  }
  if (const char *e = std::getenv("PMC_BOUNCE")) p.maxBounce = std::atoi(e);
  // PMC_EMITCLEAR=0|1: the clear restart of a re-emitted neutral of finite
  // size (VoxelPMCParameters::emitClear), on by default. With 0 an
  // overlapping neutral meets the same cell at distance 0 and moves a
  // thousandth of a cell per decision.
  if (const char *e = std::getenv("PMC_EMITCLEAR")) p.emitClear = std::atoi(e) != 0;
  // PMC_SIDETRAVEL=<nm>: the length a flight segment may travel across the
  // mirrored sides, as ceil(<nm> / w) side mirrors, w the narrowest mirrored
  // width (the slab's depth), the images of the GPU's mirror strip included;
  // a contact beyond them is no hit. DEFAULT 10000 (9223 mirrors in a slab 4
  // cells deep). PMC_SIDETRAVEL=1084.324 allows 1000 mirrors, 1.08 um in that
  // slab.
  if (const char *e = std::getenv("PMC_SIDETRAVEL")) p.maxSideTravel = T(std::atof(e));
  // THE CASCADE (the chemistry unless single species, a mechanism or a
  // deposition is chosen): the cell carries a chemical IDENTITY in place of a
  // coverage flag, one of Si, SiF, SiF2, SiF3, SiF4 (which leaves) and SiO.
  // Four fluorine arrivals at the SAME cell are what 4F* + Si -> SiF4 costs,
  // so the cell must be one silicon atom (dx = 0.271 nm, in 2D as a slice one
  // cell thick). Its settings apply whenever they are given:
  // PMC_CASCADEN: the number of steps (default 4, each at p = 0.134615).
  // PMC_CASCADEP: one probability for all steps, which is what makes the
  // transport identical to the level set (a single sticking number there).
  // Only sum(1/p_i) sets the blanket rate. PMC_CASCADEP<k>: step k alone.
  // PMC_IESTEP=<n> (Cl2 after Tsuda et al. 2014): the ion-enhanced yield on a
  // halogenated cell is its halogen count over n times the yield of the
  // saturated surface, (x/4) Y_SiCl4 with n = 4.
  // PMC_CASCADE=1 prints the steps, the atom count and the blanket rate the
  // chain predicts, as a check that changes no setting.
  if (const char *e = std::getenv("PMC_CASCADEN")) p.Cascade.steps = std::atoi(e);
  {
    const int n = std::max(1, p.Cascade.steps);
    if (const char *e = std::getenv("PMC_CASCADEP"))
      p.Cascade.probability.assign(n, T(std::atof(e)));
    for (int k = 0; k < n && k < 10; ++k)
      if (const char *e = std::getenv(("PMC_CASCADEP" + std::to_string(k)).c_str())) {
        if (static_cast<int>(p.Cascade.probability.size()) < n)
          p.Cascade.probability.resize(n, T(-1));
        p.Cascade.probability[k] = std::atof(e);
      }
  }
  if (const char *e = std::getenv("PMC_IESTEP")) p.Cascade.ionEnhancedStepFull = std::atof(e);
  if (std::getenv("PMC_HITTALLY")) p.Diagnostics.hitTally = true;
  if (const char *e = std::getenv("PMC_IONW")) p.ionWeight = std::atof(e);
  // PMC_GPU=1 traces the cell set's batches on the GPU where it supports them.
  // Every other batch stays on the CPU threads, and the GPU BATCHES line after
  // the etch contains the number of batches that ran on the GPU.
  if (std::getenv("PMC_GPU")) p.GPU.use = true;
  // PMC_GPUPROF=1 (a diagnostic, with PMC_GPU=1): the cycles of every GPU
  // flight in its traversal and in the parts of its collision program, summed
  // over the particles and over the longest flight of each batch (GPU PROFILE)
  if (std::getenv("PMC_GPUPROF")) p.Diagnostics.gpuProfile = true;
  // PMC_CARRY=K: in the parallel transport a neutral is followed for at most
  // K segments in one batch; the rest of its flight goes on in the next step's
  // batch of its species, and finishFlights() ends what is still in flight
  // after the last step. 0 (the default): every flight ends in its batch. With
  // PMC_GPU=1 the GPU batches limit their flights and launch the carried ones
  // from their points.
  if (const char *e = std::getenv("PMC_CARRY")) p.carrySegments = std::atoi(e);
  // PMC_GPUSTRIP=<ratio> (the mirrored sides in one traversal): with
  // PMC_GPU=1, along a lateral axis on which the box is more than <ratio>
  // times taller than wide (default 4: the trench slab's y axis), the cell
  // set's mirror images across the sides are instances on the GPU, so that a
  // segment crosses those sides inside one traversal; 0: every side mirrored
  // with a new query.
  if (const char *e = std::getenv("PMC_GPUSTRIP")) p.GPU.mirrorStripRatio = std::atof(e);
  // PMC_GPUFITCACHE=<0|1|2> (the re-hit rule's plane fits as a table per
  // cell): with PMC_GPU=1 the flights store each plane fit of the re-hit rule
  // they compute per cell id and read it there later, until a write that
  // turns a solid bit within the fit's reach clears it (the same values). 1 is
  // the default. 2 also adds to each launch of neutrals a job per exposed cell
  // whose entry was cleared, which fills it while the flights fly. 0 computes
  // every fit.
  if (const char *e = std::getenv("PMC_GPUFITCACHE")) p.GPU.fitTable = std::atoi(e);
  // PMC_GPUDRAINMIN=<n>: with PMC_GPU=1 a drain's group of particles (the
  // products, the neutrals turned back or flying on, one gas) goes to the GPU
  // from n particles on (default 64); smaller groups stay on the CPU threads
  if (const char *e = std::getenv("PMC_GPUDRAINMIN")) p.GPU.drainMin = std::atoll(e);
  // PMC_PSIZE: the particle size in cells (the MCFPM's seven-point molecule,
  // 0 = point particle) of every particle without a radius of its own
  if (const char *e = std::getenv("PMC_PSIZE")) p.particleSize = std::atof(e);
  // PMC_IONTILT=<degrees>: the ions' cosine law tilted from the downward
  // source axis toward +x, in every chemistry; the neutrals keep the source
  // axis. Default 0.
  if (const char *e = std::getenv("PMC_IONTILT")) p.ionTiltAngle = T(std::atof(e));
  // PMC_SPUTTERALL=0: sputter bare cells only. DEFAULT ON: an ion on a
  // fluorinated or oxidised cell sputters as well, as in the mechanism's
  // reaction R10.
  if (const char *e = std::getenv("PMC_SPUTTERALL")) p.Cascade.sputterAll = std::atoi(e) != 0;
  // PMC_IEANG=1 / PMC_SPANG=1 (Cl2 after Tsuda et al. 2014): the
  // angular laws of the Sawin group for the ion-enhanced yield (Guo and Sawin
  // 2009, Table II) and for sputtering (Guo, Bai and Sawin 2009, Eq. 8); 0 keeps
  // the SF6/O2 model's laws
  if (const char *e = std::getenv("PMC_IEANG")) p.Cascade.ionEnhancedAngularLaw = std::atoi(e);
  if (const char *e = std::getenv("PMC_SPANG")) p.Cascade.sputterAngularLaw = std::atoi(e);
  // PMC_RADIUS_F / PMC_RADIUS_O = <nm>: F and O trace with their
  // own radius in nm (van der Waals radii: F 0.147, O 0.152 nm, the defaults);
  // where only one is given, the other traces with PMC_PSIZE cells
  if (std::getenv("PMC_RADIUS_F") || std::getenv("PMC_RADIUS_O")) {
    const char *ef = std::getenv("PMC_RADIUS_F");
    const char *eo = std::getenv("PMC_RADIUS_O");
    p.radiusF = ef ? T(std::atof(ef)) : T(-1);
    p.radiusO = eo ? T(std::atof(eo)) : T(-1);
  }
  // PMC_PARALLEL=<threads>: the transport in parallel batches, stack and
  // resolve (psVoxelPMC.hpp, parDeliver), in every mode. THE DEFAULT: as many
  // threads as OpenMP has (OMP_NUM_THREADS). 0 or 1: the batches on one
  // thread, with the cells of any other number of threads; the serial
  // transport runs only with a serial-only tally.
  if (const char *e = std::getenv("PMC_PARALLEL")) p.threads = std::max(1, std::atoi(e));
}

/// The cell set's settings as the model took them, after its construction.
template <class T, int D>
void printCellSettings(const ps::VoxelPMC<T, D> &pmc, const CellContext<T> &ctx) {
  if (D == 2)
    std::cout << "  [2D " << (pmc.slice2D() ? "as a slice one cell thick" : "counted per nm (PMC_SLICE=0)")
              << ": " << std::setprecision(4) << pmc.atomsPerCellNow() << " atoms per cell]\n";
  if (const char *e = std::getenv("PMC_HOPW"))
    std::cout << "  [neutral hop weights by distance: " << e << "]\n";
  if (std::getenv("PMC_CASCADE") && pmc.cascade()) {
    std::cout << "  cascade n = " << pmc.cascadeN() << " steps, p =";
    for (int k = 0; k < pmc.cascadeN(); ++k)
      std::cout << (k ? "/" : " ") << pmc.cascadeP(k);
    std::cout << ", sum(1/p) = " << pmc.cascadeHarmonic() << " (target "
              << pmc.atomsPerCellNow() * pmc.cascadeHarmonicTarget()
              << "), effective sticking "
              << pmc.cascadeN() / pmc.cascadeHarmonic() << "\n";
    std::cout << "  cascade: " << pmc.atomsPerCellNow()
              << " atoms/cell (needs 1.0000), blanket "
              << pmc.cascadeBlanketRate() << " nm/s\n";
    if (pmc.ionEnhancedStepFull() > T(0))
      std::cout << "  ion-enhanced yield scaled by the cell's halogen count / "
                << pmc.ionEnhancedStepFull() << "\n";
  }
  std::cout << "  sputtering acts on " << (pmc.sputterAll() ? "every state" : "bare cells only") << std::endl;
  if (pmc.ionEnhancedAngularLaw() || pmc.sputterAngularLaw())
    std::cout << "  angular laws: ion-enhanced "
              << (pmc.ionEnhancedAngularLaw() == 1 ? "Guo and Sawin 2009" : "default")
              << ", sputtering "
              << (pmc.sputterAngularLaw() == 1 ? "Guo, Bai and Sawin 2009" : "default") << std::endl;
  std::cout << "  particle size " << pmc.particleSize()
            << " cells (seven-point molecule)" << std::endl;
  if (pmc.ionTilt() != T(0))
    std::cout << "  ions tilted " << pmc.ionTilt()
              << " degrees from the source axis toward +x (PMC_IONTILT)\n";
  std::cout << "  particle radius: F " << pmc.radiusF() << " nm ("
            << pmc.radiusF() / ctx.dx << " cells), O " << pmc.radiusO()
            << " nm (" << pmc.radiusO() / ctx.dx << " cells), ions " << 0.0
            << " nm; BVH padded for " << pmc.paddingRadius() << " nm\n";
  std::cout << "  [cell set: transport "
            << (pmc.parallelThreads() > 1
                    ? "in parallel batches on " + std::to_string(pmc.parallelThreads()) + " threads"
                    : std::string("in batches on one thread"))
            << (pmc.parallelActive() ? std::string("")
                                     : std::string(", NOT USED: a serial-only tally is on"))
            << " (PMC_PARALLEL)]\n";
  // the GPU on, but no batch can go there: printed here, since the drivers
  // hide the library's warnings
  if (const auto why = pmc.gpuFallback(); !why.empty())
    std::cout << "  [cell set: the GPU is on (PMC_GPU), but every batch runs on the CPU threads: " << why
              << "]\n";
}

/// The statistics of the parallel transport after a run.
template <class T, int D> void printParallel(const ps::VoxelPMC<T, D> &pmc) {
  if (!pmc.parallelActive())
    return;
  std::cout << "    PARALLEL TRANSPORT: " << pmc.parallelThreads() << " threads, "
            << pmc.statistics().nParBatches << " batches, " << pmc.statistics().nParEvents << " events applied, "
            << pmc.statistics().nParRejected << " neutrals turned back (" << pmc.statistics().nParGone
            << " on a cell removed in the batch); tracing " << pmc.statistics().tParTrace
            << " s, applying " << pmc.statistics().tParApply
            << " s; normals on first read in the batches " << pmc.statistics().tParLazyThreads
            << " s over the threads, " << pmc.statistics().tParLazyWall
            << " s of wall time; threads busy " << pmc.statistics().tParBusy << " s of "
            << pmc.statistics().tParThreadWall
            << " s of thread time in the batches; the transport's diagnostic counters are not synchronised in this mode\n";
  if (pmc.carrySegments() > 0)
    std::cout << "    CARRIED FLIGHTS: at most " << pmc.carrySegments()
              << " segments of a flight per batch; " << pmc.statistics().nCarried
              << " flights carried into the next step, " << pmc.statistics().nCarryResumed
              << " resumed there, " << pmc.statistics().nCarryFinished
              << " finished after the last step, " << pmc.statistics().nCarryLeft
              << " not resumed in their step; at most " << pmc.statistics().carryPeak
              << " carried out of one step\n";
  if (pmc.useGPU()) {
    // the batches, in the tracing time of the line above
    std::cout << "    GPU BATCHES: " << pmc.gpuBatches() << " of the "
              << pmc.statistics().nParBatches << " batches, " << pmc.gpuBatchParticles()
              << " particles, " << pmc.gpuBatchSeconds()
              << " s (in the tracing time above): writes followed "
              << pmc.gpuFillsSeconds() << " s, launches: parameters "
              << pmc.gpuUploadSeconds() << " s, queued " << pmc.gpuQueueSeconds()
              << " s, waiting " << pmc.gpuWaitSeconds()
              << " s, records taken " << pmc.gpuDownloadSeconds()
              << " s, records to events " << pmc.gpuRecordsSeconds() << " s\n";
    // the band on the GPU, in the prepare time of the STEP TIMING line
    std::cout << "    GPU BAND: set-up " << pmc.gpuSetupSeconds() << " s, "
              << pmc.gpuBandUploads() << " updates in " << pmc.gpuBandSeconds()
              << " s (in the prepare time above; GPU part " << pmc.gpuBandGPUSeconds()
              << " s), " << pmc.gpuFullBuilds() << " full builds, "
              << pmc.gpuSmallBuilds() << " builds of small parts, "
              << pmc.gpuFlagsScattered() << " live flags scattered\n";
    {
      const auto im = pmc.gpuStripImages();
      std::cout << "    GPU STRIP: mirror images on either side along x " << im[0]
                << ", along y " << im[1] << " (PMC_GPUSTRIP " << pmc.gpuMirrorStripRatio()
                << "), " << pmc.gpuStripBuilds() << " builds of the strip's instances\n";
    }
    std::cout << "    GPU FIT TABLE: the re-hit rule's plane fits read from the table "
              << pmc.gpuFitsRead() << ", computed in the flights " << pmc.gpuFitsComputed()
              << "; jobs " << pmc.gpuFitJobs() << ", of which computed "
              << pmc.gpuFitJobsComputed() << "; entries cleared " << pmc.gpuFitsCleared()
              << ", the whole table cleared " << pmc.gpuFitClearAlls()
              << " times (PMC_GPUFITCACHE " << pmc.gpuFitTable() << ")\n";
    // the profile of the GPU's flights (PMC_GPUPROF)
    if (pmc.gpuProfile())
      std::cout << pmc.gpuProfileReport();
  }
}

} // namespace vsettings
