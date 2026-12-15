#pragma once

// The cell set's batches on the GPU (psVoxelPMC with PMC_GPU=1): the parameter
// block and the records that the host side (psVoxelPMCGPU.hpp) and the GPU
// programs (gpu/models/VoxelPMC.cuh) share. ONE definition, included by both,
// so the two sides cannot drift apart.

namespace viennaps {

// ---- Batches with the CPU's rule (ViennaRay GeneralPipelineCellSet.cu,
// raygTraceCellSet.hpp). The GPU reads the cell set as it stands at the start
// of a batch and records what each particle does, as the CPU threads do in
// recording mode (parRun in psVoxelPMCTransport.hpp). The host turns the
// records into its events and applies them with parApply. The records come in
// any order, and the host orders them by particle.

/// What a record commits when the host applies it.
enum VoxelPMCBatchKindGPU : int {
  pmcbSimple = 0,       ///< single species: the particle takes its atoms (kSimple)
  pmcbSimpleRemove = 1, ///< single species with simpleStick < 0: the cell goes (kSimpleRemove)
  pmcbDeposit = 2,      ///< conformal deposition: the film grows (kDeposit)
  pmcbCvd = 3,          ///< silane: SiH3* on the site, H* on the mate (kCvd)
  /// a flight carried into the next step (PMC_CARRY): point and dir its last
  /// re-emission, site the cell it left, bounce its decisions so far
  pmcbCarry = 4,
  /// the mechanism mode: a neutral's step r drawn with probability
  /// pRec on the reaction site `site` (kMech; mFire on the host)
  pmcbMech = 5,
  /// the mechanism mode: an ion's impact with its energy E and the
  /// cosine cosT of its incidence on the averaged normal (kMech with ion;
  /// mIonHit on the host); bounce numbers the impacts of one ion
  pmcbIon = 6
};

/// One step of the mechanism that consumes the traced gas (mNeutralHit and
/// mCovPart): its rate constant, by material where the file lists one, and
/// its coverage and free-site factors.
struct VoxelPMCMechStepGPU {
  static constexpr int kMaxMat = 8, kMaxCov = 4;
  int r = -1;     ///< the step's index in the mechanism's reactions
  float k = 0.f;  ///< the constant where no material's own is given
  int nMat = 0;
  int matId[kMaxMat] = {0, 0, 0, 0, 0, 0, 0, 0};
  float matK[kMaxMat] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int nCov = 0;
  int covIdx[kMaxCov] = {0, 0, 0, 0}; ///< the coverage, its exponent below
  int covExp[kMaxCov] = {0, 0, 0, 0};
  int freeExp = 0;
};

struct VoxelPMCBatchEventGPU {
  unsigned long long particle = 0;  ///< its index in the batch
  int kind = 0;                     ///< VoxelPMCBatchKindGPU
  int cell = -1;                    ///< the cell hit, its cell id
  int part = -1;                    ///< where the GPU holds it: its part
  int prim = -1;                    ///< and its primitive there
  int face = -1;                    ///< entered face, axis * 2 + (sign > 0);
                                    ///< -1: the origin lay in the cell
  int bounce = 0;                   ///< reflections before the hit
  float t = 0.f;                    ///< distance from the segment's origin
  float point[3] = {0.f, 0.f, 0.f}; ///< the centre at contact
  float dir[3] = {0.f, 0.f, 0.f};   ///< the direction at the hit
  /// the deposition modes: the reaction site (hopSite), and the
  /// growth site by coordination (deposition, `picked` where one was found) or
  /// the cell for the hydrogen (silane), lattice coordinates as the CPU's
  int site[3] = {0, 0, 0};
  int mate[3] = {0, 0, 0};
  int picked = 0;
  /// the mechanism mode (pmcbMech): the step and the probability it was drawn
  /// with (ParEvent::r, pRec)
  int r = -1;
  float pRec = 0.f;
  /// an ion's impact (pmcbIon): its energy and incidence cosine
  float E = 0.f;
  float cosT = 0.f;
};

struct VoxelPMCBatchParamsGPU {
  static constexpr int numCounters = 59;
  const unsigned char *cellMask = nullptr; ///< 1 for a mask cell, per cell id
  /// single species: consumed with simpleStick and then, unless on the mask,
  /// taking atoms with simpleReactP (kSimple); with simpleStick < 0 the
  /// removal rule, the cell taken with simpleRemoveP (kSimpleRemove); otherwise
  /// the particle reflects
  float simpleStick = 1.f;
  float simpleReactP = 1.f;
  float simpleRemoveP = 0.f;
  // the flight (neutralPath and reemitFrom in psVoxelPMCTransport.hpp)
  int sameFacetCells = 2;   ///< the re-hit rule: Chebyshev range of a re-hit
  float cosSameFacet = 0.f; ///< and the cosine of the angle within one facet
  int reflectRadius = 3;    ///< the plane fit of the re-hit rule
  int emitR = 1;            ///< the emission normal's interface average
  float emitOff = 0.f;      ///< the restart, cells beyond the contact
  int normR = 3;            ///< the radius of the estimator's cached normals
  unsigned int maxBounce = 1000000; ///< decisions per particle at most
  // the plane fit's settings (VoxelInteraction, csLatticeNormals.hpp)
  int fitSegment = 1;
  int fitSeedRadius = 2;
  double fitSegmentTol = 1.5;
  int fitCurvatureCap = 1;
  double fitCurvAlpha = 0.18;
  int fitMinRadius = 2;
  VoxelPMCBatchEventGPU *events = nullptr;
  unsigned int *eventCount = nullptr;
  unsigned int eventCapacity = 0;
  unsigned long long *counters = nullptr; ///< numCounters entries
  // the deposition modes (neutralPath in psVoxelPMCTransport.hpp)
  int mode = 0;               ///< 0 a single species, 1 conformal deposition, 2 silane,
                              ///< 3 the mechanism mode
  float depositP = 1.f;       ///< deposition: sticking per hit (depP_)
  int depCoordPlace = 0;      ///< the growth site picked by coordination
  float cvdRelaxSphere = 4.f; ///< the growth site within this distance in cells
  int hopR = 2;               ///< the reaction site's box (fHopR_)
  float hopW[3] = {0.30f, 0.20f, 0.15f}; ///< its weights by distance (hopW_)
  float cvdStick = 0.f;               ///< silane: sticking per hit (cvdStick_)
  const unsigned char *cellBare = nullptr; ///< silane: 1 where a cell is Bare, per cell id
  /// FLIGHTS CARRIED OVER STEPS (PMC_CARRY, carryK_): a flight re-emitted at
  /// its carrySegments-th decision in the launch is recorded (pmcbCarry) and
  /// ends there; 0: every flight ends in its launch
  unsigned int carrySegments = 0;
  /// In the mechanism mode (mode 3) the GPU reads the steps of the gas traced,
  /// the coverage species and the sites per cell face (mNC_, mC_), the
  /// coverage counts per cell id (a byte per species, four to a word,
  /// mechWords words per cell, species i in bits 8 (i % 4) of the cell's word
  /// i / 4) and the material per cell id, as the host holds them at the
  /// launch.
  const VoxelPMCMechStepGPU *mechStep = nullptr;
  int mechSteps = 0;
  int mechNC = 0;
  int mechC = 1;
  const unsigned int *cellCounts = nullptr;
  const int *cellMaterial = nullptr;
  /// The parameters of the ions of the mechanism mode (the ion path of
  /// step()) are the energy drawn at the source (mean, standard deviation),
  /// the lowest threshold a reflected ion must keep (minEth), the reflection's
  /// angles in radians (thetaRMin, thetaRMax, the cone's minAngle, the energy
  /// law's inflectAngle) and exponent n_l, the radius of the averaged normal
  /// (ionNormR_) and the pass-throughs of an ion moving away (ionAwayCap_).
  float ionMeanEnergy = 0.f;
  float ionSigmaEnergy = 0.f;
  float ionMinEth = 0.f;
  float ionTMin = 0.f;
  float ionTMax = 0.f;
  float ionMinAngle = 0.f;
  float ionInflect = 0.f;
  float ionNl = 10.f;
  int ionNormR = 7;
  int ionAwayCap = 64;
  /// The table of the re-hit rule's plane fits (PMC_GPUFITCACHE) holds per
  /// cell id a state (0 none, 1 held, 2 being written) and the fit's normal at
  /// reflectRadius on the fills as they stand (four floats, the fourth
  /// unused). Before the next launch the host clears the entries within the
  /// fit's reach of every cell whose solid bit a write turned. With the jobs
  /// on (PMC_GPUFITCACHE 2) it also adds a job per cleared exposed cell to the
  /// next launch of neutrals (a start of mode 5, the cell in prev), which
  /// fills its entry while the flights fly. Null pointers mean no table.
  unsigned int *fitState = nullptr;
  float *fitNormal = nullptr;
  /// The clear restart (VoxelPMCParameters::emitClear, on by default) is on
  /// (1) or off (0). A restart within clearCheck cells beyond the radius of a
  /// cell is in contact, a neutral moved out keeps clearPush cells, and the
  /// move is searched over at most clearCells cells (clearCheck_, clearPush_
  /// and clearCells_ in psVoxelPMC.hpp).
  int emitClear = 1;
  float clearCheck = 1e-4f;
  float clearPush = 1e-3f;
  float clearCells = 2.f;
  /// In the mechanism mode cellCounts holds ceil(mechNC / 4) words of coverage
  /// counts per cell id, so that any number of coverage species fits.
  int mechWords = 1;
};

/// The GPU's counters of the batches.
enum VoxelPMCBatchCounterGPU : int {
  pmcbHits = 0,         ///< hits a decision was made on (nHitN)
  pmcbMaskHits,         ///< consumed on the mask, nothing taken
  pmcbOverflow,         ///< records beyond the buffer, lost
  pmcbBounces,          ///< re-emissions tried (nBounce)
  pmcbBounceFail,       ///< re-emissions that could not be placed (nBounceFail)
  pmcbInside,           ///< a re-emitted particle met a buried cell (nNeutInside)
  pmcbEscape,           ///< re-emitted or in the re-hit pass, left the domain or,
                        ///< in the pass, met a buried cell (nEscape with pmcbInside)
  pmcbSubRes,           ///< re-hits refused as sub-resolution (nSubRes)
  pmcbCornerKeep,       ///< close re-hits kept as a corner (nCornerKeep)
  pmcbRehitPass,        ///< steps of the re-hit pass traced (nRehitPass)
  pmcbRehitBlocked,     ///< re-hit passes blocked by a thick step (nRehitPassBlocked)
  pmcbEmitFallback,     ///< no gas along the normal: restarted at the contact
  pmcbEmitFallbackFail, ///< ... and the contact held material: ended
  pmcbEmitOriginSolid,  ///< the restart lay in solid: moved to the contact
  pmcbEmitSolidFail,    ///< ... and the contact held material: ended
  pmcbReemitCell,       ///< re-emissions placed along the normal (nReemitCell)
  // the CPU's diagnostics of the emission (reemitFrom): walks that met gas only
  // beyond solid cells by the steepest axis (nEmitJumpAxis), walks that met no
  // gas by the steepest axis, by the entered face and by depth in bins of
  // 50 nm (nEmitNoGasAxis, nEmitNoGasEntered, nEmitNoGasDepth), restarts in
  // solid after such a jump (nEmitOriginSolidJump)
  pmcbEmitJumpAxis0,
  pmcbEmitNoGasAxis0 = pmcbEmitJumpAxis0 + 3,
  pmcbEmitNoGasEntered0 = pmcbEmitNoGasAxis0 + 3,
  pmcbEmitNoGasDepth0 = pmcbEmitNoGasEntered0 + 3,
  pmcbEmitOriginSolidJump = pmcbEmitNoGasDepth0 + 12,
  // the traversal's sides (ReflectiveSides::Counts), written by ViennaRay's
  // GeneralPipelineCellSet.cu: side mirrors, hits beyond a side refused and
  // mirrored, origins folded in (nSideMirror, nSideFold, nOriginFold)
  pmcbSideMirrors,
  pmcbSideFolds,
  pmcbOriginFolds,
  pmcbHopHidden, ///< reaction-site candidates out of sight (nHopHidden)
  // silane (cvd_ branch of neutralPath): reflected off the mask, the site not
  // bare, no neighbour for the hydrogen, the neighbour not bare
  pmcbMaskReflect,
  pmcbCvdSiteBusy,
  pmcbCvdNoMate,
  pmcbCvdMateBusy,
  pmcbMechReflect, ///< the mechanism mode: no step drawn, the neutral reflects
  // the ions: impacts moving away from the averaged surface, passed
  // through (nIonAway), those beyond the cap (nIonAwayCap), passes that met no
  // exposed cell (nIonAwayEnd)
  pmcbIonAway,
  pmcbIonAwayCap,
  pmcbIonAwayEnd,
  pmcbStartLost, ///< a drain's particle whose first segment met no exposed cell (nMechEmitLost)
  // the plane fits of the re-hit rule (PMC_GPUFITCACHE): read from the table,
  // computed in the flights, computed by the jobs that fill the table
  pmcbFitRead,
  pmcbFitComputed,
  pmcbFitJob,
  // the clear restart (emitClear): neutrals that met a cell while they
  // overlapped one, moved out and dropped; emission normals turned to the
  // touched face; restarts in contact moved out and dropped (nClearPush,
  // nClearDrop, nClearFace, nClearRestart, nClearRestartDrop)
  pmcbClearPush,
  pmcbClearDrop,
  pmcbClearFace,
  pmcbClearRestart,
  pmcbClearRestartDrop,
  pmcbCounterEnd
};
static_assert(pmcbCounterEnd == VoxelPMCBatchParamsGPU::numCounters,
              "numCounters is the number of counters");

/// The parts of the collision program in a profile of the flights (PMC_GPUPROF;
/// ViennaRay CellSetProfile::model, PerRayData::cellProf): the exposure test of
/// a hit, the plane fits of the re-hit rule (with an ion's averaged normal),
/// the re-emission, the hit's normal of a deposition, silane or mechanism
/// decision, the reaction site, the growth site, the neighbour for the
/// hydrogen, the records.
enum VoxelPMCProfilePartGPU : int {
  pmcbProfExposure = 0,
  pmcbProfFits,
  pmcbProfEmission,
  pmcbProfHitNormal,
  pmcbProfSite,
  pmcbProfGrowth,
  pmcbProfMate,
  pmcbProfRecord
};
inline const char *pmcbProfileName(int k) {
  static const char *names[8] = {"exposure", "re-hit fits", "re-emission", "hit normal",
                                 "reaction site", "growth site", "H* neighbour", "records"};
  return k >= 0 && k < 8 ? names[k] : "?";
}

} // namespace viennaps
