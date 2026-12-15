#pragma once

// psVoxelPMCStatistics.hpp holds the statistics of the cell set (VoxelPMC),
// its counters, tallies, histograms and clocks. The model writes them as it
// runs, and callers read them through VoxelPMC::statistics(). They are
// diagnostics, except that the chemistry compares removedCells_,
// depositedCells_ and nRemoveFail before and after a call to tell whether the
// call removed a cell, grew one or failed to remove one.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace viennaps {

struct VoxelPMCStatistics {
  /// the most steps of the cascade (VoxelPMC::setCascadeN); sizes nCasAdv
  static constexpr std::uint8_t kCascadeMax = 32;

  size_t removedCells_ = 0;
  /// THE BATCHES ON THE GPU: the batches traced there, their particles, and
  /// their wall time (in tParTrace too)
  size_t nGpuBatches = 0, nGpuBatchParticles = 0;
  double tGpuBatch = 0;
  /// Their parts are the set-up of the GPU (context, modules, pipeline; once),
  /// the band's uploads (once per step, host and GPU part), the fills, and the
  /// records to events. The launches' own parts are VoxelPMCBatchGPU's.
  size_t nGpuBandUploads = 0;
  double tGpuSetup = 0, tGpuBand = 0, tGpuFills = 0, tGpuRecords = 0;
  size_t nGpuFitRead = 0, nGpuFitComputed = 0, nGpuFitCleared = 0, nGpuFitClearAll = 0;
  size_t nGpuFitJobs = 0, nGpuFitJobComputed = 0;
  // event counters, to check the balance against the continuum rates
  size_t nAdsF = 0, nAdsO = 0, nClearF = 0, nClearO = 0;
  /// clearSwept audit. sweptWantF is what the sweep ITSELF expects to clear,
  /// sum over calls of p * (number of `from` candidates in the box); sweptSiteF
  /// is the continuum target, sum of sites * (local coverage in the box). If
  /// the first matches nClearF the loop and RNG are sound; if the first differs
  /// from the second the geometry factor want/inside is not delivering
  /// sites*theta, which is what the routine claims to do.
  double sweptWantF = 0, sweptSiteF = 0;
  size_t nFarr = 0;   ///< F neutrals that reached a non-mask surface cell
  size_t nThermO = 0;   ///< O* lost to thermal desorption
  size_t nIons = 0, nIonsOnF = 0;
  size_t nBounce = 0, nBounceFail = 0, nBounceCap = 0, nEscape = 0;
  /// Re-emissions of F and O whose walk along the steepest axis of the
  /// emission normal met no gas within 8 cells (the drops of nBounceFail, or
  /// the restarts of restartAtContact), by that axis, by the axis of the face the
  /// neutral entered through, and by depth below z = 0 in bins of 50 nm (the
  /// last bin collects the rest); nEmitJump: walks that met gas only after
  /// solid cells, so the restart lies beyond them. nEmitFallback: restarts
  /// in the cell the neutral came from (restartAtContact), nEmitFallbackFail:
  /// that cell was not gas either, the neutral is dropped. Diagnostics only.
  std::array<size_t, 3> nEmitNoGasAxis{}, nEmitNoGasEntered{};
  std::array<size_t, 12> nEmitNoGasDepth{};
  size_t nEmitJump = 0, nEmitFallback = 0, nEmitFallbackFail = 0;
  std::array<size_t, 3> nEmitJumpAxis{};   ///< nEmitJump by the steepest axis
  /// re-emission origins of F and O that lie in a solid cell (diagnostic),
  /// and of those the ones placed beyond solid cells (nEmitJump)
  size_t nEmitOriginSolid = 0, nEmitOriginSolidJump = 0;
  /// restarts at the contact that replaced a restart in a solid cell, and the
  /// neutrals dropped because the contact point lay in a solid cell as well
  size_t nEmitFallbackSolid = 0, nEmitSolidFail = 0;
  /// Counters of the clear restart (VoxelPMCParameters::emitClear). Neutrals
  /// that met a cell while they overlapped one are moved out (nClearPush) or
  /// dropped when no move within two cells cleared them (nClearDrop).
  /// Emission normals that pointed into the touched face are turned to it
  /// (nClearFace). Restarts in contact with a cell are moved out
  /// (nClearRestart) or dropped (nClearRestartDrop). Diagnostics only.
  size_t nClearPush = 0, nClearDrop = 0, nClearFace = 0;
  size_t nClearRestart = 0, nClearRestartDrop = 0;
  /// re-emitted F and O counted in nEscape that met a buried cell (not
  /// exposed) instead of leaving the domain. Diagnostic only.
  size_t nNeutInside = 0;
  size_t nLaunch = 0;   ///< particles emitted, to get hits/particle
  /// Wall-clock seconds in the parts of step(), summed over the run (timing
  /// only): the whole step, the band and normal cache (prepare), the
  /// transport, the timed events (the cascade's R11, the silane mechanism),
  /// and settleDetached.
  double tStep = 0, tPrepare = 0, tTransport = 0, tTimed = 0, tSettle = 0;
  /// Of tSettle, the update of the surface lists (syncSurface) that
  /// settleDetached runs when no timed pass of the step ran it.
  double tSettleSync = 0;
  /// The thermal pass of the runs without the cascade, R11 on the exposed
  /// cells (oxideLoss) with the update of the surface lists before it.
  double tScan = 0;
  size_t nHitN = 0;     ///< neutral surface hits actually processed
  /// Particles that struck a cell already removed earlier in the same step and
  /// were carried on through the gap instead of being consumed.
  size_t nPassRemoved = 0;
  /// Cells left with no solid face neighbour and moved back onto the surface,
  /// and those for which no supported site was found within settleRadius_.
  size_t nSettled = 0;
  size_t nSettleFail = 0;
  /// Particles bounced off the mask rather than absorbed by it.
  size_t nMaskReflect = 0;
  size_t nRem0 = 0, nRemB = 0;  ///< removals on the FIRST hit vs after a reflection
  size_t nStickFail = 0;   ///< neutral hits that failed the sticking draw
  double sumCosIon = 0; size_t nCosIon = 0;   ///< angle ions see
  size_t nSideMirror = 0;                     ///< rays mirrored at a side wall
  /// Neighbours reset to Bare because a removal uncovered them. Per
  /// removed cell this is the rate at which fresh, uncovered silicon is
  /// created, and it is what the adsorption has to keep up with. A 3D
  /// removal can uncover more neighbours than a 2D one.
  size_t nBareReset = 0;
  /// The fractional ledger. atomsOwed is everything the yields asked
  /// for; removedCells*atomsPerCell is what was actually taken; the
  /// difference must be the credit still outstanding, or atoms are
  /// being lost. nRemoveFail counts the times a column had a whole
  /// cell's worth owed but nothing could be removed for it.
  double atomsOwed = 0;
  size_t nRemoveFail = 0;
  size_t remIE = 0, remSp = 0, remTh = 0;     ///< cells, by channel
  /// ion removals restricted to the hit cell's own species: hit cells taken,
  /// and further cells the yield asked for but the footprint held none of that
  /// species
  size_t nIonHitTaken = 0, nIonShort = 0;
  /// Oxide clearing has its own tally. An ion on an SiO cell uses
  /// yieldClearO, the same A_p as the mechanism's ion + SiO reaction, and
  /// removes the cell. Counted in remIE, these removals would hide the oxide
  /// channel that the level set reports separately.
  size_t remOx = 0;
  /// CASCADE counters. nCasAdv[k] counts advances OUT of step k, so
  /// nCasAdv[0] is Si -> SiF and nCasAdv[3] is SiF3 -> SiF4. In steady state
  /// all four must be equal: the cascade is a chain, so every step passes the
  /// same current, and a split between them means a step is leaking.
  size_t nCasAdv[kCascadeMax] = {0};   ///< last index is the removing arrival
  size_t nFHop = 0, nFHopStay = 0;
  /// Oxygen and the ions react on the same neighbourhood as F. Without it for
  /// the ions, F piles up on cells no ion reaches and leaves as SiF4 (on a
  /// blanket, side-only cells took 117 of 292 SiF4 events without it and 33
  /// of 205 with it). The rule is geometry agnostic and uses only the lattice
  /// distance and whether a cell touches gas.
  size_t nIonHop = 0, nIonHopStay = 0;
  size_t nSideFold = 0;   ///< hits beyond a side, refused and mirrored
  size_t nOriginFold = 0; ///< ray origins beyond a side, folded back in
  /// Re-hit pass. A re-hit that the re-hit rule calls sub-resolution (a step
  /// of the surface the particle just left) is passed through, and the
  /// particle flies on along its path. Otherwise a particle that hits the
  /// bottom of an etched hole and reflects towards the corner strikes a cell
  /// in its immediate vicinity instead of reaching the corner. It goes with
  /// the restart at the contact (emitOff_ = 0), which keeps real corners fed
  /// but on a staircase sends particles into the neighbouring step.
  size_t nRehitPass = 0, nRehitPassBlocked = 0;
  /// passes whose point beyond the step lies off the lattice across a mirrored
  /// side, in a solid cell of the mirror image. An in-lattice test alone would
  /// let them through into the material, so they are blocked (counted in
  /// nRehitPassBlocked too).
  size_t nRehitPassSideSolid = 0;
  size_t nIonAway = 0, nIonAwayEnd = 0, nIonAwayCap = 0;
  /// where F bonds and where SiF4 leaves: a TOP cell (gas directly above, the
  /// face a near-vertical ion can reach) or a SIDE-only exposed cell
  size_t nFbondTop = 0, nFbondSide = 0, nSiF4Top = 0, nSiF4Side = 0;
  size_t nOHop = 0;
  /// Spreading is limited to the line of sight of the particle, as part of
  /// the finite particle size. A candidate counts only if the straight line
  /// from where the particle met the surface to the gas just outside one of the
  /// candidate's exposed faces crosses no solid cell. Without it the spreading
  /// reaches cells behind a one-cell oxide skin, in the cavity the etch has
  /// opened there, and F hollows the wall out from behind the skin it cannot
  /// react with.
  size_t nHopHidden = 0;   ///< spreading candidates excluded as hidden
  size_t nReemitCell = 0;     ///< re-emissions placed
  size_t nSubRes = 0;         ///< re-hits refused as sub-resolution
  size_t nCornerKeep = 0;     ///< close re-hits KEPT, being a real corner
  size_t nSettleOntoBare = 0; ///< relocations that landed on bare silicon
  size_t nCasDesorb = 0;      ///< SiF4 left, taking its cell
  size_t nCasODesorb = 0;     ///< SiO -> Si, the oxide left and the Si stayed
  size_t nCasFonO = 0;        ///< F reflected off SiO
  size_t nCasIonSi = 0, nCasIonF = 0, nCasIonO = 0;   ///< ion, by identity
  /// fluorocarbon tallies
  size_t nPolyGrown = 0, nPolySputter = 0, nPolyFEtch = 0, nPolyAct = 0;
  size_t nPolyWafer = 0;   ///< carbons the ion + P + SiO2 channel consumed
  /// Which channel took each silicon: ion chemical sputtering of SiF_x,
  /// the F cascade's last step, and the ion + P + SiO2 interface reaction.
  size_t nSiIon = 0, nSiF = 0, nSiPolyWafer = 0;
  size_t nOxPassivate = 0;   ///< passivation events
  /// The quantities the rate is actually computed from: reaction events, and
  /// the atoms they took. A cell count is the same number rounded to whole
  /// cells, which at 2 SiO2 units per cell is most of the noise.
  size_t nOxEvents = 0;
  double oxAtomsRemoved = 0, polyAtomsRemoved = 0;
  size_t nIonStopped = 0, nIonThrough = 0;
  size_t nDepStick = 0;   ///< precursors consumed by the surface
  size_t nDepFail = 0;    ///< stuck, but with nowhere to put the atoms
  size_t depositedCells_ = 0;
  /// Silane CVD: R1 adsorptions, and the R1 attempts that passed the sticking
  /// draw but found the site taken, no exposed neighbour, or the neighbour
  /// taken; R2 events and the cells they grew; R3 pair desorptions and the
  /// firings whose neighbour carried no H*; H* hops made and blocked; and
  /// adsorbates moved off, or lost under, a newly grown cell.
  size_t nCvdAds = 0, nCvdSiteBusy = 0, nCvdNoMate = 0, nCvdMateBusy = 0;
  size_t nCvdGrow = 0, nCvdGrowCell = 0, nCvdH2 = 0, nCvdR3Miss = 0;
  size_t nCvdHop = 0, nCvdHopBlocked = 0, nCvdMoved = 0, nCvdLost = 0;
  /// where the ions land and where they bite, binned by lateral cell index
  std::vector<size_t> histHit, histOnF, histRem, histTh;
  /// ion response vs local surface angle: 10-degree bins of theta
  std::array<size_t, 9> angHit{}, angRem{};
  /// ion-enhanced yield by incidence angle, split by WHERE it landed:
  /// a wall cell (exposed laterally, not from above) or a floor cell
  std::array<size_t, 9> wallHit{}, floorHit{};
  /// REFLECTED ions only (bounce > 0): where they deposit ion-enhanced yield,
  /// binned laterally, and the angle they arrive at. This is the microtrench
  /// channel. An ion grazing the wall reflects down onto the foot of it and
  /// lands near 60 deg, where f_sp is close to its peak of 4.2 at 53 deg
  /// and f_ion is still unity.
  std::vector<size_t> reflRem, directRem;
  std::array<size_t, 9> reflAng{};
  /// Where a reflection is BORN, binned by the incidence angle there, split by
  /// whether the reflecting cell is a wall cell or a floor cell.
  ///
  /// This is the discretisation test. Reflection only fires above thetaRMin =
  /// 70 deg. A SMOOTH floor under an exponent-500 beam is hit at ~0 deg, so a
  /// smooth floor can produce no reflections at all; a staircase floor offers
  /// the vertical faces of its steps at ~90 deg. Reflections born on floor
  /// cells are therefore pure grid artefact, and the level set has no
  /// equivalent of them however its ion model is configured.
  std::array<size_t, 9> reflSrcFloor{}, reflSrcWall{};
  /// Wall-cell ion impacts that come out at NEAR-NORMAL incidence, split by
  /// how the impact got its normal and which face the ray entered through.
  ///
  /// A wall cell's true normal is horizontal (measured: median 90 deg tilt,
  /// 88 % of them exactly 90), so a near-vertical ion must see ~90 deg there.
  /// It sees 0-20 deg instead. VoxelInteraction::hitNormal falls back to the
  /// face normal of the entered face whenever the interface estimator has
  /// nothing cached for the cell, and a top face reads +z. The result is
  /// normal incidence and the full floor yield on a sidewall.
  size_t nWallNear = 0;        ///< wall hits at < 20 deg
  size_t nWallNearFace = 0;    ///< ... of those, the estimator had no normal
  size_t nWallNearTop = 0;     ///< ... of those, entered through the TOP face
  size_t nWallHits = 0;
  /// Where the ion clearing of O* actually lands. In 2D cascadeRadius(1.28
  /// sites) = 0.64 cells, so clearSwept sweeps a 3x3 box: spreading can only
  /// reach a wall cell from an impact right beside it. These counters separate
  /// that spill from clearing on cells the ion hit directly.
  size_t nClearOWall = 0;        ///< O* cleared ON a wall cell
  size_t nClearOWallDirect = 0;  ///< ... where the IMPACT was on a wall cell too
  size_t nClearOFloor = 0;
  /// Every way an O* can die, so the sidewall balance has to close. The
  /// coverage there demands a sink near 285/s and the counted channels (ion
  /// clearing on wall cells, under-mask removals) are two orders short.
  /// Lateral displacement between the event that triggered a removal and the
  /// cell actually taken, in cells, per channel. This is delocalisation
  /// measured rather than inferred: a reaction is local, so any nonzero mean
  /// here is material leaving from somewhere it never happened.
  std::array<size_t, 12> dxTh{}, dxIE{}, dxSp{};
  double sumDxTh = 0, sumDxIE = 0, sumDxSp = 0;
  size_t nDxTh = 0, nDxIE = 0, nDxSp = 0;
  size_t nFLostRemoved = 0;   ///< the FLUORINATED cell was itself removed
  size_t nFRemTh = 0, nFRemIE = 0, nFRemSp = 0, nFRemOther = 0;
  size_t nOLostRemoved = 0;   ///< the oxidised cell was itself removed
  size_t nOLostReset = 0;     ///< an oxidised neighbour was reset to Bare
  /// Complete O* destruction accounting. Every adsorbed O must be destroyed
  /// by exactly one of these or still be on the surface, so that the budget
  /// closes.
  size_t nClearODirect = 0;   ///< cleared by an ion that had not reflected
  size_t nClearORefl = 0;     ///< cleared by a reflected ion
  size_t nORemTh = 0;         ///< its cell removed by the THERMAL channel
  size_t nORemIE = 0;         ///< ... by ion-enhanced
  size_t nORemSp = 0;         ///< ... by sputter
  size_t nOHitOccupied = 0;   ///< an O ARRIVAL found the cell already taken
  size_t nOHitBare = 0;       ///< ... found it bare (so it could adsorb)
  std::vector<size_t> hitO_, hitF_;
  /// Per-cell ION arrivals, binned the same way, so the sidewall ion flux can
  /// be compared with the level set's R4_yieldFlux field on equal terms
  /// instead of through the loose lat&&!up wall classifier.
  std::vector<size_t> hitIon_;
  /// Yield-WEIGHTED ion flux per cell, sum of yieldEnhanced(E, cosT). This is
  /// the quantity the level set stores as R4_yieldFlux; a raw hit count is not
  /// comparable to it, because a grazing ray genuinely does strike a vertical
  /// wall but must deposit almost no yield there.
  std::vector<double> hitIonY_;
  /// |n_z| of the normal the impact actually used, accumulated per cell. On a
  /// VERTICAL wall this must be ~0 (horizontal normal, grazing hit, no yield);
  /// ~1 says the impact saw an upward-facing surface there. Distinguishes a
  /// wrong normal from hits landing on genuine ledges in the flared region.
  std::vector<double> hitIonNz_;
  /// ARRIVAL ANGLE, per cell: sum of cos(theta) between the ion's direction and
  /// the local surface normal, and of cos^2, so both the mean and the spread of
  /// the incidence distribution can be reported ALONG the wall and ALONG the
  /// floor rather than as one aggregate. Also the sputter yield, whose angular
  /// law (the B term) differs sharply from the enhanced yield's. The ratio of
  /// the two is an angle diagnostic the level set can match, since it exports
  /// R5_yieldFlux and R4_yieldFlux at every point.
  std::vector<double> hitIonCos_, hitIonCos2_, hitIonYsp_;
  /// A few near-normal wall hits written out in full (the 3x3 occupancy, the
  /// estimator's normal and the entered face), so that the configuration can
  /// be read directly.
  std::string wallTrace;
  int wallTraceLeft = 14;
  std::array<size_t, 12> bounceHist{};   ///< reflections per ion
  double reflY = 0, directY = 0;
  std::array<double, 9> wallY{}, floorY{};
  size_t nCarried = 0;       ///< flights carried into the next step
  size_t nCarryResumed = 0;  ///< ... resumed in the next step's batch
  size_t nCarryFinished = 0; ///< ... resumed by finishFlights()
  size_t nCarryLeft = 0;     ///< ... not resumed in their step (moved on)
  size_t carryPeak = 0;      ///< the most flights carried out of one step
  size_t nParEvents = 0;     ///< events applied after a parallel batch
  size_t nParRejected = 0;   ///< neutral events the cell no longer allowed
  size_t nParGone = 0;       ///< of those, on a cell removed in the meantime
  size_t nParBatches = 0;    ///< parallel batches traced
  double tParTrace = 0, tParApply = 0;   ///< seconds in the two phases
  /// normals computed on first read in the parallel phase: seconds summed
  /// over the threads, and their share of the phase's wall time
  double tParLazyThreads = 0, tParLazyWall = 0;
  /// the threads' busy time in the batches, each thread from its first
  /// particle to the end of its last, and the batches' wall time times their
  /// threads. The difference is the time threads wait for the others.
  double tParBusy = 0, tParThreadWall = 0;
  size_t nMechNeutralReact = 0, nMechNeutralReflect = 0, nMechNoSolid = 0;
  size_t nMechThermal = 0;      ///< events of the thermal steps (mechThermal)
  size_t nMechIonEvents = 0, nMechRemovedCells = 0, nMechDeposits = 0;
  size_t nMechHandedDown = 0, nMechLostAdsorbate = 0, nMechOverflow = 0;
  size_t nMechMixed = 0;   ///< uncovered cells mixed with their surroundings
  size_t nMechEmitted = 0;      ///< products launched (mEmit_)
  size_t nMechEmitLost = 0;     ///< products that met no surface
  size_t nMechEmitNoStart = 0;  ///< products with no gas cell to start in
  std::vector<size_t> nMechRx_;       ///< events of each step
};

} // namespace viennaps
