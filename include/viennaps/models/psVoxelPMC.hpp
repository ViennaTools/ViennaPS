#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <tuple>

#include <csBinaryCells.hpp>
#include <csCellSurface.hpp>
#include <csVoxelInteraction.hpp>
#include <rayParticleLaunch.hpp>
#include <rayReflection.hpp>
#include <rayTraceCell.hpp>
#include <materials/psMaterialMap.hpp>
#ifdef VIENNACORE_COMPILE_GPU
#include "psVoxelPMCGPU.hpp"
#endif
#include "psVoxelPMCParameters.hpp"
#include "psVoxelPMCStatistics.hpp"
#include <memory>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <cmath>
#include <limits>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace viennaps {

using namespace viennacore;

/// A BINARY-cell particle Monte Carlo, beside the filling-fraction arm.
///
/// A particle hits a cell and reacts there or reflects. Detached cells are
/// SETTLED back onto the surface (settleOrphan per removal, settleDetached
/// per step) with their state, so nothing is deleted.
///
/// The two arms share transport. Both trace with viennaray::TraceCell, with
/// the same traversal, the same BVH and the same source law, so a comparison
/// between them isolates the REPRESENTATION and nothing else.
///
/// What differs is everything downstream of a hit.
///
///   filling fraction        f in [0,1] per cell; rays deposit a flux field;
///                           coverages solve from that field; a velocity moves
///                           the fill; overflow redistributes.
///
///   this class             f in {0,1}; each ray fires ONE event at the cell it
///                           hits; the cell's own state carries the chemistry;
///                           a cell either survives or turns to gas.
///
/// So there is no flux field, no coverage solve, no velocity, and no advance.
/// The whole redistribution and anchoring machinery exists to move a
/// fractional interface and has nothing to move here.
///
/// THE STATE IS THE CELL. A surface cell carries its own chemical state (the
/// halogen count or the oxide of the cascade, the surface species of the
/// fluorocarbon chemistry, or the adsorbates of silane or of a mechanism). A
/// coverage is never stored as a field. It is recovered by counting over the
/// surface cells when a diagnostic needs it.
///
/// TWO CONVERSIONS carry the continuum model onto discrete cells:
///
///   a yield is in ATOMS, a cell holds rho*dx^3 of them, so an ion removes
///       n = Y / (rho*dx^3)   cells,
///   an expected COUNT which may exceed one (remove floor(n), plus one more
///   with the remainder). Keeping n < 1 wants dx > (Ymax/rho)^(1/3).
///
///   a thermal step is driven by TIME: the oxide's loss R11, the silane steps
///   R2 and R3 and the thermal steps of a mechanism fire on the exposed cells
///   with a probability set by their rate and the time step. The spontaneous
///   etch of the cascade is a chain of arrivals instead, in which a silicon
///   cell takes the halogens one step at a time (cascadeP_) and leaves as
///   SiF4 with the last.
///
/// Events do not commute: if one particle removes a cell, a later particle
/// should fly through the hole. The transport therefore traces a species in
/// parallel batches, records the events per particle and applies them
/// serially afterwards (see PARALLEL TRANSPORT below).
template <class NumericType, int D>
class VoxelPMC : protected VoxelPMCStatistics {
public:
  /// 0-2 are the SF6/O2 states. 4-10 are Table I's surface species: P* on a
  /// polymer cell, and the wafer's own chain on a SiO2 or Si cell. Bare is
  /// SiO2_s / Si_s, a site with nothing on it. 11 and 12 are the silane CVD
  /// adsorbates (setCVD).
  enum State : std::uint8_t {
    Bare = 0, Fluorinated = 1, Oxidised = 2,
    Passivated = 4,      ///< reduced fluorocarbon model, kept for comparison
    Activated = 5,       ///< P*, a polymer site a low-energy ion activated
    SiF2CO2 = 6,         ///< SiF2CO2_s, from CF2 on SiO2_s
    SiFCO2 = 7,          ///< SiFCO2_s,  from CF  on SiO2_s
    SiF1 = 8, SiF2 = 9, SiF3 = 10,
    Silyl = 11,          ///< SiH3*
    Hydrogenated = 12    ///< H*
  };


  /// The settings of the model in one struct (psVoxelPMCParameters.hpp);
  /// the constructor applies them.
  using Parameters = VoxelPMCParameters<NumericType>;
  using Chemistry = typename Parameters::Chemistry;
  /// the fluorocarbon mechanism's constants (Parameters::Fluorocarbon)
  using FCParameters = typename Parameters::FluorocarbonType;
  /// The statistics of the run, read only (psVoxelPMCStatistics.hpp)
  using Statistics = VoxelPMCStatistics;
  const Statistics &statistics() const { return *this; }

private:
  const viennacs::LatticeMap<NumericType, D> *lattice_;
  std::vector<NumericType> *fill_; ///< kept binary: 0 or 1
  std::vector<int> *material_;
  std::vector<std::uint8_t> state_;
  viennacs::VoxelInteraction<NumericType, D> interaction_;
  /// the binary field of the cells (solid, exposed, neighbours), and the
  /// surface followed from step to step (exposed list, column table,
  /// attachment), both in ViennaCS
  viennacs::BinaryCells<NumericType, D> cells_;
  viennacs::CellSurface<NumericType, D> surface_;
  Parameters p_;
  std::mt19937_64 rng_{1};
  /// viennaray's reflection helpers take a concrete viennacore::RNG, so the
  /// PMC carries one purely to call them. Seeded from the same seed as rng_
  /// in setSeed, so a run is still reproducible from one number.
  RNG reflRng_{1};
  /// Super-particles on the ION channel: trace `ionWeight_` times as many
  /// ions, each carrying 1/ionWeight_ of the yield. The mean is unchanged and
  /// the removal noise falls as 1/sqrt(ionWeight_), provided the accounting is
  /// fractional. Otherwise the variance sits in the integer count of cells
  /// removed and no amount of slicing touches it. Ions are a few per cent of
  /// the particle budget, so this is nearly free.
  ///
  /// IT IS NOT PURELY VARIANCE REDUCTION AT LOW WEIGHT, so the default is not
  /// free to choose. One ion event asks for Y ~ 42 atoms, which at weight 4 is
  /// a clump far larger than the local F* population; clearing it in one go
  /// leaves the next ions arriving on bare cells that can only sputter, and
  /// ion-enhanced removal collapses. Measured on a 20 nm trench, PMC floor
  /// advance / level set, three seeds at 16 and 32:
  ///     weight   1      2      4      8      16            32
  ///     ratio    0.542  0.761  0.810  0.860  0.927+-0.014  0.913+-0.004
  /// so weight 4 is under-resolved by ~12 %, and the answer is converged from
  /// about 16 (16 and 32 agree within their error bars). Floor roughness falls
  /// with it too, sd 1.29 -> 0.47 nm, which is where most of the surface
  /// roughness that looked like a method property actually came from.
  /// The default is 48 because each channel removes only its own species, so
  /// a traced ion must carry at most one cell, the one it hit. Y_ie ~ 42 at
  /// 100 eV amounts to 0.9 cell at 48. At 16 the yield of an ion amounts to
  /// 2.6 fluorinated cells, and for 29 % of that the footprint holds none
  /// (trench -21 % at 16, -9.5 % at 48). Raise it for higher ion energies.
  NumericType ionWeight_ = 48;
  /// Search distance for the normal fit, in cells. MCFPM uses 4*dx.
  ///
  /// Set from the sputtering-only benchmark (ions on bare silicon, no
  /// fluorine, no oxygen, no ion-enhanced channel), where the incidence
  /// angle is the only ingredient and f_sp = (1 + 9.3 sin^2 t) cos t peaks
  /// about 4x near 53 deg. On a W=40 nm trench etched 8 nm the profile
  /// against the level set is:
  ///
  ///   radius 2      floor sits high, the central mound rides above
  ///   radius 3      tracks the contour across the floor and both corners
  ///   radius 4      as good at the corners, looser in the middle
  ///   radius 8, 12  corner troughs to -18/-19 nm against the level set's -12
  ///
  /// A WIDE stencil averages the corner's real curvature away, so cells at
  /// the wall foot report a tilt closer to the wall than they have, pushing
  /// theta into the range where f_sp is amplified. The answer is flat over
  /// 2--4 and degrades sharply beyond, so the exact value does not matter
  /// much inside that band; 3 is also where the estimator itself is most
  /// accurate against voxelised planes (2.5 deg, against 3.1 at R = 2).
  static constexpr int fitRadius_ = 3;
  /// Stencil, in cells, of the plane fits whose normals the re-hit rule
  /// compares (see SUB-RESOLUTION RE-HIT), and of the fit the GPU band
  /// carries; the same value as fitRadius_.
  static constexpr int reflectRadius_ = 3;
  bool freeze_ = false;   ///< adsorb and desorb, but never remove or add material
  static constexpr bool sideReflect_ = true;  ///< mirror rays at the lateral walls
  bool slice2D_ = (D == 2);  ///< 2D counted per dx of trench, see depth()
  /// Radius, in cells, over which the ion's incidence normal is averaged.
  /// The ion's incidence angle comes from the normal averaged over this many
  /// cells (ionFitNormal, cached). At high O the floor stays rough at the
  /// scale of single cells, and the per-cell normal sends a share of ions in
  /// at more than 60 deg, where yields fall and ions reflect, while the level
  /// set's yield laws refer to the macroscopic angle. Averaging over 6 cells
  /// moved the corner deficit at O 800 from -7.1 to -5.0 % and left O 100
  /// unchanged.
  static constexpr int ionNormR_ = 7;
  std::vector<std::uint8_t> nF_, nO_;
  /// In the cascade, each cell carries a chemical identity instead of a
  /// coverage flag.
  ///
  /// nF_[id] is how many fluorine are bonded to this cell's silicon:
  ///     0 = Si      1 = SiF     2 = SiF2     3 = SiF3     4 = SiF4
  /// and Oxidised is SiO. A cell is ONE silicon atom, so the four F that
  /// 4F* + Si -> SiF4 needs are four arrivals at the SAME cell, and SiF4
  /// leaves as a molecule. Nothing is ever taken back off: no step is
  /// reduced, no coverage is cleared, an ion takes the whole cell.
  ///
  /// This replaces theta entirely. There is no nu, no per-cell site budget
  /// and no sub-cell occupancy. The flag model cannot express this chemistry,
  /// because one site per cell cannot hold both an O and the four F that a
  /// removal costs.
  ///
  /// dx IS PINNED. The stoichiometry is four F per ATOM, so a cell must be
  /// one atom: rho times the cell volume is 1, i.e. dx = rho^(-1/3) = 0.2711
  /// nm in 3D and in the 2D slice (slice2D), and dx = rho^(-1/2) = 0.141139
  /// nm for a 2D run counted per nm of depth, at rho = 50.2/nm^3. A cell
  /// holding two atoms would still leave on four F and etch twice too fast.
  bool cascade_ = true;
  /// some cell was set oxidised at some time (the per-step search for one is
  /// skipped until then)
  bool oxidisedSeen_ = false;
  std::uint64_t seed_ = 0;      ///< the seed of setSeed, for the timed passes
  std::uint64_t timedPass_ = 0; ///< timed passes so far (oxideLoss)
  /// Steps are 0..cascadeTop_; an F arriving on cascadeTop_ removes the cell.
  /// n = cascadeTop_+1 steps. Each silicon atom takes four fluorine, so a cell
  /// holding rho*dx^D atoms needs n = 4*rho*dx^D of them. That is the whole
  /// reason the step count is not fixed at 4. It is 4 only where a cell is one
  /// atom.
  ///
  /// Holding n proportional to the atom count keeps BOTH invariants while dx
  /// moves: the blanket rate (sum(1/p_i) = rho*dx^D * 29.714) and the
  /// effective sticking (sum p_i*theta_i = n/sum(1/p_i) = 0.13462, constant).
  /// Rescaling only the last step would hold the rate but let the sticking
  /// swing 4x, and trapping depends on sticking, so that test would measure
  /// the wrong thing.
  std::uint8_t cascadeTop_ = 3;
  /// Per-step probabilities: p[0] F on Si, p[1] on SiF, p[2] on SiF2, and
  /// p[3] on SiF3, which leaves as SiF4 and takes the cell with it. An F that
  /// does not react reflects, so each p is both the sticking and the reaction
  /// probability. This is the mechanism format's "stickingAppliedIn":
  /// "rateLawAndReflection" convention, with the same four reactions the
  /// level set reads from the mechanism file.
  ///
  /// ONLY THE HARMONIC SUM IS PINNED. Steady state over the chain gives
  ///     R = a / sum(1/p_i),   a = arrivals per cell per second
  /// so the blanket is v = Gamma / (rho * sum(1/p_i)). The site density
  /// cancels, which is why this is dx-free and a real chemistry rather than a
  /// lattice artefact. Matching k_sigma's blanket, v = k_sigma*theta_F*sigma0/rho
  /// = 12.0671 nm/s, needs sum(1/p_i) = Gamma/(rho*v) = 29.714. All four
  /// steps take the same probability, p_i = 4/29.714 = 0.134615, so that the
  /// sticking in the transport is a single number, as in the level set.
  NumericType cascadeP_[kCascadeMax] = {0.134615, 0.134615, 0.134615, 0.134615};
  /// Ion-enhanced yield by halogen count, for Cl2 after Tsuda et al., J. Vac.
  /// Sci. Technol. B 32, 031212 (2014), Sec. II A 3. On SiCl_x the yield is
  /// (x/4) Y_SiCl4, Y_SiCl4 that of the chlorine-saturated surface.
  /// ieStepFull_ > 0 scales the cascade's ion-enhanced yield by the hit cell's
  /// halogen count over ieStepFull_ (4 for Si -> SiCl4), capped at 1; 0 keeps
  /// the full yield on every halogenated cell, as the SF6/O2 model has it.
  NumericType ieStepFull_ = 0;
  /// Angular laws of the ion yields, for Cl2 after Tsuda et al. 2014, whose
  /// yields are those of the Sawin group. 0 (default): the SF6/O2 model's,
  /// ion-enhanced 1 up to 60 deg and then linear to 0 at 90 deg, sputtering
  /// (1 + B_sp sin^2) cos. ieAngLaw_ = 1: Guo and Sawin, J. Vac. Sci. Technol. A
  /// 27, 1326 (2009), Table II, ion-induced etching: 1 below 25 deg, then
  /// (90 - t)/65 - (t - 25)(t - 90)/5000 with t in degrees. spAngLaw_ = 1: Guo,
  /// Bai and Sawin, J. Vac. Sci. Technol. A 27, 388 (2009), Eq. (8), physical
  /// sputtering: -81.70 c^5 + 224.03 c^4 - 208.19 c^3 + 67.569 c^2 - 0.711 c
  /// - 0.0242 with c = cos(theta) (0.974 at normal incidence, about 2 near 65 deg).
  int ieAngLaw_ = 0, spAngLaw_ = 0;
  /// SIMPLE FLUX ETCH (the cascade off). One particle, one cell, one decision:
  /// an F that hits a silicon cell either removes it or reflects. No state, no
  /// coverage, no conversion between species. The probability follows from
  /// the steady state of the same two reactions:
  ///
  ///   theta = fluxF*s0 / (fluxF*s0 + 4*k_sigma)      (= 0.808)
  ///   atoms removed per arriving F = s0*(1-theta)/4  (= 0.0336)
  ///   p(remove the cell hit) = that / (rho*dx^D)     (= 6.7e-4 at dx = 1)
  NumericType simpleStick_ = -1;   ///< >=0 decouples sticking from removal
  NumericType simpleAtoms_ = 1;    ///< solid atoms one consumed particle takes
  NumericType simpleReactP_ = 1;   ///< P(remove | consumed), which scales the rate
  /// GPU (setUseGPU, PMC_GPU in voxelCompare): the batches the GPU supports
  /// (gpuBatchReady) are traced there
  /// with the CPU's batch rule (gpuBatchRun, psVoxelPMCGPU.hpp, gpu/models/
  /// VoxelPMC.cuh) and their records applied here with parApply; every other
  /// batch is traced on the CPU threads.
  bool useGPU_ = false;
  bool gpuProfile_ = false; ///< PMC_GPUPROF: the profile of the GPU's flights
  /// PMC_GPUSTRIP: the mirror strip of the GPU's traversal (ViennaRay
  /// TraceCellSet::setMirrorStrip): the box's height over its width above
  /// which a lateral axis gets mirror images as instances (0: none), and the
  /// most images on either side
  double gpuStripRatio_ = 4.0;
  int gpuStripCap_ = 64;
  /// PMC_GPUDRAINMIN: the fewest particles of a drain's group (one gas) that
  /// go to the GPU; smaller groups stay on the CPU threads
  long long gpuDrainMin_ = 64;
  std::uint8_t deliverState_ = 0; ///< the state the species being delivered adsorbs as
  /// silane on the GPU: the cells whose state changed since the
  /// last batch (cvdSet, addCellAt), whose Bare flags go to the GPU with the
  /// next batch
  bool gpuTrackStates_ = false;
  std::vector<unsigned> gpuStateDirty_;
  size_t gpuBareCells_ = 0;
#ifdef VIENNACORE_COMPILE_GPU
  std::unique_ptr<VoxelPMCBatchGPU<NumericType, D>> gpuBatch_;
  size_t gpuReported_ = 0; ///< the interaction's reported writes the GPU has taken
  size_t gpuMaskCells_ = 0; ///< the cells the GPU's mask was made for
  std::vector<VoxelPMCBatchEventGPU> gpuBatchEvents_;
  std::array<unsigned long long, VoxelPMCBatchParamsGPU::numCounters> gpuBatchCtr_{};
  std::vector<viennaray::gpu::CellSetStart> gpuStarts_; ///< carried flights' starts
  size_t gpuMechCells_ = 0; ///< the cells the GPU's counts and materials were made for
  int gpuMechGas_ = -2;     ///< the gas whose steps the GPU holds
  /// the warning that the GPU is on but every batch runs on the CPU threads
  /// (gpuFallbackReason) printed once
  bool gpuFallbackNoted_ = false;
#endif
  /// the mechanism mode on the GPU: the cells whose coverage counts
  /// or material changed since the GPU's last batch (mNote)
  bool gpuTrackMech_ = false;
  std::vector<unsigned int> gpuMechDirty_;
  /// The table of the re-hit rule's plane fits on the GPU (PMC_GPUFITCACHE).
  /// The members hold whether it is on; the cells whose entries the writes of
  /// the fills since the GPU's last batch reach (each listed once, by its
  /// mark), or all of them; the lattice site of each cell id; the fit's
  /// settings the entries hold; the fits read from the table and computed on
  /// the GPU, the entries cleared and the times the whole table was cleared
  bool gpuFitTable_ = true;
  bool gpuFitJobsOn_ = false; ///< the jobs that fill the cleared entries (PMC_GPUFITCACHE 2; default 1)
  bool gpuFitAll_ = true;
  std::vector<unsigned int> gpuFitDirty_;
  std::vector<unsigned int> gpuFitMark_;
  unsigned int gpuFitEpoch_ = 1;
  std::vector<size_t> gpuFitSite_;
  std::vector<unsigned char> gpuFitSolid_; ///< each cell's solid bit the table was cleared for
  std::array<double, 7> gpuFitKey_{};
  /// the jobs that fill the table: the exposed cells whose entries were
  /// cleared, for the next batch of neutrals (each listed once)
  std::vector<unsigned int> gpuFitJobs_;
  std::vector<unsigned char> gpuFitJobbed_;
  /// SUB-RESOLUTION RE-HIT.
  ///
  /// A reflected particle that strikes the neighbouring cell has moved one
  /// cell, a distance below the resolution of the continuum, where that point
  /// has one reaction chance of probability s and then the particle leaves. So
  /// on such a re-hit the cell arm should not hand out a fresh independent test.
  ///
  /// Distance alone is not the test, because a genuine concave corner (a
  /// trench foot, the mask base) also re-captures at sub-cell range, and the
  /// level set re-captures there too. Suppressing that would delete real
  /// physics exactly where corners dominate. The discriminator is whether the
  /// underlying continuum surface is one facet or two:
  ///   staircase roughness  discretises a locally PLANAR surface; the fitted
  ///                        normals either side agree to a few degrees
  ///                        (interface-average reads 2.5 deg on voxel planes)
  ///   a genuine corner     is a real discontinuity in the normal; the two
  ///                        faces differ by tens of degrees
  /// so a re-hit is suppressed only when it is close AND on the same facet.
  /// The two populations sit near 2.5 and 90 degrees, so the answer should not
  /// depend on the threshold. That independence is the test of whether this is
  /// sound.
  ///
  /// It is local and dynamic by construction: nothing fires on a locally flat
  /// patch, and the suppression grows as the front roughens.
  ///
  /// THIS EMULATES THE LEVEL SET rather than restoring a symmetry. The
  /// continuum surface is smooth BY CONSTRUCTION and never develops the ~2
  /// cells of relief this front does, at any dx. Correcting the transport
  /// consequence of grid-set roughness is defensible; the price is that the
  /// cell arm stops being independent evidence about transport, and stays
  /// independent only about morphology.
  /// RE-HIT RULE. A re-emitted neutral
  /// that lands again within sameFacetCells_ cells (Chebyshev) of the cell it
  /// left gets no new reaction and travels on, unless the fitted normals at the
  /// two cells point more than sameFacetAngle_ apart. A smooth surface cannot be
  /// hit again that close to where a particle left it, so on the staircase such
  /// a re-hit is re-capture that the level set does not have; and the reaction
  /// site is already drawn from the same 2-cell neighbourhood (fHopR_), so a
  /// landing inside it is the same interaction. ANGLE 30 degrees, from a
  /// sweep of the etched area against the level set with six seeds per
  /// setting: rule off +1.2 % blanket / +2.3 % 20 nm trench;
  /// 1 cell, 90 deg +0.4 / +0.4; 2 cells, 30 deg -0.5 +- 1.0 / -0.3 +- 0.2;
  /// 2 cells, 90 deg -1.4 / -1.6. At 30 deg the trench SiF4 excess is 1.13 and
  /// ion-enhanced 0.97. No effect at s = 1, where nothing re-emits.
  /// FINITE PARTICLE SIZE, in cells (setParticleSize, PMC_PSIZE): every
  /// neutral is the MCFPM's seven-point molecule, its centre plus one
  /// point this far along each axis, and meets a cell when any point enters
  /// it (viennaray::EmbreeCellTraversal). At one atom per cell an F atom is itself
  /// about a cell across, and a point particle slips through one-cell gaps in
  /// the oxide skin that no atom could pass. The default is 1 cell: in the
  /// AR-10 trench the floor then tracks the level set within 0.5 % to
  /// 60 nm instead of falling 3.4 % behind. Zero is the point particle
  /// (PMC_PSIZE=0).
  NumericType particleSize_ = 1;
  static constexpr int sameFacetCells_ = 2;        ///< Chebyshev range counted as sub-resolution
  static constexpr NumericType sameFacetAngle_ = 30;   ///< degrees; beyond this it is a corner
  /// CONFORMAL DEPOSITION. The mirror of the simple flux etch, and the same
  /// single decision. A precursor that hits a solid cell either sticks and is
  /// consumed there, or reflects diffusively and flies on. A stuck
  /// molecule hands `depAtoms_` atoms to the gas cell the ray last crossed;
  /// that cell turns solid once a whole cell's worth has arrived, so growth
  /// is quantised in exactly the way removal is.
  ///
  /// depP_ is the NET sticking probability s0*(1-theta) taken from the
  /// mechanism's own steady state, so the blanket growth rate is
  /// flux*sigma0*depP_/rho. Lowering it is what makes the film conformal:
  /// a molecule that does not stick is still in the trench and gets another
  /// chance further down.
  bool fluorocarbon_ = false;
  FCParameters fc_;
  NumericType depRho_ = 0;        ///< >0 overrides p_.rho for a deposited cell
  bool depNormal_ = false;        ///< grow along the interface normal
  bool depRelax_ = false;         ///< let a stuck molecule settle into a hollow
  /// Generic deposition places the new cell as the silane growth does
  /// (cvdGrowTarget): the gas cell within cvdRelaxSphere_ of the struck cell
  /// that touches the most solid cells. Grown where it lands instead, the film
  /// is ballistic, porous and branched.
  bool depCoordPlace_ = false;
  /// The mechanism step whose film depositAt places (set by mFire, -1
  /// otherwise); depBarred keeps its cells off the materials it cannot act on.
  int depStepRx_ = -1;
  /// A RELOCATED CELL KEEPS ITS STATE AND SEEKS BARE SILICON.
  ///
  /// Settling is a numerical repair for a cell that has lost every neighbour
  /// and would otherwise float in the gas or hang off one corner.
  ///
  /// Carrying the state to the nearest supported site is self-reinforcing
  /// and builds O* filaments. The passivation rule of removeNearby keeps an
  /// oxidised cell out of the spontaneous pool, so the bare silicon AROUND it
  /// is eaten first; the survivor is then unsupported; settleOrphan relocates
  /// it to the nearest site with any solid support, which on a surface being
  /// stripped is another surviving oxidised cell; and state_[bid] =
  /// state_[id] delivers it still oxidised. Each pass welds one more
  /// protected cell onto the protected cluster, so the cluster grows into the
  /// gas as a one-cell-wide worm instead of passivating anything.
  ///
  /// DISCARDING THE STATE IS THE WRONG CURE, because it DESTROYS the
  /// adsorbate. Measured on a trench, discarding it let 4054 oxidised cells
  /// arrive bare, theta_O fell 0.464 -> 0.179 and 10 % more silicon was
  /// removed, because passivant that should still have been shielding
  /// something had simply been deleted.
  /// THE CURE IS THE DESTINATION. A relocated cell keeps what it carries, but
  /// lands on BARE silicon in preference to another occupied cell. The oxygen
  /// is conserved and goes on to passivate fresh silicon, which is what it
  /// should do, while the filament cannot grow: welding a protected cell onto
  /// the protected cluster is the whole feedback, and a bare-seeking target
  /// never does it.
  static constexpr int settleRadius_ = 3;          ///< how far to look for a supported site
  int clusterRadius_ = 8;         ///< ...and for a whole detached cluster
  /// Incremental surface passes. The timed SiO loss of the cascade and
  /// settleDetached follow the cells whose solid() changed since the last
  /// step, since a pass over every cell of the lattice every step takes most
  /// of a step on a large lattice (24 + 49 s of 174 s on a 560 nm trench slab
  /// at 0.271 nm). The results are those of the full passes, and
  /// setIncrementalCheck(true) (PMC_INCCHECK=1) compares the two every step.
  bool incCheck_ = false;
  bool surfSynced_ = false; ///< synced by the timed pass of this step
  /// Consecutive gas cells a walk through the film will cross before deciding
  /// it has left the film. A grown film is never solid to the last cell.
  static constexpr int kVoidRun = 3;
  /// Atoms still standing in each SOLID cell. The mirror of depCredit_: a cell
  /// disappears when a whole cell's worth has been taken out of it, not once
  /// per reaction. Lazily initialised to a full cell.
  std::vector<NumericType> remCredit_;
  bool deposit_ = false;
  NumericType depP_ = 1;
  NumericType depAtoms_ = 1;      ///< solid atoms carried by one molecule
  int filmMaterial_ = -1;         ///< <0: adopt the cell grown on
  std::vector<NumericType> depCredit_;  ///< atoms banked, per cell
  std::array<int, D> lastAdded_{};      ///< where addCellAt last grew a cell
  /// SILANE CVD (setCVD), the three reactions of silane.mechanism.json:
  ///   R1  SiH4 + 2* -> SiH3* + H*    sticking s(T) on a free site pair
  ///   R2  SiH3* -> Si + H* + H2      k1 per site, grows the film
  ///   R3  2H* -> H2 + 2*             k2 per site
  bool cvd_ = false;
  NumericType cvdStick_ = 0, cvdK1_ = 0, cvdK2_ = 0;
  /// H* hops per R3 attempt. R1 puts the two hydrogens of one SiH4 on
  /// neighbouring cells, and R3 pairs neighbouring cells, so immobile H*
  /// recombines with its own partner far more often than the level set's
  /// mean-field rate law k2*theta_H^2 allows. A 1D lattice model of R1 to R3
  /// at 900 K (s = 4.4e-4) gave theta_H 40 % low and growth 9 % fast; 100
  /// hops per R3 attempt bring both within 1 % of the rate law, at s = 4.4e-4
  /// and at s = 0.05 alike. The hops only mix: the rate law has no diffusion,
  /// and the mixing length is a few nm.
  NumericType cvdMix_ = 100;
  /// Reach, in cell lengths, of the site an R2 silicon joins the film at:
  /// the gas cell within this distance of the SiH3* cell that touches the
  /// most solid cells. Growing straight off the SiH3* cell builds a porous,
  /// columnar film (packing 0.57 on the blanket, 0.83 with the one-cell
  /// relaxation of relaxTarget). A compact film still roughens unless the
  /// reach is wide enough, and a rough film catches a molecule more than
  /// once: on the s = 0.05 blanket at 5 nm, reach 2, 3 and 4 gave 1.079,
  /// 1.028 and 1.014 hits per molecule (a flat wafer gives 1), roughness
  /// 2.9, 1.6 and 1.2 cells, and second-half growth +7.7, +2.4 and -0.6 %
  /// against the rate law, while the free-site odds an arriving molecule
  /// meets matched the rate law in all three.
  /// The reaches above were measured with the cube of that many cells along
  /// each axis; cvdGrowTarget searches the sphere (3D) or disk (2D) of this
  /// radius.
  NumericType cvdRelaxSphere_ = 4;
  std::vector<int> cvdList_;      ///< cells carrying SiH3* or H*
  std::vector<int> cvdPos_;       ///< position in cvdList_, -1 if absent
  std::vector<std::array<int, D>> cellIdx_;  ///< lattice index of each cell
  /// Re-emissions a neutral may make before it is discarded. With a
  /// small per-hit reaction probability a particle needs many bounces
  /// to react at all, and the ones that would reach a shadowed region
  /// are the first to be cut off by a low budget.
  /// 1e6 is effectively unlimited, as ViennaRay's maxReflections is for the
  /// level set. A budget of 200 would drop exactly the particles that need
  /// many bounces to react and bias every low-sticking species.
  int kMaxBounce = 1000000;
  /// Side-wall mirrors per flight segment, from the length a segment may
  /// travel across the mirrored sides (VoxelPMCParameters::maxSideTravel,
  /// setMaxSideTravel): ceil(travel / the narrowest mirrored width). A fixed
  /// count of 1000, as ViennaRay's maxBoundaryHits for the level set, ends a
  /// segment in a slab 4 cells deep after 1.08 um along y and loses about
  /// 0.6 % of the molecules on a deep trench at the sticking 0.020, and a cap
  /// of 8 loses 0.4 % of the blanket's neutral hits.
  int kMaxSideBounce = 1000;
  NumericType maxSideTravel_ = 10000; ///< nm, see kMaxSideBounce

public:
  mutable size_t surfCellCount_ = 0;   ///< denominator used by coverages()
  double bandSeconds() const {
    return interaction_.bandSeconds() + tracer_.treeSeconds();
  }
  /// builds of the large and of the small tree of the ray tracing
  size_t treeBuilds() const { return tracer_.treeBuilds(); }
  size_t recentTreeBuilds() const { return tracer_.recentTreeBuilds(); }
  size_t treeBoxesFull() const { return tracer_.treeBoxesFull(); }
  size_t treeBoxesSmall() const { return tracer_.treeBoxesSmall(); }
  int smallTrees() const { return tracer_.smallTrees(); }
  double normalSeconds() const { return interaction_.normalSeconds(); }
  double syncSeconds() const { return interaction_.syncSeconds(); }
  struct StepClock {
    double &acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    bool on = true;
    void stop() {
      if (on)
        acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      on = false;
    }
    ~StepClock() { stop(); }
  };
  int ionOnly_ = -1;              ///< species the current ion may remove, -1 any
  /// SPUTTERING ACTS ON EVERY STATE, as in the mechanism (R10, Ar + Si -> Si_s,
  /// no coverage term): an ion whose reaction site is fluorinated or oxidised
  /// also sputters Ysp/M atoms from the exposed cells of its footprint,
  /// whatever their state. A bare site sputters through its own channel, and
  /// the cells beyond the site come from every state as well.
  /// Without this the cell set loses 0.4 % (O 100) and 0.9 % (O 400) of the
  /// etched area of the 20 nm trench. On by default; PMC_SPUTTERALL=0
  /// sputters bare cells only.
  bool sputterAll_ = true;
  bool sputterAll() const { return sputterAll_; }
  void sputterCovered(const std::array<int, D> &rat, NumericType E,
                      NumericType cosT, NumericType atomsPerCell);
  /// F hopping: bonds placed on a neighbour, and on the hit cell.
  /// The radius is 2: an adsorbing F bonds to a random exposed silicon within
  /// 2 cells. On a blanket (one seed) this moves the etch from -6.5 % to
  /// -2.1 % against the level set and the ion-enhanced removal from 0.93x to
  /// 0.99x.
  static constexpr int fHopR_ = 2;
  int fHopRadius() const { return fHopR_; }
  /// Side fold. With a
  /// finite particle the cell boxes reach radius_ past the mirrored sides, so a
  /// ray that has already left the domain can still meet a cell there, at a
  /// point outside; the re-emission then starts outside and, pointed further
  /// out, never comes back (counted as escaped). Measured on the frozen W 20 nm
  /// trench at s = 0, dx 0.271 nm, F at 0.147 nm: hits per launch 1.2017 in a
  /// slab 2 cells deep and 1.2216 at 15 cells against 1.2265 in the 2D slice;
  /// point particles 1.2243 at 2 cells. With the fold a hit beyond a side is
  /// refused and the ray is mirrored at the side and traced on, so it meets
  /// the mirror image from inside; an origin beyond a side is folded back in.
  static constexpr bool sideFold_ = true;
  /// THE TRACER of the cells (ViennaRay): source, traversal, reflective
  /// sides, restarts, line of sight; the normal at a hit comes from
  /// interaction_ (bindTracer)
  using Tracer =
      viennaray::TraceCell<NumericType, D, viennacs::LatticeMap<NumericType, D>>;
  using Hit = viennaray::CellHit<NumericType, D>;
  using Flight = typename Tracer::Flight;
  using SideCounts = typename viennaray::ReflectiveSides<NumericType, D>::Counts;
  Tracer tracer_;
  /// THE IONS' SOURCE when they are tilted (setIonTilt): the tracer's source
  /// face, its cosine law about the tilted axis; untilted, the ions sample the
  /// tracer's source as the neutrals do
  viennaray::BoxSource<NumericType, D> ionSource_;
  NumericType ionTilt_ = 0; ///< degrees toward +x
  /// the counts of the sides of a flight into the diagnostic counters
  void addSideCounts(const SideCounts &c) {
    nSideMirror += c.mirrors;
    nSideFold += c.sideFolds;
    nOriginFold += c.originFolds;
  }
  bool incrementalCheck() const { return incCheck_; }
  /// Seconds spent computing stale normals on first read (inside transport)
  double lazyNormalSeconds() const { return interaction_.lazyNormalSeconds(); }
  /// The same as wall-clock time. Inside a parallel batch the threads compute
  /// normals at once and their seconds add up (lazyNormalSeconds); there each
  /// batch counts the share of its wall time the threads spent in them
  /// (parRun). Outside the batches the two are the same.
  double lazyNormalWallSeconds() const {
    return interaction_.lazyNormalSeconds() - tParLazyThreads + tParLazyWall;
  }
  /// Steps checked against the full passes (cell set, interaction).
  size_t incrementalChecks() const { return surface_.checks(); }
  size_t incrementalChecksInteraction() const {
    return interaction_.incrementalChecks();
  }
  bool slice2D() const { return slice2D_; }
  /// emitR_: a re-emitted F or O
  /// leaves about the interface-average normal over a cube of this radius in
  /// cells around the struck cell. The estimator's normal, the interface
  /// average over fitRadius_ (3), under-etches features (it smooths real
  /// corners away), the face normal over-etches the rough evolving surface.
  static constexpr int emitR_ = 1;
  /// emitOff_: the restart of a re-emitted F or O lies this many cells beyond
  /// the contact along the emission normal.
  static constexpr NumericType emitOff_ = 0;
  /// The clear restart (emitClear_, PMC_EMITCLEAR, VoxelPMCParameters::
  /// emitClear). A re-emitted neutral of finite size never restarts
  /// overlapping a cell.
  /// clearCheck_: a restart this many cells or nearer beyond the radius counts
  /// as in contact; clearPush_: a neutral moved out keeps this many cells;
  /// clearCells_: the move is searched over at most this many cells
  /// (TraceCell::pushOut).
  bool emitClear_ = true;
  static constexpr NumericType clearCheck_ = NumericType(1e-4);
  static constexpr NumericType clearPush_ = NumericType(1e-3);
  static constexpr NumericType clearCells_ = NumericType(2);


  /// Ions moving away (CPU ion path only). An ion that meets a cell while it
  /// already moves away from the fitted surface there (incidence cosine about
  /// the ion normal <= 0) has met the staircase instead of the surface, and
  /// travels on without a reaction, an energy loss or a reflection. A ray
  /// leaving a plane cannot meet that plane
  /// again. With the contact restart a reflected ion otherwise re-enters the
  /// cell it has just left at cosine 0, reflects again, and repeats this up to
  /// ~25 times until its energy is gone.
  int ionAwayCap_ = 64;          ///< pass-throughs per ion before it is dropped
  /// THE REACTION SITE of a neutral that landed at `at`: a random exposed
  /// surface cell (any state, not mask) within fHopR_ cells, Chebyshev, the hit
  /// cell included. Choosing it this way gives the level set's s*Gamma*theta:
  /// the chance the site is SiO (F reflects) or bare (O bonds) is the local
  /// coverage, not the state of whichever cell the ray happened to strike.
  std::array<int, D> hopSite(const std::array<int, D> &at,
                             const std::array<NumericType, D> *from = nullptr);
  /// A cell the spreading could pick now: solid, not mask, exposed (the
  /// tests of hopSite above). In a batch of the cascade cells only go, which
  /// can open a line of sight but not close one, so a cell the hop picked
  /// in the batch is not tested for it again.
  bool hopCandidate(const std::array<int, D> &site) const {
    const int id = lattice_->cellId(site);
    return id >= 0 && cells_.solid(id) && !isMask(id) && cells_.exposed(site);
  }
  size_t hopHidden() const { return nHopHidden; }

  /// Where the particle stands when it meets the surface at `h`, a quarter
  /// cell out along the normal so that a line from it does not graze the
  /// face it just met.
  std::array<NumericType, D>
  viewPoint(const viennaray::CellHit<NumericType, D> &h) const;


  /// Is the exposed cell `nb` visible from `p`: from the face that turns
  /// most towards p, a quarter cell out into the gas.
  bool visibleFrom(const std::array<NumericType, D> &p,
                   const std::array<int, D> &nb) const;

  /// Per-cell weights by distance 0 / 1 / 2 from the landing cell. With the
  /// default 0.30 / 0.20 / 0.15 the etched area of a blanket (6 seeds) is
  /// +1.5 +- 1.4 % against the level set, and +2.2 +- 0.9 % with the uniform
  /// box. All zero (PMC_HOPW=0,0,0) is uniform over the box.
  NumericType hopW_[3] = {0.30, 0.20, 0.15};
  bool ionHasReflected_ = false;  ///< set while tracing, read by clearSwept
  mutable std::vector<std::uint8_t> cellIsWall_;
  /// Per-cell neutral arrivals, so the sidewall flux can be compared with the
  /// level set's own O_flux field rather than fitted from a relaxation curve.
  bool hitTally_ = false;

private:

  NumericType delta() const { return lattice_->gridDelta(); }

  /// The depth a 2D cell stands for. By convention a 2D run is
  /// counted per nm of trench, so a 2D cell is a rod dx x dx x 1 nm, and one
  /// silicon atom per cell holds at dx = 0.141 nm. With slice2D_, a 2D run is a
  /// slice of the 3D lattice one cell thick: the depth is dx, a cell is the
  /// cube of the 3D lattice, and one atom per cell holds at dx = rho^(-1/3) =
  /// 0.271 nm in 2D as in 3D, with the same sites per cell face. 3D: always 1.
  NumericType depth() const {
    return (D == 2 && slice2D_) ? delta() : NumericType(1);
  }
  /// volume of a cell [nm^3] and area of a cell face [nm^2], the 2D depth included
  NumericType cellVolume() const { return std::pow(delta(), D) * depth(); }
  NumericType cellFace() const { return std::pow(delta(), D - 1) * depth(); }


  /// The first hit, with the lateral sides reflective (sideReflect_) and the
  /// fold for finite particles (sideFold_): viennaray::ReflectiveSides, which
  /// repeats the query after each mirror, at most kMaxSideBounce times.
  viennaray::CellHit<NumericType, D>
  traceReflective(std::array<NumericType, D> &o,
                  std::array<NumericType, D> &dir);
  /// THE BAND after the fills changed: the interaction's prepare() (the band,
  /// the normals), the CPU's trees and, with the GPU, its parts and live
  /// flags, which first take the writes the interaction is about to forget.
  void prepareBand();
  /// The tracer's normal at a hit: the estimator's (interaction_). Bound again
  /// at every step, so a moved object traces against its own cells.
  void bindTracer() {
    tracer_.setNormal([this](int id, const std::array<int, D> &idx,
                             const viennacore::Vec3D<NumericType> &face) {
      return interaction_.hitNormal(id, idx, face);
    });
  }
  NumericType uni() {
    return std::uniform_real_distribution<NumericType>(0, 1)(rngT());
  }
  /// THE GENERATORS of the calling code: in a parallel batch the stream of
  /// the particle being traced (viennaray::launchParticles), the run's rng_ /
  /// reflRng_ everywhere else. rngT() returns 64-bit numbers either way, in a
  /// batch two of the stream's 32-bit ones, so every distribution draws from
  /// it as from rng_.
  struct DrawRng {
    using result_type = std::uint64_t;
    std::mt19937_64 *run = nullptr;
    viennacore::PhiloxRNG *part = nullptr;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() {
      return std::numeric_limits<result_type>::max();
    }
    result_type operator()() {
      if (part != nullptr) {
        const result_type hi = (*part)();
        return (hi << 32) | (*part)();
      }
      return (*run)();
    }
  };
  static_assert(std::is_same_v<RNG, viennacore::PhiloxRNG>,
                "reflT() hands the particle's Philox stream to viennaray's "
                "reflection helpers, which take viennacore::RNG");
  DrawRng &rngT() {
    tlDraw_.run = &rng_;
    tlDraw_.part = tlPart_;
    return tlDraw_;
  }
  RNG &reflT() { return tlPart_ != nullptr ? *tlPart_ : reflRng_; }


  bool isMask(int id) const {
    return id >= 0 && (*material_)[id] == static_cast<int>(Material::Mask);
  }

  /// An exposed cell that is not mask: the surface the chemistry acts on.
  /// The exposed cells of the binary field (viennacs::BinaryCells::exposed)
  /// include the mask: a mask cell bears no chemistry, but it is still a
  /// perfectly good reflector, and a ray that lands on one must bounce, not be
  /// discarded. In a hole the mask sidewall is several times the opening area,
  /// so dropping those rays starves the floor of everything. A neighbour off
  /// the lattice continues the field rather than being gas. Treating it as gas
  /// would make every boundary cell (both side columns and the whole bottom
  /// row) count as surface. These cells are buried and permanently bare, and
  /// they would dilute every coverage this class reports.
  bool isSurface(const std::array<int, D> &idx) const {
    return !isMask(lattice_->cellId(idx)) && cells_.exposed(idx);
  }

  /// Radius, in cells, of the damage cascade (the volume an ion disturbs),
  /// which sets how far material removal can reach.
  ///
  /// This is NOT cascadeRadius(2Y). That one is the surface patch over which
  /// the ion consumes adsorbate, 2Y/sigma0 = 8.58 nm^2, and using it for
  /// removal lets an ion on the trench floor take a cell 4.29 nm away, which
  /// shows as a 2.3 nm flare under the mask where the level set undercuts
  /// 0.09 nm. The cascade that actually displaces atoms is the sphere holding
  /// Y atoms, radius (3Y/4*pi*rho)^(1/3) ~ 0.6 nm at 100 eV (Y = 42.9), which
  /// is also the right order for a 100 eV Ar ion in silicon.
  /// Radius of the ball an impact removes cells from. The callers pass the
  /// yield of one super-particle, Y/ionWeight_, so the ball holds the Y/M
  /// atoms it removes. With the full yield a super-particle would scatter its
  /// Y/M atoms over the footprint of a whole cascade, and as removeNearby
  /// samples the ball UNIFORMLY among exposed cells, an impact at the trench
  /// corner would take a cell sideways under the mask as often as one
  /// straight down. That purely geometric lateral reach shows as an undercut
  /// that no chemical change moves.
  NumericType damageRadius(NumericType Y) const {
    const NumericType r = std::cbrt(3 * Y / (4 * NumericType(M_PI) * p_.rho));
    return r / delta();
  }

  /// Radius, in cells, of the surface patch holding `sites` adsorbate sites.
  /// The patch has area sites/sigma0. In 3D that is a disc, R = sqrt(A/pi);
  /// in 2D it is a length per unit depth, so the half-length is A/2. At
  /// Y_ie = 42.9 this is 1.65 cells in 3D but 4.29 in 2D, so using the 3D
  /// form in 2D searches a patch 2.6x too small.
  NumericType cascadeRadius(NumericType sites) const {
    const NumericType area = sites / p_.sigma0;      // nm^(D-1)
    if constexpr (D == 3)
      return std::sqrt(area / NumericType(M_PI)) / delta();
    else
      return area / (2 * depth() * delta());
  }

  /// fraction of a cell's sites that are fluorinated
  NumericType fFrac(int id) const {
    return state_[id] == Fluorinated ? NumericType(1) : NumericType(0);
  }

  /// Energy an ion keeps on reflecting, as psIonModelUtil::updateEnergy:
  /// a peak fraction set by the incidence angle, smeared by 10 %.
  NumericType reflectedEnergy(NumericType E, NumericType incAngle);


  /// THE CONTACT RESTART (viennaray::TraceCell::restartAtContact): a re-emitted
  /// F or O starts again at its contact point, in the gas cell it came
  /// from, cosine-distributed about the face it entered through, as on the
  /// mask; false when that point does not lie in a gas cell. reemitFrom does
  /// this for a neutral whose emission normal has no gas within 8 cells along
  /// its steepest axis: in the 4-cell slab at 0.271 nm that axis can run
  /// along the trench into the wall, and dropping these neutrals would lose
  /// 14 to 26 % of the neutrals of the deep trench that did not escape (2D:
  /// none). It does the same for every
  /// re-emission whose usual restart (the contact, or beyond the solid cells
  /// the walk crossed, along the tilted normal) lies in a solid cell: 0.5 % of
  /// the re-emissions in 20 nm of the O 200 deep trench from 300 nm, which
  /// would otherwise travel inside the material. CPU transport only.
  ///
  /// false when the ray could not be placed in gas. Walking out along the
  /// steepest axis alone does not always escape (a face normal at a step can
  /// point along a direction with material behind it), and a ray restarted
  /// inside the solid goes on to adsorb onto buried cells.
  /// neutral: the F and O re-emission of step() (diagnostic counters and
  /// restartAtContact apply only there).
  bool reemitFrom(const viennaray::CellHit<NumericType, D> &h,
                  std::array<NumericType, D> &origin,
                  std::array<NumericType, D> &direction,
                  bool atContact = false, bool faceNormal = false,
                  int avgR = -1, NumericType offCells = -1,
                  bool neutral = false);

  /// The same placement, keeping the caller's direction: what an ion needs
  /// after it reflects. It restarts at the contact (atContact of reemitFrom).
  bool placeOutside(const viennaray::CellHit<NumericType, D> &h,
                    std::array<NumericType, D> &origin);

  /// unit outward normal at a hit
  std::array<NumericType, D>
  unitNormal(const viennaray::CellHit<NumericType, D> &h) const;

  /// an expected count becomes an integer: floor, plus one with the remainder
  int drawCount(NumericType n) {
    const int k = static_cast<int>(std::floor(n));
    return k + (uni() < n - static_cast<NumericType>(k) ? 1 : 0);
  }




  /// Remove one exposed, non-mask cell from within `radiusCells` of the
  /// IMPACT, chosen uniformly by reservoir sampling.
  ///
  /// Not the topmost cell of a drawn column. On a sidewall the topmost cell
  /// of a column sits up at the mask, tens of cells above the impact, and
  /// taking it carves a taper into the wall: the trench widens under the mask
  /// while the floor is still descending. Sputtered material leaves from the
  /// surface AT the cascade, so the cell taken has to be near the impact.
  bool removeNearby(const std::array<int, D> &idx, NumericType radiusCells,
                    bool spillToNeighbours = false);

  size_t *removalTally_ = nullptr;


  /// SETTLE AN UNSUPPORTED CELL. A solid cell with no solid FACE neighbour is
  /// not part of the surface: it either floats in the gas or hangs on by a
  /// corner, and for transport and for the removal candidate test those are
  /// the same thing. Island pruning DELETES such cells, which loses the
  /// material; here it is MOVED to the nearest gas site that has solid
  /// support, carrying its state with it, so nothing is created or destroyed.
  ///
  /// The target is chosen by DISTANCE, never by a direction. "Drop it down"
  /// needs an axis, and an axis is wrong the moment the surface is not a
  /// blanket. Pooling by column has the same flaw.
  bool settleOrphan(const std::array<int, D> &at);

  /// Move a cell onto the surface, requiring the target to touch solid that is
  /// connected to the bulk, since otherwise a detached pair just shuffles about.
  bool settleOnto(const std::array<int, D> &at);

  /// SETTLE DETACHED CLUSTERS, once per step.
  ///
  /// settleOrphan is local: it fires on a cell with no solid FACE neighbour.
  /// It therefore cannot see a PAIR that floats together, because each cell is
  /// the other's face neighbour. Measured at dx = 0.141 with settleOrphan on:
  /// single unsupported cells fell to 1-2 per run, but 10-30 cells were still
  /// detached, almost all in clusters of 2 to 6.
  ///
  /// Being connected to the bulk is a global property, so this runs once per
  /// step instead of per removal: flood the solid from the substrate and the
  /// mask, then move whatever was not reached onto the surface.
  ///
  /// Incremental form: a cell can only come
  /// loose next to a cell that stopped being solid, so the search starts
  /// from the solid face neighbours of those cells, from cells that became
  /// solid, and from cells still floating after the last step. The flood, the
  /// search and the order of the passes belong to the surface of the cell set
  /// (viennacs::CellSurface::settleDetached); settleOnto is the move.
  void settleDetached();








  /// The cells whose solid() changed since the last call: the exposed list,
  /// the column table and the pending changes of settleDetached follow them.
  void syncSurface();





  void removeCellAt(const std::array<int, D> &atIn);

  /// Turn one gas cell into film. The material is the film's own, so a cell
  /// grown over the mask is film and etches, reflects and prunes as film.
  void addCellAt(const std::array<int, D> &at, int grownOn);

  /// Put a cell into a CVD state and keep the list of occupied cells.
  void cvdSet(int id, std::uint8_t s);

  /// A random exposed, non-mask cell within `reach` cells (Chebyshev) of
  /// `at`, `at` itself excluded, or among the free ones only. False if there
  /// is none.
  bool cvdNeighbour(const std::array<int, D> &at, std::array<int, D> &out,
                    bool freeOnly = false, int reach = 1);

  /// Solid at a lattice index, with the side walls of the domain mirrored and
  /// the substrate continuing below the lattice.
  bool cvdSolidAt(std::array<int, D> idx) const;

  /// Where the silicon of one R2 event joins the film: among the gas cells
  /// within cvdRelaxSphere_ cell lengths of the SiH3* cell that share a face
  /// with the film, the one with the most solid cells among its 3^D - 1
  /// neighbours, ties broken at random. A crevice fills before a flat
  /// stretch, and a flat stretch before the top of a protrusion, which is
  /// what surface mobility does to a real film.
  bool cvdGrowTarget(const std::array<int, D> &at, std::array<int, D> &out);
  /// A site cvdGrowTarget could pick now: empty, with a face on a full cell
  /// that is not mask. depositAt takes a site picked in a parallel batch
  /// while this holds.
  bool growSiteOpen(const std::array<int, D> &g) const;
  /// A gas cell with a face on a solid cell on which the step that grows the
  /// film cannot fire (its material factor is 0): no film cell goes there, so
  /// a deposit neither lands on nor climbs along such a material, so that
  /// silicon does not redeposit on the mask when the redeposition steps act
  /// on silicon only. Nothing is barred outside a mechanism step
  /// (depStepRx_ < 0).
  bool depBarred(const std::array<int, D> &g) const;

  /// A cell grown at `t` can take the exposure of its face neighbours. An
  /// adsorbate on one of those moves to the nearest free exposed cell, within
  /// three cells, and is lost only if there is none. Searching only the
  /// adjacent cells lost 5 % of all H* on the s = 0.05 blanket, at theta_H
  /// 0.5, which the rate law removes only through R3.
  void cvdBury(const std::array<int, D> &t);

  /// The timed half of the silane mechanism. A cell stands for
  /// nu = sigma0*dx^(D-1) sites and already receives nu times a site's
  /// arrivals, so each per-site rate constant is applied nu times over, the
  /// same scaling as the cascade's O* loss.
  void cvdThermal(NumericType dt);



  /// SURFACE RELAXATION. Arriving material settles into the neighbouring empty
  /// site with the most occupied neighbours, filling hollows before ledges.
  ///
  /// Without it this is ballistic deposition (a molecule sticks exactly where
  /// it lands), and a ballistic film is columnar and porous, worse the thicker
  /// it gets. On the fluorocarbon blanket with every consumption channel off,
  /// the packing falls from 0.82 at 5.6 monolayers to 0.71 at 14.1. The
  /// consumption channels then take it to 0.54. A film that porous has no
  /// thickness for the shielding to depend on, which is the whole mechanism.
  std::array<int, D> relaxTarget(const std::array<int, D> &t) const;

  /// One stuck precursor. Its atoms go into the gas cell the ray crossed to
  /// reach the surface (the cell that is about to become film), and that
  /// cell flips when it holds a whole cell's worth.
  ///
  /// The remainder is HANDED OUTWARD: a cell that has just filled passes what
  /// it holds over to whatever grows on top of it. Without that, every new
  /// layer starts its accumulator at zero and the film lags the dose by half
  /// a cell per layer, which is a growth rate short by dx/(2*thickness) at
  /// every thickness. Nothing is invented and nothing is discarded; the only
  /// material not yet visible is the fraction in flight on the top cell.
  /// `grow`: the growth site by coordination picked in a parallel batch,
  /// taken while it is still empty and on the film (growSiteOpen); otherwise
  /// it is picked again on the surface as it is now.
  bool depositAt(const viennaray::CellHit<NumericType, D> &h,
                 const std::array<NumericType, D> &dir,
                 const std::array<int, D> *grow = nullptr);

  void removeCells(const std::array<int, D> &idx, int count,
                   NumericType radiusCells = 0);

  /// Remove `atoms` atoms at `idx`, EVENT DRIVEN: one draw per event, nothing
  /// carried between events, floor(atoms/atomsPerCell) cells for certain and
  /// one more with the remainder as probability. Mean-exact by construction.
  bool removeAtoms(const std::array<int, D> &idx, NumericType atoms,
                   NumericType radiusCells = 0);


  /// Sweep the cascade and clear EVERY cell of `from` inside it.
  ///
  /// The continuum sink is 2*Y_ie*J_i*theta_F: proportional to coverage.
  /// Conditioning on the ion landing on an F cell AND THEN clearing a fixed
  /// 2Y sites would double-count theta_F and ask for 2Y/nu fluorinated cells
  /// inside a patch that only holds theta_F of that many, which clears ~35 %
  /// short (measured as theta_F 0.455 on the floor against 0.387). Sweeping
  /// the patch instead clears
  /// area*sigma0*theta_F = 2*Y*theta_F sites in expectation, which is the
  /// continuum term exactly, and it is self-limiting: it can only take the
  /// fluorine that is actually there.
  void clearSwept(std::uint8_t from, NumericType sites,
                  const std::array<int, D> &centre);





  NumericType yieldSputter(NumericType E, NumericType cosT) const;
  NumericType fIon(NumericType cosT) const {
    const NumericType th = std::acos(std::min(NumericType(1), std::max(NumericType(-1), cosT)));
    if (th <= NumericType(M_PI) / 3)
      return 1;
    return std::max(NumericType(0), 3 - 6 * th / NumericType(M_PI));
  }
  /// angular factor of the ion-enhanced yield (see ieAngLaw_)
  NumericType fIE(NumericType cosT) const;
  NumericType yieldEnhanced(NumericType E, NumericType cosT) const {
    return p_.A_ie * std::max(NumericType(0), std::sqrt(E) - std::sqrt(p_.Eth_ie)) * fIE(cosT);
  }
  /// factor on the cascade's ion-enhanced yield for the cell `id`: its halogen
  /// count over ieStepFull_ (see ieStepFull_), 1 when the option is off
  NumericType ieStepFactor(int id) const {
    if (ieStepFull_ <= NumericType(0) || !cascade_ || id < 0 ||
        static_cast<size_t>(id) >= nF_.size())
      return NumericType(1);
    return std::min(NumericType(1), NumericType(nF_[id]) / ieStepFull_);
  }
  NumericType yieldClearO(NumericType E, NumericType cosT) const {
    return p_.A_p * std::max(NumericType(0), std::sqrt(E) - std::sqrt(p_.Eth_p)) * fIon(cosT);
  }

  /// origin on the top face, direction by the cosine law: ViennaRay's
  /// SourceRandom (viennaray::BoxSource), sampled in 3D and projected in 2D,
  /// drawn from the calling thread's ViennaCore generator (reflT); an ion
  /// from the tilted source when the ions are tilted (setIonTilt)
  void sampleRay(NumericType power, std::array<NumericType, D> &origin,
                 std::array<NumericType, D> &direction, bool ion = false) {
    if (ion && ionSource_.tilted())
      ionSource_.sample(power, reflT(), origin, direction);
    else
      tracer_.sample(power, reflT(), origin, direction);
  }

public:
  VoxelPMC(const viennacs::LatticeMap<NumericType, D> &lattice,
           std::vector<NumericType> &fill, std::vector<int> &material,
           const Parameters &p = Parameters{})
      : lattice_(&lattice), fill_(&fill), material_(&material),
        interaction_(lattice, fill,
                     viennacs::NormalEstimator::InterfaceAverage),
        cells_(lattice, fill),
        surface_(lattice, fill, material, static_cast<int>(Material::Mask)),
        p_(p), tracer_(lattice, fill), ionSource_(lattice) {
    // InterfaceAverage, radius 3, by default. Measured on a W=40 nm trench,
    // 30 nm etch, 3 seeds, against the level set: volume removed +4.1 % with
    // this estimator, +13.1 % with Youngs' 3^D stencil, +27.4 % with the face
    // normal. The face normal is not an estimate at all. A downward ray
    // always enters through a top face, so every ion is assigned normal
    // incidence.
    // Same traversal as the filling-fraction arm: the Embree BVH over the
    // cell boxes, not the grid walk. Both arms must trace identically or the
    // comparison measures the tracer as well as the representation.
    tracer_.setTraversalEngine(viennaray::TraversalEngine::EmbreeBVH);
    interaction_.setBand(tracer_.usesTrees());
    bindTracer();
    interaction_.setInterfaceRadius(fitRadius_);
    tracer_.setParticleRadius(paddingRadius());
    // every write of the fill goes through touchFill, which reports the cell
    interaction_.setChangeTracking(true);
    state_.assign(fill.size(), Bare);
    if (cascade_) {
      nF_.assign(state_.size(), 0);
      nO_.assign(state_.size(), 0);
    }
    // binary from the outset: a fractional cell has no meaning here
    for (auto &f : *fill_)
      f = f >= NumericType(0.5) ? NumericType(1) : NumericType(0);
    configure();
  }

private:
  /// THE SETTINGS OF p_ APPLIED (VoxelPMCParameters). The order matters for
  /// the result: the seed comes first because setDeposition draws from the
  /// run's generator, the number of cascade steps before the step
  /// probabilities it bounds, and the chemistry last because a mechanism
  /// replaces the F and O radii and the ion source set before it.
  void configure() {
    const Parameters &s = p_;
    setSeed(s.seed);
    if (D == 2)
      setSlice2D(s.slice2D);
    if (s.chemistry == Chemistry::SingleSpecies)
      setSimpleStick(s.SingleSpecies.sticking);
    setSimpleAtoms(s.SingleSpecies.atoms);
    setSimpleReactP(s.SingleSpecies.reactionProbability);
    setIncrementalCheck(s.Diagnostics.incrementalCheck);
    setHopWeights(s.hopWeights[0], s.hopWeights[1], s.hopWeights[2]);
    setMaxBounce(s.maxBounce);
    setEmitClear(s.emitClear);
    setMaxSideTravel(s.maxSideTravel);
    setCascadeN(s.Cascade.steps);
    for (int k = 0; k < cascadeN() && k < static_cast<int>(s.Cascade.probability.size()); ++k)
      if (s.Cascade.probability[k] >= NumericType(0))
        setCascadeP(k, s.Cascade.probability[k]);
    for (int k = 0; k < cascadeN(); ++k)
      if (cascadeP(k) <= NumericType(0)) {
        VIENNACORE_LOG_WARNING("VoxelPMC: cascade step " + std::to_string(k + 1) +
                               " has no probability (Cascade.probability), so "
                               "no cell completes the cascade.");
        break;
      }
    setIonEnhancedStepFull(s.Cascade.ionEnhancedStepFull);
    setHitTally(s.Diagnostics.hitTally);
    setIonWeight(s.ionWeight);
    setUseGPU(s.GPU.use);
    setGpuProfile(s.Diagnostics.gpuProfile);
    setCarry(s.carrySegments);
    setGpuMirrorStrip(s.GPU.mirrorStripRatio, s.GPU.mirrorStripCap);
    setGpuFitTable(s.GPU.fitTable);
    setGpuDrainMin(s.GPU.drainMin);
    setParticleSize(s.particleSize);
    setSputterAll(s.Cascade.sputterAll);
    setIonEnhancedAngularLaw(s.Cascade.ionEnhancedAngularLaw);
    setSputterAngularLaw(s.Cascade.sputterAngularLaw);
    setSpeciesRadiusNm(s.radiusF, s.radiusO);
    setIonTilt(s.ionTiltAngle);
    int threads = s.threads;
    if (threads <= 0) {
      threads = 1;
#ifdef _OPENMP
      threads = omp_get_max_threads();
#endif
    }
    setParallel(threads);
    switch (s.chemistry) {
    case Chemistry::Mechanism:
      if (!s.Mechanism.mechanism)
        throw std::invalid_argument("VoxelPMC: the Mechanism chemistry needs Mechanism.mechanism");
      setMechanism(mechanismTablesOf(*s.Mechanism.mechanism, *material_, s.Mechanism.radiiNm));
      setThermalProducts(s.Mechanism.traceThermalProducts);
      setShareIonsOnly(s.Mechanism.shareIonsOnly);
      setSettleBareByCoverage(s.Mechanism.settleBareByCoverage);
      setCVDRelaxSphere(s.growthReach);
      break;
    case Chemistry::SilaneCVD:
      setCVD(true, s.CVD.sticking, s.CVD.k1, s.CVD.k2);
      setCVDMixing(s.CVD.mixing);
      setCVDRelaxSphere(s.growthReach);
      break;
    case Chemistry::Deposition:
      setDeposition(true);
      setDepositionP(s.Deposition.sticking);
      setDepositCoordinationPlacement(true);
      setCVDRelaxSphere(s.growthReach);
      setDepositAlongNormal(true);
      break;
    case Chemistry::Fluorocarbon:
      setFluorocarbon(true, s.Fluorocarbon);
      break;
    default:
      break;
    }
    setFreezeSurface(s.Diagnostics.freezeSurface);
  }


public:

  NumericType ionWeight() const { return ionWeight_; }
  /// the ions' tilt from the downward source axis toward +x, in degrees
  NumericType ionTilt() const { return ionTilt_; }
  void capStats(long &f, long &fired, double &meanR) const {
    interaction_.capStats(f, fired, meanR); }
  /// Hold the geometry still: chemistry runs, nothing is removed.
  void setFreezeSurface(bool on) { freeze_ = on; }
  bool useGPU() const { return useGPU_; }
  /// Why every batch runs on the CPU threads although the GPU is on; empty
  /// when the GPU traces batches or is off (the drivers print it, since they
  /// hide the library's warnings)
  std::string gpuFallback() const {
#ifdef VIENNACORE_COMPILE_GPU
    return useGPU_ && !gpuUsable() ? gpuFallbackReason() : std::string();
#else
    return std::string();
#endif
  }
  /// the batches the GPU traced, their particles and their wall
  /// time (part of tParTrace)
  size_t gpuBatches() const { return nGpuBatches; }
  size_t gpuBatchParticles() const { return nGpuBatchParticles; }
  double gpuBatchSeconds() const { return tGpuBatch; }
  /// the parts of the GPU's work: set-up and band updates (in the steps'
  /// prepare; how many, and their GPU part), and of gpuBatchSeconds the writes
  /// followed, the launches' parameters, the host's queuing, the wait at the
  /// synchronisation, the records taken and turned into events
  double gpuSetupSeconds() const { return tGpuSetup; }
  size_t gpuBandUploads() const { return nGpuBandUploads; }
  double gpuBandSeconds() const { return tGpuBand; }
  double gpuFillsSeconds() const { return tGpuFills; }
  double gpuRecordsSeconds() const { return tGpuRecords; }
  /// the GPU's parts: full builds, builds of small parts, and the
  /// live flags scattered
#ifdef VIENNACORE_COMPILE_GPU
  size_t gpuFullBuilds() const { return gpuBatch_ ? gpuBatch_->fullBuilds() : 0; }
  size_t gpuSmallBuilds() const { return gpuBatch_ ? gpuBatch_->smallBuilds() : 0; }
  size_t gpuFlagsScattered() const { return gpuBatch_ ? gpuBatch_->flagsScattered() : 0; }
#else
  size_t gpuFullBuilds() const { return 0; }
  size_t gpuSmallBuilds() const { return 0; }
  size_t gpuFlagsScattered() const { return 0; }
#endif
#ifdef VIENNACORE_COMPILE_GPU
  double gpuBandGPUSeconds() const { return gpuBatch_ ? gpuBatch_->bandSeconds() : 0.0; }
  double gpuUploadSeconds() const { return gpuBatch_ ? gpuBatch_->uploadSeconds() : 0.0; }
  double gpuQueueSeconds() const { return gpuBatch_ ? gpuBatch_->queueSeconds() : 0.0; }
  double gpuWaitSeconds() const { return gpuBatch_ ? gpuBatch_->waitSeconds() : 0.0; }
  double gpuDownloadSeconds() const { return gpuBatch_ ? gpuBatch_->downloadSeconds() : 0.0; }
#else
  double gpuBandGPUSeconds() const { return 0.0; }
  double gpuUploadSeconds() const { return 0.0; }
  double gpuQueueSeconds() const { return 0.0; }
  double gpuWaitSeconds() const { return 0.0; }
  double gpuDownloadSeconds() const { return 0.0; }
#endif
  bool gpuProfile() const { return gpuProfile_; }
  int gpuFitTable() const { return gpuFitTable_ ? (gpuFitJobsOn_ ? 2 : 1) : 0; }
  /// the fits read from the table and computed on the GPU, the entries
  /// cleared, the times the whole table was cleared
  size_t gpuFitsRead() const { return nGpuFitRead; }
  size_t gpuFitsComputed() const { return nGpuFitComputed; }
  size_t gpuFitsCleared() const { return nGpuFitCleared; }
  size_t gpuFitClearAlls() const { return nGpuFitClearAll; }
  /// the jobs that filled the table, and the fits they computed (the others
  /// found their entry filled by a flight)
  size_t gpuFitJobs() const { return nGpuFitJobs; }
  size_t gpuFitJobsComputed() const { return nGpuFitJobComputed; }
  double gpuMirrorStripRatio() const { return gpuStripRatio_; }
  /// side-wall mirrors per flight segment, and the length (nm) they reach
  /// across the narrowest mirrored width (VoxelPMCParameters::maxSideTravel)
  int maxSideBounce() const { return kMaxSideBounce; }
  NumericType maxSideTravel() const { return maxSideTravel_; }
  /// the clear restart of a re-emitted neutral (VoxelPMCParameters::emitClear)
  bool emitClear() const { return emitClear_; }
  /// the images of the strip on either side along each lateral axis (0: none)
  std::array<int, 2> gpuStripImages() const {
#ifdef VIENNACORE_COMPILE_GPU
    if (gpuBatch_)
      return gpuBatch_->stripImages();
#endif
    return {0, 0};
  }
  size_t gpuStripBuilds() const {
#ifdef VIENNACORE_COMPILE_GPU
    if (gpuBatch_)
      return gpuBatch_->stripBuilds();
#endif
    return 0;
  }
  /// the profile as log lines (empty without it)
  std::string gpuProfileReport() const;
  NumericType particleSize() const { return particleSize_; }
  /// radiusFnm_ / radiusOnm_ (PMC_RADIUS_F / PMC_RADIUS_O): the particle size
  /// as a length per species, the radius in nm with which F and O trace, e.g.
  /// their van der Waals radii 0.147 and 0.152 nm (Bondi 1964). < 0 keeps
  /// particleSize_ cells. Ions trace as points. The BVH of a step is padded
  /// for the largest radius in use and each species queries its own.
  NumericType radiusFnm_ = 0.147, radiusOnm_ = 0.152;
  NumericType radiusF() const {
    return radiusFnm_ >= NumericType(0) ? radiusFnm_ : particleSize_ * delta();
  }
  NumericType radiusO() const {
    return radiusOnm_ >= NumericType(0) ? radiusOnm_ : particleSize_ * delta();
  }
  NumericType paddingRadius() const;
  bool speciesRadius() const {
    return radiusFnm_ >= NumericType(0) || radiusOnm_ >= NumericType(0);
  }
  size_t subResolutionSkips() const { return nSubRes; }
  size_t cornerKeeps() const { return nCornerKeep; }
  /// hits per launched neutral (H). With every sticking at zero on a frozen
  /// surface this is H0, and p = 1 - 1/H0.
  double hitsPerLaunch() const {
    return nLaunch ? double(nHitN) / double(nLaunch) : 0.0;
  }
  size_t settleOntoBare() const { return nSettleOntoBare; }

  /// The ion normal at ionNormR_, CACHED per cell: the face-normal average
  /// over a disk of ionNormR_ cells, the level set's averaged normal on the
  /// cells (the segmented plane fit reads a leaning foot steeper than the
  /// surface), cached by the cell set
  /// (viennacs::VoxelInteraction::avgNormalCached). THE PARALLEL PHASE
  /// (tlRecord_) only reads the cache: an entry it computes or refreshes goes
  /// to the thread's buffer, and parApply writes it in serially.
  size_t ionFitQuiet() const { return interaction_.avgNormalQuiet(); }
  size_t ionFitHits() const { return interaction_.avgNormalHits(); }
  size_t ionFitMisses() const { return interaction_.avgNormalMisses(); }
  /// A write of the fill: stamped and reported to the incremental passes of
  /// the interaction, and reported to the surface.
  void touchFill(const std::array<int, D> &at) {
    const int cid = interaction_.noteWrite(at);
    if (cid >= 0)
      surface_.report(cid);
  }
  viennacore::Vec3D<NumericType> ionFitNormal(const std::array<int, D> &idx) {
    return interaction_.avgNormalCached(idx, ionNormR_, tlRecord_,
                                        tlRecord_ ? &tlBuf_->fit : nullptr);
  }
  /// The estimator's normal at every surface cell, for validation against a
  /// geometry whose angle is known analytically. Sampling it through ion
  /// impacts instead carries the ion statistics; this does not.
  ///
  /// On all threads: every surface cell writes only its own
  /// value, and a normal computed on its first read here is published
  /// as in a batch (VoxelInteraction::cachedNormal), so the values are those
  /// of one thread. Those first reads count with their share of the loop's
  /// wall time, as in parRun.
  void fillNormalZ(std::vector<NumericType> &nz);
  /// R11, THE OXIDE'S LOSS PER UNIT TIME (SiO -> O + * of the SF6/O2
  /// mechanism, Belen's O* loss): every exposed cell in the oxidised state
  /// turns bare with the probability 1 - exp(-rate dt), once per step. The
  /// cells are visited on all threads when there are many, and each draws its
  /// number from a generator keyed by the seed, the pass and its cell id
  /// (viennacore::keyedUniform), so the cells that turn bare do not depend on
  /// the threads or their order. Returns the cells that turned bare.
  size_t oxideLoss(NumericType rate, NumericType dt);
  /// Thermal steps of the mechanism mode. A step with a rate constant k and
  /// neither a gas nor an ion fires on every exposed cell at the level set's
  /// rate law per site, k prod_i theta_i^m_i theta_free^m_free with the
  /// coverages of the cell's counts, times the sites of its face, nu = sigma0
  /// dx^2 before rounding. This rule for a rate constant keeps the ratio to
  /// the arrival-driven steps, since a cell receives the arrivals of its face.
  /// The events of a step of dt on a cell follow a Poisson distribution with
  /// that mean; they are drawn on all threads (viennacore::keyedUniform of the seed, the
  /// pass, the cell and the step), and carried out afterwards in the order of
  /// the cells and steps, one after another while the cell allows them
  /// (mFire), as the events of an arrival: the stoichiometry on the counts and
  /// the solid by the volume rule; the products leave the surface, as in the
  /// level set, unless setThermalProducts(true). The cells and the events do
  /// not depend on the threads.
  void mechThermal(NumericType dt);
  /// The hit a thermal step fires with: the cell, and the exposed face whose
  /// outward normal is closest to the cell's surface normal (the interface
  /// average of the re-emission), its centre the contact point, where a
  /// deposition grows. False when the cell has no face to a gas cell.
  bool thermalHit(int id, const std::array<int, D> &at,
                  viennaray::CellHit<NumericType, D> &h);
  /// Per-cell arrivals accumulated while the surface MOVES are meaningless:
  /// a floor cell exists for one step of the descent while a wall cell stays
  /// exposed for the whole run, so the ratio measures exposure time, not flux.
  /// Reset at the start of a frozen window and the tally is the flux.
  /// Every tally sized to the cell count before a step, so that a species
  /// that never arrives (NO_O2, NO_ION) reads as zero arrivals. Sized only at
  /// a species' first hit, it would leave an EMPTY vector that the per-cell
  /// flux output indexes past.
  void sizeHitTally();
  void resetHitTally() { hitO_.assign(fill_->size(), 0); hitF_.assign(fill_->size(), 0);
                        hitIon_.assign(fill_->size(), 0);
                        hitIonY_.assign(fill_->size(), 0.0);
                        hitIonNz_.assign(fill_->size(), 0.0);
                        hitIonCos_.assign(fill_->size(), 0.0);
                        hitIonCos2_.assign(fill_->size(), 0.0);
                        hitIonYsp_.assign(fill_->size(), 0.0); }
  const std::vector<double> &ionNzPerCell() const { return hitIonNz_; }
  const std::vector<double> &ionCosPerCell() const { return hitIonCos_; }
  const std::vector<double> &ionCos2PerCell() const { return hitIonCos2_; }
  const std::vector<double> &ionYspPerCell() const { return hitIonYsp_; }
  const std::vector<double> &ionYieldPerCell() const { return hitIonY_; }
  const std::vector<size_t> &ionHitsPerCell() const { return hitIon_; }
  /// Fractional-ledger audit: what the yields ASKED for, versus what the
  /// lattice could actually give up. A large gap means removeNearby ran out
  /// of exposed cells inside the damage ball (the cascade can be pushed only
  /// across the surface and never into the volume), so the credit is carried
  /// rather than spent and the channel silently under-etches.
  double atomsAsked() const { return atomsOwed; }
  size_t removeFails() const { return nRemoveFail; }
  const std::vector<size_t> &neutralHitsO() const { return hitO_; }
  const std::vector<size_t> &neutralHitsF() const { return hitF_; }
  NumericType ionFlux() const { return p_.fluxIon; }

  // ---- MECHANISM MODE ------------------------------------------------------
  //
  // The cell set uses the same chemistry data files as the level set. The
  // driver hands over the ChemicalMechanism that the
  // level set reads from the same ViennaChem JSON, as the plain tables below,
  // and the cell set then takes ALL its chemistry from them: the gases and
  // their fluxes, every step's constant per material, its coverage and
  // free-site factors and stoichiometry, the ion yields with their angular
  // laws and per-material values, the ion source and its reflection, and the
  // solids with their densities.
  //
  // A cell carries the level set's coverages as whole numbers of adsorbates
  // on its sites. The sites per cell are the mechanism's site density times
  // the cell face, 5.44e15 /cm2 x (0.271 nm)^2 = 4.0 for the Cl2 mechanisms,
  // the four sites the halogen cascade always counted. An arrival reacts
  // with the probability the level set's rate law gives per arriving
  // particle for that cell: the step's constant times its coverage factors
  // (count / sites) and free-site factor, over the steps that consume the
  // gas; anything else reflects. An ion super-particle fires each ion step
  // drawCount(Y / ionWeight) times, Y the step's yield at the impact times
  // its coverage factors. A step applies its stoichiometry to the counts and
  // its solid atoms through the per-event volume rule: a removal takes whole
  // cells of that solid (atoms over the atoms one cell holds), a deposition
  // grows cells of the film (depositAt, its own density). The mask is never
  // removed. A thermal step, with neither a gas nor an ion, fires with time on
  // the exposed cells (mechThermal).
  struct MechReaction {
    std::string eq;
    int gas = -1;    ///< the traced neutral it consumes; -1 for an ion step
    int yield = -1;  ///< index into MechTables::yields for an ion step
    NumericType k = 0;                                  ///< constant, default
    std::vector<std::pair<int, NumericType>> kMat;      ///< (material id, k)
    std::vector<std::pair<int, int>> cov;               ///< (coverage, exp)
    int freeExp = 0;
    std::vector<int> nu;              ///< count change per coverage per event
    std::vector<NumericType> solid;   ///< units of each solid per event
    /// set by setMechanism: the cells one event adds or takes (largest over
    /// its solids), e.g. 2.28 for a unit of Guo's film at 0.271 nm, 1 for Si
    NumericType cells = 0;
    /// the traced gases one event releases, one entry per molecule,
    /// launched from the reacting cell and traced like any
    /// neutral, so that etch products can redeposit (Guo et al. 2024, Table 2)
    std::vector<int> emit;
  };
  struct MechYield {
    NumericType A = 0, Eth = 0, B = 0;
    bool enhanced = false;
    int law = 0;   ///< IonYield::angularLaw: 0 default forms, 1 guo-sawin-2009
    std::vector<std::tuple<int, NumericType, NumericType>> mat; ///< (id, A, Eth)
  };
  struct MechGas {
    std::string name;
    NumericType flux = 0;       ///< 1e15 /cm2/s, as the level set's source
    NumericType radiusNm = -1;  ///< transport radius; < 0: particleSize_
    std::vector<int> rx;        ///< the steps that consume it
    /// set by setMechanism for a gas that deposits: one unit of its solid fills
    /// depCells cells (2.28 for Guo's film at 0.271 nm); it is traced as mult =
    /// ceil(depCells) particles per molecule, each placing ONE cell with
    /// probability depCells / mult (3 particles with 2.28/3 each for Guo's
    /// film)
    int mult = 1;
    NumericType depCells = 0;
  };
  struct MechTables {
    std::vector<std::string> coverages;
    NumericType sitesPerNm2 = 0;   ///< the mechanism's site density
    std::vector<MechGas> gases;
    std::vector<MechReaction> reactions;
    std::vector<MechYield> yields;
    std::vector<int> ionRx;        ///< the ion steps, in file order
    std::vector<int> thermalRx;    ///< the thermal steps (no gas, no ion)
    NumericType ionFlux = 0, meanEnergy = 100, sigmaEnergy = 0, ionExponent = 500;
    NumericType thetaRMin = 70, thetaRMax = 90, minAngle = 80, inflectAngle = 89,
                n_l = 10;
    std::vector<std::string> solids;
    std::vector<NumericType> rhoPerNm3;  ///< density of each solid
    int filmSolid = -1;     ///< the solid that deposits, grown as filmMaterial
    int bulkSolid = 0;      ///< the solid every other non-mask cell is
    int filmMaterial = -1;  ///< material id of the film cells
  };

  /// The cell set's tables of a mechanism, so that the cell set uses the same
  /// chemistry data files as the level set. They are the tables of
  /// VoxelPMC::setMechanism from the level set's own mechanism. The constants
  /// are evaluated per material, at the mechanism's temperature, for every
  /// material in the cell set (`cellMaterials`) and for the film (Polymer, the
  /// material the level set's film takes). The traced gases keep the
  /// mechanism's order; `radiiNm` gives a gas its radius for the transport by
  /// name, and a gas not listed traces with the particle size. A step that
  /// consumes no traced gas and no ion is thermal and fires with time on the
  /// exposed cells (VoxelPMC::mechThermal); the traced gases a step releases are
  /// launched from the reacting cell.
  static MechTables
  mechanismTablesOf(const ChemicalMechanism<NumericType> &mech,
                    const std::vector<int> &cellMaterials,
                    const std::map<std::string, NumericType> &radiiNm = {});

  bool mechanismMode() const { return mech_; }
  bool thermalProducts() const { return thermalProducts_; }
  int parallelThreads() const { return par_; }
  /// whether the parallel transport runs (it refuses the serial-only tallies)
  bool parallelActive() const { return parActive(); }
  int carrySegments() const { return carryK_; }
  /// The flights still carried after the last step (PMC_CARRY) to their end:
  /// a step of no time, with no new particles and no limit on the segments.
  void finishFlights() {
    if (carry_.empty() && carryIn_.empty())
      return;
    finishing_ = true;
    step(NumericType(0));
    finishing_ = false;
  }
  int mechanismSitesPerCell() const { return mC_; }
  const std::vector<size_t> &mechanismEvents() const { return nMechRx_; }
  const MechTables &mechanismTables() const { return mt_; }
  /// the adsorbates of coverage species i (in the order of
  /// mechanismTables().coverages) on cell id, a whole number of its
  /// mechanismSitesPerCell() sites
  int mechanismCount(int id, int i) const { return mCount(id, i); }
  /// every adsorbate held anywhere, per species: on exposed substrate cells,
  /// on buried solid cells, on gas cells (must be none)
  std::vector<size_t> mechanismInventory() const;
  /// the mean coverage of every species over the exposed substrate cells (not
  /// mask, not film), then the number of those cells and of exposed film cells
  std::vector<NumericType> mechanismSurfaceCoverage() const;

private:
  bool mech_ = false;
  MechTables mt_;
  int mC_ = 4;                        ///< sites per cell face
  NumericType mNu_ = 4;               ///< ... before rounding (mechThermal)
  bool thermalProducts_ = false;      ///< products of thermal steps traced
  bool shareIonsOnly_ = true;         ///< share adsorbates only on ion removals
  bool settleBareByCov_ = true;       ///< settling: bare = no adsorbate
  int mNC_ = 0;                       ///< coverage species
  std::vector<std::uint8_t> mcount_;  ///< mNC_ adsorbate counts per cell
  int mGasNow_ = -1;                  ///< the gas deliver() is tracing
  /// Products in flight. A step that releases a traced gas (an etch product
  /// such as SiCl, or Cl) queues it here with a start point in
  /// the gas beside the reacting cell and a cosine direction about the local
  /// normal, taken before the step changes the surface. deliver() traces the
  /// queue between its particles, each product as a neutral of its own gas.
  struct MechEmit {
    int gas;
    std::array<NumericType, D> o, d;
    std::array<int, D> left{};  ///< turned back in a batch: the cell it left
    bool reemitted = false;     ///< ... and re-emitted from it (parReflect)
    int bounce0 = 0;            ///< carried (PMC_CARRY): its decisions so far
  };
  std::vector<MechEmit> mEmit_;
  /// A FLIGHT CARRIED into the next step (PMC_CARRY): where it was re-emitted,
  /// the species whose batch resumes it (the gas in the mechanism mode, else
  /// the state deliver() was called with) and its particle in the batch, which
  /// orders the carried flights for any number of threads.
  struct Carry {
    MechEmit m;
    int species = 0;
    long long part = 0;
  };
  int carryK_ = 0;              ///< segments of a flight per batch, 0 = no limit
  bool finishing_ = false;      ///< finishFlights(): no source, no limit
  std::vector<Carry> carry_;    ///< carried in this step, for the next one
  std::vector<Carry> carryIn_;  ///< carried into this step, not yet resumed

  // ---- PARALLEL TRANSPORT ----
  // The particles of one species (one gas of the mechanism, or the ions) of a
  // step are traced in parallel on the surface and the states as they stand
  // at the start of the batch: a reaction decision only READS state and
  // records an event (tlRecord_). The events are then applied one by one, in
  // random order, each against the cell as it is by then (parApply), through
  // the same commits the serial transport calls (mFire, mIonHit, casOCommit,
  // casFCommit, depositAt, cvdCommit, simpleCommit, simpleRemoveCommit,
  // cascadeIonImpact, flatIonImpact). A neutral whose cell no longer allows its
  // step is turned back as a reflection from its impact, and one whose cell
  // has gone flies on through the gap. What the applied events release
  // (products) or turn back is traced in the next parallel batch, until
  // nothing is left (parDrain).
  // Thread safety: each particle draws from its own stream (rngT, reflT),
  // keyed by a number the batch takes from the run's generator, and the
  // threads take the particles as they become free (viennaray::
  // launchParticles). The events are put in the order of their particles
  // before they are shuffled, so a run ends with the same cells for any
  // number of threads. One thread takes the batches as well, because the serial
  // transport, which applies each event as it is drawn, ends with other
  // cells than the batches; it runs only with a serial-only tally. The cache
  // of ion normals is only read in the parallel phase and its new entries are
  // merged serially; the plane fits keep their scratch per thread
  // (VoxelInteraction). The
  // DIAGNOSTIC COUNTERS of the transport (nHitN, nBounce, nEscape, nLaunch,
  // nHopHidden, ...) are plain integers incremented from every thread: in
  // parallel mode they are not synchronised and may undercount; nothing
  // they hold enters the physics. The per-hit diagnostics that allocate,
  // append or sum into arrays are skipped in the parallel phase, and the
  // parallel mode is not used with hit tallies (parActive).
  int par_ = 1;
  /// what a recorded event commits when it is applied
  enum : std::uint8_t {
    kMech = 0,     ///< a step of the mechanism file, neutral or ion (mFire, mIonHit)
    kCasO,         ///< cascade: O makes SiO on a bare site (casOCommit)
    kCasF,         ///< cascade: F takes one step or completes SiF4 (casFCommit)
    kDeposit,      ///< conformal deposition: the precursor grows film (depositAt)
    kCvd,          ///< silane: SiH3* on a free site, H* on its mate (cvdCommit)
    kSimple,       ///< single species: the particle takes its atoms (simpleCommit)
    kSimpleRemove, ///< single species: the particle takes the cell (simpleRemoveCommit)
    kIon           ///< cascade or flat ion impact (cascadeIonImpact, flatIonImpact)
  };
  struct ParEvent {
    std::uint8_t kind = kMech;
    bool ion = false;                        ///< kMech: an ion step
    int r = -1, gas = -1;
    int bounce = 0;                          ///< reflections before this impact
    long long part = 0;                      ///< its particle in the batch (orders the events)
    NumericType mult = 1, pRec = 0;          ///< neutral: split, step probability
    viennaray::CellHit<NumericType, D> h;    ///< the impact
    std::array<int, D> site{};               ///< neutral: the reacting cell
    std::array<int, D> mate{};               ///< silane: the cell for H*
    std::array<NumericType, D> dir{};
    NumericType E = 0, cosT = 0;             ///< ion
    /// picked on the threads: kIon in the cascade, site is the
    /// cell of the collision cascade the hop chose; kDeposit, mate is the
    /// growth site by coordination. Applied if still valid, else picked again.
    bool picked = false;
  };
  struct ParBuf {
    std::vector<ParEvent> ev;
    std::vector<Carry> carry;  ///< flights carried into the next step (PMC_CARRY)
    /// ion normals to cache
    std::vector<typename viennacs::VoxelInteraction<NumericType, D>::AvgNormalWrite> fit;
  };
  std::vector<ParBuf> parBuf_;
  /// in a batch the stream of the particle a thread traces and its index,
  /// which orders the batch's events (parRecord, parApply)
  inline static thread_local viennacore::PhiloxRNG *tlPart_ = nullptr;
  inline static thread_local long long tlIndex_ = 0;
  inline static thread_local DrawRng tlDraw_{};
  inline static thread_local bool tlRecord_ = false;
  inline static thread_local ParBuf *tlBuf_ = nullptr;

  bool parActive() const {
    return par_ >= 1 && !hitTally_;
  }
  /// one event buffer per thread (the particles bring their own streams);
  /// the ion-normal cache sized before any thread reads it
  void parSetup() {
    const int T = par_;
    if (static_cast<int>(parBuf_.size()) != T)
      parBuf_.assign(static_cast<size_t>(T), ParBuf{});
    interaction_.prepareAvgNormalCache();
  }
  /// an event of the parallel phase into the thread's buffer
  void parRecord(std::uint8_t kind, const viennaray::CellHit<NumericType, D> &h,
                 const std::array<NumericType, D> &dir,
                 const std::array<int, D> &site, NumericType pRec = 0,
                 const std::array<int, D> &mate = {}, int bounce = 0);
  /// an event of the parallel phase into the thread's buffer, stamped with
  /// the index of its particle, by which parApply orders the batch: every
  /// recorded event goes through here
  void parPush(ParEvent &ev) {
    ev.part = tlIndex_;
    tlBuf_->ev.push_back(ev);
  }
  /// a neutral re-emitted at its carryK_-th decision in a batch: the rest of
  /// its flight, from where it was re-emitted, into the thread's buffer
  void parCarry(const std::array<NumericType, D> &o,
                const std::array<NumericType, D> &d,
                const std::array<int, D> &left, int decisions, int species);
  /// the batch's carried flights into carry_, in the order of their particles
  void parCollectCarry();
  /// fn(i) for i < count on the threads, each particle with its own stream
  /// (rngT, reflT), each thread in recording mode with its own buffer
  /// The clock of a batch: each thread clocks its own busy time,
  /// and the normals computed on first read in the batch (lazyNormalSeconds,
  /// summed over the threads) count with their share of that busy time in
  /// the batch's wall time (tParLazyWall).
  template <class F> void parRun(long long count, F &&fn);
  /// The recorded events, serially: the ion normals into the cache first
  /// (they belong to the surface the batch saw, and their epochs say so), then
  /// the events in random order, shuffled from the order of their particles.
  void parApply();
  /// A recorded neutral step of the mechanism against the cell as it is now:
  /// the cell must still be solid, and the step fires with the probability it
  /// has now, thinned from the one it was drawn with (no more, the draw is
  /// spent). Otherwise the neutral reflects, as serially when mFire declines.
  void parApplyMech(const ParEvent &e);
  /// A recorded neutral of the other modes against the cell as it is now,
  /// through the commit the serial transport calls. False when the cell no
  /// longer allows the step: the neutral then reflects (parReflect). A
  /// particle whose cell has gone flies on through the gap, as serially.
  bool parApplyNeutral(const ParEvent &e);
  /// a neutral whose impact cell has gone flies on through the gap, as the
  /// serial transport carries it on (passThrough), in the next batch
  void parFlyOn(const ParEvent &e) {
    MechEmit m{e.gas, {}, e.dir};
    tracer_.passThrough(e.h, e.dir, m.o);
    mEmit_.push_back(m);
  }
  /// A neutral the cell no longer allows reflects, as serially: it is
  /// re-emitted from its impact into the next batch, where the re-hit rule
  /// applies to the cell it left, or flies on through the place where its
  /// impact cell stood.
  void parReflect(const ParEvent &e);
  /// What the applied events released or turned back, in parallel batches
  /// until none is left. In the mechanism mode gas by gas, each with its own
  /// radius; otherwise all of the species being delivered, at its radius.
  template <class NF> void parDrain(NF &neutralPath);
  /// deliver() in parallel: the n particles of this species in one parallel
  /// batch, the events applied, then the drain. The flights of the species
  /// carried over the last step (PMC_CARRY) go on in the same batch, after
  /// the n new particles, each from where it was re-emitted, as the drain
  /// resumes a neutral turned back.
  template <class NF, class IF>
  void parDeliver(long long n, NumericType power, bool ion, NF &neutralPath,
                  IF &ionPath, int species);
  // ---- THE COMMITS of the neutral steps outside the mechanism mode: the
  // serial transport calls them where a step fires, and the parallel batches
  // when they apply its event (parApplyNeutral).
  /// cascade: O on a bare site makes SiO
  void casOCommit(int sid, const std::array<int, D> &site) {
    state_[sid] = Oxidised;
    oxidisedSeen_ = true;
    ++nAdsO;
  }
  /// cascade: F takes one step of the cell, or completes SiF4, which leaves
  /// with the silicon
  void casFCommit(int sid, const std::array<int, D> &site);
  /// silane R1: SiH3* on the site, H* on its mate
  void cvdCommit(int sid, int mid) {
    cvdSet(sid, Silyl);
    cvdSet(mid, Hydrogenated);
    ++nCvdAds;
  }
  /// single species: the consumed particle takes simpleAtoms_ atoms at h.
  /// False when nothing was removed because the cell had gone: the particle
  /// has not reacted and flies on. removeAtoms returns false for TWO different
  /// reasons: the event-wise draw legitimately asked for no cell this time
  /// (normal whenever rho*dx^D > 1), or a removal was attempted and no
  /// eligible cell existed. Only the second means the particle has not
  /// reacted. nRemoveFail moves only in that case, so compare it across the
  /// call.
  bool simpleCommit(const viennaray::CellHit<NumericType, D> &h, int bounce);
  /// single species without separate sticking: the cell hit goes
  void simpleRemoveCommit(const viennaray::CellHit<NumericType, D> &h,
                          int bounce) {
    removalTally_ = &remTh;
    if (bounce == 0) ++nRem0; else ++nRemB;
    removeCellAt(h.index);
  }
  /// THE CASCADE'S ION IMPACT at h (energy E, cosine cosT), as the ion path
  /// calls it serially and the parallel batches apply it (kIon). `picked`:
  /// the cell the hop chose in the batch, taken while it is still one the
  /// hop could choose (solid, not mask, exposed); otherwise the hop picks
  /// again on the surface as it is now.
  void cascadeIonImpact(const viennaray::CellHit<NumericType, D> &h,
                        NumericType E, NumericType cosT,
                        const std::array<int, D> *picked = nullptr);
  /// THE ION IMPACT without the cascade (sputtering, ion-enhanced removal on
  /// fluorinated cells, the swept clearing), serial or applied from a batch
  void flatIonImpact(const viennaray::CellHit<NumericType, D> &h,
                     NumericType E, NumericType cosT, int bounce);
  /// the transport radius of gas g, or of the ions for g < 0
  NumericType mRadiusOf(int g) const {
    if (g >= 0 && g < static_cast<int>(mt_.gases.size()))
      return mt_.gases[g].radiusNm >= NumericType(0) ? mt_.gases[g].radiusNm
                                                    : particleSize_ * delta();
    return NumericType(0);
  }
  std::vector<NumericType> mUnitsPerCell_;
  int onlyMaterial_ = -1;             ///< removeNearby: only this material

  NumericType mK(const MechReaction &r, int mat) const {
    for (const auto &km : r.kMat)
      if (km.first == mat) return km.second;
    return r.k;
  }
  int mCount(int id, int i) const { return mcount_[size_t(id) * mNC_ + i]; }
  NumericType mFree(int id) const {
    int s = 0;
    for (int i = 0; i < mNC_; ++i) s += mCount(id, i);
    return NumericType(std::max(0, mC_ - s)) / mC_;
  }
  /// the step's coverage and free-site factors on cell id
  NumericType mCovPart(const MechReaction &r, int id) const;
  /// a cell whose counts or material changed, for the GPU's copy
  void mNote(int id) {
    if (gpuTrackMech_ && id >= 0)
      gpuMechDirty_.push_back(static_cast<unsigned int>(id));
  }
  void mClear(int id) {
    if (mech_ && id >= 0) {
      if (mNC_ > 0)
        std::fill_n(mcount_.begin() + size_t(id) * mNC_, mNC_, std::uint8_t(0));
      mNote(id); // also its material, which a caller may just have set
    }
  }
  void mCopy(int from, int to) {
    if (!mech_ || from < 0 || to < 0) return;
    for (int i = 0; i < mNC_; ++i)
      mcount_[size_t(to) * mNC_ + i] = mcount_[size_t(from) * mNC_ + i];
    mNote(to);
  }
  /// whether the settling counts cell id as bare: the cascade state, or in
  /// the mechanism mode with settleBareByCov_ no adsorbate on the cell
  bool settleBare(int id) const {
    if (mech_ && settleBareByCov_) {
      for (int i = 0; i < mNC_; ++i)
        if (mcount_[size_t(id) * mNC_ + i]) return false;
      return true;
    }
    return state_[id] == Bare;
  }
  /// the solid cell id is made of: -1 for the mask (never removed)
  int mSolidOf(int id) const {
    if (id < 0 || !cells_.solid(id) || isMask(id)) return -1;
    if (mt_.filmSolid >= 0 && (*material_)[id] == mt_.filmMaterial)
      return mt_.filmSolid;
    return mt_.bulkSolid;
  }
  /// the yield of ion step r's channel at the impact, on material mat
  NumericType mYield(const MechYield &y, int mat, NumericType E,
                     NumericType cosT) const;
  /// The uncovered cell uid (at `at`) and the exposed cells of its material in
  /// its 3^D neighbourhood share their adsorbates evenly: per species the
  /// total is dealt out, the same whole number to each, the remainder one by
  /// one to cells drawn at random among those with a free site. Nothing is
  /// created or lost; no cell holds more than its sites.
  void mMixAround(const std::array<int, D> &at, int uid);

  /// ONE EVENT of step r at the cell `at` (h: the hit, for a deposition).
  /// False when it cannot happen there: the cell holds none of the solid it
  /// removes, or is no longer solid, or lacks the adsorbates it consumes
  /// without removing the cell.
  bool mFire(int r, const viennaray::CellHit<NumericType, D> &h,
             const std::array<NumericType, D> &dir, bool byIon,
             NumericType split = 1, bool products = true);
  /// A neutral of gas mGasNow_ arriving on the cell h: react or not. The
  /// reaction site is the cell hit, or on the substrate one picked by the
  /// same spreading as the cascade's (hopSite); mask cells react in place.
  bool mNeutralHit(const viennaray::CellHit<NumericType, D> &h,
                   const std::array<NumericType, D> &dir);
  /// An ion super-particle at the impact h (energy E, cosine cosT): every ion
  /// step fires drawCount(Y / ionWeight_) times, Y its yield on the reaction
  /// site's material times its constant and coverage factors there, all taken
  /// from the counts before any of them fires.
  void mIonHit(const viennaray::CellHit<NumericType, D> &h,
               const std::array<NumericType, D> &dir, NumericType E,
               NumericType cosT);

public:
  const FCParameters &fcParameters() const { return fc_; }
  NumericType cvdRelaxSphere() const { return cvdRelaxSphere_; }
  bool cvd() const { return cvd_; }
  NumericType cvdMixing() const { return cvdMix_; }
  /// Exposed non-mask cells that are free, SiH3* and H*.
  std::array<size_t, 3> cvdCensus() const;
  bool deposition() const { return deposit_; }
  size_t depositedCells() const { return depositedCells_; }
  /// removal probability per hit, set so ONE hit per particle reproduces
  /// the analytic blanket rate: s0*(1-theta)/4 atoms, over rho*dx^D per cell
  NumericType simpleRemoveP() const {
    const NumericType a = p_.fluxF * p_.stickF;
    const NumericType th = a / (a + 4 * p_.kSigma);
    return p_.stickF * (1 - th) / 4 / (p_.rho * cellVolume());
  }
  NumericType ionEnhancedStepFull() const { return ieStepFull_; }
  int ionEnhancedAngularLaw() const { return ieAngLaw_; }
  int sputterAngularLaw() const { return spAngLaw_; }
  int cascadeN() const { return cascadeTop_ + 1; }
  NumericType cascadeP(int step) const { return cascadeP_[step]; }
  /// sum(1/p_i), the only combination of the four the blanket rate sees
  NumericType cascadeHarmonic() const {
    NumericType h = 0;
    for (int k = 0; k <= cascadeTop_; ++k)
      h += cascadeP_[k] > NumericType(0) ? 1 / cascadeP_[k] : NumericType(0);
    return h;
  }
  /// the sum(1/p_i) that reproduces the reference k_sigma blanket
  NumericType cascadeHarmonicTarget() const {
    const NumericType a = p_.fluxF * p_.stickF;
    const NumericType th = a / (a + 4 * p_.kSigma);
    const NumericType v = p_.kSigma * th * p_.sigma0 / p_.rho;
    return v > NumericType(0) ? p_.fluxF * p_.sigma0 / (p_.rho * v)
                              : NumericType(0);
  }
  bool cascade() const { return cascade_; }
  /// per-cell bonded-fluorine count, 0..4 (the cascade's identity field)
  const std::vector<std::uint8_t> &fluorCount() const { return nF_; }
  /// Exposed cells by identity: [0..4] = Si, SiF, SiF2, SiF3, SiF4, [5] = SiO.
  /// This IS the coverage, counted rather than solved.
  std::vector<size_t> cascadeCensus() const;
  /// atoms per cell. The cascade is only self-consistent at 1.
  NumericType atomsPerCellNow() const {
    return p_.rho * cellVolume();
  }
  /// The blanket rate this cascade predicts, in nm/s, from the chain alone.
  /// A cell completes the chain after sum(1/p_i) fluorine arrivals on
  /// average, which gives
  ///     R = fluxF * sigma0 / (rho * sum(1/p_i)).
  /// Compare with k_sigma*sigma0*theta_F/rho, the continuum's own blanket;
  /// cascadeHarmonicTarget() is the sum(1/p_i) at which the two agree.
  NumericType cascadeBlanketRate() const {
    const NumericType h = cascadeHarmonic();
    return h > NumericType(0) ? p_.fluxF * p_.sigma0 / (p_.rho * h)
                              : NumericType(0);
  }
  viennaray::TraversalEngine traversalEngine() const {
    return tracer_.traversalEngine(); }
  size_t removedCells() const { return removedCells_; }
  const std::vector<std::uint8_t> &states() const { return state_; }


  /// theta_F, theta_O (counted, never stored)
  std::array<NumericType, 2> coverages() const;


  // ------------------------------------------------------------ fluorocarbon
  // Both ask solid() as well as the label. removeCellAt empties a cell but
  // leaves its material alone, so an etched polymer cell still reads Polymer
  // and an etched oxide cell still reads SiO2. Without the solid() test the F
  // walk spends its events on cells that are already gas and the ion walk
  // proceeds as if it were still inside the film, so the thickness balance
  // never closes and the polymer grows without limit.
  bool isPolymer(int id) const {
    return id >= 0 && cells_.solid(id) &&
           (*material_)[id] == static_cast<int>(Material::Polymer);
  }
  bool isOxide(int id) const {
    return id >= 0 && cells_.solid(id) &&
           (*material_)[id] == static_cast<int>(Material::SiO2);
  }
  /// Eq. (3): an ion probability at energy E.
  NumericType pIonE(NumericType p0, NumericType E) const {
    const NumericType num = std::sqrt(std::max(E, NumericType(0))) -
                            std::sqrt(fc_.Eth);
    if (num <= 0) return 0;
    return p0 * num / (std::sqrt(fc_.Er) - std::sqrt(fc_.Eth));
  }
  /// Eq. (4): low-energy activation of a polymerisation site.
  NumericType kActE(NumericType E) const {
    return fc_.kAct * std::max(NumericType(0), NumericType(1) - E / fc_.Ec);
  }
  /// Every carbon the lattice is holding: whole cells, the part-eaten cells
  /// on the ledger, and the credit banked in gas cells that has not yet
  /// become a cell. Against the in/out tally this is a closed mass balance,
  /// so any gap between them is a leak.
  double polymerCarbons() const;

  /// Polymer monolayers standing over the wafer at this column, only reported
  /// and never used to scale a rate. It is [P] of Eq. (5), measured on a model
  /// that does not need it.
  NumericType polymerMonolayers() const;

  /// Take `atoms` out of the film, at the outermost polymer cell of the column
  /// the event happened in.
  ///
  /// SUB-CELL, symmetric with depositAt. Table I's probabilities are per event
  /// and one event takes one carbon-bearing unit, not one cell. Flipping a
  /// whole cell per event instead makes removal 1.5 times stronger than
  /// deposition at dx = 0.3 nm, where a cell holds only 1.5 carbons: growth
  /// alone builds a film of packing 0.82, and switching the consumption
  /// channels on takes it to 0.51 and chews the oxide into a 3 nm rough band.
  /// The asymmetry is invisible at dx = 1 nm with 50 atoms in a cell, which is
  /// why the SF6/O2 arm never showed it.
  /// Returns the atoms it actually took, which is not always what was asked
  /// for: the walk can run out of material to debit. The caller must tally
  /// the returned amount. Assuming one carbon per event when the debit falls
  /// short over-counts consumption, which appears as a 32 % hole in a mass
  /// balance that is otherwise closed.
  NumericType removeAtomsAt(std::array<int, D> cell,
                            const std::array<NumericType, D> &dir,
                            NumericType atoms, NumericType rho, bool polymer);

  /// One carbon out of the film, at the cell the ray entered it through.
  ///
  /// firstHit already returns the outermost solid cell along the ray, so that
  /// IS the top of the film as this particle sees it. Walking back from where
  /// the reaction happened instead follows -dir diagonally out of the column
  /// and stops at the first void it meets, so the cell taken is an interior
  /// one beside a hole and the hole grows: the film stayed at packing 0.53
  /// while growth alone gives 0.82.
  bool removeOutermostPolymer(const std::array<int, D> &entry,
                              const std::array<NumericType, D> &dir);

  /// Walk the film from `entry` along `dir`. True when a species with mean
  /// diffusion depth `range` gets through to the wafer, and then `wafer` is
  /// the cell it lands on.
  bool reachesWafer(const std::array<int, D> &entry,
                    const std::array<NumericType, D> &dir, NumericType range,
                    std::array<int, D> &wafer);

  bool isWafer(int id) const { return isOxide(id) || isSubstrate(id); }
  bool isSubstrate(int id) const {
    return id >= 0 && cells_.solid(id) &&
           (*material_)[id] == static_cast<int>(Material::Si);
  }
  NumericType waferRho(int id) const {
    return isSubstrate(id) ? fc_.rhoSi : fc_.rhoOxide;
  }

  /// The film RESTS on the wafer, so when the wafer recedes the film follows.
  ///
  /// The polymer-wafer channel takes an oxide cell from UNDER the film. Left
  /// alone, the film stays where it was and the surface pulls away beneath it:
  /// on the blanket the polymer ended up hanging in the gas 4 nm above an
  /// oxide that had receded to -5, so what looked like a porous film was
  /// mostly detached debris. Shift the contiguous polymer column down by one
  /// cell into the void instead.
  void collapsePolymerInto(std::array<int, D> hole,
                           const std::array<NumericType, D> &dir);

  /// One Si leaves the wafer at this cell, exposing fresh material under it.
  void etchWaferAt(const std::array<int, D> &cell,
                   const std::array<NumericType, D> &dir);

  /// TABLE I, the wafer's own chain, driven by an F atom.
  ///
  ///   F + SiF2CO2_s -> SiF3_s + CO2      F + SiF_s   -> SiF2_s
  ///   F + SiFCO2_s  -> SiF2_s + CO2      F + SiF2_s  -> SiF3_s
  ///   F + Si_s      -> SiF_s             F + SiF3_s  -> SiF4(g) + fresh site
  ///
  /// There is no F + SiO2_s step. On oxide the only way into the chain is a
  /// CF_x chemisorption, in line with the paper's point that SiO2 etching is a
  /// polymer-wafer interaction. The last step removes silicon with no ion
  /// involved, and is the etch path the reduced model was missing.
  bool fluorinateWafer(const std::array<int, D> &cell,
                       const std::array<NumericType, D> &dir);

  /// TABLE I, the wafer's chain driven by an ion that reached it.
  ///
  ///   ion + SiF_xCO2_s -> SiF_x_s + CO2                    p0 = 0.1
  ///   ion + SiF_x_s    -> SiF_(x+1)(g) + fresh site        p0 = 0.11
  ///   ion + P + SiO2_s -> SiF2(g) + CO2 + fresh site       p0 = 0.023
  bool ionOnWafer(const std::array<int, D> &cell,
                  const std::array<NumericType, D> &dir, NumericType E,
                  bool crossedPolymer,
                  const std::array<int, D> &filmEntry);

  /// One step of the fluorocarbon mechanism. Kept apart from step() rather
  /// than woven into it: the two share the transport and nothing else.
  void stepFluorocarbon(NumericType dt);

#ifdef VIENNACORE_COMPILE_GPU
  /// What the GPU's batches trace: the neutrals of a single species, of a
  /// deposition, of silane and of a mechanism, with their re-emission, and
  /// the ions of the mechanism mode, where the hit's normal is the
  /// interface-average estimator's (the GPU computes it as VoxelInteraction
  /// does, csLatticeNormals.hpp). The cascade and the fluorocarbon chemistry
  /// stay on the CPU threads. gpuUsable: the run has such batches, so the GPU
  /// follows the band (prepareBand).
  bool gpuUsable() const;
  bool gpuBatchReady(bool ion) const {
    if (!gpuUsable())
      return false;
    if (ion)
      return mech_; // the ions of the mechanism mode
    return deliverState_ == (cvd_ ? Silyl : Fluorinated);
  }
  /// A drain's neutrals on the GPU: what the batches of the species allow; in
  /// the mechanism mode whatever deliver() runs (the products of the ions
  /// too, since there the batch follows the gas instead of the deliver's
  /// state).
  bool gpuDrainReady() const {
    return gpuUsable() && (mech_ || deliverState_ == (cvd_ ? Silyl : Fluorinated));
  }
  /// The mechanism mode on the GPU: every gas's steps within the table's room
  /// (VoxelPMCMechStepGPU), with any number of coverage species
  /// (gpuMechWords).
  bool gpuMechFits() const;
  /// Why every batch runs on the CPU threads although the GPU is on (useGPU_
  /// and not gpuUsable), for the warning prepareBand prints once.
  std::string gpuFallbackReason() const;
  /// the words of a cell's coverage counts on the GPU: a byte per species,
  /// four to a word
  int gpuMechWordsPerCell() const { return std::max(1, (mNC_ + 3) / 4); }
  /// a cell's coverage counts packed for the GPU into gpuMechWordsPerCell()
  /// words from w on, species i in bits 8 (i % 4) of word i / 4
  void gpuMechWords(int id, unsigned int *w) const {
    const int W = gpuMechWordsPerCell();
    for (int k = 0; k < W; ++k)
      w[k] = 0;
    for (int i = 0; i < mNC_; ++i)
      w[i >> 2] |= static_cast<unsigned int>(mCount(id, i)) << (8 * (i & 3));
  }

  /// The writes of the fill since the GPU's last batch, which the interaction
  /// reports (touchFill) and forgets at its next prepare(): their cells' live
  /// flags go to the GPU with the next batch. Without the reports, every cell
  /// of the band is evaluated again.
  void gpuFollowWrites();

  /// the reach of a plane fit of the re-hit rule: the cells whose solid bits
  /// it reads lie within the fit's radius + 1 (the face neighbours of its
  /// cells), the seed's radius + 1 and the polling's 3 cells
  /// (csLatticeNormals.hpp, latticeFitNormal)
  int gpuFitReach() const {
    return std::max({reflectRadius_ + 1, interaction_.seedRadius() + 1, 3});
  }
  /// The entries of the table of fits that a write of cell `id` reaches: none
  /// unless the write turned the cell's solid bit, which is all a fit reads;
  /// else the cells within the fit's reach of it, inside the lattice (the
  /// table holds coordinates inside it only; across a mirrored side a write
  /// reaches no farther), each listed once per batch. A cell the site map does
  /// not hold clears the whole table.
  void gpuFitNote(int id);
  /// The table of fits for the next launch: built when the cells change (all
  /// entries cleared), cleared whole without the reports of the writes or
  /// when the fit's settings changed, else the entries the writes since the
  /// last batch reach.
  void gpuFitPrepare();

  /// The band on the GPU after the interaction's prepare(), as the CPU's trees
  /// follow it: the tracer's parts follow the band's changes; the
  /// mask goes in once per cell id; the GPU is set up at the first call.
  void gpuPrepare();

  /// One batch on the GPU of n source particles and the flights `car` carried
  /// into this step (PMC_CARRY), launched from their points after the source
  /// particles as parRun traces them: the writes since the last batch, a key
  /// from the run's generator (as parRun draws it), the CPU's events from the
  /// GPU's records, into a thread buffer for parApply, and the flights carried
  /// on into the next step, in the order of their particles, into carry_.
  void gpuBatchRun(long long n, NumericType power, const std::vector<Carry> &car,
                   int species, bool ion = false, bool drain = false);
#endif

  /// One step of `dt`: deliver the particles that arrive in that time, then
  /// fire the thermal events that occur in it.
  void step(NumericType dt);

private:
  /// THE SETTERS, called by configure() only (the struct is the way in)
  void setSputterAll(bool on) { sputterAll_ = on; }
  /// Incremental surface passes: the band and normal cache of the
  /// interaction, the timed SiO loss of the cascade and settleDetached follow
  /// the changed cells instead of reading the whole lattice every step, with
  /// identical results. The check compares every step with the full passes
  /// and aborts at the first difference.
  void setIncrementalCheck(bool on) {
    incCheck_ = on;
    interaction_.setIncrementalCheck(on);
    surface_.setCheck(on);
  }
  /// 2D as a slice of the 3D lattice, one cell thick (see depth()).
  void setSlice2D(bool on) { slice2D_ = on; }
  void setHopWeights(NumericType w0, NumericType w1, NumericType w2) {
    hopW_[0] = w0; hopW_[1] = w1; hopW_[2] = w2;
  }
  /// Split each ion into `w` super-particles.
  void setIonWeight(NumericType w) { ionWeight_ = w; }
  /// Sticking probability per hit, INDEPENDENT of how much is removed.
  /// s = 1 is then a genuine unity-sticking particle: never reflects, and
  /// removes simpleAtoms_ atoms rather than a whole cell.
  /// The single-species mode: a sticking that does not set the amount removed.
  /// It has no cascade (the cascade is the SF6/O2 and sputtering chemistry).
  void setSimpleStick(NumericType s) {
    simpleStick_ = s;
    if (s >= NumericType(0))
      setCascade(false);
  }
  /// Solid atoms one consumed particle carries off (1 = Si + F -> one atom).
  void setSimpleAtoms(NumericType a) { simpleAtoms_ = a; }
  /// Probability that a consumed particle removes anything. Scales the etch
  /// rate and leaves the transport untouched.
  void setSimpleReactP(NumericType p) { simpleReactP_ = p; }
  /// Trace the particles on the GPU (see useGPU_).
  void setUseGPU(bool on);
  /// THE PROFILE OF THE GPU'S FLIGHTS (PMC_GPUPROF, a diagnostic): every
  /// particle's cycles of the GPU's clock in its traversal and in the parts of
  /// its collision program, with its part traversals, side mirrors, segments
  /// and collision calls (ViennaRay CellSetProfile); summed over the particles
  /// and over the longest flight of each batch, which sets the batch's time.
  void setGpuProfile(bool on) { gpuProfile_ = on; }
  /// a drain's group of particles goes to the GPU from n particles on
  void setGpuDrainMin(long long n) { gpuDrainMin_ = n > 0 ? n : 1; }
  /// The table of the re-hit rule's plane fits on the GPU (PMC_GPUFITCACHE).
  /// The flights store each fit they compute per cell id and read it there
  /// later, until a write of the fills within the fit's reach clears it; the
  /// same values as without it.
  /// 0 off, 1 the table, 2 the table with the jobs that fill its cleared
  /// entries of exposed cells in the launches of neutrals
  void setGpuFitTable(int mode) {
    gpuFitTable_ = mode > 0;
    gpuFitJobsOn_ = mode > 1;
  }
  /// The mirror strip of the GPU, the mirrored sides in one traversal. Along
  /// a lateral axis on which the box is more than `ratio` times taller than
  /// wide (the trench slab's y axis), the cell set's mirror images across the
  /// sides are instances on the GPU, at most `cap` on either side, so that a
  /// segment crosses those sides inside one traversal; ratio 0: every side
  /// mirrored with a new query. Set before the first GPU batch.
  void setGpuMirrorStrip(double ratio, int cap) {
    gpuStripRatio_ = ratio;
    gpuStripCap_ = cap;
  }
  void setParticleSize(NumericType cells) {
    particleSize_ = cells > NumericType(0) ? cells : NumericType(0);
    tracer_.setParticleRadius(paddingRadius());
  }
  /// the ions' cosine law about the axis tilted by `degrees` from the
  /// downward source axis toward +x (ionTiltAngle); 0 keeps the source axis
  void setIonTilt(NumericType degrees) {
    if (!(std::abs(degrees) < NumericType(90)))
      throw std::invalid_argument(
          "VoxelPMC: ionTiltAngle must lie between -90 and 90 degrees");
    ionTilt_ = degrees;
    const NumericType a = degrees * NumericType(M_PI) / NumericType(180);
    viennacore::Vec3D<NumericType> axis{std::sin(a), NumericType(0),
                                        NumericType(0)};
    axis[D - 1] = -std::cos(a);
    ionSource_.setDirection(axis);
  }
  void setSpeciesRadiusNm(NumericType f, NumericType o) {
    radiusFnm_ = f;
    radiusOnm_ = o;
    tracer_.setParticleRadius(paddingRadius());
  }
  void setMaxBounce(int n) { kMaxBounce = n > 0 ? n : 1; }
  /// THE CLEAR RESTART of a re-emitted neutral (VoxelPMCParameters::emitClear)
  void setEmitClear(bool on) { emitClear_ = on; }
  /// the length (nm) a flight segment may travel across the mirrored sides,
  /// as side mirrors over the narrowest mirrored width of the lattice box
  void setMaxSideTravel(NumericType nm) {
    maxSideTravel_ = nm > NumericType(0) ? nm : NumericType(0);
    NumericType w = std::numeric_limits<NumericType>::max();
    for (int d = 0; d < D - 1; ++d)
      w = std::min(w, lattice_->gridDelta() *
                          static_cast<NumericType>(lattice_->dims()[d]));
    // a length within 1e-6 widths of a whole number of widths gives that number
    const double n = std::ceil(static_cast<double>(maxSideTravel_ / w) - 1e-6);
    kMaxSideBounce = static_cast<int>(std::clamp(n, 1.0, 1e9));
  }
  void setHitTally(bool on) { hitTally_ = on; }
  /// Take the chemistry from a mechanism (see above). Call after the
  /// settings, before the first step.
  void setMechanism(const MechTables &t);
  /// The products of the thermal steps. By default they leave the surface,
  /// as in the level set, which traces no products, so that the default is
  /// the setting closest to the level set. Traced, they are launched from the
  /// cell like the products of the other steps: the oxygen of SiO -> O + *
  /// then lands on a flat blanket again and raises theta_SiO from the level
  /// set's 0.424 to 0.58 (k = 10 /s, one site per cell face), against 0.425
  /// when it leaves.
  void setThermalProducts(bool traced) { thermalProducts_ = traced; }
  /// share the adsorbates of the neighbourhood with an uncovered cell only
  /// when an ion removed the cell (default); false: on every removal
  void setShareIonsOnly(bool on) { shareIonsOnly_ = on; }
  /// the settling counts a cell as bare when it holds no adsorbate
  /// (mechanism mode, default); false: every silicon cell counts as bare
  void setSettleBareByCoverage(bool on) { settleBareByCov_ = on; }
  /// PARALLEL TRANSPORT (drivers: PMC_PARALLEL, default the OpenMP threads):
  /// the particles of a step on this many threads, in batches (see
  /// parDeliver); 0 or 1: the batches on one thread, with the cells of any
  /// other number of threads
  void setParallel(int threads) { par_ = std::max(1, threads); }
  /// FLIGHTS CARRIED OVER STEPS (PMC_CARRY), so that a flight with many
  /// reflections does not hold one thread while the others wait. In the
  /// parallel transport a neutral is followed for at most this many segments
  /// in one batch: the segment to its first hit there and those after its
  /// re-emissions. Re-emitted at the last of its decisions in the batch, the
  /// rest of its flight goes on in the next step's batch of its species, from
  /// the point and direction of that re-emission, on the surface of that
  /// step. finishFlights() takes the flights still carried after the last
  /// step to their end. 0 (the default): every flight ends in its batch. The
  /// GPU's batches (PMC_GPU) end their flights by the same rule (VoxelPMC.cuh,
  /// pmcbCarry records) and launch the carried flights from their points
  /// (ViennaRay CellSetStart, LaunchParams::cellStarts).
  void setCarry(int segments) { carryK_ = segments > 0 ? segments : 0; }
  /// Conformal deposition instead of etching: the surface grows.
  void setDeposition(bool on);
  /// The fluorocarbon mechanism instead of SF6/O2. Deposition machinery is
  /// shared: a polymer cell is grown exactly as a film cell is.
  void setFluorocarbon(bool on, const FCParameters &f = FCParameters{});
  /// Silane CVD instead of SF6/O2: SiH4 on the neutral channel (fluxF) and
  /// the three reactions of silane.mechanism.json, with s the sticking of R1
  /// and k1, k2 the per-site constants of R2 and R3, all at the mechanism's
  /// temperature. Every surface cell starts free.
  void setCVD(bool on, NumericType s = 0, NumericType k1 = 0,
              NumericType k2 = 0);
  void setCVDMixing(NumericType hopsPerR3) { cvdMix_ = hopsPerR3; }
  void setCVDRelaxSphere(NumericType cells) { cvdRelaxSphere_ = cells; }
  /// net sticking probability per surface hit
  void setDepositionP(NumericType p) { depP_ = p; }
  /// Hand a stuck molecule's atoms to the gas neighbour along the interface
  /// normal rather than to the cell the ray crossed.
  void setDepositAlongNormal(bool on) { depNormal_ = on; }
  void setDepositCoordinationPlacement(bool on) { depCoordPlace_ = on; }
  void setCascadeP(int step, NumericType q) {
    if (step >= 0 && step < kCascadeMax) cascadeP_[step] = q;
  }
  void setIonEnhancedStepFull(NumericType n) { ieStepFull_ = n; }
  void setIonEnhancedAngularLaw(int law) { ieAngLaw_ = law; }
  void setSputterAngularLaw(int law) { spAngLaw_ = law; }
  /// Force the step count. n = 1 is the lumped chemical etch, in which one F
  /// arriving on bare silicon removes the cell with p[0]. Together with the
  /// passivant state and the two ion yields this is exactly the four-reaction
  /// HAR mechanism with R1 P + * -> P*, R2 F + Si -> SiF4 (blocked where P*
  /// sits, because F reflects off it), R3 ion + P* -> P and R4 ion + Si -> Si_s.
  void setCascadeN(int n) {
    n = std::max(1, std::min<int>(kCascadeMax, n));
    cascadeTop_ = static_cast<std::uint8_t>(n - 1);
  }
  void setCascade(bool on);
  void setSeed(unsigned s) {
    rng_.seed(s);
    reflRng_ = RNG(s * 7919u + 1u);
    seed_ = s;
  }
};

} // namespace viennaps

// the definitions of the large member functions, by topic
#include "psVoxelPMCTransport.hpp"
#include "psVoxelPMCChemistry.hpp"
#include "psVoxelPMCGPUBatches.hpp"
#include "psVoxelPMCSurface.hpp"
