#pragma once

// psVoxelPMCParameters.hpp holds the settings of the ViennaPS cell set
// (VoxelPMC) in one struct, the one way to set the model up. The chemistry is
// one of the built-in ones (the halogen and oxygen cascade, one species,
// conformal deposition, silane CVD, fluorocarbon) or a ViennaChem mechanism,
// the level set's own description of the chemistry. The other members hold
// the particles, the transport, the GPU and the diagnostics.

#include "psSurfaceChemistry.hpp"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace viennaps {

template <typename NumericType> struct VoxelPMCParameters {
  /// What the cell set computes.
  enum class Chemistry {
    Cascade,       ///< the halogen and oxygen cascade: Cascade and the constants below
    SingleSpecies, ///< one neutral species on the F channel: SingleSpecies
    Deposition,    ///< conformal deposition at a constant sticking: Deposition
    SilaneCVD,     ///< the surface kinetics of silane: CVD
    Mechanism,     ///< the steps of a ViennaChem mechanism: Mechanism
    Fluorocarbon   ///< the C2F6/SiO2 mechanism of Zhang and Kushner: Fluorocarbon
  };
  Chemistry chemistry = Chemistry::Cascade;

  /// THE CONSTANTS OF THE BUILT-IN CHEMISTRIES: SF6/O2, the numbers of
  /// sf6o2.mechanism.json. Yields are Y = A*(sqrt(E)-sqrt(Eth))*f(theta), in
  /// ATOMS per ion. The one species of SingleSpecies, Deposition and SilaneCVD
  /// arrives with fluxF, and rho and sigma0 are its solid and its sites; a
  /// Mechanism brings its own ion source.
  NumericType fluxF = 1800, fluxO = 100, fluxIon = 12;
  NumericType stickF = 0.7, stickO = 1.0;
  /// beta_sigma takes the reference value of Belen 2005, which lists TWO
  /// parameter sets. Table III ("best match with experiments") has
  /// beta_sigma,Si = 4e13 cm^-2 s^-1 for every O2 fraction, alongside
  /// A_O = 3 and Eth_O = 10 eV; Table IV ("base values") has 1e13, but
  /// alongside A_O = 0.7 and Eth_O = 15 eV. This model uses A_O = 3 and
  /// Eth_O = 10, so it is the Table III set and 4e13 / sigma0 = 0.04 /s goes
  /// with it. ViennaPS's own psSF6O2Etching.hpp agrees (beta_sigma = 4.0e-2),
  /// and sf6o2.yaml carries the identical value for the continuum arm.
  /// Table IV's 0.01 inside Table III's set would form a parameter set the
  /// paper does not offer, so the tables must not be mixed.
  NumericType kSigma = 75, betaSigma = 0.04;
  NumericType rho = 50.2;   ///< silicon atoms per nm^3
  NumericType meanEnergy = 100, sigmaEnergy = 10;
  NumericType cosinePowerNeutral = 1, cosinePowerIon = 500;
  NumericType A_sp = 0.0337, Eth_sp = 20, B_sp = 9.3; ///< sputter Si
  NumericType A_ie = 7.0, Eth_ie = 15;                ///< ion-enhanced Si
  NumericType A_p = 3.0, Eth_p = 10;                  ///< clear O
  /// Areal density of adsorption sites. The mechanism quotes fluxes in
  /// 1e15/cm^2/s = 10/nm^2/s and rho in 1e22/cm^3 = 10/nm^3, so the same
  /// number serves as an areal flux in ER and a per-site rate in the
  /// coverage balance only if sigma0 = 10/nm^2. That value lies between the
  /// Si(100) surface density 6.8 and rho^(2/3) = 13.6.
  NumericType sigma0 = 10.0;
  /// Ion reflection, the ionSource block of the mechanism. Below
  /// thetaRMin the ion sticks; between thetaRMin and thetaRMax it reflects
  /// with a coned-cosine direction and a reduced energy. Without this the
  /// ion-enhanced channel (84 % of the removal) loses every grazing
  /// ion instead of letting it carry its yield deeper.
  NumericType thetaRMin = 70, thetaRMax = 90;   ///< degrees
  NumericType minAngle = 80, inflectAngle = 89; ///< degrees
  NumericType n_l = 10;

  /// THE CASCADE: the cell carries Si, SiF, SiF2, SiF3 (the fourth step leaves
  /// as SiF4) or SiO; with other constants and steps it is Cl2 (Tsuda et al.
  /// 2014) or Ar sputtering.
  struct CascadeType {
    /// the number of halogenation steps
    int steps = 4;
    /// the probability of each step for an arriving halogen; an entry below 0
    /// or beyond the vector keeps the default (0.134615 for the first four,
    /// none for a step beyond them, which therefore needs an entry)
    std::vector<NumericType> probability;
    /// > 0: the ion-enhanced yield on a cell with x halogens is x over this
    /// number times the yield of the saturated surface ((x/4) Y_SiCl4 in Cl2)
    NumericType ionEnhancedStepFull = 0;
    /// the angular laws: 0 those of the SF6/O2 model, 1 those of the Sawin
    /// group (Guo and Sawin 2009 for the ion-enhanced yield, Guo, Bai and
    /// Sawin 2009 for sputtering)
    int ionEnhancedAngularLaw = 0, sputterAngularLaw = 0;
    /// an ion on a halogenated or oxidised cell sputters as well (R10);
    /// false: sputtering takes bare cells only
    bool sputterAll = true;
  } Cascade;

  /// ONE SPECIES on the F channel, its sticking apart from what it removes.
  struct SingleSpeciesType {
    NumericType sticking = 1;            ///< per hit
    NumericType atoms = 1;               ///< solid atoms one consumed particle takes
    NumericType reactionProbability = 1; ///< P(remove | consumed): scales the rate
  } SingleSpecies;

  /// CONFORMAL DEPOSITION of the species on the F channel; each new cell goes
  /// to the growth site (growthReach)
  struct DepositionType {
    NumericType sticking = 1; ///< net sticking per hit
  } Deposition;

  /// SILANE CVD: SiH4 on the F channel and the three steps of
  /// silane.mechanism.json at its temperature
  struct CVDType {
    NumericType sticking = 0;   ///< s of R1, SiH4 adsorbing on a free site pair
    NumericType k1 = 0, k2 = 0; ///< the per-site constants of R2 and R3
    NumericType mixing = 100;   ///< H* hops per R3 attempt
  } CVD;

  /// A VIENNACHEM MECHANISM, read by the level set as well
  struct MechanismType {
    std::shared_ptr<const ChemicalMechanism<NumericType>> mechanism;
    /// the transport radius of a gas, in nm, by its name in the mechanism; a
    /// gas not listed traces with particleSize
    std::map<std::string, NumericType> radiiNm;
    /// the products of the thermal steps traced like those of the other
    /// steps; false: they leave the surface, as in the level set
    bool traceThermalProducts = false;
    /// a cell that a removal uncovers shares the adsorbates of the exposed
    /// cells around it when an ion removed the cell, since the ions mix the
    /// top nanometre; false: on every removal
    bool shareIonsOnly = true;
    /// the settling of a detached cell prefers a site next to a cell without
    /// adsorbate, as the cascade prefers a bare cell; false: every silicon
    /// cell counts as bare for the settling in this mode
    bool settleBareByCoverage = true;
  } Mechanism;

  /// FLUOROCARBON, the C2F6/SiO2 mechanism of Zhang & Kushner, JVST A 19, 524
  /// (2001), reduced to seven reactions.
  ///
  /// The paper's equipment-scale model regulates every wafer reaction with a
  /// transfer coefficient, Eq. (5), lambda = 1/(1 + alpha[P] + gamma[P]^2),
  /// where [P] is the polymer thickness in monolayers. Their FEATURE-scale
  /// model does not, and says why (p. 534): "thick polymer coverage occurs by
  /// 'stacking' mesh cells representing the polymer on the surface ... the
  /// polymer thickness dependent plasma-wafer reactions are realized by the
  /// fact that increasing thickness of polymer cells decreases the probability
  /// for the wafer surface to be exposed to the plasma and react."
  ///
  /// That is this arm exactly. No lambda appears below: an ion is given a
  /// penetration depth drawn from its energy and either reaches the wafer or
  /// stops in the film, so the regulation is geometric. Whether the resulting
  /// effective transfer coefficient looks like Eq. (5) is a RESULT.
  struct FluorocarbonType {
    /// Table II, fluxes to the wafer centre, in 1e15/cm^2/s, per species.
    NumericType fluxCF2 = 558.0, fluxCF = 228.0;
    NumericType fluxC2F3 = 0.95, fluxC2F4 = 1.02;
    NumericType fluxF = 1210.0;
    NumericType fluxCF3p = 47.8, fluxCF2p = 17.4;
    NumericType fluxC2F4p = 0.228, fluxC2F5p = 0.0345;
    NumericType fluxArp = 0.0;      ///< only for the Ar-dilution study
    /// The reduced model's lumped fluxes, kept so the two can be compared on
    /// the same geometry.
    NumericType fluxPoly = 786.0, fluxIon = 65.5;
    bool fullTable = true;          ///< the whole of Table I, not the seven
    NumericType stickOx = 0.0033;   ///< a polymerising neutral on bare oxide
    NumericType stickPoly = 0.005;  ///< on an ordinary top-layer polymer site
    NumericType stickAct = 0.08;    ///< on an ion-activated one
    NumericType kAct = 0.011, Ec = 65;      ///< Eq. (4), low-energy activation
    NumericType pFPoly = 0.00057;           ///< F + P -> CF4, per monolayer
    NumericType pSputterP = 0.0225;         ///< an ion sputters polymer
    NumericType pPolyWafer = 0.023;         ///< ion + P + SiO2 -> SiF2 + CO2
    NumericType pPassivate = 0.0085;        ///< CF2/CF + SiO2 -> SiF_xCO2
    NumericType pChemSputter = 0.11;        ///< ion + SiF_x -> SiF_(x+1) (g)
    NumericType pDissociate = 0.1;          ///< ion + SiF_xCO2 -> SiF_x + CO2
    /// Fluorination, Table I: 0.008 for the first two steps on Si, 0.0085 for
    /// the rest and for both carbonyl complexes.
    NumericType pFluor1 = 0.008, pFluor2 = 0.0085;
    NumericType rhoSi = 50.0;       ///< Si atoms per nm^3, for the substrate
    NumericType Er = 70, Eth = 3;           ///< Eq. (3)
    NumericType meanEnergy = 98, sigmaEnergy = 10;
    NumericType monolayer = 0.6;    ///< nm of film per monolayer (1e15 C/cm^2)
    /// Mean penetration depth per eV. The one parameter that is not in the
    /// paper: it replaces lambda. 0.0128 nm/eV puts the mean range at 1.26 nm
    /// for a 98 eV ion, which reproduces lambda(2 monolayers) = 0.385.
    NumericType rangePerEv = 0.0128;
    /// Mean depth a neutral's carbon diffuses into the film, nm. Table I's
    /// CF_x chemisorption is written on a bare SiO2 site, but the paper has
    /// the carbon arriving "from either the polymer or directly from the
    /// plasma" (p. 528) and F atoms "which diffuse through the polymer". That
    /// diffusion is the other half of what lambda stands in for (the first
    /// half is the ion energy transfer), and in a cell model it is a
    /// penetration depth, exactly as the ion's is. Without it the film seals
    /// the wafer off completely: measured on the blanket, a 3 monolayer film
    /// covering 61 of 68 columns left the SiF_x cascade unseeded and every
    /// silicon leaving through the single ion + P + SiO2 channel.
    /// The value 8 nm lies on the plateau of a sweep. The etch rate rises
    /// 28 -> 44 -> 49 -> 50 nm/min over 1.2, 3, 8, 20 nm and is flat beyond
    /// ~8, where the wafer holds about a third bare sites and entry to the
    /// etch chain is limited by free sites rather than by transport. Sitting
    /// in the saturated regime keeps the result from being an artefact of
    /// this number.
    NumericType neutralRange = 8.0;
    NumericType rhoPoly = 16.67;    ///< C atoms per nm^3 in the film
    NumericType rhoOxide = 22.05;   ///< SiO2 units per nm^3
  } Fluorocarbon;

  /// THE RUN of a process through VoxelPMCModel (Process, CellSetStrategy):
  /// the time step in s (the drivers take 300 steps per nm of blanket etch,
  /// and for silane keep nu*k2*dt <= 0.025), and, for the first cell-set
  /// process on a domain, the cells built from it: a plane closes the
  /// substrate depthBelow (nm) under the lowest point of the surface, and gas
  /// fills the cells up to coverAbove (nm) over its highest point. A later
  /// process goes on from the cells the earlier one left.
  struct RunType {
    NumericType timeStep = 0;
    NumericType depthBelow = 40;
    NumericType coverAbove = 10;
  } Run;

  /// THE GROWTH SITE of a deposition, of silane and of a mechanism's film: the
  /// empty cell within this many cell lengths of the struck cell that touches
  /// the most solid cells (a sphere in 3D, a disk in 2D)
  NumericType growthReach = 4;

  /// THE PARTICLES: the size, in cells, of every particle without a radius of
  /// its own (the MCFPM's seven-point molecule, 0 a point particle), and the
  /// radii of F and O in nm (< 0: the particle size; van der Waals radii)
  NumericType particleSize = 1;
  NumericType radiusF = 0.147, radiusO = 0.152;
  /// the ions' cosine law tilted from the downward source axis by this angle,
  /// in degrees, toward +x (IonBeamParameters::tiltAngle's convention), in
  /// every chemistry, a mechanism's ions too; the neutrals keep the source
  /// axis
  NumericType ionTiltAngle = 0;

  /// 2D: the domain is a slice of the 3D lattice one cell thick; false: it is
  /// counted per nm of depth. No effect in 3D.
  bool slice2D = true;
  /// the seed of the run's random streams
  unsigned seed = 1;

  /// TRANSPORT AND NUMERICS
  NumericType ionWeight = 48; ///< super-particles per ion
  /// the hop weights of the reaction site by distance from the struck cell
  std::array<NumericType, 3> hopWeights = {0.30, 0.20, 0.15};
  int maxBounce = 1000000; ///< re-emissions a neutral may make
  /// The clear restart of a neutral of finite size, on the CPU and the GPU. A
  /// neutral that met a cell while it already overlapped one is moved out of
  /// every cell by the shortest step along an axis and leaves about that
  /// step's direction. An emission normal pointing into the face the neutral
  /// touched becomes that face's normal. A restart that overlaps a cell, or
  /// lies within 1e-4 cells of one, is moved out by the shortest step along an
  /// axis. With false, an overlapping neutral meets the same cell at distance
  /// 0 and moves a thousandth of a cell per decision.
  bool emitClear = true;
  /// the length (nm) a flight segment may travel across the mirrored lateral
  /// sides: ceil(maxSideTravel / w) side mirrors per segment, w the narrowest
  /// mirrored width of the box (the slab's depth), the images of the GPU's
  /// mirror strip included; a contact beyond them is no hit
  NumericType maxSideTravel = 10000;
  /// threads of the transport, which runs in parallel batches; 0: the OpenMP
  /// threads; 1: the batches on one thread, with the cells of any other
  /// number of threads
  int threads = 0;
  /// > 0: a neutral is followed for at most this many segments in one batch,
  /// the rest of its flight in the next step's batch of its species; 0: every
  /// flight ends in its batch
  int carrySegments = 0;

  /// THE GPU (a build with VIENNACORE_COMPILE_GPU): the batches of a single
  /// species, the depositions, silane and a mechanism on the GPU, the cascade
  /// on the CPU threads
  struct GPUType {
    bool use = false;
    /// a drain's group of particles goes to the GPU from this many particles
    long long drainMin = 64;
    /// the re-hit rule's plane fits as a table per cell: 1 on, 2 with the jobs
    /// that fill its cleared entries, 0 off
    int fitTable = 1;
    /// along a lateral axis on which the box is more than this many times
    /// taller than wide, the mirror images across the sides are instances on
    /// the GPU, at most mirrorStripCap on either side; 0: off
    double mirrorStripRatio = 4;
    int mirrorStripCap = 64;
  } GPU;

  /// DIAGNOSTICS
  struct DiagnosticsType {
    /// hold the geometry still: the chemistry runs, nothing is removed or grown
    bool freezeSurface = false;
    /// the arrivals per cell (the transport then runs serially)
    bool hitTally = false;
    /// the incremental surface passes against full passes at every step
    bool incrementalCheck = false;
    /// the cycles of every GPU flight in its parts
    bool gpuProfile = false;
  } Diagnostics;
};

} // namespace viennaps
