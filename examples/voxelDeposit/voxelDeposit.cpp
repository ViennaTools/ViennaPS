// Conformal deposition into a trench, written out by all three surface
// representations so they can be laid over one another:
//
//   level set        an implicit surface, read as a mesh          -> .vtp/.csv
//   voxel            cells carrying a FILLING FRACTION in [0,1]   -> .vtu
//   binary-cell PMC  cells that are solid or gas                  -> .vtu
//
// The chemistry is one reaction with one decision (reactions/conformal.yaml):
//
//     A -> Si,  adsorption, sticking s0
//
// A precursor that hits the surface sticks with probability s0 and becomes
// solid there; otherwise it re-emits diffusively and carries on into the
// trench. No coverage, no thermal channel, no ion, so nothing here depends on
// the angle of incidence and the three arms differ only in transport.
//
// s0 is the conformality knob: at s0 = 1 the film is shadow limited and pinches
// off at the mouth, and as s0 falls a molecule gets many more chances further
// down, so the step coverage climbs toward one. DEP_S0 sets it; the growth rate
// and hence the process time follow from it automatically.
//
//   ./voxelDeposit [thickness_nm] [seed] [dx]
//
//   DEP_S0=0.02   sticking probability, overriding the mechanism's
//   DEP_W, DEP_H  trench width and depth in nm
//   DEP_BLANKET=1 a flat wafer 4*DEP_W wide instead of the trench
//   DEP_PMCONLY   skip the two continuum arms
//   LS_ONLY       the level set alone
//   DEP_FF=1      run the filling-fraction arm as well (off by default)
//   DEP_BOUNCE    re-emissions a molecule may make before it is discarded
//   MECH_FILE     the mechanism, default reactions/conformal.mechanism.json
//   LS_PREEQ=1    pre-equilibrate the level set's coverages (comparison only;
//                 by default it starts bare, like the cell set)
//
// SILANE CVD. With MECH_FILE=.../silane.mechanism.json the cell set runs the
// mechanism's own surface kinetics (VoxelPMC::setCVD): SiH4 adsorbs on a free
// site pair with s(T), SiH3* grows the film at k1, H* pairs leave as H2 at k2,
// all three read from the mechanism at its temperature. The time step keeps
// the R3 probability per step at 0.025 or below.
//   PMC_CVDMIX    H* hops per R3 attempt (default 100)
//   PMC_CVDRADIUS the growth site within this distance in cell lengths, default 4
//                 (a sphere in 3D, a disk in 2D)
//   DEP_STEPS     cell-set steps, overriding that choice
//
// SQUARE HOLE (3D): DEP_SQUARE=1 cuts a square hole DEP_W wide and
// DEP_H deep into a plane at the centre of a square domain DEP_EXTENT nm wide
// (default 1.5 DEP_W), with mirrored sides. DEP_HOLE=1 cuts a cylindrical hole
// DEP_W wide and DEP_H deep instead (ps::MakeHole). In 3D, LS_ONLY=1 runs the level set
// alone on the same domain (LS_GPU for GPU triangles), and without it the cell
// set runs alone.
#include <models/psChemicalMechanismIO.hpp>
#include <models/psSurfaceChemistry.hpp>
#include <models/psVoxelChemistry.hpp>
#include <models/psVoxelPMC.hpp>
#include <psDomain.hpp>
#include <geometries/psMakeHole.hpp>
#include <geometries/psMakePlane.hpp>
#include <geometries/psMakeTrench.hpp>
#include <process/psProcess.hpp>
#include "../voxelCompare/voxelSettings.hpp"

#include <csDenseCellSet.hpp>
#include <lsBooleanOperation.hpp>
#include <lsMakeGeometry.hpp>
#include <lsToSurfaceMesh.hpp>
#include <lsVTKWriter.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <cstdio>
#include <string>

namespace ls = viennals; namespace cs = viennacs; namespace ps = viennaps;
// VD_DIM: the dimension, 2 unless the build sets it (target voxelDepositTrench3D
// sets 3). In 3D the trench runs along y over PMC_YEXT nm (default 4) with
// mirrored sides, and the cell set runs alone unless LS_ONLY is set.
#ifndef VD_DIM
#define VD_DIM 2
#endif
using T = double; constexpr int D = VD_DIM;
#ifndef VIENNAPS_MECHANISM_DIR
#define VIENNAPS_MECHANISM_DIR "."
#endif

static T DX = 1.0;                  // argv[3]: grid spacing
static T W = 40.0, H = 80.0;        // trench width and depth, nm
static T TARGET = 12.0;             // argv[1]: nm of film on the open field
static unsigned SEED = 7;           // argv[2]
static bool BLANKET = false;        // DEP_BLANKET
static bool SQUARE = false;         // DEP_SQUARE, 3D only
static bool HOLE = false;           // DEP_HOLE, 3D only
static T EXT = 0;                   // DEP_EXTENT: the side of the square domain

// the substrate has to reach below the trench and the gas well above the
// field, or the film grows out of the cell set
static T yExtent() { return 2 * (H + 40); }
static T floorY()  { return BLANKET ? T(-20) : -H - 20; }
// the length along the trench: PMC_YEXT nm in 3D (default 4), 1 in 2D, where
// a cell stands for 1 nm of trench
static T yLength() {
  if (D != 3) return T(1);
  const char *e = std::getenv("PMC_YEXT");
  return e ? T(std::atof(e)) : T(4);
}
// the depth a 2D cell stands for, as VoxelPMC::depth: dx for a slice of the 3D
// lattice (the default in 2D), 1 nm with PMC_SLICE=0; 1 in 3D
static T cellDepth() {
  const char *e = std::getenv("PMC_SLICE");
  return (D == 2 && !(e && std::atoi(e) == 0)) ? DX : T(1);
}

static ps::SmartPointer<ps::Domain<T, D>> makeDomain() {
  if constexpr (D == 3) {
    if (HOLE) {
      // a cylindrical hole DEP_W wide and DEP_H deep, on the axis, no mask
      auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(DX, EXT, EXT);
      ps::MakeHole<T, D>(dom, W / 2, H, T(0), T(0), T(0), ps::HoleShape::FULL,
                         ps::Material::Si).apply();
      return dom;
    }
    if (SQUARE) {
      // a plane with the box |x|, |y| < W/2, -H < z cut out of it
      auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(DX, EXT, EXT);
      ps::MakePlane<T, D>(dom, T(0), ps::Material::Si).apply();
      auto box = ls::SmartPointer<ls::Domain<T, D>>::New(dom->getGrid());
      // three entries: this branch is compiled in 2D too (outside a template a
      // discarded constexpr branch is still checked), where it never runs
      T lo[3] = {-W / 2, -W / 2, -H}, hi[3] = {W / 2, W / 2, T(1)};
      ls::MakeGeometry<T, D>(box, ls::SmartPointer<ls::Box<T, D>>::New(lo, hi)).apply();
      dom->applyBooleanOperation(box, ls::BooleanOperationEnum::RELATIVE_COMPLEMENT);
      return dom;
    }
  }
  auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(DX, T(4) * W, D == 3 ? yLength() : yExtent());
  if (BLANKET)
    ps::MakePlane<T, D>(dom, T(0), ps::Material::Si).apply();
  else
    ps::MakeTrench<T, D>(dom, W, H, T(0), T(0), T(0), false, ps::Material::Si)
        .apply();
  return dom;
}

// mean height of the level-set surface, for the blanket
static T meanHeight(ps::SmartPointer<ps::Domain<T, D>> dom) {
  auto mesh = ps::SmartPointer<ls::Mesh<T>>::New();
  ls::ToSurfaceMesh<T, D>(dom->getLevelSets().back(), mesh).apply();
  T s = 0;
  for (const auto &n : mesh->getNodes()) s += n[D - 1];
  return mesh->getNodes().empty() ? T(0) : s / T(mesh->getNodes().size());
}

static ps::SmartPointer<cs::DenseCellSet<T, D>>
makeCells(ps::SmartPointer<ps::Domain<T, D>> dom) {
  auto top = dom->getLevelSets().back();
  auto deep = ls::SmartPointer<ls::Domain<T, D>>::New(top->getGrid());
  { T o[D] = {}, n[D] = {}; o[D - 1] = floorY(); n[D - 1] = T(1);
    ls::MakeGeometry<T, D>(deep,
        ls::SmartPointer<ls::Plane<T, D>>::New(o, n)).apply(); }
  std::vector<ls::SmartPointer<ls::Domain<T, D>>> lss{deep};
  auto mm = ls::SmartPointer<ls::MaterialMap>::New();
  mm->insertNextMaterial((int)ps::Material::Si);
  for (size_t l = 0; l < dom->getLevelSets().size(); ++l) {
    lss.push_back(dom->getLevelSets()[l]);
    mm->insertNextMaterial((int)dom->getMaterialMap()->getMaterialAtIdx(l));
  }
  auto cs_ = ps::SmartPointer<cs::DenseCellSet<T, D>>::New();
  cs_->setCellSetPosition(true);
  cs_->setCoverMaterial((int)ps::Material::GAS);
  cs_->fromLevelSets(lss, mm, TARGET + T(8));
  return cs_;
}

static void writeSurface(ps::SmartPointer<ps::Domain<T, D>> dom,
                         const std::string &name) {
  auto mesh = ps::SmartPointer<ls::Mesh<T>>::New();
  ls::ToSurfaceMesh<T, D>(dom->getLevelSets().back(), mesh).apply();
  ls::VTKWriter<T>(mesh, name).apply();
  const std::string csv = name.substr(0, name.rfind('.')) + ".csv";
  std::ofstream f(csv);
  const auto &nodes = mesh->getNodes();
  if constexpr (D == 2) {
    f << "x0,y0,x1,y1\n";
    for (const auto &l : mesh->template getElements<2>())
      f << nodes[l[0]][0] << ',' << nodes[l[0]][1] << ',' << nodes[l[1]][0] << ','
        << nodes[l[1]][1] << '\n';
  } else {
    // 3D: the triangles, three corners per row (VTK 9.1 does not read the
    // .vtp)
    f << "x0,y0,z0,x1,y1,z1,x2,y2,z2\n";
    for (const auto &t : mesh->template getElements<3>())
      for (int k = 0; k < 3; ++k)
        f << nodes[t[k]][0] << ',' << nodes[t[k]][1] << ',' << nodes[t[k]][2]
          << (k < 2 ? ',' : '\n');
  }
  std::cout << "    wrote " << name << " and " << csv << "\n";
}

int main(int argc, char **argv) {
  if (argc > 1) TARGET = std::atof(argv[1]);
  if (argc > 2) SEED = (unsigned)std::atoi(argv[2]);
  if (argc > 3) DX = std::atof(argv[3]);
  if (const char *e = std::getenv("DEP_W")) W = std::atof(e);
  if (const char *e = std::getenv("DEP_H")) H = std::atof(e);
  BLANKET = std::getenv("DEP_BLANKET") != nullptr;
  SQUARE = D == 3 && std::getenv("DEP_SQUARE") != nullptr;
  HOLE = D == 3 && std::getenv("DEP_HOLE") != nullptr;
  EXT = std::getenv("DEP_EXTENT") ? T(std::atof(std::getenv("DEP_EXTENT"))) : T(1.5) * W;
  // LS_ONLY: the level set alone (as in voxelCompare), e.g. the 2D level set
  // against a cell set run in 3D; in 3D the 3D level set
  const bool lsOnly = std::getenv("LS_ONLY") != nullptr;
  // in 3D the cell set runs alone unless LS_ONLY asks for the level set
  const bool pmcOnly = (D == 3 && !lsOnly) || std::getenv("DEP_PMCONLY") != nullptr;
  ps::Logger::setLogLevel(ps::LogLevel::ERROR);
  ps::units::Length::setUnit("nm");
  ps::units::Time::setUnit("s");
  const std::string mechFile =
      std::getenv("MECH_FILE")
          ? std::string(std::getenv("MECH_FILE"))
          : std::string(VIENNAPS_MECHANISM_DIR) + "/conformal.mechanism.json";
  auto mech = ps::readChemicalMechanism<T>(mechFile);
  std::cout << "mechanism " << mechFile << "\n";
  if (D == 3) {
    std::cout << "3D: the " << (lsOnly ? "level set" : "cell set") << " alone, ";
    if (HOLE)
      std::cout << "a cylindrical hole " << W << " nm wide and " << H
                << " nm deep in a domain " << EXT << " x " << EXT << " nm with mirrored sides\n";
    else if (SQUARE)
      std::cout << "a square hole " << W << " nm wide and " << H
                << " nm deep in a domain " << EXT << " x " << EXT << " nm with mirrored sides\n";
    else
      std::cout << "the trench along y over " << yLength() << " nm with mirrored sides\n";
  }
  vsettings::applyMechanismSettings(mech);

  // DEP_S0 overrides the sticking of the one adsorption step, as the sticking
  // at the mechanism's temperature (no activation energy). It appears in the
  // rate law AND in the particle's re-emission, so both have to move. The
  // rate law reads materialConstant through rateConstantsFor, and the growth
  // rate below, hence the process time and the cell set's sticking, is
  // computed through it; setting the prefactor alone left them at the file's
  // value while the level set took the override.
  if (const char *e = std::getenv("DEP_S0")) {
    const T s0 = std::atof(e);
    using RC = typename ps::ChemicalMechanism<T>::RateConstant;
    for (auto &g : mech.gas)
      if (g.traced && !g.isIonChannel) {
        g.s0 = s0;
        g.stickingEa = 0;
        g.stickingBeta = 0;
        g.stickingConstant =
            ps::MaterialValueMap<RC>::fromDefault(RC{s0, 0, 0});
      }
    for (auto &r : mech.reactions)
      if (r.isAdsorption) {
        r.prefactor = s0;
        r.Ea = 0;
        r.beta = 0;
        r.materialConstant = ps::MaterialValueMap<RC>::fromDefault(RC{s0, 0, 0});
      }
  }
  // the silane mechanism's two adsorbates: the cell set runs its kinetics
  const bool cvd = mech.coverageNames.size() == 2 &&
                   mech.coverageNames[0] == "SiH3*" &&
                   mech.coverageNames[1] == "H*" && mech.reactions.size() == 3;

  const auto gam = mech.sourceFluxes(ps::Material::Si);
  const auto kc = mech.rateConstantsFor(ps::Material::Si);
  std::vector<T> th(mech.coverageNames.size(), T(0));
  mech.solveCoverages(gam, kc, th);
  const T GR = mech.growthRate(gam, kc, th, ps::Material::Si);
  if (GR <= T(0)) {
    std::cout << "the mechanism does not grow (rate " << GR << ")\n";
    return 1;
  }
  const T time = TARGET / GR;

  // the PMC's own knob: the probability that one impact sticks. On a blanket
  // the film grows at flux*sigma0*p/rho, so p is fixed by the same rate the
  // other two arms use.
  const T sigma0 = 10.0, rho = mech.solids.front().rho * 10.0; // 1e22/cm3 -> /nm3
  T fluxA = 0;
  for (const auto &g : mech.gas)
    if (g.traced && !g.isIonChannel) fluxA = g.sourceFlux;
  const T pStick = GR * rho / (fluxA * sigma0);

  std::cout << std::fixed << std::setprecision(4)
            << (BLANKET ? "blanket, width " : "trench W=")
            << (BLANKET ? T(4) * W : W);
  if (!BLANKET) std::cout << " depth=" << H;
  std::cout << " dx=" << DX << ",  growth rate " << GR << " nm/s,  t = "
            << time << " s (" << TARGET << " nm on the open field)\n";
  if (cvd) {
    std::cout << std::scientific << std::setprecision(4) << "silane CVD at "
              << mech.temperature << " K, flux " << fluxA << ":\n";
    for (size_t r = 0; r < mech.reactions.size(); ++r)
      std::cout << "    " << mech.reactions[r].equation << "   "
                << (r == 0 ? "s = " : "k = ") << kc[r] << "\n";
    std::cout << std::fixed << std::setprecision(5)
              << "    rate law on a flat wafer: theta_SiH3 " << th[0]
              << ",  theta_H " << th[1] << ",  free "
              << 1 - th[0] - th[1] << "\n\n";
  } else {
    std::cout << "PMC sticking probability per impact " << pStick << "\n\n";
  }

  // ------------------------------------------------------------- level set
  if (!pmcOnly) {
    auto dom = makeDomain();
    writeSurface(dom, "dep_ls_initial.vtp");
    auto model = ps::SmartPointer<ps::SurfaceChemistry<T, D>>::New(mech);
    ps::Process<T, D> proc(dom, model, time);
    // The level-set settings of the etch driver (voxelSettings.hpp): CPU
    // triangles unless LS_GPU, 400 rays per point unless LS_RPP, ray seed 1000
    // unless LS_SEED, no coverage pre-equilibration unless LS_PREEQ, and the
    // schemes of LS_SCHEME, LS_TEMPORAL and LS_INTERVEL. DEP_RPP (the frozen
    // flux of DEP_FROZEN) sets LS_RPP where LS_RPP is not given.
    if (const char *e = std::getenv("DEP_RPP"); e && !std::getenv("LS_RPP"))
      setenv("LS_RPP", e, 1);
    if (!vsettings::applyLevelSetSettings(proc))
      return 2;
    std::cout << "level set"
              << (std::getenv("LS_PREEQ") ? " (coverages pre-equilibrated)"
                                          : " (starts bare)")
              << ":\n";
    proc.apply();
    writeSurface(dom, "dep_ls_final.vtp");
    // TEST (DEP_FROZEN): the flux field of the last step, in the format of
    // voxelCompare's cmp_ls_flux.csv
    if (std::getenv("LS_FLUXDUMP")) {
      const auto &labels = model->fluxFieldLabels();
      const auto &fields = model->fluxFields();
      const auto &pts = model->fluxFieldCoords();
      std::ofstream ff("dep_ls_flux.csv");
      ff << (D == 3 ? "x,y,z" : "x,z");
      for (const auto &l : labels) ff << ',' << l;
      ff << "\n";
      for (size_t i = 0; i < pts.size(); ++i) {
        ff << pts[i][0] << ',' << pts[i][1];
        if (D == 3) ff << ',' << pts[i][2];
        for (size_t g = 0; g < fields.size(); ++g) ff << ',' << fields[g][i];
        ff << "\n";
      }
      std::cout << "    wrote dep_ls_flux.csv (" << pts.size() << " points, "
                << (std::getenv("LS_RPP") ? std::atoi(std::getenv("LS_RPP")) : 400)
                << " rays per point)\n";
    }
    if (BLANKET)
      std::cout << "    film " << meanHeight(dom) << " nm against the rate "
                << "law's " << GR * time << " nm\n";
  }

  // --------------------------------------------------- filling-fraction voxel
  // Off unless DEP_FF=1: the comparison is the level set against the cell set.
  if (!pmcOnly && !lsOnly && std::getenv("DEP_FF")) {
    auto cells = makeCells(makeDomain());
    cs::LatticeMap<T, D> lat(*cells);
    const auto &mid = *cells->getScalarData("Material");
    std::vector<T> fill(cells->getNumberOfCells(), T(0));
    std::vector<int> material(cells->getNumberOfCells());
    for (size_t c = 0; c < fill.size(); ++c) {
      material[c] = (int)mid[c];
      fill[c] = material[c] == (int)ps::Material::GAS ? T(0) : T(1);
    }
    const std::vector<T> fill0 = fill;
    cells->addScalarData("State", 0.);
    ps::VoxelChemistry<T, D> vox(mech, lat, fill, material);
    vox.setRaysPerCell(400);
    vox.setTraversalEngine(viennaray::TraversalEngine::EmbreeBVH);
    if (const char *e = std::getenv("DEP_SPREAD"))
      vox.setSurplusSpreading(std::atoi(e));
    if (const char *e = std::getenv("DEP_UNIFORMV"))
      vox.setUniformVelocity(std::atof(e) != 0 ? std::atof(e) * GR : GR);
    if (const char *e = std::getenv("DEP_NGATE"))
      vox.setFacetGate(std::atof(e));
    if (const char *e = std::getenv("DEP_MINAREA"))
      vox.setMinimumArea(std::atof(e) * std::pow(DX, D - 1));
    std::cout << "    surplus spreading " << vox.surplusSpreading()
              << ",  facet gate " << vox.facetGate()
              << ",  minimum interface area " << vox.minimumArea()
              << " (face " << std::pow(DX, D - 1) << ")\n";
    auto cov = vox.makeCoverages();
    vox.initialiseCoverages(cov, 1000u, 100, T(1e-6));
    cells->addScalarData("Velocity", 0.);
    cells->addScalarData("Flux", 0.);
    cells->addScalarData("Area", 0.);
    auto dump = [&](const std::string &name) {
      auto &ff = *cells->getFillingFractions();
      auto &mmv = *cells->getScalarData("Material");
      auto &state = *cells->getScalarData("State");
      auto &vv = *cells->getScalarData("Velocity");
      auto &fx = *cells->getScalarData("Flux");
      auto &ar = *cells->getScalarData("Area");
      for (size_t c = 0; c < fill.size(); ++c) {
        vv[c] = vox.lastVelocity().empty() ? 0. : vox.lastVelocity()[c];
        fx[c] = vox.lastFlux().empty() ? 0. : vox.lastFlux()[c];
        ar[c] = vox.lastArea().empty() ? 0. : vox.lastArea()[c];
      }
      for (size_t c = 0; c < fill.size(); ++c) {
        ff[c] = fill[c];
        // Any cell holding material is written. refreshMaterials labels a cell
        // solid only above fill 0.5, so taking its label here drops the whole
        // partial front, which is the part a deposition profile is made of.
        mmv[c] = fill[c] <= T(1e-6)
                     ? T((int)ps::Material::GAS)
                     : T(material[c] == (int)ps::Material::GAS
                             ? (int)ps::Material::Si
                             : material[c]);
        // 0 substrate, 1 film (a cell that held no material at t=0)
        state[c] = (fill0[c] <= T(0.5) && fill[c] > T(1e-6)) ? T(1) : T(0);
      }
      cells->writeVTU(name);
      std::cout << "    wrote " << name << "\n";
    };
    std::cout << "filling-fraction voxel:\n";
    dump("dep_voxel_initial.vtu");
    const int steps = 200;
    const int every = std::getenv("DEP_VOXEVERY")
                          ? std::atoi(std::getenv("DEP_VOXEVERY")) : 0;
    for (int s = 0; s < steps; ++s) {
      const auto r = vox.step(time / steps, cov, 100003u + s);
      if (every && (s + 1) % every == 0) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "dep_voxel_s%04d.vtu", s + 1);
        dump(nm);
      }
      if (s == 0 || s == steps - 1)
        std::cout << "    step " << s << ": " << r.surfaceCells
                  << " surface cells, v mean " << r.meanVelocity << " ["
                  << r.minVelocity << ", " << r.maxVelocity
                  << "] nm/s,  volume moved " << r.volumeMoved << " lost "
                  << r.volumeLost << "\n";
    }
    dump("dep_voxel_final.vtu");
  }

  // ------------------------------------------------------- binary-cell PMC
  if (!lsOnly) {
    auto cells = makeCells(makeDomain());
    cs::LatticeMap<T, D> lat(*cells);
    vsettings::applyLatticeSettings(lat);
    const auto &mid = *cells->getScalarData("Material");
    std::vector<T> fill(cells->getNumberOfCells(), T(0));
    std::vector<int> material(cells->getNumberOfCells());
    for (size_t c = 0; c < fill.size(); ++c) {
      material[c] = (int)mid[c];
      fill[c] = material[c] == (int)ps::Material::GAS ? T(0) : T(1);
    }
    const std::vector<T> fill0 = fill;
    cells->addScalarData("State", 0.);
    ps::VoxelPMC<T, D>::Parameters p;
    p.fluxF = fluxA;      // the one traced species rides the neutral channel
    p.fluxO = 0; p.fluxIon = 0;
    p.rho = rho;
    p.sigma0 = sigma0;
    p.seed = SEED;
    // every PMC_* switch of the etch driver (voxelSettings.hpp), PMC_SLICE and
    // the particle radii included; the deposition settings follow
    vsettings::cellParameters(p);
    using Chemistry = ps::VoxelPMC<T, D>::Chemistry;
    const T nu = sigma0 * std::pow(DX, D - 1) * cellDepth();   // sites per cell face
    int steps = 300;
    if (cvd) {
      p.chemistry = Chemistry::SilaneCVD;
      p.CVD.sticking = kc[0];
      p.CVD.k1 = kc[1];
      p.CVD.k2 = kc[2];
      if (const char *e = std::getenv("PMC_CVDMIX"))
        p.CVD.mixing = std::atof(e);
      if (const char *e = std::getenv("PMC_CVDRADIUS"))
        p.growthReach = std::atof(e);
      // A cell fires R3 with probability nu*k2*dt per step; keep it <= 0.025.
      // The arrivals of a step all come before its timed events, and at 0.05
      // that splitting held theta_H 2.6 % under the rate law on the s = 0.05
      // blanket (0.505 against 0.519), at 0.025 0.6 % (0.516).
      steps = std::max(steps, (int)std::ceil(time * nu * kc[2] / 0.025));
    } else {
      p.chemistry = Chemistry::Deposition;
      p.Deposition.sticking = pStick;
      // The silane growth placement for every deposition: the new cell goes
      // to the empty cell within PMC_CVDRADIUS (default 4) cell lengths of the
      // struck cell that touches the most full cells. Grown where the molecule
      // lands, the film would be ballistic, porous and branched (in a 20 x 80
      // nm trench, the material of 4 nm stands 9.5 to 11.4 nm tall on the
      // field).
      if (const char *e = std::getenv("PMC_CVDRADIUS"))
        p.growthReach = std::atof(e);
      // The rest of the silane settings: the molecule bonds on a cell picked
      // by the hop of an F or O arrival (VoxelPMC, deposit branch), and where
      // no placement is found the film grows along the local normal (as in
      // setCVD). Both come with the Deposition chemistry.
    }
    if (const char *e = std::getenv("DEP_STEPS")) steps = std::atoi(e);
    if (const char *e = std::getenv("DEP_BOUNCE")) p.maxBounce = std::atoi(e);
    // TEST (DEP_FROZEN=<nm>): the trench is held, and the molecules of a dose
    // of <nm> on the open field are counted where they arrive and where they
    // stick (dep_pmc_flux.csv); nothing grows
    const char *frozen = std::getenv("DEP_FROZEN");
    if (frozen) p.Diagnostics.freezeSurface = p.Diagnostics.hitTally = true;
    // DEP_WALLLOG (below) reads the arrival tally
    if (std::getenv("DEP_WALLLOG")) p.Diagnostics.hitTally = true;
    ps::VoxelPMC<T, D> pmc(lat, fill, material, p);
    vsettings::printCellSettings(pmc, vsettings::CellContext<T>{DX});
    if (!cvd)
      std::cout << "PMC growth placement: the empty cell within "
                << pmc.cvdRelaxSphere()
                << " cell lengths that touches the most full cells\n";
    std::cout << "PMC normal estimator: iface,  adsorption hop " << pmc.fHopRadius()
              << " cells\n";
    const T tPmc = frozen ? T(std::atof(frozen)) / GR : time;
    if (frozen)
      std::cout << "FROZEN: dose " << frozen << " nm on the field\n";
    auto dump = [&](const std::string &name) {
      auto &ff = *cells->getFillingFractions();
      auto &mmv = *cells->getScalarData("Material");
      auto &state = *cells->getScalarData("State");
      for (size_t c = 0; c < fill.size(); ++c) {
        ff[c] = fill[c];
        const bool solid = fill[c] >= T(0.5);
        mmv[c] = solid ? T(material[c]) : T((int)ps::Material::GAS);
        state[c] = (solid && fill0[c] <= T(0.5)) ? T(1) : T(0);
      }
      cells->writeVTU(name);
      std::cout << "    wrote " << name << "\n";
    };
    std::cout << "binary-cell PMC" << (cvd ? " (silane CVD, H* hops per R3 "
                                             "attempt " : "");
    if (cvd)
      std::cout << pmc.cvdMixing() << ", growth within a radius of "
                << pmc.cvdRelaxSphere() << " cells)";
    std::cout << ", " << steps << " steps of " << std::scientific
              << std::setprecision(3) << tPmc / steps << " s:\n"
              << std::fixed;
    dump("dep_pmc_initial.vtu");
    // DEP_WALLLOG=<step>,<step>,...: where the cell set and the level set
    // first differ in a deep trench. After each listed step (counted
    // from 1), dep_pmc_wall_s<step>.csv lists every solid cell that is exposed
    // or was struck since the previous listed step: its centre, the SiH4
    // arrivals on it since then, its state (0 free, 11 SiH3*, 12 H*) and whether it is
    // exposed; dep_pmc_grown_s<step>.csv lists the cells grown since the
    // previous listed step. The tally draws no random numbers, so the run is
    // the same with or without it.
    std::vector<int> wallSteps;
    if (const char *e = std::getenv("DEP_WALLLOG")) {
      const std::string ws(e);
      for (size_t a = 0; a < ws.size();) {
        size_t b = ws.find(',', a);
        if (b == std::string::npos) b = ws.size();
        if (b > a) wallSteps.push_back(std::atoi(ws.substr(a, b - a).c_str()));
        a = b + 1;
      }
      pmc.resetHitTally();   // the tally is on (DEP_WALLLOG, in the parameters)
    }
    std::vector<T> fillPrev = fill;
    auto wallLog = [&](int done) {
      const auto &arr = pmc.neutralHitsF();
      const auto &st = pmc.states();
      const auto &dd = lat.dims();
      const char *ax[3] = {"x", D == 3 ? "y" : "z", "z"};
      std::ofstream fw("dep_pmc_wall_s" + std::to_string(done) + ".csv");
      std::ofstream fg("dep_pmc_grown_s" + std::to_string(done) + ".csv");
      for (int d = 0; d < D; ++d) {
        fw << ax[d] << ',';
        fg << ax[d] << (d + 1 < D ? "," : "\n");
      }
      fw << "arrivals,state,exposed\n";
      size_t nArr = 0, nGrown = 0;
      std::array<int, D> q{};
      for (bool more = true; more;) {
        const int c = lat.cellId(q);
        if (c >= 0 && fill[c] >= T(0.5)) {
          bool exposed = false;
          for (int d = 0; d < D && !exposed; ++d)
            for (int sg = -1; sg <= 1 && !exposed; sg += 2) {
              auto nb = q; nb[d] += sg;
              const int b = lat.cellId(nb);
              if (b >= 0 && fill[b] < T(0.5)) exposed = true;
            }
          const size_t a = c < (int)arr.size() ? arr[c] : 0;
          if (exposed || a > 0) {
            for (int d = 0; d < D; ++d)
              fw << lat.minCorner()[d] + DX * (q[d] + T(0.5)) << ',';
            fw << a << ',' << int(st[c]) << ',' << int(exposed) << '\n';
            nArr += a;
          }
          if (fillPrev[c] < T(0.5)) {
            for (int d = 0; d < D; ++d)
              fg << lat.minCorner()[d] + DX * (q[d] + T(0.5))
                 << (d + 1 < D ? "," : "\n");
            ++nGrown;
          }
        }
        int d = 0;
        while (d < D && ++q[d] == dd[d]) q[d++] = 0;
        more = d < D;
      }
      const auto prec = std::cout.precision();
      std::cout << std::setprecision(6) << "    WALLLOG: step " << done
                << ", t = " << done * (tPmc / steps) << " s: " << nArr
                << " arrivals, " << nGrown << " cells grown\n";
      std::cout.precision(prec);
      pmc.resetHitTally();
      fillPrev = fill;
    };
    // coverages, averaged over the second half of the run
    std::array<double, 3> census{0, 0, 0};
    int nCensus = 0;
    const int every = std::max(1, steps / 400);
    size_t cellsHalf = 0;   // grown cells at the half-way point
    // the band, normal and change-scan clocks also run in the dumps: count them from here
    const double band0 = pmc.bandSeconds(), normals0 = pmc.normalSeconds(), sync0 = pmc.syncSeconds();
    const auto pmcStart = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
      if (2 * s == steps || 2 * s == steps + 1) cellsHalf = pmc.depositedCells();
      pmc.step(tPmc / steps);
      if (std::find(wallSteps.begin(), wallSteps.end(), s + 1) != wallSteps.end())
        wallLog(s + 1);
      if (cvd && 2 * s >= steps && (s % every) == 0) {
        const auto c = pmc.cvdCensus();
        for (int k = 0; k < 3; ++k) census[k] += double(c[k]);
        ++nCensus;
      }
    }
    pmc.finishFlights();   // PMC_CARRY: the flights still in flight to their end
    {
      const auto prec = std::cout.precision();
      const auto flags = std::cout.flags();
      std::cout << std::fixed << std::setprecision(4) << "    cell-set deposition took "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - pmcStart).count()
                << " s wall clock\n"
                << "    STEP TIMING [s]: " << steps << " steps " << pmc.statistics().tStep << ", prepare "
                << pmc.statistics().tPrepare << " (band " << pmc.bandSeconds() - band0 << ", normals "
                << pmc.normalSeconds() - normals0 << ", change scan " << pmc.syncSeconds() - sync0
                << "), transport " << pmc.statistics().tTransport << ", timed events " << pmc.statistics().tTimed
                << ", thermal scan " << pmc.statistics().tScan << ", settle detached " << pmc.statistics().tSettle
                << ", normals on first read " << pmc.lazyNormalWallSeconds()
                << std::endl;
      std::cout << "    SETTLE DETACHED [s]: surface lists " << pmc.statistics().tSettleSync
                << ", search and settling " << pmc.statistics().tSettle - pmc.statistics().tSettleSync
                << std::endl;
      std::cout << "    RAY-TRACING TREES: " << pmc.treeBuilds() << " full builds, "
                << pmc.recentTreeBuilds() << " builds of the tree of new band cells; boxes built "
              << pmc.treeBoxesFull() << " in full builds, " << pmc.treeBoxesSmall()
              << " in the " << pmc.smallTrees() << " small tree(s)\n";
      vsettings::printParallel(pmc);
      std::cout.flags(flags);
      std::cout.precision(prec);
    }
    if (cvd) {
      const double tot = census[0] + census[1] + census[2];
      std::cout << std::setprecision(5)
                << "    coverages, second half (" << nCensus << " samples of "
                << (nCensus ? tot / nCensus : 0.) << " surface cells): "
                << "SiH3 " << census[1] / std::max(tot, 1.) << ",  H "
                << census[2] / std::max(tot, 1.) << ",  free "
                << census[0] / std::max(tot, 1.) << "\n"
                << "    R1 adsorbed " << pmc.statistics().nCvdAds << ";  after the sticking "
                << "draw: site taken " << pmc.statistics().nCvdSiteBusy << ", neighbour "
                << "taken " << pmc.statistics().nCvdMateBusy << ", no neighbour "
                << pmc.statistics().nCvdNoMate << "\n"
                << "    R2 " << pmc.statistics().nCvdGrow << " (cells grown "
                << pmc.statistics().nCvdGrowCell << "),  R3 pairs " << pmc.statistics().nCvdH2
                << " (firings without a partner " << pmc.statistics().nCvdR3Miss << ")\n"
                << "    H* hops " << pmc.statistics().nCvdHop << " (blocked "
                << pmc.statistics().nCvdHopBlocked << "),  adsorbates moved off a grown "
                << "cell " << pmc.statistics().nCvdMoved << ", lost " << pmc.statistics().nCvdLost << "\n";
      if (BLANKET) {
        // the second half leaves out the bare-start transient
        const double perNm = std::pow(DX, D) / (T(4) * W * yLength());
        const double tHalf = time * double(steps - (steps + 1) / 2) / steps;
        std::cout << "    film " << double(pmc.depositedCells()) * perNm
                  << " nm against the rate law's " << GR * time << " nm;"
                  << "  second half " << double(pmc.depositedCells() - cellsHalf) *
                                             perNm / tHalf
                  << " nm/s against " << GR << "\n";
      }
    }
    dump("dep_pmc_final.vtu");
    // TEST (DEP_FROZEN): arrivals and sticks per exposed cell
    if (frozen && D == 2) {
      const auto &arr = pmc.neutralHitsF();
      const auto &stk = pmc.neutralHitsO();
      const auto &dd = lat.dims();
      std::ofstream f("dep_pmc_flux.csv");
      f << "x,z,arrivals,sticks\n";
      size_t nArr = 0, nStk = 0;
      std::array<int, D> q{};
      for (int j = 0; j < dd[1]; ++j)
        for (int i = 0; i < dd[0]; ++i) {
          q[0] = i; q[1] = j;
          const int c = lat.cellId(q);
          if (c < 0 || fill[c] < T(0.5)) continue;
          bool exposed = false;
          for (int d = 0; d < D && !exposed; ++d)
            for (int sg = -1; sg <= 1 && !exposed; sg += 2) {
              auto nb = q; nb[d] += sg;
              const int b = lat.cellId(nb);
              if (b >= 0 && fill[b] < T(0.5)) exposed = true;
            }
          if (!exposed) continue;
          const size_t a = c < (int)arr.size() ? arr[c] : 0;
          const size_t k = c < (int)stk.size() ? stk[c] : 0;
          nArr += a; nStk += k;
          f << lat.minCorner()[0] + DX * (i + T(0.5)) << ','
            << lat.minCorner()[1] + DX * (j + T(0.5)) << ',' << a << ',' << k
            << '\n';
        }
      std::cout << "    FROZEN: wrote dep_pmc_flux.csv, " << nArr
                << " arrivals and " << nStk << " sticks on exposed cells\n";
    }
    const double perCell = p.rho * std::pow(DX, D) * cellDepth();
    std::cout << std::setprecision(4)
              << "    launched " << pmc.statistics().nLaunch << ",  surface hits "
              << pmc.statistics().nHitN << "  (" << (double)pmc.statistics().nHitN / std::max<size_t>(pmc.statistics().nLaunch, 1)
              << " per particle)\n"
              << "    stuck " << pmc.statistics().nDepStick << " (" << pmc.statistics().nDepFail
              << " with nowhere to go),  cells grown " << pmc.depositedCells()
              << "  (dose " << pmc.statistics().nDepStick / perCell << " cells)\n"
              << "    reflections " << pmc.statistics().nBounce << ",  escaped " << pmc.statistics().nEscape
              << ",  capped " << pmc.statistics().nBounceCap << "\n";
  }
}
