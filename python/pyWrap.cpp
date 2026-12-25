#include "pyWrapDimension.hpp"

PYBIND11_MODULE(VIENNAPS_MODULE_NAME, module) {
  module.doc() =
      "ViennaPS is a header-only C++ library for process and topography "
      "simulation in microelectronic fabrication. It models the evolution of "
      "2D and 3D surfaces during etching, deposition, oxidation, and related "
      "steps, combining advanced level-set methods for surface evolution with "
      "Monte Carlo ray tracing for flux calculation and physics-based solvers "
      "for coupled processes. The oxidation model simulates LOCOS and trench "
      "oxidation through a fully coupled diffusion-viscous flow solver with "
      "nitride mask deformation, capturing bird's beak formation and "
      "stress-driven oxide redistribution.";

  // set version string of python module
  module.attr("__version__") = versionString();
  module.attr("version") = versionString();

  // wrap omp_set_num_threads to control number of threads
  module.def("setNumThreads", &omp_set_num_threads);

  module.def("gpuAvailable", &gpuAvailable,
             "Check if ViennaPS was compiled with GPU support.");

  py::native_enum<OxidantType>(module, "OxidantType", "enum.IntEnum")
      .value("Dry", OxidantType::Dry)
      .value("Wet", OxidantType::Wet)
      .finalize();

  py::native_enum<SiliconOrientation>(module, "SiliconOrientation",
                                      "enum.IntEnum")
      .value("Si100", SiliconOrientation::Si100)
      .value("Si110", SiliconOrientation::Si110)
      .value("Si111", SiliconOrientation::Si111)
      .value("PolySi", SiliconOrientation::PolySi)
      .finalize();

  py::native_enum<GpuMode>(module, "GpuMode", "enum.IntEnum")
      .value("Gpu", GpuMode::Gpu)
      .value("Cpu", GpuMode::Cpu)
      .finalize();

  py::native_enum<GpuPreconditioner>(module, "GpuPreconditioner",
                                     "enum.IntEnum")
      .value("Jacobi", GpuPreconditioner::Jacobi)
      .value("ILU0", GpuPreconditioner::ILU0)
      .finalize();

  // Logger
  py::class_<Logger, SmartPointer<Logger>>(module, "Logger", py::module_local())
      .def_static("setLogLevel", py::overload_cast<LogLevel>(&Logger::setLogLevel))
      .def_static("getLogLevel", &Logger::getLogLevel)
      .def_static("setLogFile", &Logger::setLogFile)
      .def_static("appendToLogFile", &Logger::appendToLogFile)
      .def_static("closeLogFile", &Logger::closeLogFile)
      .def_static("getInstance", &Logger::getInstance,
                  py::return_value_policy::reference)
      .def("addDebug", &Logger::addDebug)
      .def("addTiming", (Logger & (Logger::*)(const std::string &, double)) &
                            Logger::addTiming)
      .def("addTiming",
           (Logger & (Logger::*)(const std::string &, double, double)) &
               Logger::addTiming)
      .def("addInfo", &Logger::addInfo)
      .def("addWarning", &Logger::addWarning)
      .def("addError", &Logger::addError, py::arg("s"),
           py::arg("shouldAbort") = true)
      .def("print", [](Logger &instance) { instance.print(std::cout); });

  // Built-in material enum
  auto builtInMatEnum = py::native_enum<BuiltInMaterial>(
      module, "BuiltInMaterial", "enum.IntEnum",
      "Fixed built-in material types for domain and level sets");
#define ENUM_BIND(id, sym, cat, dens, cond, color)                             \
  builtInMatEnum.value(#sym, BuiltInMaterial::sym);
  BUILTIN_MATERIAL_LIST(ENUM_BIND)
#undef ENUM_BIND
  builtInMatEnum.finalize();

  // Unified material handle
  auto materialClass = py::class_<Material>(module, "Material");
  materialClass.def(py::init<>())
      .def(py::init<BuiltInMaterial>())
      .def(py::init<int>())
      .def_static("custom", &Material::custom, py::arg("id"))
      .def("isBuiltIn", &Material::isBuiltIn)
      .def("isCustom", &Material::isCustom)
      .def("builtIn", &Material::builtIn)
      .def("customId", &Material::customId)
      .def("legacyId", &Material::legacyId)
      .def("kind", &Material::kind)
      .def("__int__", [](const Material &m) { return static_cast<int>(m); })
      .def("__hash__",
           [](const Material &m) { return std::hash<Material>{}(m); })
      .def("__repr__",
           [](const Material &m) {
             return "Material('" + MaterialMap::toString(m) + "')";
           })
      .def(py::self == py::self)
      .def(py::self != py::self);

#define MATERIAL_CONST(id, sym, cat, dens, cond, color)                        \
  materialClass.attr(#sym) = py::cast(Material::sym);
  BUILTIN_MATERIAL_LIST(MATERIAL_CONST)
#undef MATERIAL_CONST

  py::implicitly_convertible<BuiltInMaterial, Material>();

  py::native_enum<Material::Kind>(module, "MaterialKind", "enum.IntEnum")
      .value("BuiltIn", Material::Kind::BuiltIn)
      .value("Custom", Material::Kind::Custom)
      .finalize();

  // MaterialInfo
  py::class_<MaterialInfo>(module, "MaterialInfo")
      .def_readwrite("name", &MaterialInfo::name)
      .def_readwrite("category", &MaterialInfo::category)
      .def_readwrite("density_gcm3", &MaterialInfo::density_gcm3)
      .def_readwrite("conductive", &MaterialInfo::conductive)
      .def_readwrite("color_hex", &MaterialInfo::colorHex)
      // convenience: "#RRGGBB"
      .def_property_readonly("color_rgb", [](const MaterialInfo &x) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "#%06x",
                      (unsigned)(x.colorHex & 0xFFFFFFu));
        return std::string(buf);
      });

  py::class_<MaterialRegistry>(module, "MaterialRegistry")
      .def_static(
          "instance",
          []() -> MaterialRegistry & { return MaterialRegistry::instance(); },
          py::return_value_policy::reference)
      .def("registerMaterial", &MaterialRegistry::registerMaterial,
           py::arg("name"))
      .def("hasMaterial", (bool(MaterialRegistry::*)(std::string_view) const) &
                              MaterialRegistry::hasMaterial)
      .def("hasMaterial", (bool(MaterialRegistry::*)(Material) const) &
                              MaterialRegistry::hasMaterial)
      .def("findMaterial", &MaterialRegistry::findMaterial, py::arg("name"))
      .def("getMaterial", &MaterialRegistry::getMaterial, py::arg("name"))
      .def(
          "getName",
          [](const MaterialRegistry &registry, const Material material) {
            return std::string(registry.getName(material));
          },
          py::arg("material"))
      .def("isBuiltIn", &MaterialRegistry::isBuiltIn, py::arg("material"))
      .def("getInfo", &MaterialRegistry::getInfo)
      .def("setInfo", &MaterialRegistry::setInfo)
      .def("customMaterialCount", &MaterialRegistry::customMaterialCount);

  // Material category enum
  py::native_enum<MaterialCategory>(module, "MaterialCategory", "enum.IntEnum")
      .value("Generic", MaterialCategory::Generic)
      .value("Silicon", MaterialCategory::Silicon)
      .value("OxideNitride", MaterialCategory::OxideNitride)
      .value("Hardmask", MaterialCategory::Hardmask)
      .value("Metal", MaterialCategory::Metal)
      .value("Silicide", MaterialCategory::Silicide)
      .value("Compound", MaterialCategory::Compound)
      .value("TwoD", MaterialCategory::TwoD)
      .value("TCO", MaterialCategory::TCO)
      .value("Misc", MaterialCategory::Misc)
      .finalize();

  // MaterialMap
  py::class_<MaterialMap, SmartPointer<MaterialMap>>(module, "MaterialMap")
      .def(py::init<>())
      .def("insertNextMaterial", &MaterialMap::insertNextMaterial,
           py::arg("material"))
      .def("getMaterialIdAtIdx", &MaterialMap::getMaterialIdAtIdx)
      .def("getMaterialAtIdx", &MaterialMap::getMaterialAtIdx)
      .def("getMaterialMap", &MaterialMap::getMaterialMap)
      .def("size", &MaterialMap::size)
      .def_static("mapToMaterial", &MaterialMap::mapToMaterial<T>,
                  "Map a float to a material.")
      .def_static("isMaterial", py::overload_cast<const T, const Material>(
                                    &MaterialMap::isMaterial<T>))
      .def_static("isMaterial",
                  py::overload_cast<const T, const std::span<const Material>>(
                      &MaterialMap::isMaterial<T>))
      .def_static("fromString", &MaterialMap::fromString, py::arg("name"),
                  "Resolve built-in or register custom material by name.")
      .def_static("toString",
                  py::overload_cast<const Material>(&MaterialMap::toString),
                  "Get the name of a material.")
      .def_static("toString",
                  py::overload_cast<const int>(&MaterialMap::toString),
                  "Get the name of a material.");

  // Meta Data Enum
  py::native_enum<MetaDataLevel>(module, "MetaDataLevel", "enum.IntEnum")
      .value("NONE", MetaDataLevel::NONE)
      .value("GRID", MetaDataLevel::GRID)
      .value("PROCESS", MetaDataLevel::PROCESS)
      .value("FULL", MetaDataLevel::FULL)
      .finalize();

#ifdef VIENNALS_VTK_RENDERING
  // Render Mode Enum
  py::native_enum<RenderMode>(module, "RenderMode", "enum.IntEnum")
      .value("SURFACE", RenderMode::SURFACE)
      .value("INTERFACE", RenderMode::INTERFACE)
      .value("VOLUME", RenderMode::VOLUME)
      .finalize();
#endif

  // HoleShape Enum
  py::native_enum<HoleShape>(module, "HoleShape", "enum.IntEnum")
      .value("FULL", HoleShape::FULL)
      .value("HALF", HoleShape::HALF)
      .value("QUARTER", HoleShape::QUARTER)
      .finalize();

  /****************************************************************************
   *                               MODEL FRAMEWORK                            *
   ****************************************************************************/

  // Units
  // Length
  py::native_enum<decltype(units::Length::METER)>(module, "LengthUnit",
                                                  "enum.IntEnum")
      .value("METER", units::Length::METER)
      .value("CENTIMETER", units::Length::CENTIMETER)
      .value("MILLIMETER", units::Length::MILLIMETER)
      .value("MICROMETER", units::Length::MICROMETER)
      .value("NANOMETER", units::Length::NANOMETER)
      .value("ANGSTROM", units::Length::ANGSTROM)
      .value("UNDEFINED", units::Length::UNDEFINED)
      .finalize();

  py::class_<units::Length>(module, "Length")
      .def_static("setUnit", py::overload_cast<const std::string &>(
                                 &units::Length::setUnit))
      .def_static("getInstance", &units::Length::getInstance,
                  py::return_value_policy::reference)
      .def("convertMeter", &units::Length::convertMeter)
      .def("convertCentimeter", &units::Length::convertCentimeter)
      .def("convertMillimeter", &units::Length::convertMillimeter)
      .def("convertMicrometer", &units::Length::convertMicrometer)
      .def("convertNanometer", &units::Length::convertNanometer)
      .def("convertAngstrom", &units::Length::convertAngstrom)
      .def("toString", &units::Length::toString)
      .def("toShortString", &units::Length::toShortString);

  // Time
  py::native_enum<decltype(units::Time::MINUTE)>(module, "TimeUnit",
                                                 "enum.IntEnum")
      .value("MINUTE", units::Time::MINUTE)
      .value("SECOND", units::Time::SECOND)
      .value("MILLISECOND", units::Time::MILLISECOND)
      .value("UNDEFINED", units::Time::UNDEFINED)
      .finalize();

  py::class_<units::Time>(module, "Time")
      .def_static("setUnit",
                  py::overload_cast<const std::string &>(&units::Time::setUnit))
      .def_static("getInstance", &units::Time::getInstance,
                  py::return_value_policy::reference)
      .def("convertMinute", &units::Time::convertMinute)
      .def("convertSecond", &units::Time::convertSecond)
      .def("convertMillisecond", &units::Time::convertMillisecond)
      .def("toString", &units::Time::toString)
      .def("toShortString", &units::Time::toShortString);

  // MaterialValueMap
  py::class_<MaterialValueMap<T>>(module, "MaterialValueMap")
      .def(py::init<>())
      .def(py::init([](py::dict d) {
             MaterialValueMap<T> m;
             for (auto item : d)
               m.set(item.first.cast<Material>(), item.second.cast<T>());
             return m;
           }),
           py::arg("d"))
      .def("set", &MaterialValueMap<T>::set, py::arg("material"),
           py::arg("value"))
      .def("get",
           (T(MaterialValueMap<T>::*)(Material) const) &
               MaterialValueMap<T>::get,
           py::arg("material"))
      .def("getDefault", &MaterialValueMap<T>::getDefault)
      .def("setDefault", &MaterialValueMap<T>::setDefault, py::arg("value"))
      .def("clearAll", &MaterialValueMap<T>::clearAll);
  py::implicitly_convertible<py::dict, MaterialValueMap<T>>();

  // ProcessParams
  py::class_<ProcessParams<T>, SmartPointer<ProcessParams<T>>>(module,
                                                               "ProcessParams")
      .def(py::init<>())
      .def("insertNextScalar", &ProcessParams<T>::insertNextScalar)
      .def("getScalarData",
           (T & (ProcessParams<T>::*)(int)) & ProcessParams<T>::getScalarData)
      .def("getScalarData", (const T &(ProcessParams<T>::*)(int) const) &
                                ProcessParams<T>::getScalarData)
      .def("getScalarData", (T & (ProcessParams<T>::*)(const std::string &)) &
                                ProcessParams<T>::getScalarData)
      .def("getScalarDataIndex", &ProcessParams<T>::getScalarDataIndex)
      .def("getScalarData", (std::vector<T> & (ProcessParams<T>::*)()) &
                                ProcessParams<T>::getScalarData)
      .def("getScalarData",
           (const std::vector<T> &(ProcessParams<T>::*)() const) &
               ProcessParams<T>::getScalarData)
      .def("getScalarDataLabel", &ProcessParams<T>::getScalarDataLabel);

  // Neutral Transport Parameters
  py::class_<NeutralTransportParameters<T>>(module,
                                            "NeutralTransportParameters")
      .def(py::init<>())
      .def_readwrite("incomingFlux",
                     &NeutralTransportParameters<T>::incomingFlux)
      .def_readwrite("zeroCoverageSticking",
                     &NeutralTransportParameters<T>::zeroCoverageSticking)
      .def_readwrite("etchFrontSticking",
                     &NeutralTransportParameters<T>::etchFrontSticking)
      .def_readwrite("desorptionRate",
                     &NeutralTransportParameters<T>::desorptionRate)
      .def_readwrite("surfaceSiteDensity",
                     &NeutralTransportParameters<T>::surfaceSiteDensity)
      .def_readwrite("coverageTimeStep",
                     &NeutralTransportParameters<T>::coverageTimeStep)
      .def_readwrite("useSteadyStateCoverage",
                     &NeutralTransportParameters<T>::useSteadyStateCoverage)
      .def_readwrite(
          "surfaceDiffusionCoefficient",
          &NeutralTransportParameters<T>::surfaceDiffusionCoefficient)
      //   .def_readwrite("surfaceDiffusionRadius",
      //                  &NeutralTransportParameters<T>::surfaceDiffusionRadius)
      //   .def_readwrite("surfaceDiffusionTolerance",
      //                  &NeutralTransportParameters<T>::surfaceDiffusionTolerance)
      //   .def_readwrite("etchRate", &NeutralTransportParameters<T>::etchRate)
      .def_readwrite("sourceDistributionPower",
                     &NeutralTransportParameters<T>::sourceDistributionPower)
      .def_readwrite("etchFrontMaterial",
                     &NeutralTransportParameters<T>::etchFrontMaterial)
      .def_readwrite("fluxLabel", &NeutralTransportParameters<T>::fluxLabel)
      .def_readwrite("coverageLabel",
                     &NeutralTransportParameters<T>::coverageLabel);

  // Plasma Etching Parameters
  py::class_<PlasmaEtchingParameters<T>::MaskType>(
      module, "PlasmaEtchingParametersMask")
      .def(py::init<>())
      .def_readwrite("rho", &PlasmaEtchingParameters<T>::MaskType::rho)
      .def_readwrite("A_sp", &PlasmaEtchingParameters<T>::MaskType::A_sp)
      .def_readwrite("B_sp", &PlasmaEtchingParameters<T>::MaskType::B_sp)
      .def_readwrite("Eth_sp", &PlasmaEtchingParameters<T>::MaskType::Eth_sp);

  py::class_<PlasmaEtchingParameters<T>::PolymerType>(
      module, "PlasmaEtchingParametersPolymer")
      .def(py::init<>())
      .def_readwrite("rho", &PlasmaEtchingParameters<T>::PolymerType::rho)
      .def_readwrite("A_sp", &PlasmaEtchingParameters<T>::PolymerType::A_sp)
      .def_readwrite("B_sp", &PlasmaEtchingParameters<T>::PolymerType::B_sp)
      .def_readwrite("Eth_sp", &PlasmaEtchingParameters<T>::PolymerType::Eth_sp)
      .def_readwrite(
          "usePolyCosThetaYield",
          &PlasmaEtchingParameters<T>::PolymerType::usePolyCosThetaYield)
      .def_readwrite("a1", &PlasmaEtchingParameters<T>::PolymerType::a1)
      .def_readwrite("a2", &PlasmaEtchingParameters<T>::PolymerType::a2)
      .def_readwrite("a3", &PlasmaEtchingParameters<T>::PolymerType::a3)
      .def_readwrite("a4", &PlasmaEtchingParameters<T>::PolymerType::a4);

  py::class_<PlasmaEtchingParameters<T>::MaterialType>(
      module, "PlasmaEtchingParametersSubstrate")
      .def(py::init<>())
      .def_readwrite("rho", &PlasmaEtchingParameters<T>::MaterialType::rho)
      .def_readwrite("k_sigma",
                     &PlasmaEtchingParameters<T>::MaterialType::k_sigma)
      .def_readwrite("beta_sigma",
                     &PlasmaEtchingParameters<T>::MaterialType::beta_sigma)
      .def_readwrite("Eth_sp",
                     &PlasmaEtchingParameters<T>::MaterialType::Eth_sp)
      .def_readwrite("A_sp", &PlasmaEtchingParameters<T>::MaterialType::A_sp)
      .def_readwrite("B_sp", &PlasmaEtchingParameters<T>::MaterialType::B_sp)
      //  .def_readwrite("theta_g_sp",
      //                 &PlasmaEtchingParameters<T>::MaterialType::theta_g_sp)
      .def_readwrite("Eth_ie",
                     &PlasmaEtchingParameters<T>::MaterialType::Eth_ie)
      .def_readwrite("A_ie", &PlasmaEtchingParameters<T>::MaterialType::A_ie)
      .def_readwrite("B_ie", &PlasmaEtchingParameters<T>::MaterialType::B_ie);
  //  .def_readwrite("theta_g_ie",
  //  &PlasmaEtchingParameters<T>::MaterialType::theta_g_ie);

  py::class_<PlasmaEtchingParameters<T>::PassivationType>(
      module, "PlasmaEtchingParametersPassivation")
      .def(py::init<>())
      .def_readwrite("Eth_ie",
                     &PlasmaEtchingParameters<T>::PassivationType::Eth_ie)
      .def_readwrite("A_ie",
                     &PlasmaEtchingParameters<T>::PassivationType::A_ie);

  py::class_<PlasmaEtchingParameters<T>::IonType>(module,
                                                  "PlasmaEtchingParametersIons")
      .def(py::init<>())
      .def_readwrite("meanEnergy",
                     &PlasmaEtchingParameters<T>::IonType::meanEnergy)
      .def_readwrite("sigmaEnergy",
                     &PlasmaEtchingParameters<T>::IonType::sigmaEnergy)
      .def_readwrite("exponent", &PlasmaEtchingParameters<T>::IonType::exponent)
      .def_readwrite("inflectAngle",
                     &PlasmaEtchingParameters<T>::IonType::inflectAngle)
      .def_readwrite("n_l", &PlasmaEtchingParameters<T>::IonType::n_l)
      .def_readwrite("minAngle", &PlasmaEtchingParameters<T>::IonType::minAngle)
      .def_readwrite("thetaRMin",
                     &PlasmaEtchingParameters<T>::IonType::thetaRMin)
      .def_readwrite("thetaRMax",
                     &PlasmaEtchingParameters<T>::IonType::thetaRMax);

  py::class_<PlasmaEtchingParameters<T>>(module, "PlasmaEtchingParameters")
      .def(py::init<>())
      .def_readwrite("ionFlux", &PlasmaEtchingParameters<T>::ionFlux)
      .def_readwrite("etchantFlux", &PlasmaEtchingParameters<T>::etchantFlux)
      .def_readwrite("passivationFlux",
                     &PlasmaEtchingParameters<T>::passivationFlux)
      .def_readwrite("etchStopDepth",
                     &PlasmaEtchingParameters<T>::etchStopDepth)
      .def_readwrite("etchantDiffusionCoefficient",
                     &PlasmaEtchingParameters<T>::etchantDiffusionCoefficient)
      .def_readwrite(
          "passivationDiffusionCoefficient",
          &PlasmaEtchingParameters<T>::passivationDiffusionCoefficient)
      .def_readwrite("rateFactors", &PlasmaEtchingParameters<T>::rateFactors)
      .def_readwrite("beta_E", &PlasmaEtchingParameters<T>::beta_E)
      .def_readwrite("beta_P", &PlasmaEtchingParameters<T>::beta_P)
      .def_readwrite("Mask", &PlasmaEtchingParameters<T>::Mask)
      .def_readwrite("Substrate", &PlasmaEtchingParameters<T>::Substrate)
      .def_readwrite("Passivation", &PlasmaEtchingParameters<T>::Passivation)
      .def_readwrite("Polymer", &PlasmaEtchingParameters<T>::Polymer)
      .def_readwrite("Ions", &PlasmaEtchingParameters<T>::Ions);

  // CF4O2 Parameters
  py::class_<CF4O2Parameters<T>::MaskType>(module, "CF4O2ParametersMask")
      .def(py::init<>())
      .def_readwrite("rho", &CF4O2Parameters<T>::MaskType::rho)
      .def_readwrite("A_sp", &CF4O2Parameters<T>::MaskType::A_sp)
      .def_readwrite("Eth_sp", &CF4O2Parameters<T>::MaskType::Eth_sp);

  py::class_<CF4O2Parameters<T>::SiType>(module, "CF4O2ParametersSi")
      .def(py::init<>())
      .def_readwrite("rho", &CF4O2Parameters<T>::SiType::rho)
      .def_readwrite("k_sigma", &CF4O2Parameters<T>::SiType::k_sigma)
      .def_readwrite("beta_sigma", &CF4O2Parameters<T>::SiType::beta_sigma)
      .def_readwrite("Eth_sp", &CF4O2Parameters<T>::SiType::Eth_sp)
      .def_readwrite("A_sp", &CF4O2Parameters<T>::SiType::A_sp)
      .def_readwrite("Eth_ie", &CF4O2Parameters<T>::SiType::Eth_ie)
      .def_readwrite("A_ie", &CF4O2Parameters<T>::SiType::A_ie);

  py::class_<CF4O2Parameters<T>::SiGeType>(module, "CF4O2ParametersSiGe")
      .def(py::init<>())
      .def_readwrite("x", &CF4O2Parameters<T>::SiGeType::x)
      .def_readwrite("rho", &CF4O2Parameters<T>::SiGeType::rho)
      .def_readwrite("k_sigma", &CF4O2Parameters<T>::SiGeType::k_sigma)
      .def_readwrite("beta_sigma", &CF4O2Parameters<T>::SiGeType::beta_sigma)
      .def_readwrite("Eth_sp", &CF4O2Parameters<T>::SiGeType::Eth_sp)
      .def_readwrite("A_sp", &CF4O2Parameters<T>::SiGeType::A_sp)
      .def_readwrite("Eth_ie", &CF4O2Parameters<T>::SiGeType::Eth_ie)
      .def_readwrite("A_ie", &CF4O2Parameters<T>::SiGeType::A_ie)
      .def("k_sigma_SiGe", &CF4O2Parameters<T>::SiGeType::k_sigma_SiGe);

  py::class_<CF4O2Parameters<T>::PassivationType>(module,
                                                  "CF4O2ParametersPassivation")
      .def(py::init<>())
      .def_readwrite("Eth_O_ie", &CF4O2Parameters<T>::PassivationType::Eth_O_ie)
      .def_readwrite("Eth_C_ie", &CF4O2Parameters<T>::PassivationType::Eth_C_ie)
      .def_readwrite("A_O_ie", &CF4O2Parameters<T>::PassivationType::A_O_ie)
      .def_readwrite("A_C_ie", &CF4O2Parameters<T>::PassivationType::A_C_ie);

  py::class_<CF4O2Parameters<T>::IonType>(module, "CF4O2ParametersIons")
      .def(py::init<>())
      .def_readwrite("meanEnergy", &CF4O2Parameters<T>::IonType::meanEnergy)
      .def_readwrite("sigmaEnergy", &CF4O2Parameters<T>::IonType::sigmaEnergy)
      .def_readwrite("exponent", &CF4O2Parameters<T>::IonType::exponent)
      .def_readwrite("inflectAngle", &CF4O2Parameters<T>::IonType::inflectAngle)
      .def_readwrite("n_l", &CF4O2Parameters<T>::IonType::n_l)
      .def_readwrite("minAngle", &CF4O2Parameters<T>::IonType::minAngle);

  py::class_<CF4O2Parameters<T>>(module, "CF4O2Parameters")
      .def(py::init<>())
      .def_readwrite("ionFlux", &CF4O2Parameters<T>::ionFlux)
      .def_readwrite("etchantFlux", &CF4O2Parameters<T>::etchantFlux)
      .def_readwrite("oxygenFlux", &CF4O2Parameters<T>::oxygenFlux)
      .def_readwrite("polymerFlux", &CF4O2Parameters<T>::polymerFlux)
      .def_readwrite("etchStopDepth", &CF4O2Parameters<T>::etchStopDepth)
      .def_readwrite("fluxIncludeSticking",
                     &CF4O2Parameters<T>::fluxIncludeSticking)
      .def_readwrite("gamma_F", &CF4O2Parameters<T>::gamma_F)
      .def_readwrite("gamma_F_oxidized", &CF4O2Parameters<T>::gamma_F_oxidized)
      .def_readwrite("gamma_O", &CF4O2Parameters<T>::gamma_O)
      .def_readwrite("gamma_O_passivated",
                     &CF4O2Parameters<T>::gamma_O_passivated)
      .def_readwrite("gamma_C", &CF4O2Parameters<T>::gamma_C)
      .def_readwrite("gamma_C_oxidized", &CF4O2Parameters<T>::gamma_C_oxidized)
      .def_readwrite("Mask", &CF4O2Parameters<T>::Mask)
      .def_readwrite("Si", &CF4O2Parameters<T>::Si)
      .def_readwrite("SiGe", &CF4O2Parameters<T>::SiGe)
      .def_readwrite("Passivation", &CF4O2Parameters<T>::Passivation)
      .def_readwrite("Ions", &CF4O2Parameters<T>::Ions);

  // Chemical Mechanism (data-driven CVD surface chemistry)
  py::class_<ChemicalMechanism<T>>(module, "ChemicalMechanism")
      .def(py::init<>())
      .def_static("fromFile", &readChemicalMechanism<T>, py::arg("filename"),
                  "Read a mechanism from a mechanism file, as written by "
                  "ViennaChem. The same reader a C++ example uses.")
      .def_static("fromJSON", &parseChemicalMechanism<T>, py::arg("text"),
                  "Read a mechanism from mechanism data held in memory, e.g. "
                  "`json.dumps(viennachem.from_file(...))`. The same reader as "
                  "fromFile, so there is one implementation, not two.")
      .def_readwrite("name", &ChemicalMechanism<T>::name)
      .def_readwrite("temperature", &ChemicalMechanism<T>::temperature)
      .def_readwrite("rhoSolid", &ChemicalMechanism<T>::rhoSolid)
      .def_readwrite("siteDensity", &ChemicalMechanism<T>::siteDensity)
      .def("setSiteTypeCount", &ChemicalMechanism<T>::setSiteTypeCount,
           py::arg("count"),
           "Declare how many surface site types the mechanism has (default 1).")
      .def("addCoverage", &ChemicalMechanism<T>::addCoverage, py::arg("name"),
           py::arg("diffusion") = 0., py::arg("site") = 0,
           "Declare a coverage field on site type `site`. Returns its index.")
      .def("addGasSpecies", &ChemicalMechanism<T>::addGasSpecies,
           py::arg("label"), py::arg("sourceFlux"), py::arg("traced"),
           "Declare a gas species. Returns its index.")
      .def("setSticking", &ChemicalMechanism<T>::setSticking,
           py::arg("gasIndex"), py::arg("s0"), py::arg("Ea"),
           py::arg("freeSiteExponent"), py::arg("beta") = 0., py::arg("site") = 0,
           "Sticking of the adsorption step that consumes this species. beta is "
           "the temperature exponent, -0.5 when derived from k_ads; site is the "
           "site type its free sites belong to.")
      .def("addReaction", &ChemicalMechanism<T>::addReaction,
           py::arg("prefactor"), py::arg("Ea"), py::arg("isAdsorption"),
           py::arg("freeSiteExponent"), py::arg("nu"), py::arg("solidAtoms"),
           py::arg("beta") = 0.,
           "Add a reaction. k = prefactor * T^beta * exp(-Ea/kT). "
           "freeSiteExponent is a list with one entry per site type. Returns "
           "its index.")
      .def(
          "setMaterialConstant",
          [](ChemicalMechanism<T> &m, int reactionIndex,
             const std::string &material, T prefactor, T Ea, T beta) {
            m.setMaterialConstant(reactionIndex,
                                  Material(builtInMaterialFromString(material)),
                                  prefactor, Ea, beta);
          },
          py::arg("reactionIndex"), py::arg("material"), py::arg("prefactor"),
          py::arg("Ea"), py::arg("beta") = 0.,
          "The rate constant this reaction takes on the named material. The "
          "prefactor, the barrier and the temperature exponent may each differ; "
          "a prefactor of zero means the step does not occur there.")
      .def("setMaterialConstantDefault",
           &ChemicalMechanism<T>::setMaterialConstantDefault,
           py::arg("reactionIndex"), py::arg("prefactor"), py::arg("Ea"),
           py::arg("beta") = 0.,
           "The rate constant for every material not named explicitly.")
      .def(
          "setStickingMaterialConstant",
          [](ChemicalMechanism<T> &m, int gasIndex, const std::string &material,
             T s0, T Ea, T beta) {
            m.setStickingMaterialConstant(
                gasIndex, Material(builtInMaterialFromString(material)), s0, Ea,
                beta);
          },
          py::arg("gasIndex"), py::arg("material"), py::arg("s0"),
          py::arg("Ea"), py::arg("beta") = 0.,
          "The sticking this species takes on the named material, so the "
          "particle re-emits according to the material it hit.")
      .def("setStickingMaterialConstantDefault",
           &ChemicalMechanism<T>::setStickingMaterialConstantDefault,
           py::arg("gasIndex"), py::arg("s0"), py::arg("Ea"),
           py::arg("beta") = 0.,
           "The sticking for every material not named explicitly.")
      .def("setIonSource", &ChemicalMechanism<T>::setIonSource,
           py::arg("meanEnergy"), py::arg("sigmaEnergy"), py::arg("exponent"),
           "Declare the ion source: mean and spread of the energy, and the "
           "source distribution power.")
      .def("setIonReflection", &ChemicalMechanism<T>::setIonReflection,
           py::arg("inflectAngle"), py::arg("n_l"), py::arg("minAngle"),
           py::arg("thetaRMin"), py::arg("thetaRMax"),
           "Angles governing how an ion loses energy and reflects, in degrees.")
      .def("addIonYield", &ChemicalMechanism<T>::addIonYield, py::arg("label"),
           py::arg("A"), py::arg("Eth"), py::arg("B") = 0.,
           py::arg("enhanced") = false, py::arg("sourceFlux") = 1.,
           "Declare a yield channel Y = A*max(sqrt(E)-sqrt(Eth),0)*f(theta). "
           "Returns the gas index carrying that yield-weighted flux, so an "
           "ion-driven reaction takes it as an ordinary gas factor.")
      .def(
          "setIonYieldMaterial",
          [](ChemicalMechanism<T> &m, int yieldIndex,
             const std::string &material, T A, T Eth) {
            m.setIonYieldMaterial(yieldIndex,
                                  Material(builtInMaterialFromString(material)),
                                  A, Eth);
          },
          py::arg("yieldIndex"), py::arg("material"), py::arg("A"),
          py::arg("Eth"),
          "The yield prefactor and threshold on the named material, for "
          "selectivity to a mask or a stop layer.")
      .def("addGasFactor", &ChemicalMechanism<T>::addGasFactor,
           py::arg("reactionIndex"), py::arg("gasIndex"), py::arg("exponent"))
      .def("addCoverageFactor", &ChemicalMechanism<T>::addCoverageFactor,
           py::arg("reactionIndex"), py::arg("coverageIndex"),
           py::arg("exponent"))
      .def("rateConstants", &ChemicalMechanism<T>::rateConstants)
      .def("stickingOf",
           static_cast<T (ChemicalMechanism<T>::*)(int) const>(
               &ChemicalMechanism<T>::stickingOf),
           py::arg("gasIndex"),
           "Sticking of this species, using the default material.")
      .def(
          "stickingOf",
          [](const ChemicalMechanism<T> &m, int gasIndex,
             const std::string &material) {
            return m.stickingOf(gasIndex,
                                Material(builtInMaterialFromString(material)));
          },
          py::arg("gasIndex"), py::arg("material"),
          "Sticking of this species on the named material.")
      .def(
          "solveCoverages",
          [](const ChemicalMechanism<T> &m, const std::vector<T> &gamma,
             std::vector<T> theta) {
            m.solveCoverages(gamma, m.rateConstants(), theta);
            return theta;
          },
          py::arg("gamma"), py::arg("theta0"),
          "Steady-state coverages for a given local flux vector.")
      .def(
          "growthRate",
          [](const ChemicalMechanism<T> &m, const std::vector<T> &gamma,
             const std::vector<T> &theta) {
            return m.growthRate(gamma, m.rateConstants(), theta);
          },
          py::arg("gamma"), py::arg("theta"),
          "Growth rate in nm/s for given coverages and local flux.")
      .def(
          "sourceFluxes",
          [](const ChemicalMechanism<T> &m, const std::string &material) {
            return m.sourceFluxes(
                material.empty() ? Material(BuiltInMaterial::Undefined)
                                 : Material(builtInMaterialFromString(material)));
          },
          py::arg("material") = "",
          "Incident flux of every gas species, with an ion yield channel "
          "evaluated at normal incidence.")
      .def_property_readonly(
          "coverageNames",
          [](const ChemicalMechanism<T> &m) { return m.coverageNames; })
      .def_property_readonly("solidNames",
                             [](const ChemicalMechanism<T> &m) {
                               std::vector<std::string> out;
                               for (const auto &s : m.solids)
                                 out.push_back(s.name);
                               return out;
                             })
      .def_property_readonly("particleLabels",
                             [](const ChemicalMechanism<T> &m) {
                               std::vector<std::string> out;
                               for (const auto &g : m.gas)
                                 if (g.traced && !g.isIonChannel)
                                   out.push_back(g.label);
                               return out;
                             })
      .def_property_readonly(
          "hasIonSource",
          [](const ChemicalMechanism<T> &m) { return m.ionSource.present; })
      .def_property_readonly(
          "ionMeanEnergy",
          [](const ChemicalMechanism<T> &m) { return m.ionSource.meanEnergy; })
      .def(
          "reactionSummary",
          [](const ChemicalMechanism<T> &m) {
            std::vector<std::string> out;
            out.reserve(m.reactions.size());
            for (const auto &r : m.reactions)
              out.push_back(r.equation);
            return out;
          },
          "The reactions as written in the mechanism file.")
      .def(
          "solveCoveragesOn",
          [](const ChemicalMechanism<T> &m, const std::vector<T> &gamma,
             std::vector<T> theta, const std::string &material) {
            const auto mat = Material(builtInMaterialFromString(material));
            m.solveCoverages(gamma, m.rateConstantsFor(mat), theta);
            return theta;
          },
          py::arg("gamma"), py::arg("theta0"), py::arg("material"),
          "Steady-state coverages on a named material, using its rate "
          "constants.")
      .def(
          "growthRateOn",
          [](const ChemicalMechanism<T> &m, const std::vector<T> &gamma,
             const std::vector<T> &theta, const std::string &material) {
            const auto mat = Material(builtInMaterialFromString(material));
            return m.growthRate(gamma, m.rateConstantsFor(mat), theta, mat);
          },
          py::arg("gamma"), py::arg("theta"), py::arg("material"),
          "Growth rate on a named material: its rate constants and its solid "
          "densities.")
      .def("addSolid", &ChemicalMechanism<T>::addSolid, py::arg("name"),
           py::arg("rho"),
           "Declare a solid phase and its density. Returns its index.")
      .def("setSolidDensity",
           [](ChemicalMechanism<T> &m, int solidIndex,
              const std::string &material, T rho) {
             m.setSolidDensity(solidIndex,
                               Material(builtInMaterialFromString(material)),
                               rho);
           },
           py::arg("solidIndex"), py::arg("material"), py::arg("rho"),
           "Density of this solid on a named material, when it differs.")
      .def("setEquation", &ChemicalMechanism<T>::setEquation,
           py::arg("reactionIndex"), py::arg("equation"),
           "The reaction as written in the file, kept for reporting.")
      .def("setSolidAtoms", &ChemicalMechanism<T>::setSolidAtoms,
           py::arg("reactionIndex"), py::arg("solidIndex"), py::arg("atoms"),
           "Atoms of a given solid added (or, negative, removed) per event.");

  // THE CELL SET's parameters (VoxelPMCParameters, models/psVoxelPMCParameters.hpp),
  // the one way to set the cell set up. The process model that takes them is
  // VoxelPMCModel (d2, d3).
  {
    using P = VoxelPMCParameters<T>;
    py::native_enum<P::Chemistry>(module, "VoxelPMCChemistry", "enum.IntEnum")
        .value("Cascade", P::Chemistry::Cascade)
        .value("SingleSpecies", P::Chemistry::SingleSpecies)
        .value("Deposition", P::Chemistry::Deposition)
        .value("SilaneCVD", P::Chemistry::SilaneCVD)
        .value("Mechanism", P::Chemistry::Mechanism)
        .value("Fluorocarbon", P::Chemistry::Fluorocarbon)
        .finalize();
    py::class_<P::CascadeType>(module, "VoxelPMCParametersCascade")
        .def(py::init<>())
        .def_readwrite("steps", &P::CascadeType::steps)
        .def_readwrite("probability", &P::CascadeType::probability)
        .def_readwrite("ionEnhancedStepFull", &P::CascadeType::ionEnhancedStepFull)
        .def_readwrite("ionEnhancedAngularLaw", &P::CascadeType::ionEnhancedAngularLaw)
        .def_readwrite("sputterAngularLaw", &P::CascadeType::sputterAngularLaw)
        .def_readwrite("sputterAll", &P::CascadeType::sputterAll);
    py::class_<P::SingleSpeciesType>(module, "VoxelPMCParametersSingleSpecies")
        .def(py::init<>())
        .def_readwrite("sticking", &P::SingleSpeciesType::sticking)
        .def_readwrite("atoms", &P::SingleSpeciesType::atoms)
        .def_readwrite("reactionProbability", &P::SingleSpeciesType::reactionProbability);
    py::class_<P::DepositionType>(module, "VoxelPMCParametersDeposition")
        .def(py::init<>())
        .def_readwrite("sticking", &P::DepositionType::sticking);
    py::class_<P::CVDType>(module, "VoxelPMCParametersCVD")
        .def(py::init<>())
        .def_readwrite("sticking", &P::CVDType::sticking)
        .def_readwrite("k1", &P::CVDType::k1)
        .def_readwrite("k2", &P::CVDType::k2)
        .def_readwrite("mixing", &P::CVDType::mixing);
    py::class_<P::MechanismType>(module, "VoxelPMCParametersMechanism")
        .def(py::init<>())
        // a copy of the mechanism goes in, and a copy comes out (None if unset)
        .def_property(
            "mechanism",
            [](const P::MechanismType &m) -> py::object {
              if (!m.mechanism)
                return py::none();
              return py::cast(ChemicalMechanism<T>(*m.mechanism));
            },
            [](P::MechanismType &m, const ChemicalMechanism<T> &mech) {
              m.mechanism = std::make_shared<const ChemicalMechanism<T>>(mech);
            })
        .def_readwrite("radiiNm", &P::MechanismType::radiiNm)
        .def_readwrite("traceThermalProducts",
                       &P::MechanismType::traceThermalProducts)
        .def_readwrite("shareIonsOnly", &P::MechanismType::shareIonsOnly)
        .def_readwrite("settleBareByCoverage",
                       &P::MechanismType::settleBareByCoverage);
    py::class_<P::FluorocarbonType>(module, "VoxelPMCParametersFluorocarbon")
        .def(py::init<>())
        .def_readwrite("fluxCF2", &P::FluorocarbonType::fluxCF2)
        .def_readwrite("fluxCF", &P::FluorocarbonType::fluxCF)
        .def_readwrite("fluxC2F3", &P::FluorocarbonType::fluxC2F3)
        .def_readwrite("fluxC2F4", &P::FluorocarbonType::fluxC2F4)
        .def_readwrite("fluxF", &P::FluorocarbonType::fluxF)
        .def_readwrite("fluxCF3p", &P::FluorocarbonType::fluxCF3p)
        .def_readwrite("fluxCF2p", &P::FluorocarbonType::fluxCF2p)
        .def_readwrite("fluxC2F4p", &P::FluorocarbonType::fluxC2F4p)
        .def_readwrite("fluxC2F5p", &P::FluorocarbonType::fluxC2F5p)
        .def_readwrite("fluxArp", &P::FluorocarbonType::fluxArp)
        .def_readwrite("fluxPoly", &P::FluorocarbonType::fluxPoly)
        .def_readwrite("fluxIon", &P::FluorocarbonType::fluxIon)
        .def_readwrite("fullTable", &P::FluorocarbonType::fullTable)
        .def_readwrite("stickOx", &P::FluorocarbonType::stickOx)
        .def_readwrite("stickPoly", &P::FluorocarbonType::stickPoly)
        .def_readwrite("stickAct", &P::FluorocarbonType::stickAct)
        .def_readwrite("kAct", &P::FluorocarbonType::kAct)
        .def_readwrite("Ec", &P::FluorocarbonType::Ec)
        .def_readwrite("pFPoly", &P::FluorocarbonType::pFPoly)
        .def_readwrite("pSputterP", &P::FluorocarbonType::pSputterP)
        .def_readwrite("pPolyWafer", &P::FluorocarbonType::pPolyWafer)
        .def_readwrite("pPassivate", &P::FluorocarbonType::pPassivate)
        .def_readwrite("pChemSputter", &P::FluorocarbonType::pChemSputter)
        .def_readwrite("pDissociate", &P::FluorocarbonType::pDissociate)
        .def_readwrite("pFluor1", &P::FluorocarbonType::pFluor1)
        .def_readwrite("pFluor2", &P::FluorocarbonType::pFluor2)
        .def_readwrite("rhoSi", &P::FluorocarbonType::rhoSi)
        .def_readwrite("Er", &P::FluorocarbonType::Er)
        .def_readwrite("Eth", &P::FluorocarbonType::Eth)
        .def_readwrite("meanEnergy", &P::FluorocarbonType::meanEnergy)
        .def_readwrite("sigmaEnergy", &P::FluorocarbonType::sigmaEnergy)
        .def_readwrite("monolayer", &P::FluorocarbonType::monolayer)
        .def_readwrite("rangePerEv", &P::FluorocarbonType::rangePerEv)
        .def_readwrite("neutralRange", &P::FluorocarbonType::neutralRange)
        .def_readwrite("rhoPoly", &P::FluorocarbonType::rhoPoly)
        .def_readwrite("rhoOxide", &P::FluorocarbonType::rhoOxide);
    py::class_<P::RunType>(module, "VoxelPMCParametersRun")
        .def(py::init<>())
        .def_readwrite("timeStep", &P::RunType::timeStep)
        .def_readwrite("depthBelow", &P::RunType::depthBelow)
        .def_readwrite("coverAbove", &P::RunType::coverAbove);
    py::class_<P::GPUType>(module, "VoxelPMCParametersGPU")
        .def(py::init<>())
        .def_readwrite("use", &P::GPUType::use)
        .def_readwrite("drainMin", &P::GPUType::drainMin)
        .def_readwrite("fitTable", &P::GPUType::fitTable)
        .def_readwrite("mirrorStripRatio", &P::GPUType::mirrorStripRatio)
        .def_readwrite("mirrorStripCap", &P::GPUType::mirrorStripCap);
    py::class_<P::DiagnosticsType>(module, "VoxelPMCParametersDiagnostics")
        .def(py::init<>())
        .def_readwrite("freezeSurface", &P::DiagnosticsType::freezeSurface)
        .def_readwrite("hitTally", &P::DiagnosticsType::hitTally)
        .def_readwrite("incrementalCheck", &P::DiagnosticsType::incrementalCheck)
        .def_readwrite("gpuProfile", &P::DiagnosticsType::gpuProfile);
    py::class_<P>(module, "VoxelPMCParameters")
        .def(py::init<>())
        .def_readwrite("chemistry", &P::chemistry)
        .def_readwrite("fluxF", &P::fluxF)
        .def_readwrite("fluxO", &P::fluxO)
        .def_readwrite("fluxIon", &P::fluxIon)
        .def_readwrite("stickF", &P::stickF)
        .def_readwrite("stickO", &P::stickO)
        .def_readwrite("kSigma", &P::kSigma)
        .def_readwrite("betaSigma", &P::betaSigma)
        .def_readwrite("rho", &P::rho)
        .def_readwrite("meanEnergy", &P::meanEnergy)
        .def_readwrite("sigmaEnergy", &P::sigmaEnergy)
        .def_readwrite("cosinePowerNeutral", &P::cosinePowerNeutral)
        .def_readwrite("cosinePowerIon", &P::cosinePowerIon)
        .def_readwrite("A_sp", &P::A_sp)
        .def_readwrite("Eth_sp", &P::Eth_sp)
        .def_readwrite("B_sp", &P::B_sp)
        .def_readwrite("A_ie", &P::A_ie)
        .def_readwrite("Eth_ie", &P::Eth_ie)
        .def_readwrite("A_p", &P::A_p)
        .def_readwrite("Eth_p", &P::Eth_p)
        .def_readwrite("sigma0", &P::sigma0)
        .def_readwrite("thetaRMin", &P::thetaRMin)
        .def_readwrite("thetaRMax", &P::thetaRMax)
        .def_readwrite("minAngle", &P::minAngle)
        .def_readwrite("inflectAngle", &P::inflectAngle)
        .def_readwrite("n_l", &P::n_l)
        .def_readwrite("Cascade", &P::Cascade)
        .def_readwrite("SingleSpecies", &P::SingleSpecies)
        .def_readwrite("Deposition", &P::Deposition)
        .def_readwrite("CVD", &P::CVD)
        .def_readwrite("Mechanism", &P::Mechanism)
        .def_readwrite("Fluorocarbon", &P::Fluorocarbon)
        .def_readwrite("Run", &P::Run)
        .def_readwrite("growthReach", &P::growthReach)
        .def_readwrite("particleSize", &P::particleSize)
        .def_readwrite("radiusF", &P::radiusF)
        .def_readwrite("radiusO", &P::radiusO)
        .def_readwrite("ionTiltAngle", &P::ionTiltAngle)
        .def_readwrite("slice2D", &P::slice2D)
        .def_readwrite("seed", &P::seed)
        .def_readwrite("ionWeight", &P::ionWeight)
        .def_readwrite("hopWeights", &P::hopWeights)
        .def_readwrite("maxBounce", &P::maxBounce)
        .def_readwrite("emitClear", &P::emitClear)
        .def_readwrite("maxSideTravel", &P::maxSideTravel)
        .def_readwrite("threads", &P::threads)
        .def_readwrite("carrySegments", &P::carrySegments)
        .def_readwrite("GPU", &P::GPU)
        .def_readwrite("Diagnostics", &P::Diagnostics);
  }

  // Fluorocarbon Parameters
  py::class_<FluorocarbonParameters<T>::MaterialParameters>(
      module, "FluorocarbonMaterialParameters")
      .def(py::init<>())
      .def_readwrite("density",
                     &FluorocarbonParameters<T>::MaterialParameters::density)
      .def_readwrite("beta_p",
                     &FluorocarbonParameters<T>::MaterialParameters::beta_p)
      .def_readwrite("beta_e",
                     &FluorocarbonParameters<T>::MaterialParameters::beta_e)
      .def_readwrite("Eth_sp",
                     &FluorocarbonParameters<T>::MaterialParameters::Eth_sp)
      .def_readwrite("Eth_ie",
                     &FluorocarbonParameters<T>::MaterialParameters::Eth_ie)
      .def_readwrite("A_sp",
                     &FluorocarbonParameters<T>::MaterialParameters::A_sp)
      .def_readwrite("B_sp",
                     &FluorocarbonParameters<T>::MaterialParameters::B_sp)
      .def_readwrite("A_ie",
                     &FluorocarbonParameters<T>::MaterialParameters::A_ie)
      .def_readwrite("Eth_sp",
                     &FluorocarbonParameters<T>::MaterialParameters::Eth_sp)
      .def_readwrite("K", &FluorocarbonParameters<T>::MaterialParameters::K)
      .def_readwrite("E_a", &FluorocarbonParameters<T>::MaterialParameters::E_a)
      .def_readwrite("id", &FluorocarbonParameters<T>::MaterialParameters::id);

  py::class_<FluorocarbonParameters<T>::IonType>(module,
                                                 "FluorocarbonParametersIons")
      .def(py::init<>())
      .def_readwrite("meanEnergy",
                     &FluorocarbonParameters<T>::IonType::meanEnergy)
      .def_readwrite("sigmaEnergy",
                     &FluorocarbonParameters<T>::IonType::sigmaEnergy)
      .def_readwrite("exponent", &FluorocarbonParameters<T>::IonType::exponent)
      .def_readwrite("inflectAngle",
                     &FluorocarbonParameters<T>::IonType::inflectAngle)
      .def_readwrite("n_l", &FluorocarbonParameters<T>::IonType::n_l)
      .def_readwrite("minAngle", &FluorocarbonParameters<T>::IonType::minAngle);

  py::class_<FluorocarbonParameters<T>>(module, "FluorocarbonParameters")
      .def(py::init<>())
      .def("addMaterial", &FluorocarbonParameters<T>::addMaterial,
           py::arg("materialParameters"))
      .def("getMaterialParameters",
           &FluorocarbonParameters<T>::getMaterialParameters,
           py::arg("material"))
      .def_readwrite("ionFlux", &FluorocarbonParameters<T>::ionFlux)
      .def_readwrite("etchantFlux", &FluorocarbonParameters<T>::etchantFlux)
      .def_readwrite("polyFlux", &FluorocarbonParameters<T>::polyFlux)
      .def_readwrite("delta_p", &FluorocarbonParameters<T>::delta_p)
      .def_readwrite("etchStopDepth", &FluorocarbonParameters<T>::etchStopDepth)
      .def_readwrite("temperature", &FluorocarbonParameters<T>::temperature)
      .def_readwrite("k_ie", &FluorocarbonParameters<T>::k_ie)
      .def_readwrite("k_ev", &FluorocarbonParameters<T>::k_ev)
      .def_readwrite("Ions", &FluorocarbonParameters<T>::Ions);

  py::class_<IBEParameters<T>::cos4YieldType>(module, "IBEParametersCos4Yield")
      .def(py::init<>())
      .def_readwrite("a1", &IBEParameters<T>::cos4YieldType::a1)
      .def_readwrite("a2", &IBEParameters<T>::cos4YieldType::a2)
      .def_readwrite("a3", &IBEParameters<T>::cos4YieldType::a3)
      .def_readwrite("a4", &IBEParameters<T>::cos4YieldType::a4)
      .def_readwrite("isDefined", &IBEParameters<T>::cos4YieldType::isDefined)
      .def("aSum", &IBEParameters<T>::cos4YieldType::aSum);

  // Ion Beam Etching Parameters
  py::class_<IBEParameters<T>>(module, "IBEParameters")
      .def(py::init<>())
      .def_readwrite("planeWaferRate", &IBEParameters<T>::planeWaferRate)
      .def_readwrite("materialPlaneWaferRate",
                     &IBEParameters<T>::materialPlaneWaferRate)
      .def_readwrite("meanEnergy", &IBEParameters<T>::meanEnergy)
      .def_readwrite("sigmaEnergy", &IBEParameters<T>::sigmaEnergy)
      .def_readwrite("thresholdEnergy", &IBEParameters<T>::thresholdEnergy)
      .def_readwrite("n_l", &IBEParameters<T>::n_l)
      .def_readwrite("inflectAngle", &IBEParameters<T>::inflectAngle)
      .def_readwrite("minAngle", &IBEParameters<T>::minAngle)
      .def_readwrite("tiltAngle", &IBEParameters<T>::tiltAngle)
      .def_readwrite("exponent", &IBEParameters<T>::exponent)
      //   .def_readwrite("yieldFunction", &IBEParameters<T>::yieldFunction) //
      //   problem with GIL
      .def_readwrite("cos4Yield", &IBEParameters<T>::cos4Yield)
      .def_readwrite("thetaRMin", &IBEParameters<T>::thetaRMin)
      .def_readwrite("thetaRMax", &IBEParameters<T>::thetaRMax)
      .def_readwrite("redepositionThreshold",
                     &IBEParameters<T>::redepositionThreshold)
      .def_readwrite("redepositionRate", &IBEParameters<T>::redepositionRate)
      .def("toProcessMetaData", &IBEParameters<T>::toProcessMetaData,
           "Convert the IBE parameters to a metadata dict.");

  // Faraday Cage Etching
  py::class_<FaradayCageParameters<T>>(module, "FaradayCageParameters")
      .def(py::init<>())
      .def_readwrite("ibeParams", &FaradayCageParameters<T>::ibeParams)
      .def_readwrite("cageAngle", &FaradayCageParameters<T>::cageAngle);

  // Expose RateSet struct to Python
  py::class_<impl::RateSet<T>>(module, "RateSet")
      .def(py::init<const Vec3D<T> &, T, T, const std::vector<Material> &,
                    bool>(),
           py::arg("direction") = std::array<T, 3>{0., 0., 0.},
           py::arg("directionalVelocity") = 0.,
           py::arg("isotropicVelocity") = 0.,
           py::arg("maskMaterials") = std::vector<Material>{Material::Mask},
           py::arg("calculateVisibility") = true)
      .def_readwrite("direction", &impl::RateSet<T>::direction)
      .def_readwrite("directionalVelocity",
                     &impl::RateSet<T>::directionalVelocity)
      .def_readwrite("isotropicVelocity", &impl::RateSet<T>::isotropicVelocity)
      .def_readwrite("maskMaterials", &impl::RateSet<T>::maskMaterials)
      .def_readwrite("calculateVisibility",
                     &impl::RateSet<T>::calculateVisibility)
      .def("print", &impl::RateSet<T>::print);

  // Single Particle ALD
  py::class_<SingleParticleALDParams>(module, "SingleParticleALDParams")
      .def(py::init<>())
      .def_readwrite("stickingProbability",
                     &SingleParticleALDParams::stickingProbability)
      .def_readwrite("gasMeanFreePath",
                     &SingleParticleALDParams::gasMeanFreePath)
      .def_readwrite("growthPerCycle", &SingleParticleALDParams::growthPerCycle)
      .def_readwrite("evaporationFlux",
                     &SingleParticleALDParams::evaporationFlux)
      .def_readwrite("incomingFlux", &SingleParticleALDParams::incomingFlux)
      .def_readwrite("s0", &SingleParticleALDParams::s0)
      .def_readwrite("coverageDiffusionCoefficient",
                     &SingleParticleALDParams::coverageDiffusionCoefficient);

  // ***************************************************************************
  //                                 PROCESS
  // ***************************************************************************

  // Normalization Enum
  py::native_enum<viennaray::NormalizationType>(module, "NormalizationType",
                                                "enum.IntEnum")
      .value("SOURCE", viennaray::NormalizationType::SOURCE)
      .value("MAX", viennaray::NormalizationType::MAX)
      .finalize();

  // Voxel arm: how the normal is estimated and how a ray finds the surface
  py::native_enum<viennacs::NormalEstimator>(module, "NormalEstimator",
                                             "enum.IntEnum")
      .value("Face", viennacs::NormalEstimator::Face)
      .value("FillGradient", viennacs::NormalEstimator::FillGradient)
      .value("FillGradientYoungs",
             viennacs::NormalEstimator::FillGradientYoungs)
      .finalize();

  py::native_enum<viennaray::TraversalEngine>(module, "TraversalEngine",
                                             "enum.IntEnum")
      .value("GridDDA", viennaray::TraversalEngine::GridDDA)
      .value("EmbreeBVH", viennaray::TraversalEngine::EmbreeBVH)
      .value("Hybrid", viennaray::TraversalEngine::Hybrid)
      .finalize();

  // Flux Engine Type Enum
  py::native_enum<FluxEngineType>(module, "FluxEngineType", "enum.IntEnum")
      .value("AUTO", FluxEngineType::AUTO)
      .value("CPU_DISK", FluxEngineType::CPU_DISK)
      .value("CPU_TRIANGLE", FluxEngineType::CPU_TRIANGLE)
      .value("GPU_DISK", FluxEngineType::GPU_DISK)
      .value("GPU_TRIANGLE", FluxEngineType::GPU_TRIANGLE)
      .value("GPU_LINE", FluxEngineType::GPU_LINE)
      .finalize();

  // Where an apply() spent its wall time, for benchmarking
  py::class_<ProcessingTimes>(module, "ProcessingTimes")
      .def_readonly("total", &ProcessingTimes::total)
      .def_readonly("flux", &ProcessingTimes::flux)
      .def_readonly("advection", &ProcessingTimes::advection);

  // RayTracingParameters
  py::class_<RayTracingParameters>(module, "RayTracingParameters")
      .def(py::init<>())
      .def_readwrite("normalizationType",
                     &RayTracingParameters::normalizationType)
      .def_readwrite("raysPerPoint", &RayTracingParameters::raysPerPoint)
      .def_readwrite("diskRadius", &RayTracingParameters::diskRadius)
      .def_readwrite("useRandomSeeds", &RayTracingParameters::useRandomSeeds)
      .def_readwrite("rngSeed", &RayTracingParameters::rngSeed)
      .def_readwrite("ignoreFluxBoundaries",
                     &RayTracingParameters::ignoreFluxBoundaries)
      .def_readwrite("smoothingNeighbors",
                     &RayTracingParameters::smoothingNeighbors)
      .def_readwrite("minNodeDistanceFactor",
                     &RayTracingParameters::minNodeDistanceFactor)
      .def_readwrite("maxReflections", &RayTracingParameters::maxReflections)
      .def_readwrite("maxBoundaryHits", &RayTracingParameters::maxBoundaryHits)
      .def("toMetaData", &RayTracingParameters::toMetaData,
           "Convert the ray tracing parameters to a metadata dict.")
      .def("toMetaDataString", &RayTracingParameters::toMetaDataString,
           "Convert the ray tracing parameters to a metadata string.");

  // AdvectionParameters
  py::class_<AdvectionParameters>(module, "AdvectionParameters")
      .def(py::init<>())
      .def_readwrite("spatialScheme", &AdvectionParameters::spatialScheme)
      // integrationScheme is depreciated
      .def_property(
          "integrationScheme",
          [](AdvectionParameters &self) {
            VIENNACORE_LOG_WARNING("The parameter 'integrationScheme' is "
                                   "deprecated and will be removed in a future "
                                   "release. Please use 'spatialScheme' "
                                   "instead.");
            return self.spatialScheme;
          },
          [](AdvectionParameters &self, viennals::SpatialSchemeEnum scheme) {
            VIENNACORE_LOG_WARNING("The parameter 'integrationScheme' is "
                                   "deprecated and will be removed in a future "
                                   "release. Please use 'spatialScheme' "
                                   "instead.");
            self.spatialScheme = scheme;
          })
      .def_readwrite("temporalScheme", &AdvectionParameters::temporalScheme)
      .def_readwrite("timeStepRatio", &AdvectionParameters::timeStepRatio)
      .def_readwrite("dissipationAlpha", &AdvectionParameters::dissipationAlpha)
      .def_readwrite("checkDissipation", &AdvectionParameters::checkDissipation)
      .def_readwrite("velocityOutput", &AdvectionParameters::velocityOutput)
      .def_readwrite("ignoreVoids", &AdvectionParameters::ignoreVoids)
      .def_readwrite("adaptiveTimeStepping",
                     &AdvectionParameters::adaptiveTimeStepping)
      .def_readwrite("adaptiveTimeStepSubdivisions",
                     &AdvectionParameters::adaptiveTimeStepSubdivisions)
      .def_readwrite("calculateIntermediateVelocities",
                     &AdvectionParameters::calculateIntermediateVelocities)
      .def("toMetaData", &AdvectionParameters::toMetaData,
           "Convert the advection parameters to a metadata dict.")
      .def("toMetaDataString", &AdvectionParameters::toMetaDataString,
           "Convert the advection parameters to a metadata string.");

  // CoverageParameters
  py::class_<CoverageParameters>(module, "CoverageParameters")
      .def(py::init<>())
      .def_readwrite("tolerance", &CoverageParameters::tolerance)
      .def_readwrite("maxIterations", &CoverageParameters::maxIterations)
      .def_readwrite("initialized", &CoverageParameters::initialized)
      .def("toMetaData", &CoverageParameters::toMetaData,
           "Convert the coverage parameters to a metadata dict.")
      .def("toMetaDataString", &CoverageParameters::toMetaDataString,
           "Convert the coverage parameters to a metadata string.");

  // AtomicLayerProcessParameters
  py::class_<AtomicLayerProcessParameters>(module,
                                           "AtomicLayerProcessParameters")
      .def(py::init<>())
      .def_readwrite("numCycles", &AtomicLayerProcessParameters::numCycles)
      .def_readwrite("pulseTime", &AtomicLayerProcessParameters::pulseTime)
      .def_readwrite("coverageTimeStep",
                     &AtomicLayerProcessParameters::coverageTimeStep)
      .def_readwrite("purgePulseTime",
                     &AtomicLayerProcessParameters::purgePulseTime)
      .def_readwrite("purgeTimeStep",
                     &AtomicLayerProcessParameters::purgeTimeStep)
      .def("toMetaData", &AtomicLayerProcessParameters::toMetaData,
           "Convert the ALD process parameters to a metadata dict.")
      .def("toMetaDataString", &AtomicLayerProcessParameters::toMetaDataString,
           "Convert the ALD process parameters to a metadata string.");

  // SurfaceDiffusionParameters
  py::class_<SurfaceDiffusionParameters>(module, "SurfaceDiffusionParameters")
      .def(py::init<>())
      .def_readwrite("stabilityFactor",
                     &SurfaceDiffusionParameters::stabilityFactor)
      .def_readwrite("kNeighbors", &SurfaceDiffusionParameters::kNeighbors)
      .def_readwrite("radius", &SurfaceDiffusionParameters::radius)
      .def_readwrite("normalCutoff", &SurfaceDiffusionParameters::normalCutoff)
      .def_readwrite("sigmaNormal", &SurfaceDiffusionParameters::sigmaNormal)
      .def_readwrite("normalizeByLocalScale",
                     &SurfaceDiffusionParameters::normalizeByLocalScale)
      .def_readwrite("symmetrizeWeights",
                     &SurfaceDiffusionParameters::symmetrizeWeights)
      .def("toMetaData", &SurfaceDiffusionParameters::toMetaData,
           "Convert the surface diffusion parameters to a metadata dict.")
      .def("toMetaDataString", &SurfaceDiffusionParameters::toMetaDataString,
           "Convert the surface diffusion parameters to a metadata string.");

  //   ***************************************************************************
  //                                  OTHER
  //   ***************************************************************************

  // Constants
  auto m_constants =
      module.def_submodule("constants", "Physical and material constants.");
  m_constants.attr("kB") = constants::kB;
  m_constants.attr("roomTemperature") = constants::roomTemperature;
  m_constants.attr("N_A") = constants::N_A;
  m_constants.attr("R") = constants::R;
  m_constants.def("torrToPascal", &constants::torrToPascal,
                  "Convert pressure from torr to pascal.");
  m_constants.def("celsiusToKelvin", &constants::celsiusToKelvin,
                  "Convert temperature from Celsius to Kelvin.");
  m_constants.def("gasMeanFreePath", &constants::gasMeanFreePath,
                  "Calculate the mean free path of a gas molecule.");
  m_constants.def("gasMeanThermalVelocity", &constants::gasMeanThermalVelocity,
                  "Calculate the mean thermal velocity of a gas molecule.");
  m_constants.def("molecularEffusionFlux", &constants::molecularEffusionFlux,
                  "Calculate the molecular effusion flux of a gas.");

  // Utility functions
  auto m_util = module.def_submodule("util", "Utility functions.");
  m_util.def("convertSpatialScheme", &util::convertSpatialScheme,
             "Convert a string to an discretization scheme.");
  // convertIntegrationScheme is deprecated
  m_util.attr("convertIntegrationScheme") = m_util.attr("convertSpatialScheme");
  m_util.def("convertFluxEngineType", &util::convertFluxEngineType,
             "Convert a string to a flux engine type.");
  m_util.def("convertTemporalScheme", &util::convertTemporalScheme,
             "Convert a string to a time integration scheme.");

  //   ***************************************************************************
  //                                  MAIN API
  //   ***************************************************************************
  // Submodule for 2D
  auto m2 = module.def_submodule("d2", "2D bindings");
  m2.attr("__name__") = "viennaps.d2";
  m2.attr("__package__") = "viennaps";
  bindApi<2>(m2);

  // Submodule for 3D
  auto m3 = module.def_submodule("d3", "3D bindings");
  m3.attr("__name__") = "viennaps.d3";
  m3.attr("__package__") = "viennaps";
  bindApi<3>(m3);

  // Extrude domain (2D to 3D)
  py::class_<Extrude<T>>(module, "Extrude")
      .def(py::init())
      .def(py::init<SmartPointer<Domain<T, 2>> &, SmartPointer<Domain<T, 3>> &,
                    std::array<T, 2>, int, std::array<BoundaryType, 3>>(),
           py::arg("inputDomain"), py::arg("outputDomain"), py::arg("extent"),
           py::arg("extrusionAxis"), py::arg("boundaryConditions"))
      .def("setInputDomain", &Extrude<T>::setInputDomain,
           "Set the input domain to be extruded.")
      .def("setOutputDomain", &Extrude<T>::setOutputDomain,
           "Set the output domain. The 3D output domain will be overwritten by "
           "the extruded domain.")
      .def("setExtent", &Extrude<T>::setExtent,
           "Set the min and max extent in the extruded dimension.")
      .def("setExtrusionAxis", &Extrude<T>::setExtrusionAxis,
           "Set the axis along which to extrude (0, 1, or 2).")
      .def("setBoundaryConditions",
           py::overload_cast<std::array<BoundaryType, 3>>(
               &Extrude<T>::setBoundaryConditions),
           "Set the boundary conditions in the extruded domain.")
      .def("apply", &Extrude<T>::apply, "Run the extrusion.");

  // Slice domain (3D to 2D)
  py::class_<Slice<T>>(module, "Slice")
      .def(py::init())
      .def(py::init<SmartPointer<Domain<T, 3>> &, SmartPointer<Domain<T, 2>> &,
                    int, T>(),
           py::arg("inputDomain"), py::arg("outputDomain"),
           py::arg("sliceDimension"), py::arg("slicePosition"))
      .def("setInputDomain", &Slice<T>::setInputDomain,
           "Set the input domain to be sliced.")
      .def("setOutputDomain", &Slice<T>::setOutputDomain,
           "Set the output domain. The 2D output domain will be overwritten by "
           "the sliced domain.")
      .def("setSliceDimension", &Slice<T>::setSliceDimension,
           "Set the dimension along which to slice (0, 1).")
      .def("setSlicePosition", &Slice<T>::setSlicePosition,
           "Set the position along the slice dimension at which to slice.")
      .def("setReflectX", &Slice<T>::setReflectX,
           "Set whether to reflect the slice along the X axis.")
      .def("apply", &Slice<T>::apply, "Run the slicing.");

  // ***************************************************************************
  //                                 GPU SUPPORT
  // ***************************************************************************

#ifdef VIENNACORE_COMPILE_GPU
  auto m_gpu = module.def_submodule("gpu", "GPU support functions.");

  py::class_<std::filesystem::path>(m_gpu, "Path").def(py::init<std::string>());
  py::implicitly_convertible<std::string, std::filesystem::path>();

  py::class_<DeviceContext, std::shared_ptr<DeviceContext>>(m_gpu, "Context")
      .def(py::init())
      //  .def_readwrite("modulePath", &Context::modulePath)
      //  .def_readwrite("moduleNames", &Context::moduleNames)
      //  .def_readwrite("cuda", &Context::cuda, "Cuda context.")
      //  .def_readwrite("optix", &Context::optix, "Optix context.")
      //  .def_readwrite("deviceProps", &Context::deviceProps,
      //                 "Device properties.")
      //  .def("getModule", &Context::getModule)
      .def_static("createContext", &DeviceContext::createContext,
                  "Create a new context.",
                  py::arg("modulePath") = VIENNACORE_KERNELS_PATH,
                  py::arg("deviceID") = 0, py::arg("registerInGlobal") = true)
      .def_static("getContextFromRegistry",
                  &DeviceContext::getContextFromRegistry,
                  "Get a context from the global registry by device ID.",
                  py::arg("deviceID") = 0)
      .def_static(
          "hasContextInRegistry", &DeviceContext::hasContextInRegistry,
          "Check if a context exists in the global registry by device ID.",
          py::arg("deviceID") = 0)
      .def_static("getRegisteredDeviceIDs",
                  &DeviceContext::getRegisteredDeviceIDs,
                  "Get a list of all device IDs with registered contexts.")
      .def("create", &DeviceContext::create, "Create a new context.",
           py::arg("modulePath") = VIENNACORE_KERNELS_PATH,
           py::arg("deviceID") = 0)
      .def("destroy", &DeviceContext::destroy, "Destroy the context.")
      .def("addModule", &DeviceContext::addModule,
           "Add a module to the context.")
      .def("getModulePath", &DeviceContext::getModulePath,
           "Get the module path.")
      .def_readwrite("deviceID", &DeviceContext::deviceID, "Device ID.");
#endif
}
