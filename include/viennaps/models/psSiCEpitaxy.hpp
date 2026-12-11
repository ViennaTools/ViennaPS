#pragma once

#include "../materials/psMaterialMap.hpp"
#include "../materials/psMaterialValueMap.hpp"
#include "../process/psProcessModel.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace viennaps {

using namespace viennacore;

namespace impl {

// Math & geometry utilities
template <class NumericType>
NumericType pi() {
    static const NumericType static_pi = std::acos(NumericType(-1));
    return static_pi;
}

template <class NumericType>
inline NumericType dot3(const Vec3D<NumericType>& a, const Vec3D<NumericType>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <class NumericType>
inline Vec3D<NumericType> cross3(const Vec3D<NumericType>& a, const Vec3D<NumericType>& b) {
    return Vec3D<NumericType>{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

template <class NumericType>
inline Vec3D<NumericType> unitDirection(NumericType x, NumericType y, NumericType z) {
    const NumericType length = std::sqrt(x*x + y*y + z*z);
    return Vec3D<NumericType>{x / length, y / length, z / length};
}

template <class NumericType>
bool isInsideSphericalTriangle(const Vec3D<NumericType>& n, 
                               const Vec3D<NumericType>& a, 
                               const Vec3D<NumericType>& b, 
                               const Vec3D<NumericType>& c,
                               NumericType tolerance = NumericType(1e-8)) {
    const auto gAB = cross3(a, b);
    const auto gBC = cross3(b, c);
    const auto gCA = cross3(c, a);

    const NumericType testAB = dot3(gAB, n) * dot3(gAB, c);
    const NumericType testBC = dot3(gBC, n) * dot3(gBC, a);
    const NumericType testCA = dot3(gCA, n) * dot3(gCA, b);

    return testAB >= -tolerance && testBC >= -tolerance && testCA >= -tolerance;
}

// Crystallographic directions
template <class NumericType>
struct CrystalDirections {
    static const Vec3D<NumericType>& v001()     { static const auto v = unitDirection<NumericType>(0, 0, 1); return v; }
    static const Vec3D<NumericType>& v1bar11()  { static const auto v = unitDirection<NumericType>(1, -1, 1); return v; }
    static const Vec3D<NumericType>& v111()     { static const auto v = unitDirection<NumericType>(1, 1, 1); return v; return v; }
    static const Vec3D<NumericType>& v101()     { static const auto v = unitDirection<NumericType>(1, 0, 1); return v; }
    static const Vec3D<NumericType>& v1bar10()  { static const auto v = unitDirection<NumericType>(1, -1, 0); return v; }
    static const Vec3D<NumericType>& v110()     { static const auto v = unitDirection<NumericType>(1, 1, 0); return v; }
    static const Vec3D<NumericType>& v100()     { static const auto v = unitDirection<NumericType>(1, 0, 0); return v; }
};

template <class NumericType>
bool isInTriangleF(const Vec3D<NumericType>& n) {
    return isInsideSphericalTriangle(n, CrystalDirections<NumericType>::v111(), CrystalDirections<NumericType>::v110(), CrystalDirections<NumericType>::v100());
}

template <class NumericType>
bool isInTriangleE(const Vec3D<NumericType>& n) {
    return isInsideSphericalTriangle(n, CrystalDirections<NumericType>::v1bar11(), CrystalDirections<NumericType>::v100(), CrystalDirections<NumericType>::v1bar10());
}

template <class NumericType>
bool isInTriangleC_or_D(const Vec3D<NumericType>& n) {
    const bool inC = isInsideSphericalTriangle(n, CrystalDirections<NumericType>::v1bar11(), CrystalDirections<NumericType>::v101(), CrystalDirections<NumericType>::v100());
    const bool inD = isInsideSphericalTriangle(n, CrystalDirections<NumericType>::v101(), CrystalDirections<NumericType>::v111(), CrystalDirections<NumericType>::v100());
    return inC || inD;
}

// Symmetry operations
template <class NumericType>
inline Vec3D<NumericType> reflectSigma0(const Vec3D<NumericType>& n) { return Vec3D<NumericType>{n[1], n[0], n[2]}; }

template <class NumericType>
inline Vec3D<NumericType> reflectSigma1(const Vec3D<NumericType>& n) { return Vec3D<NumericType>{-n[1], -n[0], n[2]}; }

template <class NumericType>
inline Vec3D<NumericType> rotateC2(const Vec3D<NumericType>& n) { return Vec3D<NumericType>{n[0], -n[1], -n[2]}; }

template <class NumericType>
inline Vec3D<NumericType> rotateC3Const(const Vec3D<NumericType>& n, NumericType cos_angle, NumericType sin_angle) {
    static const NumericType invSqrt3 = NumericType(1) / std::sqrt(NumericType(3));
    static const Vec3D<NumericType> axis{invSqrt3, invSqrt3, invSqrt3};
    
    const NumericType dot = axis[0] * n[0] + axis[1] * n[1] + axis[2] * n[2];
    const Vec3D<NumericType> cross{
        axis[1] * n[2] - axis[2] * n[1],
        axis[2] * n[0] - axis[0] * n[2],
        axis[0] * n[1] - axis[1] * n[0]
    };
    
    const NumericType oneMinusC = NumericType(1) - cos_angle;
    const NumericType axisDotFactor = oneMinusC * dot;

    return Vec3D<NumericType>{
        n[0] * cos_angle + cross[0] * sin_angle + axis[0] * axisDotFactor,
        n[1] * cos_angle + cross[1] * sin_angle + axis[1] * axisDotFactor,
        n[2] * cos_angle + cross[2] * sin_angle + axis[2] * axisDotFactor
    };
}

template <class NumericType>
Vec3D<NumericType> reduceInitialSymmetries(const Vec3D<NumericType>& input) {
    Vec3D<NumericType> n = input;
    const NumericType length = std::sqrt(dot3(n, n));
    if (length < NumericType(1e-12)) return Vec3D<NumericType>{0, 0, 0};
    const NumericType invLength = NumericType(1) / length;
    for (int i = 0; i < 3; ++i) n[i] *= invLength;

    if ((n[0] + n[1]) < NumericType(0)) { n = reflectSigma1(n); }
    if (n[1] > std::abs(n[0]))           { n = reflectSigma0(n); }
    if (n[2] < NumericType(0))           { n = rotateC2(n); }
    return n;
}

// Velocity field class
template <class NumericType, int D>
class SiCEpitaxyVelocityField : public VelocityField<NumericType, D> {
private:
    const MaterialValueMap<NumericType>& materialRates_;
    const NumericType R100_;
    const NumericType R110_;
    const NumericType R111_;
    const NumericType R1bar11_;
    const NumericType B_;
    const NumericType h_T_;
    const NumericType z0_;
    const NumericType baseHeight_;

    mutable NumericType currentMaxZ_ = -1.0;

    Vec3D<NumericType> transformToCrystalCoordinates(const Vec3D<NumericType>& normal) const {
        static const NumericType invSqrt2 = NumericType(1) / std::sqrt(NumericType(2));
        static const NumericType invSqrt6 = NumericType(1) / std::sqrt(NumericType(6));
        static const NumericType invSqrt3 = NumericType(1) / std::sqrt(NumericType(3));

        Vec3D<NumericType> cN{
            invSqrt2 * normal[0] + invSqrt6 * normal[1] + invSqrt3 * normal[2],
            -invSqrt2 * normal[0] + invSqrt6 * normal[1] + invSqrt3 * normal[2],
            -NumericType(2) * invSqrt6 * normal[1] + invSqrt3 * normal[2]
        };

        NumericType len = std::sqrt(cN[0]*cN[0] + cN[1]*cN[1] + cN[2]*cN[2]);
        if (len > NumericType(1e-12)) {
            NumericType invLen = NumericType(1) / len;
            cN[0] *= invLen; cN[1] *= invLen; cN[2] *= invLen;
        }
        return cN;
    }

    Vec3D<NumericType> reduceToFundamentalDomain(const Vec3D<NumericType>& crystalNormal);
    NumericType getCrystalGrowthRate(const Vec3D<NumericType>& nvF);
    NumericType getMaterialFlux(const Vec3D<NumericType>& position, const Vec3D<NumericType>& nv);

public:
    SiCEpitaxyVelocityField(
        const MaterialValueMap<NumericType>& materials,
        NumericType r100,
        NumericType r110,
        NumericType r111,
        NumericType r1bar11,
        NumericType fluxB,
        NumericType h_T,
        NumericType z0,
        NumericType baseHeight
    )
        : materialRates_(materials),
        R100_(r100),
        R110_(r110),
        R111_(r111),
        R1bar11_(r1bar11),
        B_(fluxB),
        h_T_(h_T),
        z0_(z0),
        baseHeight_(baseHeight),
        currentMaxZ_(z0) {}

    NumericType getScalarVelocity(const Vec3D<NumericType>& position, int material, const Vec3D<NumericType>& nv, unsigned long pointId) override {
        auto rate = materialRates_.get(Material::fromLegacyId(material));
        if (rate <= NumericType(0)) return NumericType(0);
        if (position[2] <= baseHeight_ + NumericType(0.10)) return NumericType(0);

        auto normal = nv;
        viennacore::Normalize(normal);

        auto crystalNormal = transformToCrystalCoordinates(normal);
        auto normalF = reduceToFundamentalDomain(crystalNormal);
        auto crystalRate = getCrystalGrowthRate(normalF);
        auto flux = getMaterialFlux(position, normal);

        return crystalRate * flux * rate;
    }
};

// Method implementations
template <class NumericType, int D>
Vec3D<NumericType> SiCEpitaxyVelocityField<NumericType, D>::reduceToFundamentalDomain(const Vec3D<NumericType>& crystalNormal) {
    Vec3D<NumericType> n = reduceInitialSymmetries(crystalNormal);

    static const NumericType cos_2pi3 = -NumericType(0.5);
    static const NumericType sin_2pi3 = std::sqrt(NumericType(3)) * NumericType(0.5);
    static const NumericType cos_4pi3 = -NumericType(0.5);
    static const NumericType sin_4pi3 = -std::sqrt(NumericType(3)) * NumericType(0.5);

    if (isInTriangleF(n)) { 
        n = rotateC3Const(n, cos_4pi3, sin_4pi3); 
    }
    else if (isInTriangleE(n)) { 
        n = rotateC2(n); 
        n = rotateC3Const(n, cos_4pi3, sin_4pi3); 
    }
    else if (isInTriangleC_or_D(n)) { 
        n = reflectSigma0(n); 
        n = rotateC3Const(n, cos_2pi3, sin_2pi3); 
    }

    NumericType len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    if (len > NumericType(1e-12)) {
        NumericType invLen = NumericType(1) / len;
        n[0] *= invLen; n[1] *= invLen; n[2] *= invLen;
    }
    return n;
}

template <class NumericType, int D>
NumericType SiCEpitaxyVelocityField<NumericType, D>::getCrystalGrowthRate(const Vec3D<NumericType>& nvF) {
    const auto& v001 = CrystalDirections<NumericType>::v001();
    const auto& v101 = CrystalDirections<NumericType>::v101();
    const auto& v111 = CrystalDirections<NumericType>::v111();
    const auto& v1bar11 = CrystalDirections<NumericType>::v1bar11();

    Vec3D<NumericType> v1, v2, v3;
    NumericType R1, R2, R3;

    if (nvF[1] < NumericType(0)) {
        v1 = v001; v2 = v1bar11; v3 = v101;
        R1 = R100_; R2 = R1bar11_; R3 = R110_;
    } else {
        v1 = v001; v2 = v111; v3 = v101;
        R1 = R100_; R2 = R111_; R3 = R110_;
    }

    const Vec3D<NumericType> K1{
        dot3(nvF, cross3(v2, v3)),
        dot3(nvF, cross3(v3, v1)),
        dot3(nvF, cross3(v1, v2))
    };

    const Vec3D<NumericType> K2{
        dot3(v1, cross3(v2, v3)),
        dot3(v2, cross3(v3, v1)),
        dot3(v3, cross3(v1, v2))
    };

    Vec3D<NumericType> b;
    NumericType sum_b = NumericType(0);

    for (int i = 0; i < 3; ++i) {
        b[i] = std::abs(K2[i]) > NumericType(1e-9)
            ? K1[i] / K2[i]
            : NumericType(0);

        b[i] = std::max(NumericType(0), b[i]);
        sum_b += b[i];
    }

    if (sum_b > NumericType(1e-9)) {
        return (b[0] * R1 + b[1] * R2 + b[2] * R3) / sum_b;
    }

    return R1;
}

template <class NumericType, int D>
NumericType SiCEpitaxyVelocityField<NumericType, D>::getMaterialFlux(const Vec3D<NumericType> &position, const Vec3D<NumericType> &nv) {
    NumericType F_D = std::max(static_cast<NumericType>(0.0), nv[2]);
    NumericType z = position[2];

    if (z > currentMaxZ_) {
        currentMaxZ_ = z;
    }

    NumericType current_z0 = currentMaxZ_;
    NumericType F_hT = NumericType(1.0);
    if (z < current_z0) { 
        F_hT = std::exp(h_T_ * (z - current_z0));
    }

    return B_ * F_D + (NumericType(1.0) - B_) * F_hT;
}

} // namespace impl


// 3C-SiC epitaxy process model
template <typename NumericType, int D>
class SiCEpitaxy : public ProcessModelCPU<NumericType, D> {
public:
    SiCEpitaxy(NumericType r100, NumericType r110, NumericType r111, NumericType r1bar11,
            NumericType ThieleModulus, NumericType B, NumericType z0, NumericType baseHeight)
        : R100_(r100), R110_(r110), R111_(r111), R1bar11_(r1bar11),
        h_T_(ThieleModulus), B_(B), z0_(z0), baseHeight_(baseHeight) {
        setup();
    }

    void setMaterialRate(Material material, NumericType rate) {
        materialRates_.set(material, rate);
        setup(); 
    }

    void initialize(SmartPointer<Domain<NumericType, D>> domain, const NumericType processDuration) final { }

    void finalize(SmartPointer<Domain<NumericType, D>> domain, const NumericType processedDuration) final { }

private:
    MaterialValueMap<NumericType> materialRates_;
    NumericType R100_;
    NumericType R110_;
    NumericType R111_;
    NumericType R1bar11_;
    NumericType h_T_;
    NumericType B_;
    NumericType z0_;
    NumericType baseHeight_;

    mutable NumericType currentMaxZ_ = NumericType(-1.0);

    void setup() {
        auto surfModel = SmartPointer<SurfaceModel<NumericType>>::New();
        auto velField = SmartPointer<impl::SiCEpitaxyVelocityField<NumericType, D>>::New(
            materialRates_, R100_, R110_, R111_, R1bar11_, B_, h_T_, z0_, baseHeight_
        );

        this->setSurfaceModel(surfModel);
        this->setVelocityField(velField);
        this->setProcessName("SiCEpitaxy");
    }
};

} // namespace viennaps