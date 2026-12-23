# finOxidation

Simulates thermal oxidation of a silicon fin structure. A rectangular Si fin is
centered at x = 0 on a flat Si substrate, and oxide grows simultaneously on the
fin top, both sidewalls, and the surrounding substrate.

## Geometry

```
       │← finWidth →│
   ────┤            ├────  y = finHeight
       │    Si fin  │
       │            │
 ──────┴────────────┴──────  y = 0  (substrate top)
         Si substrate
```

The domain spans x from −xExtent to xExtent with reflective boundaries at both
ends, so the simulation represents a row of fins with a pitch of 2 × xExtent
(1.2 µm in the default configuration). In 3D the fin is extruded uniformly
along y, z is the vertical axis, and `zExtent` sets the half-length of the
domain along the fin.

## Configuration Parameters

All lengths are in **micrometers (µm)**, time in **hours (hr)**, pressure in **atm**.

| Parameter | Default | Description |
|---|---|---|
| `dimensions` | `2` | Simulation dimensionality: `2` or `3` |
| `numThreads` | `16` | OpenMP thread count |
| `gridDelta` | `0.01` | Cartesian grid spacing (µm) |
| `xExtent` | `0.6` | Half-width of the domain in x (µm) |
| `zExtent` | `0.03` | 3D only: half-length of the domain along the fin (µm) |
| `finWidth` | `0.2` | Width of the Si fin (µm) |
| `finHeight` | `0.5` | Height of the Si fin above the substrate (µm) |
| `oxideThickness` | `0.0` | Oxide on the silicon at t = 0 (µm); 0 = bare silicon. Thinner than three grid cells, it first grows by the 1-D Deal-Grove law until the solver resolves it, and this time counts towards `oxidationTime` |
| `oxidationTime` | `0.2` | Total oxidation time (hr) |
| `temperature` | `1000.` | Furnace temperature (°C). The rate laws cover 700 to 1200 °C |
| `pressure` | `1.` | Ambient pressure (atm); scales both B and B/A linearly |
| `oxidant` | `wet` | `wet` (H₂O) or `dry` (O₂) |
| `orientation` | `100` | Wafer orientation: `100`, `110`, `111`, or `poly` |
| `maxGridPoints` | *(5M)* | Optional cap on Cartesian solve grid nodes |
| `useGpu` | `cpu` | Large linear solves on the GPU: `cpu`, `gpu`, or `auto` (GPU requires `VIENNALS_USE_GPU=ON`) |
| `outputPrefix` | `ps_fin_oxidation` | Prefix for all output file names |

### Grid Sizing Guide

The coupled solve starts once the oxide spans three grid cells. Until then,
every point of the silicon surface grows by the 1-D Deal-Grove law without
stress effects, so `gridDelta` must stay well below a third of the final oxide
thickness, 117 nm in the default run. With `gridDelta=0.01` the solve takes
over at 30 nm of oxide, after 0.04 hr. The number of solve grid points scales
as (L/δ)^D, so halving `gridDelta` increases the solve time about 4× in 2D and
8× in 3D.

## Output Files

| File | Contents |
|---|---|
| `<prefix>_initial.vtp` | Surface mesh before oxidation |
| `<prefix>_initial_volume.vtu` | Volume mesh before oxidation |
| `<prefix>_after.vtp` | Surface mesh after oxidation |
| `<prefix>_after_volume.vtu` | Volume mesh after oxidation |
| `<prefix>_after_oxide_fields.vtp` | Oxide fields on the grid points of the oxide |

The C++ example inserts `_stack` after the prefix, for example
`<prefix>_stack_after.vtp`. The oxide fields are `OxConcentration` (oxidant
concentration relative to its equilibrium value), `OxMechanicsPressure`
(pressure in Pa, compression positive), `OxViscosity` (viscosity relative to its
low-stress value), `OxVelocity` (oxide velocity in µm/hr), and `OxStressR0` to
`OxStressR2` (rows of the deviatoric stress in Pa). Open the files in ParaView
and show the oxide fields as points.

## What to Look For

The numbers below are from the default configuration, 0.2 hr of wet oxidation
at 1000 °C on a (100) wafer with a 10 nm grid.

- On a (100) wafer the vertical sidewalls oxidize as (110) faces, whose linear
  rate constant B/A is 1.45 times that of the (100) surfaces. The sidewalls grow
  137 nm of oxide and the substrate 113 nm, a ratio of 1.2, since the growth is
  partly limited by the oxidant diffusion. Each sidewall consumes 60 nm of
  silicon, and the fin thins from 200 nm to 80 nm.
- The top of the fin grows 90 nm. The oxide on the narrow fin top is compressed
  (about 0.8 GPa next to the silicon in `OxMechanicsPressure`), and the
  compressive stress normal to the interface slows the reaction.
- Both corner types grow less oxide than the faces next to them. The oxide next
  to the silicon is compressed to about 1 GPa at the top corners and 0.5 GPa at
  the foot of the fin. At the foot the silicon recedes by 16 nm along the corner
  bisector, against 49 nm on the substrate and 60 nm on the sidewalls, and the
  oxidant concentration at the silicon drops to 0.2 to 0.3 of its equilibrium
  value. The oxide surface above the foot forms a sharp groove, where the
  compression reaches its maximum of 1.75 GPa. The outer oxide above the fin
  top and around its corners is in tension, down to −0.7 GPa.
- The substrate grows 113 nm, a little less than the planar Deal-Grove estimate
  of 117 nm printed at the end of the run. The sidewall oxide of the fins
  squeezes the oxide between them, and the pressure of up to 0.2 GPa in this
  oxide lowers the oxidant diffusivity.

## Solver

Each time step solves two coupled problems on the Cartesian grid points of the
oxide.

**1. Oxidant diffusion** (Deal-Grove model)

```
∇·(D(p) ∇C) = 0   inside oxide
```

with Robin conditions for the gas transfer at the oxide surface and for the
reaction rate `k(σ_nn) · C / N` at the Si/SiO2 interface. Compressive stress normal to the
interface slows the reaction (activation volume V_k = 10 Å³, at most to a tenth
of the stress-free rate), and compressive pressure in the oxide slows the
oxidant diffusion (V_D = 42 Å³ for wet and 25.5 Å³ for dry oxidation), while
tension leaves the diffusivity unchanged. V_k, V_D, and the oxide viscosity
were calibrated together on the oxidized silicon cylinders of Kao et al.
(1987). Solved with BiCGSTAB and a smoothed-aggregation AMG preconditioner
(AMGCL), on the CPU or the GPU.

**2. Oxide mechanics** (incompressible Stokes flow with Maxwell viscoelasticity)

```
−∇p + ∇·s = 0         (momentum)
∇·u = 0               (incompressible oxide)
```

The volume expansion β = 2.27 enters as a velocity boundary condition at the
Si/SiO2 interface and drives the oxide outward while the Si recedes. The
silicon turns into oxide in a conversion zone of 1 nm, in which the new oxide
sheds the in-plane part of its expansion by flow. The deviatoric stress s is
Maxwell viscoelastic (shear modulus G = 3×10¹⁰ Pa) with a stress-dependent
(Eyring) viscosity, whose low-stress value is 1.1×10¹⁰ Pa·hr for wet and
3.0×10¹³ Pa·hr for dry oxide at 1000 °C. Velocity and pressure are solved
together on a staggered grid (sparse LU in 2-D, AMGCL in 3-D), repeated until
viscosity and flow agree.

**Coupling loop**

The oxide pressure and the interface normal stress set D and k in the diffusion
solve, and the concentration sets the expansion velocity at the interface. An
outer loop with Aitken relaxation iterates the two until they agree.

**Orientation correction**

The linear Deal-Grove rate constant B/A is set per face from the local surface
normal, in the ratios (100):(110):(111) = 1 : 1.45 : 1.68. For Si(100) the
vertical sidewalls are (110) faces.

**Time stepping**

The first internal step is at most 0.004 hr. Each later step is at most twice
the previous one and satisfies `v_max · Δt / gridDelta ≤ 0.499` for the largest
interface speed of the last solve. A step whose coupled solve does not converge
is halved, up to 16 times.

**GPU acceleration**

If ViennaLS is built with `VIENNALS_USE_GPU=ON`, `useGpu=gpu` (or `auto`: the GPU
when one is available) solves the diffusion system and, in 3-D, the velocity-pressure
system on the GPU, from 20 000 unknowns: the same AMGCL solvers as on the CPU, on
AMGCL's CUDA backend. Assembly, the AMG setup and the level-set work stay on the CPU;
the 2-D mechanics (sparse LU) always runs on the CPU.

See [`docs/OxidationSolver.md`](https://github.com/ViennaTools/ViennaLS/blob/master/docs/OxidationSolver.md)
in the ViennaLS repository for the full mathematical and implementation details,
and the [Thermal Oxidation](https://viennatools.github.io/ViennaPS/models/prebuilt/oxidation.html)
page of the ViennaPS documentation for all model parameters.
