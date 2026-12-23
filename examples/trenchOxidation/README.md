# trenchOxidation

Simulates thermal oxidation inside a rectangular Si trench. Oxide grows on the
trench floor, both sidewalls, and the flat substrate surface surrounding the
trench opening.

## Geometry

```
 ──────┬────────────┬──────  y = 0  (substrate top)
       │   trench   │
       │← trench W →│
       │            │
       └────────────┘        y = −trenchDepth  (trench floor)
         Si substrate
```

The domain spans x from −xExtent to xExtent with reflective boundaries at both
ends, so the simulation represents a row of trenches with a pitch of
2 × xExtent (1.2 µm in the default configuration). In 3D the trench is extruded
uniformly along y (slot geometry), z is the vertical axis, and `zExtent` sets
the half-length of the domain along the trench.

## Configuration Parameters

All lengths are in **micrometers (µm)**, time in **hours (hr)**, pressure in **atm**.

| Parameter | Default | Description |
|---|---|---|
| `dimensions` | `2` | Simulation dimensionality: `2` or `3` |
| `numThreads` | `16` | OpenMP thread count |
| `gridDelta` | `0.005` | Cartesian grid spacing (µm) |
| `xExtent` | `0.6` | Half-width of the domain in x (µm) |
| `zExtent` | *(= xExtent)* | 3D only: half-length of the domain along the trench (µm) |
| `trenchWidth` | `0.3` | Width of the trench opening (µm) |
| `trenchDepth` | `0.5` | Depth of the trench below y = 0 (µm) |
| `oxideThickness` | `0.0` | Oxide on the silicon at t = 0 (µm); 0 = bare silicon. Thinner than three grid cells, it first grows by the 1-D Deal-Grove law until the solver resolves it, and this time counts towards `oxidationTime` |
| `oxidationTime` | `0.2` | Total oxidation time (hr) |
| `temperature` | `1000.` | Furnace temperature (°C). The rate laws cover 700 to 1200 °C |
| `pressure` | `1.` | Ambient pressure (atm); scales both B and B/A linearly |
| `oxidant` | `wet` | `wet` (H₂O) or `dry` (O₂) |
| `orientation` | `100` | Wafer orientation: `100`, `110`, `111`, or `poly` |
| `maxGridPoints` | *(5M)* | Optional cap on Cartesian solve grid nodes |
| `useGpu` | `cpu` | Large linear solves on the GPU: `cpu`, `gpu`, or `auto` (GPU requires `VIENNALS_USE_GPU=ON`) |
| `outputPrefix` | `ps_trench_oxidation` | Prefix for all output file names |

### Grid Sizing Guide

The coupled solve starts once the oxide spans three grid cells. Until then,
every point of the silicon surface grows by the 1-D Deal-Grove law without
stress effects, so `gridDelta` must stay well below a third of the final oxide
thickness, 117 nm in the default run. With `gridDelta=0.005` the solve takes
over at 15 nm of oxide, after 0.02 hr. The number of solve grid points scales
as (L/δ)^D, so halving `gridDelta` increases the solve time about 4× in 2D and
8× in 3D. The `maxGridPoints` cap stops a run whose solve grid would exceed it.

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
at 1000 °C on a (100) wafer with a 5 nm grid.

- The top surface grows 116 nm of oxide, close to the planar Deal-Grove
  estimate of 117 nm printed at the end of the run. Its oxide is under lateral
  tension, and tension leaves the oxidant diffusivity unchanged.
- On a (100) wafer the trench sidewalls oxidize as (110) faces, whose linear
  rate constant B/A is 1.45 times that of the (100) surfaces. The sidewalls grow
  135 nm of oxide and consume 60 nm of silicon each. The trench stays open, and
  the oxide surfaces of the two sidewalls are 150 nm apart at mid-depth.
- The floor grows 92 nm, less than the top surface. The floor oxide is
  compressed (about 0.3 GPa next to the silicon in `OxMechanicsPressure`), which
  halves the oxidant diffusivity there, and `OxConcentration` at the floor
  silicon is 0.40 of its equilibrium value, against 0.65 under the top surface.
- In the bottom corners the silicon recedes by 14 nm along the corner bisector,
  against 40 nm on the floor and 60 nm on the sidewalls, and the oxidant
  concentration at the silicon drops to about 0.2. The oxide surface above them
  forms a sharp groove, where the compression reaches its maximum of 1.8 GPa.
- At the top corners the oxide next to the silicon is compressed to about
  0.9 GPa, and the silicon corner grows into a tip that stands 10 nm above the
  oxidized top surface. The outer oxide around these corners is in tension,
  down to −0.85 GPa.

## Solver

Each time step solves two coupled problems on the Cartesian grid points of the
oxide.

**1. Oxidant diffusion** (Deal-Grove model)

```
∇·(D(p) ∇C) = 0   inside oxide
```

with Robin conditions for the gas transfer at the oxide surface and for the
reaction rate `k(σ_nn) · C / N` at the Si/SiO2 interface. Compressive stress
normal to the interface slows the reaction (activation volume V_k = 10 Å³, at
most to a tenth of the stress-free rate), and compressive pressure in the oxide
slows the oxidant diffusion (V_D = 42 Å³ for wet and 25.5 Å³ for dry
oxidation), while tension leaves the diffusivity unchanged. V_k, V_D, and the
oxide viscosity were calibrated together on the oxidized silicon cylinders of
Kao et al. (1987). Solved with BiCGSTAB and a smoothed-aggregation AMG
preconditioner (AMGCL), on the CPU or the GPU.

**2. Oxide mechanics** (incompressible Stokes flow with Maxwell viscoelasticity)

```
−∇p + ∇·s = 0         (momentum)
∇·u = 0               (incompressible oxide)
```

The volume expansion β = 2.27 enters as a velocity boundary condition at the
Si/SiO2 interface and drives the oxide toward the trench interior. The silicon
turns into oxide in a conversion zone of 1 nm, in which the new oxide sheds the
in-plane part of its expansion by flow. The deviatoric stress s is Maxwell
viscoelastic (shear modulus G = 3×10¹⁰ Pa) with a stress-dependent (Eyring)
viscosity, whose low-stress value is 1.1×10¹⁰ Pa·hr for wet and 3.0×10¹³ Pa·hr
for dry oxide at 1000 °C. Velocity and pressure are solved together on a
staggered grid (sparse LU in 2-D, AMGCL in 3-D), repeated until viscosity and
flow agree.

**Coupling loop**

The oxide pressure and the interface normal stress set D and k in the diffusion
solve, and the concentration sets the expansion velocity at the interface. An
outer loop with Aitken relaxation iterates the two until they agree.

**Orientation correction**

The linear Deal-Grove rate constant B/A is set per face from the local surface
normal, in the ratios (100):(110):(111) = 1 : 1.45 : 1.68. For Si(100) wafers
the trench sidewalls are (110) faces.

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
