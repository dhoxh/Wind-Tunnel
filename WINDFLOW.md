# RustFlow — Navier–Stokes Wind Flow

This document describes the wind-flow simulation that now ships in RustFlow:
what it does, how it works, and how to use it.

The goal is **realistic, interactive wind flow in Rust**: import an arbitrary
3D model (for example, something downloaded from Sketchfab), drop it into a
virtual wind tunnel, and watch the air stream, wrap, and form wakes around it —
with live toggles for speed, viscosity, and what you're looking at.

---

## What it does

- **Real-time incompressible flow.** A 3D grid-based Navier–Stokes solver runs
  every frame and pushes air in the +X direction through the tunnel.
- **Obstacle-aware.** Any solid geometry in the domain (the default block, or an
  imported model) becomes a no-slip obstacle. The flow is forced to go *around*
  it, producing the speed-up over the body and the low-speed wake behind it.
- **Model import from disk.** Press **O** to open a native file picker, choose a
  `.glb`/`.gltf` model, and RustFlow auto-fits it into the middle of the tunnel
  and voxelizes it into the solver so the wind reacts to its real shape.
- **Streamline visualization.** A regular lattice of seed points on the upwind
  face is traced through the velocity field into smooth streamlines — the way a
  real wind tunnel reveals flow with a smoke rake. Lines bend over and around
  the body and trail into the wake, colored by local speed (blue = slow → red =
  fast).
- **On-the-ground placement.** The obstacle sits on the tunnel floor at an
  adjustable **ride height** (default 40 mm, 20–150 mm), so an imported car
  rests at realistic ground clearance and you can study ground effect.
- **Underbody flow.** The grid is refined vertically so the gap under the car
  spans several cells, the bottom rows are always kept open, and the ground is
  a **rolling road** (moving at wind speed, like a real automotive tunnel's
  belt) — so air actually flows under the model.
- **Aero numbers + neural surrogate.** Drag and lift coefficients and the
  underbody flow are measured live. A small neural network learns them from
  the running sim, and every sample is logged to `logs/` as plain text.
- **Settings menu.** An on-screen panel (egui) with sliders and toggles for wind
  speed, viscosity, rolling road, ride height, model heading, streamline
  density, FPS cap, and every visualization layer, plus the live aero readout
  and surrogate controls — all live while the sim runs. VSync is off and the
  frame rate is governed by the FPS-cap slider.

---

## How it works

### Domain & grid (`src/grid.rs`)

The tunnel is a 3D lattice fitted around the obstacle. Cells are square in X/Z
but may be up to 3× shorter in Y: cars are long and low, so vertical detail
(the underbody gap, ground effect) is bought without paying for the same
resolution along the whole wake. Row `y = 0` is a ground layer just below the
floor. `Grid3D` owns:

- `solid[]` — the obstacle mask (which cells are blocked),
- `density[]` — an optional scalar dye field,
- and the conversions between integer cell coordinates and Bevy world-space, so
  the solver, the obstacle meshes, and the particles all agree on geometry.

### The solver (`src/fluid.rs`)

A collocated-grid implementation of Jos Stam's **"Stable Fluids"** method. Each
step:

1. **Boundaries** — the upwind face is driven at the chosen wind speed (+X);
   the ground layer moves at the same speed (rolling road) or is held still.
2. **Diffusion** — viscous smoothing via Jacobi relaxation (skipped when
   viscosity is 0, so by default the flow is effectively inviscid and lively).
3. **Advection** — semi-Lagrangian backtrace: each cell pulls its new velocity
   from where the flow came from, which is unconditionally stable.
4. **Turbulence** — small random kicks next to the body plus vorticity
   confinement keep the wake swirling.
5. **Pressure projection** — y-line Jacobi: every vertical column is solved
   exactly (tridiagonal), so flattened cells don't slow convergence; 16
   warm-started sweeps. Solid cells and the ground act as Neumann walls, which
   is what makes the air wrap around obstacles instead of through them.
6. **Obstacle handling** — velocity inside solid cells is zeroed (no-slip).
7. **Measurement** — surface pressure is integrated over the body into drag
   and lift coefficients (frontal-area referenced), and the mean speed of the
   air under the body is recorded.

Every pass runs in parallel across z-planes on Bevy's compute pool. The solver
ticks at a fixed 60 Hz, at most one step per rendered frame, so a high FPS cap
doesn't pay for extra solver steps.

This trades engineering-grade CFD accuracy for **stability and responsiveness**,
which is exactly what an interactive visualization needs.

### Model import & voxelization (`src/geometry.rs`)

1. **Pick** — `rfd` opens a native dialog filtered to `.glb`/`.gltf`. A single
   `.glb` is copied as-is; a multi-file `.gltf` brings its whole folder (the
   `.bin` buffers and textures) along.
2. **Auto-fit** — the combined bounding box is scaled to the tunnel using the
   model's *rotated* extents (so a car's long axis ends up along the flow).
3. **Face the wind** — the model is rotated to point into the oncoming airflow;
   the heading is adjustable with a slider if a model's forward axis differs.
4. **Seat on the ground** — the model is translated so its underside sits at the
   chosen ride height above the floor.
5. **Voxelize** — every triangle is surface-sampled into `Grid3D::solid` and
   the enclosed interior is filled, so the solver sees the model's actual
   silhouette as a solid body. The bottom two fluid rows above the ground are
   always left open so there is an underbody channel. Changing ride height or
   heading re-seats and re-voxelizes the model live.

### Visualization (`src/renderer.rs`)

Each frame, a `density × density` lattice of seed points on the inlet is traced
through the (trilinearly sampled) velocity field by fixed-arc-length steps,
producing evenly spaced, smooth streamlines drawn with Bevy gizmos. A trace
stops when it reaches the outlet, a wall, or the obstacle, and each segment is
colored by local speed. Lines are only retraced after a solver step (or a
settings change); other frames redraw the cached lines.

### Aero measurement & neural surrogate (`src/surrogate.rs`)

Whenever the conditions (wind speed, ride height, heading, turbulence,
viscosity, rolling road) change, the sampler waits for the freestream to cross
the domain 1.5 times, then averages Cd, Cl and underbody flow over another half
crossing. Each window is one sample. A small neural network (7–16–16–3 MLP,
tanh, Adam, written in plain Rust) trains on the samples a few minibatches per
frame. Importing a different model starts a fresh network.

Output goes to `logs/` in the project folder:

- `aero_<UTC timestamp>.txt`: one row per sample (conditions, measured
  `cd cl underbody`, and the network's prediction for that row made *before*
  it trained on it), so it is both a training set and an honest learning curve.
- `aero_<UTC timestamp>_weights.txt`: the network's architecture, input/output
  scaling and weights, rewritten every 10 samples.

Tick **Auto-sweep** to randomize wind speed and ride height after every sample,
so the dataset covers a range of conditions. The numbers describe this solver,
not real-world aerodynamics.

---

## Controls

Most settings live in the **Wind Tunnel** panel (top-left): sliders for wind
speed, viscosity, ride height, heading, streamline density, and FPS cap, plus
toggles and import/restore buttons. Keyboard shortcuts mirror the common ones:

| Key | Action |
| --- | --- |
| `O` | Import a 3D model (GLB / glTF) via file picker |
| `X` | Clear the import and restore the default cube |
| `Enter` | Pause / resume the simulation |
| `R` | Reset the flow field to rest |
| `P` | Toggle streamlines |
| `B` | Toggle obstacle visibility |
| `C` | Toggle color-by-speed |
| `W A S D` | Move camera |
| `Space` / `Shift` | Move camera up / down |
| Hold Left-Mouse | Look around (ignored while over the settings panel) |

---

## Running

```bash
cargo run --release
```

A debug `cargo run` also works: dependencies are built optimized (see
`Cargo.toml`), so it stays interactive.

> **Linux build note:** Bevy needs a few system dev packages
> (`libasound2-dev`, `libudev-dev`, `libxkbcommon-dev`). The manifest forces
> `wayland-sys` to load libwayland at runtime (`dlopen`) so no wayland dev
> package is required. macOS and Windows need nothing extra.

---

### Roadmap

- GPU compute solver (wgpu) for higher-resolution, full-3D grids.
- Additional visualization modes: pressure field, vorticity heatmaps, and
  arrow/streamline glyphs.
- Drag-and-drop import in addition to the file picker.
- Adjustable inflow direction and turbulence (vorticity confinement).
