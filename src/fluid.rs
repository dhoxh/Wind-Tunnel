//! Grid-based incompressible Navier–Stokes solver (Jos Stam "Stable Fluids").
//!
//! This is a collocated 3D velocity field stored on the same lattice as
//! [`crate::grid::Grid3D`]. Each step performs:
//!   1. boundary forcing: inflow on the upwind (`x = 0`) face, and the ground
//!      layer (`y = 0`) driven as a rolling road (or held still),
//!   2. semi-Lagrangian advection of velocity,
//!   3. optional turbulence (shear noise + vorticity confinement),
//!   4. pressure projection to enforce incompressibility,
//!   5. obstacle handling: zero velocity inside solid cells (no-slip),
//!   6. measurement: drag / lift from the surface pressure, underbody flow.
//!
//! Cells may be flattened (`cell.y < cell.x`). Velocities are stored in
//! horizontal cells per second and every y-derivative is scaled by
//! `ky = cell.x / cell.y`.
//!
//! Every per-cell pass is parallelized across Bevy's `ComputeTaskPool`, one
//! task per run of z-planes, with plain row loops inside (no per-cell index
//! division). The pressure solve is y-line Jacobi: each vertical column is
//! solved exactly (tridiagonal), so flattened cells don't stall convergence,
//! and it warm-starts from the previous frame.

use bevy::prelude::*;
use bevy::tasks::ComputeTaskPool;

use crate::grid::{Grid3D, INFLOW_GAIN};

/// Line-Jacobi pressure iterations per projection.
const PRESSURE_ITERS: usize = 16;

/// Aerodynamic measurements of the obstacle, refreshed every step.
#[derive(Clone, Copy, Default, Debug)]
pub struct Aero {
    /// Drag coefficient, referenced to the frontal area.
    pub cd: f32,
    /// Lift coefficient, referenced to the frontal area; negative = downforce.
    pub cl: f32,
    /// Mean streamwise speed of the air under the body, as a fraction of the
    /// freestream (0 = no air moving underneath).
    pub underbody: f32,
}

/// All mutable fluid state for the domain. Velocity is stored in horizontal
/// cells per second; one cell == `Grid3D::cell` world units.
#[derive(Resource)]
pub struct FluidSim {
    pub w: usize,
    pub h: usize,
    pub d: usize,

    // Current velocity components.
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub ws: Vec<f32>,

    // Scratch buffers reused across steps to avoid per-frame allocation.
    u0: Vec<f32>,
    v0: Vec<f32>,
    w0: Vec<f32>,
    p: Vec<f32>,
    p1: Vec<f32>,
    div: Vec<f32>,
    /// State for the turbulence noise generator.
    rng: u64,

    /// Bumped whenever the field changes (step, reset, resize) so consumers
    /// like the streamline cache know when to refresh.
    pub revision: u64,
    /// Bumped on reset / resize: the flow restarted from rest.
    pub epoch: u64,
    /// Measurements from the last step.
    pub aero: Aero,
    /// Length of the last step (s).
    pub last_dt: f32,

    // User-tunable parameters.
    pub wind_speed: f32,
    pub viscosity: f32,
    /// Vorticity-confinement strength — injects swirling turbulence, most
    /// visible in the wake behind the obstacle.
    pub turbulence: f32,
    /// Drive the ground at freestream speed (a moving-belt tunnel) instead of
    /// a stationary floor that grows a boundary layer under the car.
    pub rolling_road: bool,
    pub running: bool,
}

impl FluidSim {
    pub fn new(w: usize, h: usize, d: usize) -> Self {
        let n = w * h * d;
        Self {
            w,
            h,
            d,
            u: vec![0.0; n],
            v: vec![0.0; n],
            ws: vec![0.0; n],
            u0: vec![0.0; n],
            v0: vec![0.0; n],
            w0: vec![0.0; n],
            p: vec![0.0; n],
            p1: vec![0.0; n],
            div: vec![0.0; n],
            rng: 0x9E3779B97F4A7C15,
            revision: 0,
            epoch: 0,
            aero: Aero::default(),
            last_dt: 0.0,
            wind_speed: 20.0,
            viscosity: 0.0,
            turbulence: 2.0,
            rolling_road: true,
            running: true,
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        z * self.w * self.h + y * self.w + x
    }

    /// Resize all buffers to new dimensions (when the grid is re-fitted around a
    /// different object). Clears the field to rest. No-op other than a reset if
    /// the dimensions are unchanged.
    pub fn resize(&mut self, w: usize, h: usize, d: usize) {
        if w == self.w && h == self.h && d == self.d {
            self.reset();
            return;
        }
        let n = w * h * d;
        self.w = w;
        self.h = h;
        self.d = d;
        self.u = vec![0.0; n];
        self.v = vec![0.0; n];
        self.ws = vec![0.0; n];
        self.u0 = vec![0.0; n];
        self.v0 = vec![0.0; n];
        self.w0 = vec![0.0; n];
        self.p = vec![0.0; n];
        self.p1 = vec![0.0; n];
        self.div = vec![0.0; n];
        self.aero = Aero::default();
        self.revision += 1;
        self.epoch += 1;
    }

    /// Reset the entire velocity field to rest.
    pub fn reset(&mut self) {
        for buf in [
            &mut self.u,
            &mut self.v,
            &mut self.ws,
            &mut self.u0,
            &mut self.v0,
            &mut self.w0,
            &mut self.p,
            &mut self.p1,
            &mut self.div,
        ] {
            buf.iter_mut().for_each(|c| *c = 0.0);
        }
        self.aero = Aero::default();
        self.revision += 1;
        self.epoch += 1;
    }

    /// Trilinearly sample the velocity field at continuous grid coordinates.
    /// Used by the streamline tracer. Out-of-domain samples clamp to the edge.
    pub fn sample_velocity(&self, gx: f32, gy: f32, gz: f32) -> Vec3 {
        let cx = gx.clamp(0.0, self.w as f32 - 1.001);
        let cy = gy.clamp(0.0, self.h as f32 - 1.001);
        let cz = gz.clamp(0.0, self.d as f32 - 1.001);

        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let z0 = cz.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let z1 = (z0 + 1).min(self.d - 1);

        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;
        let fz = cz - z0 as f32;

        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let trilerp = |field: &[f32]| {
            let c000 = field[self.idx(x0, y0, z0)];
            let c100 = field[self.idx(x1, y0, z0)];
            let c010 = field[self.idx(x0, y1, z0)];
            let c110 = field[self.idx(x1, y1, z0)];
            let c001 = field[self.idx(x0, y0, z1)];
            let c101 = field[self.idx(x1, y0, z1)];
            let c011 = field[self.idx(x0, y1, z1)];
            let c111 = field[self.idx(x1, y1, z1)];

            let c00 = lerp(c000, c100, fx);
            let c10 = lerp(c010, c110, fx);
            let c01 = lerp(c001, c101, fx);
            let c11 = lerp(c011, c111, fx);
            let c0 = lerp(c00, c10, fy);
            let c1 = lerp(c01, c11, fy);
            lerp(c0, c1, fz)
        };

        Vec3::new(trilerp(&self.u), trilerp(&self.v), trilerp(&self.ws))
    }

    /// Advance the simulation by `dt` seconds against the obstacle mask in `grid`.
    pub fn step(&mut self, grid: &Grid3D, dt: f32) {
        if !self.running || grid.solid.len() != self.u.len() {
            return;
        }
        let (w, h, d) = (self.w, self.h, self.d);
        if w < 3 || h < 3 || d < 3 {
            return;
        }
        // Clamp dt so a hitching frame can't blow the advection backtrace out
        // of the domain.
        let dt = dt.min(1.0 / 30.0);
        let ky = grid.ky();

        self.apply_boundaries();
        self.enforce_obstacles(grid);

        // --- Diffusion (viscosity) ------------------------------------------
        if self.viscosity > 0.0 {
            let a = dt * self.viscosity * (w * h * d) as f32 * 0.0005;
            self.u0.copy_from_slice(&self.u);
            self.v0.copy_from_slice(&self.v);
            self.w0.copy_from_slice(&self.ws);
            Self::diffuse(w, h, d, &mut self.u, &self.u0, a, ky, grid);
            Self::diffuse(w, h, d, &mut self.v, &self.v0, a, ky, grid);
            Self::diffuse(w, h, d, &mut self.ws, &self.w0, a, ky, grid);
            self.enforce_obstacles(grid);
        }

        // --- Advection (parallel; one backtrace moves all three components) --
        self.u0.copy_from_slice(&self.u);
        self.v0.copy_from_slice(&self.v);
        self.w0.copy_from_slice(&self.ws);
        {
            let (vu, vv, vw, solid) = (&self.u0, &self.v0, &self.w0, &grid.solid);
            par_planes3(&mut self.u, &mut self.v, &mut self.ws, w * h, |z, ou, ov, ow| {
                advect_plane(z, w, h, d, dt, ky, vu, vv, vw, solid, ou, ov, ow);
            });
        }

        self.apply_boundaries();
        self.enforce_obstacles(grid);

        // --- Turbulence: shed eddies off the body, then confine them --------
        // (both folded into the single projection below).
        if self.turbulence > 0.0 {
            self.inject_shear_turbulence(grid);
            self.apply_turbulence(grid, dt, ky);
            self.enforce_obstacles(grid);
        }

        self.project(grid, ky);
        self.apply_boundaries();
        self.enforce_obstacles(grid);

        self.aero = self.measure(grid, dt, ky);
        self.last_dt = dt;
        self.revision += 1;
    }

    /// Drive the upwind face at the chosen wind speed (+X), and the ground
    /// layer as a rolling road at freestream speed (or stationary).
    fn apply_boundaries(&mut self) {
        let speed_cells = self.wind_speed * INFLOW_GAIN;
        let ground = if self.rolling_road { speed_cells } else { 0.0 };
        let xmax = 2.min(self.w);
        for z in 0..self.d {
            for y in 0..self.h {
                for x in 0..xmax {
                    let i = self.idx(x, y, z);
                    self.u[i] = speed_cells;
                    self.v[i] = 0.0;
                    self.ws[i] = 0.0;
                }
            }
            for x in 0..self.w {
                let i = self.idx(x, 0, z);
                self.u[i] = ground;
                self.v[i] = 0.0;
                self.ws[i] = 0.0;
            }
        }
    }

    /// No-slip obstacle boundary: zero velocity inside solid cells.
    fn enforce_obstacles(&mut self, grid: &Grid3D) {
        let cells = grid.solid.iter().zip(&mut self.u).zip(&mut self.v).zip(&mut self.ws);
        for (((&solid, u), v), ws) in cells {
            if solid {
                *u = 0.0;
                *v = 0.0;
                *ws = 0.0;
            }
        }
    }

    /// Viscous diffusion via Gauss–Seidel relaxation (only runs when
    /// viscosity > 0).
    #[allow(clippy::too_many_arguments)]
    fn diffuse(
        w: usize,
        h: usize,
        d: usize,
        field: &mut [f32],
        q0: &[f32],
        a: f32,
        ky: f32,
        grid: &Grid3D,
    ) {
        let k2 = ky * ky;
        let idx = |x: usize, y: usize, z: usize| z * w * h + y * w + x;
        for _ in 0..12 {
            for z in 1..d - 1 {
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let i = idx(x, y, z);
                        if grid.solid[i] {
                            continue;
                        }
                        let nb = |nx: usize, ny: usize, nz: usize| {
                            let j = idx(nx, ny, nz);
                            if grid.solid[j] { field[i] } else { field[j] }
                        };
                        let side = nb(x + 1, y, z) + nb(x - 1, y, z) + nb(x, y, z + 1) + nb(x, y, z - 1);
                        let vert = nb(x, y + 1, z) + nb(x, y - 1, z);
                        field[i] = (q0[i] + a * (side + k2 * vert)) / (1.0 + a * (4.0 + 2.0 * k2));
                    }
                }
            }
        }
    }

    /// Generate turbulence where the flow shears past the body: every fluid
    /// cell touching a solid cell gets a small random velocity kick. The
    /// projection turns these into divergence-free eddies that advect into the
    /// wake and are sustained by vorticity confinement — this is what fills the
    /// region behind/below the wing with swirling, unsteady flow.
    fn inject_shear_turbulence(&mut self, grid: &Grid3D) {
        let (w, h, d) = (self.w, self.h, self.d);
        let (wh, solid) = (w * h, &grid.solid);
        let amp = self.turbulence * (self.wind_speed * INFLOW_GAIN) * 0.06;
        // Fresh per-step seed; each cell/component hashes it with its index so
        // the planes can be filled in parallel.
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let seed = self.rng;
        let noise = |i: usize, c: u64| {
            let mut x = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ c;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };

        par_planes3(&mut self.u, &mut self.v, &mut self.ws, wh, |z, u, v, ws| {
            if z == 0 || z == d - 1 {
                return;
            }
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let k = y * w + x;
                    let i = z * wh + k;
                    if solid[i] {
                        continue;
                    }
                    let touches_body = solid[i + 1]
                        || solid[i - 1]
                        || solid[i + w]
                        || solid[i - w]
                        || solid[i + wh]
                        || solid[i - wh];
                    if !touches_body {
                        continue;
                    }
                    u[k] += noise(i, 1) * amp;
                    v[k] += noise(i, 2) * amp;
                    ws[k] += noise(i, 3) * amp;
                }
            }
        });
    }

    /// Vorticity confinement: find each cell's local swirl (curl) and push
    /// energy back into it. Scratch lives in the advection buffers
    /// (`u0`/`v0`/`w0` hold the curl, `div` its magnitude); the subsequent
    /// projection re-derives `div`.
    fn apply_turbulence(&mut self, grid: &Grid3D, dt: f32, ky: f32) {
        let (w, h, d) = (self.w, self.h, self.d);
        let (wh, solid) = (w * h, &grid.solid);

        {
            let (u, v, ws) = (&self.u, &self.v, &self.ws);
            par_planes3(&mut self.u0, &mut self.v0, &mut self.w0, wh, |z, cx, cy, cz| {
                cx.fill(0.0);
                cy.fill(0.0);
                cz.fill(0.0);
                if z == 0 || z == d - 1 {
                    return;
                }
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let k = y * w + x;
                        let i = z * wh + k;
                        if solid[i] {
                            continue;
                        }
                        cx[k] = (ky * (ws[i + w] - ws[i - w]) - (v[i + wh] - v[i - wh])) * 0.5;
                        cy[k] = ((u[i + wh] - u[i - wh]) - (ws[i + 1] - ws[i - 1])) * 0.5;
                        cz[k] = ((v[i + 1] - v[i - 1]) - ky * (u[i + w] - u[i - w])) * 0.5;
                    }
                }
            });
        }
        {
            let (cx, cy, cz) = (&self.u0, &self.v0, &self.w0);
            par_planes(&mut self.div, wh, |z, mag| {
                for (k, m) in mag.iter_mut().enumerate() {
                    let i = z * wh + k;
                    *m = (cx[i] * cx[i] + cy[i] * cy[i] + cz[i] * cz[i]).sqrt();
                }
            });
        }

        let eps = self.turbulence;
        let (cx, cy, cz, mag) = (&self.u0, &self.v0, &self.w0, &self.div);
        par_planes3(&mut self.u, &mut self.v, &mut self.ws, wh, |z, u, v, ws| {
            if z == 0 || z == d - 1 {
                return;
            }
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let k = y * w + x;
                    let i = z * wh + k;
                    if solid[i] {
                        continue;
                    }
                    let gx = (mag[i + 1] - mag[i - 1]) * 0.5;
                    let gy = ky * (mag[i + w] - mag[i - w]) * 0.5;
                    let gz = (mag[i + wh] - mag[i - wh]) * 0.5;
                    let len = (gx * gx + gy * gy + gz * gz).sqrt() + 1e-5;
                    let (nx, ny, nz) = (gx / len, gy / len, gz / len);

                    let (ox, oy, oz) = (cx[i], cy[i], cz[i]);
                    u[k] += eps * (ny * oz - nz * oy) * dt;
                    v[k] += eps * (nz * ox - nx * oz) * dt;
                    ws[k] += eps * (nx * oy - ny * ox) * dt;
                }
            }
        });
    }

    /// Pressure projection. Solid cells and the ground act as Neumann walls so
    /// the flow is forced around obstacles; the other domain faces hold `p`
    /// fixed (open boundaries). `p` warm-starts from the previous frame.
    fn project(&mut self, grid: &Grid3D, ky: f32) {
        self.project_iters(grid, ky, PRESSURE_ITERS);
    }

    fn project_iters(&mut self, grid: &Grid3D, ky: f32, iters: usize) {
        let (w, h, d) = (self.w, self.h, self.d);
        let (wh, solid) = (w * h, &grid.solid);

        // Divergence.
        {
            let (u, v, ws) = (&self.u, &self.v, &self.ws);
            par_planes(&mut self.div, wh, |z, div| {
                div.fill(0.0);
                if z == 0 || z == d - 1 {
                    return;
                }
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let k = y * w + x;
                        let i = z * wh + k;
                        if solid[i] {
                            continue;
                        }
                        div[k] = -0.5
                            * ((u[i + 1] - u[i - 1])
                                + ky * (v[i + w] - v[i - w])
                                + (ws[i + wh] - ws[i - wh]));
                    }
                }
            });
        }

        // Line-Jacobi iterations (parallel), ping-ponging p <-> p1.
        for _ in 0..iters {
            {
                let (p_old, div) = (&self.p, &self.div);
                par_planes(&mut self.p1, wh, |z, out| {
                    line_jacobi_plane(z, w, h, d, ky, p_old, div, solid, out);
                });
            }
            std::mem::swap(&mut self.p, &mut self.p1);
        }

        // Subtract the pressure gradient.
        let p = &self.p;
        par_planes3(&mut self.u, &mut self.v, &mut self.ws, wh, |z, u, v, ws| {
            if z == 0 || z == d - 1 {
                return;
            }
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let k = y * w + x;
                    let i = z * wh + k;
                    if solid[i] {
                        continue;
                    }
                    let me = p[i];
                    let pn = |j: usize| if solid[j] { me } else { p[j] };
                    let below = if y == 1 { me } else { pn(i - w) };
                    u[k] -= 0.5 * (pn(i + 1) - pn(i - 1));
                    v[k] -= 0.5 * ky * (pn(i + w) - below);
                    ws[k] -= 0.5 * (pn(i + wh) - pn(i - wh));
                }
            }
        });
    }

    /// Drag and lift from the pressure acting on every exposed body face, and
    /// the mean streamwise speed of the air under the body.
    ///
    /// The projection's `p` is `dt · P / ρ` in cell units, so `p / dt` divided
    /// by the dynamic pressure `½U²` is a pressure coefficient. Face areas are
    /// in horizontal-cell² (x/z faces are `1/ky`, y faces are 1).
    fn measure(&self, grid: &Grid3D, dt: f32, ky: f32) -> Aero {
        let (w, h, d) = (self.w, self.h, self.d);
        let speed = self.wind_speed * INFLOW_GAIN;
        let q = 0.5 * speed * speed;
        if q < 1e-6 || dt <= 0.0 {
            return Aero::default();
        }
        let solid = &grid.solid;
        let (mut fx, mut fy) = (0.0f32, 0.0f32);
        let mut frontal = vec![false; h * d];
        let (mut under_sum, mut under_n) = (0.0f32, 0usize);

        for z in 1..d - 1 {
            for x in 1..w - 1 {
                // Air under the lowest solid cell of this column.
                if let Some(ys) = (1..h - 1).find(|&y| solid[self.idx(x, y, z)]) {
                    for y in 1..ys {
                        under_sum += self.u[self.idx(x, y, z)];
                        under_n += 1;
                    }
                }
                for y in 1..h - 1 {
                    let i = self.idx(x, y, z);
                    if !solid[i] {
                        continue;
                    }
                    frontal[z * h + y] = true;
                    let open = |j: usize| (!solid[j]).then(|| self.p[j]);
                    if let Some(p) = open(i - 1) {
                        fx += p / ky; // upstream face pushes the body downstream
                    }
                    if let Some(p) = open(i + 1) {
                        fx -= p / ky;
                    }
                    if y > 1
                        && let Some(p) = open(i - w)
                    {
                        fy += p; // pressure under the body pushes it up
                    }
                    if let Some(p) = open(i + w) {
                        fy -= p;
                    }
                }
            }
        }

        let area = frontal.iter().filter(|f| **f).count() as f32 / ky;
        if area <= 0.0 {
            return Aero::default();
        }
        let norm = dt * q * area;
        Aero {
            cd: fx / norm,
            cl: fy / norm,
            underbody: if under_n > 0 { under_sum / under_n as f32 / speed } else { 0.0 },
        }
    }
}

/// Run `f(z, plane)` over every z-plane of `out` (each `plane` cells long), in
/// parallel across the compute pool. `f` reads from immutable inputs only, so
/// the disjoint output planes are data-race free.
fn par_planes<F>(out: &mut [f32], plane: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let pool = ComputeTaskPool::get();
    let per = (out.len() / plane).div_ceil(pool.thread_num().max(1)).max(1);
    pool.scope(|scope| {
        for (ci, chunk) in out.chunks_mut(per * plane).enumerate() {
            let f = &f;
            scope.spawn(async move {
                for (k, pl) in chunk.chunks_mut(plane).enumerate() {
                    f(ci * per + k, pl);
                }
            });
        }
    });
}

/// [`par_planes`] over three same-shaped fields at once.
fn par_planes3<F>(a: &mut [f32], b: &mut [f32], c: &mut [f32], plane: usize, f: F)
where
    F: Fn(usize, &mut [f32], &mut [f32], &mut [f32]) + Sync,
{
    let pool = ComputeTaskPool::get();
    let per = (a.len() / plane).div_ceil(pool.thread_num().max(1)).max(1);
    let n = per * plane;
    pool.scope(|scope| {
        let chunks = a.chunks_mut(n).zip(b.chunks_mut(n)).zip(c.chunks_mut(n));
        for (ci, ((ca, cb), cc)) in chunks.enumerate() {
            let f = &f;
            scope.spawn(async move {
                let planes = ca.chunks_mut(plane).zip(cb.chunks_mut(plane)).zip(cc.chunks_mut(plane));
                for (k, ((pa, pb), pc)) in planes.enumerate() {
                    f(ci * per + k, pa, pb, pc);
                }
            });
        }
    });
}

/// Semi-Lagrangian backtrace advection of all three velocity components for
/// one z-plane; boundary/solid cells keep their previous value.
#[allow(clippy::too_many_arguments)]
fn advect_plane(
    z: usize,
    w: usize,
    h: usize,
    d: usize,
    dt: f32,
    ky: f32,
    u: &[f32],
    v: &[f32],
    ws: &[f32],
    solid: &[bool],
    ou: &mut [f32],
    ov: &mut [f32],
    ow: &mut [f32],
) {
    let wh = w * h;
    let base = z * wh;
    ou.copy_from_slice(&u[base..base + wh]);
    ov.copy_from_slice(&v[base..base + wh]);
    ow.copy_from_slice(&ws[base..base + wh]);
    if z == 0 || z == d - 1 {
        return;
    }

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let k = y * w + x;
            let i = base + k;
            if solid[i] {
                continue;
            }
            let px = (x as f32 - dt * u[i]).clamp(0.5, w as f32 - 1.5);
            let py = (y as f32 - dt * v[i] * ky).clamp(0.5, h as f32 - 1.5);
            let pz = (z as f32 - dt * ws[i]).clamp(0.5, d as f32 - 1.5);

            let (x0, y0, z0) = (px as usize, py as usize, pz as usize);
            let (sx, sy, sz) = (px - x0 as f32, py - y0 as f32, pz - z0 as f32);
            let j = z0 * wh + y0 * w + x0;
            let corners = [j, j + 1, j + w, j + w + 1, j + wh, j + wh + 1, j + wh + w, j + wh + w + 1];
            let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let interp = |q: &[f32]| {
                let c = corners.map(|c| q[c]);
                let c0 = l(l(c[0], c[1], sx), l(c[2], c[3], sx), sy);
                let c1 = l(l(c[4], c[5], sx), l(c[6], c[7], sx), sy);
                l(c0, c1, sz)
            };
            ou[k] = interp(u);
            ov[k] = interp(v);
            ow[k] = interp(ws);
        }
    }
}

/// One line-Jacobi pressure sweep for one z-plane: every vertical column is
/// solved exactly (Thomas algorithm) against its horizontal neighbors'
/// previous values. Solids and the ground are Neumann walls (they drop out of
/// the stencil); the top row is a fixed-pressure boundary. Boundary and solid
/// cells keep `p_old`.
///
/// All columns of the plane are swept together, row by row, with branchless
/// masks instead of per-cell branches, so the inner loops over `x` vectorize.
/// A solid cell becomes the trivial equation `p = p_old`, which also splits
/// its column into independent runs.
#[allow(clippy::too_many_arguments)]
fn line_jacobi_plane(
    z: usize,
    w: usize,
    h: usize,
    d: usize,
    ky: f32,
    p_old: &[f32],
    div: &[f32],
    solid: &[bool],
    out: &mut [f32],
) {
    let wh = w * h;
    let base = z * wh;
    out.copy_from_slice(&p_old[base..base + wh]);
    if z == 0 || z == d - 1 {
        return;
    }

    let k2 = ky * ky;
    let fluid = |j: usize| (!solid[j]) as u8 as f32;
    // Forward-sweep factors; the eliminated right-hand side goes into `out`.
    let mut cp = vec![0.0f32; wh];

    for y in 1..h - 1 {
        // Ground below row 1 and the fixed top above row h-2 are uniform per row.
        let has_below = (y > 1) as u8 as f32;
        let top = (y + 1 == h - 1) as u8 as f32;
        let row = y * w;
        for x in 1..w - 1 {
            let k = row + x;
            let i = base + k;
            let (fl, fr) = (fluid(i - 1), fluid(i + 1));
            let (fb, ff) = (fluid(i - wh), fluid(i + wh));
            let fa = has_below * fluid(i - w);
            let fc = (1.0 - top) * fluid(i + w);
            let fi = fluid(i);

            let diag = fl + fr + fb + ff + k2 * (fa + fc + top);
            let rhs = div[i]
                + fl * p_old[i - 1]
                + fr * p_old[i + 1]
                + fb * p_old[i - wh]
                + ff * p_old[i + wh]
                + top * k2 * p_old[i + w];
            // Below-coupling is -k2*fa: eliminate it with the previous row.
            let m = (diag + fa * k2 * cp[k - w]).max(1e-6);
            let r = (rhs + fa * k2 * out[k - w]) / m;
            cp[k] = fi * (-k2 * fc) / (fi * m + (1.0 - fi));
            out[k] = fi * r + (1.0 - fi) * p_old[i];
        }
    }
    for y in (1..h - 2).rev() {
        let row = y * w;
        for x in 1..w - 1 {
            let k = row + x;
            out[k] -= cp[k] * out[k + w];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::UNDERBODY_ROWS;

    /// A long, low box with a thin gap under it, like a car's floor: air must
    /// flow underneath, more so with the rolling road than over a still floor.
    #[test]
    fn air_flows_under_a_low_body() {
        ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
        let (bmin, bmax) = (Vec3::new(-6.0, 0.09, -2.3), Vec3::new(6.0, 2.8, 2.3));
        let mut grid = Grid3D::new(48, 32, 32);
        grid.fit_to(bmin, bmax);
        for z in 0..grid.depth {
            for y in UNDERBODY_ROWS + 1..grid.height {
                for x in 0..grid.width {
                    let c = grid.cell_to_world(x, y, z);
                    if c.cmpge(Vec3::new(bmin.x, 0.33, bmin.z)).all() && c.cmple(bmax).all() {
                        let i = grid.index(x, y, z);
                        grid.solid[i] = true;
                    }
                }
            }
        }

        let mut sim = FluidSim::new(grid.width, grid.height, grid.depth);
        for _ in 0..240 {
            sim.step(&grid, 1.0 / 60.0);
        }
        let rolling = sim.aero;
        sim.rolling_road = false;
        for _ in 0..240 {
            sim.step(&grid, 1.0 / 60.0);
        }
        let still = sim.aero;

        assert!(rolling.underbody > 0.3, "rolling road underbody {rolling:?}");
        assert!(still.underbody > 0.05, "static floor underbody {still:?}");
        assert!(rolling.underbody > still.underbody);
        assert!(rolling.cd > 0.0 && rolling.cd.is_finite(), "{rolling:?}");
    }
}
