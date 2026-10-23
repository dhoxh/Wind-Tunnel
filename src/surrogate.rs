//! Aerodynamic surrogate: a small neural network trained online from the
//! solver's own measurements, plus a plain-text data log.
//!
//! While the tunnel runs, the measured drag / lift / underbody flow
//! ([`crate::fluid::Aero`]) are averaged over a window once the flow has
//! settled after any change of conditions (wind speed, ride height, heading,
//! turbulence, viscosity, rolling road). Each window becomes one sample:
//!
//! ```text
//! conditions -> (Cd, Cl, underbody)
//! ```
//!
//! A tiny MLP (pure Rust, no extra crates) learns that mapping a few
//! minibatches per frame. Every sample is appended to
//! `logs/aero_<UTC timestamp>.txt` along with the network's prediction for it,
//! made *before* training on it — so the file is both the training set and an
//! honest out-of-sample learning curve. The weights are written alongside
//! (`..._weights.txt`). The surrogate is per-geometry: importing a different
//! model starts a fresh network and a new section in the log.
//!
//! The network learns *this solver*, not real-world aerodynamics.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use bevy::prelude::*;

use crate::fluid::FluidSim;
use crate::geometry::ObstacleInfo;
use crate::grid::{Grid3D, INFLOW_GAIN, UNDERBODY_ROWS};
use crate::Config;

/// Freestream distance (in domain lengths) to let the flow settle after a
/// change before sampling.
const SETTLE_FLOWS: f32 = 1.5;
/// Freestream distance (in domain lengths) each sample averages over.
const WINDOW_FLOWS: f32 = 0.5;
/// Minimum solver steps per sample window.
const MIN_WINDOW_STEPS: u32 = 30;
/// Write the weights file every this many samples.
const WEIGHTS_EVERY: usize = 10;

const INPUTS: usize = 7;
const HIDDEN: usize = 16;
const OUTPUTS: usize = 3;
const OUTPUT_NAMES: [&str; OUTPUTS] = ["cd", "cl", "underbody"];

/// Adam minibatch steps per frame and their batch size.
const STEPS_PER_FRAME: usize = 16;
const BATCH: usize = 16;
const LEARNING_RATE: f32 = 3e-3;

/// The conditions a sample was measured under.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Conditions {
    speed: f32,
    ride_mm: f32,
    yaw_deg: f32,
    turbulence: f32,
    viscosity: f32,
    rolling_road: bool,
}

impl Conditions {
    fn current(sim: &FluidSim, config: &Config) -> Self {
        Self {
            speed: sim.wind_speed,
            ride_mm: config.ride_height_mm,
            yaw_deg: config.model_yaw_deg,
            turbulence: sim.turbulence,
            viscosity: sim.viscosity,
            rolling_road: sim.rolling_road,
        }
    }

    /// Network input, each feature scaled to roughly [-1, 1].
    fn features(&self) -> [f32; INPUTS] {
        let yaw = self.yaw_deg.to_radians();
        [
            self.speed / 103.0,
            (self.ride_mm - 20.0) / 130.0,
            yaw.sin(),
            yaw.cos(),
            self.turbulence / 5.0,
            self.viscosity / 5.0,
            if self.rolling_road { 1.0 } else { 0.0 },
        ]
    }
}

#[derive(Clone, Copy)]
struct Sample {
    x: [f32; INPUTS],
    y: [f32; OUTPUTS],
}

/// Fully-connected layer with Adam state.
struct Layer {
    inp: usize,
    out: usize,
    w: Vec<f32>,
    b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Layer {
    fn new(inp: usize, out: usize, rng: &mut u64) -> Self {
        // Xavier-uniform init.
        let lim = (6.0 / (inp + out) as f32).sqrt();
        let w = (0..inp * out).map(|_| (uniform(rng) * 2.0 - 1.0) * lim).collect();
        let z = || vec![0.0; inp * out];
        Self {
            inp,
            out,
            w,
            b: vec![0.0; out],
            gw: z(),
            gb: vec![0.0; out],
            mw: z(),
            vw: z(),
            mb: vec![0.0; out],
            vb: vec![0.0; out],
        }
    }

    fn forward(&self, a: &[f32], z: &mut Vec<f32>) {
        z.clear();
        for o in 0..self.out {
            let row = &self.w[o * self.inp..(o + 1) * self.inp];
            z.push(self.b[o] + row.iter().zip(a).map(|(w, a)| w * a).sum::<f32>());
        }
    }
}

/// `INPUTS -> HIDDEN -> HIDDEN -> OUTPUTS` MLP, tanh hidden units, linear
/// output, trained with Adam on mean-squared error of standardized targets.
struct Mlp {
    layers: Vec<Layer>,
    t: i32,
}

impl Mlp {
    fn new(seed: u64) -> Self {
        let mut rng = seed | 1;
        let sizes = [INPUTS, HIDDEN, HIDDEN, OUTPUTS];
        let layers = sizes.windows(2).map(|s| Layer::new(s[0], s[1], &mut rng)).collect();
        Self { layers, t: 0 }
    }

    /// Activations of every layer (index 0 is the input).
    fn activations(&self, x: &[f32]) -> Vec<Vec<f32>> {
        let mut acts = vec![x.to_vec()];
        let last = self.layers.len() - 1;
        for (l, layer) in self.layers.iter().enumerate() {
            let mut z = Vec::with_capacity(layer.out);
            layer.forward(&acts[l], &mut z);
            if l < last {
                z.iter_mut().for_each(|v| *v = v.tanh());
            }
            acts.push(z);
        }
        acts
    }

    fn predict(&self, x: &[f32]) -> [f32; OUTPUTS] {
        let out = self.activations(x).pop().unwrap_or_default();
        std::array::from_fn(|k| out.get(k).copied().unwrap_or(0.0))
    }

    /// One Adam step on a minibatch; returns its mean-squared error.
    fn train(&mut self, batch: &[([f32; INPUTS], [f32; OUTPUTS])]) -> f32 {
        for layer in &mut self.layers {
            layer.gw.iter_mut().for_each(|g| *g = 0.0);
            layer.gb.iter_mut().for_each(|g| *g = 0.0);
        }
        let mut loss = 0.0;
        let last = self.layers.len() - 1;
        for (x, y) in batch {
            let acts = self.activations(x);
            let mut delta: Vec<f32> = acts[last + 1].iter().zip(y).map(|(p, t)| p - t).collect();
            loss += delta.iter().map(|d| d * d).sum::<f32>() / OUTPUTS as f32;
            for l in (0..=last).rev() {
                let a = &acts[l];
                let layer = &mut self.layers[l];
                for o in 0..layer.out {
                    layer.gb[o] += delta[o];
                    for i in 0..layer.inp {
                        layer.gw[o * layer.inp + i] += delta[o] * a[i];
                    }
                }
                if l > 0 {
                    delta = (0..layer.inp)
                        .map(|i| {
                            let back: f32 = (0..layer.out).map(|o| layer.w[o * layer.inp + i] * delta[o]).sum();
                            back * (1.0 - a[i] * a[i])
                        })
                        .collect();
                }
            }
        }

        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let c1 = 1.0 - b1.powi(self.t);
        let c2 = 1.0 - b2.powi(self.t);
        let scale = 2.0 / (batch.len() * OUTPUTS) as f32;
        let adam = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for k in 0..p.len() {
                let g = g[k] * scale;
                m[k] = b1 * m[k] + (1.0 - b1) * g;
                v[k] = b2 * v[k] + (1.0 - b2) * g * g;
                p[k] -= LEARNING_RATE * (m[k] / c1) / ((v[k] / c2).sqrt() + eps);
            }
        };
        for layer in &mut self.layers {
            adam(&mut layer.w, &layer.gw, &mut layer.mw, &mut layer.vw);
            adam(&mut layer.b, &layer.gb, &mut layer.mb, &mut layer.vb);
        }
        loss / batch.len() as f32
    }
}

/// Sampler + network + log, as one resource.
#[derive(Resource)]
pub struct Surrogate {
    /// Collect samples, train, and write the log.
    pub enabled: bool,
    /// After each sample, move to new random conditions (wind speed and ride
    /// height) so the network sees a spread of data.
    pub sweep: bool,

    net: Mlp,
    data: Vec<Sample>,
    /// Target standardization (recomputed as samples arrive).
    mean: [f32; OUTPUTS],
    std: [f32; OUTPUTS],
    /// Smoothed training loss (standardized units).
    pub loss: f32,
    /// Latest sample's measurement and the prediction made for it.
    pub last: Option<([f32; OUTPUTS], [f32; OUTPUTS])>,

    // Sampling state.
    obstacle: u32,
    epoch: u64,
    revision: u64,
    cond: Option<Conditions>,
    /// Freestream distance travelled (cells) since the last change.
    travel: f32,
    window_travel: f32,
    acc: [f64; OUTPUTS],
    acc_n: u32,
    rng: u64,

    // Output files.
    stamp: String,
    log: Option<BufWriter<File>>,
    header_pending: bool,
    pub log_path: Option<PathBuf>,
}

impl Default for Surrogate {
    fn default() -> Self {
        Self {
            enabled: true,
            sweep: false,
            net: Mlp::new(0x5EED_A1B2_C3D4_E5F6),
            data: Vec::new(),
            mean: [0.0; OUTPUTS],
            std: [1.0; OUTPUTS],
            loss: 0.0,
            last: None,
            obstacle: 0,
            epoch: u64::MAX,
            revision: 0,
            cond: None,
            travel: 0.0,
            window_travel: 0.0,
            acc: [0.0; OUTPUTS],
            acc_n: 0,
            rng: 0x2545_F491_4F6C_DD1D,
            stamp: utc_stamp(),
            log: None,
            header_pending: true,
            log_path: None,
        }
    }
}

impl Surrogate {
    pub fn samples(&self) -> usize {
        self.data.len()
    }

    /// Network prediction `(cd, cl, underbody)` for the current conditions.
    pub fn predict_now(&self, sim: &FluidSim, config: &Config) -> Option<[f32; OUTPUTS]> {
        (!self.data.is_empty()).then(|| self.predict(&Conditions::current(sim, config).features()))
    }

    fn predict(&self, x: &[f32; INPUTS]) -> [f32; OUTPUTS] {
        let z = self.net.predict(x);
        std::array::from_fn(|k| z[k] * self.std[k] + self.mean[k])
    }

    fn restart_window(&mut self) {
        self.travel = 0.0;
        self.window_travel = 0.0;
        self.acc = [0.0; OUTPUTS];
        self.acc_n = 0;
    }

    /// A different obstacle: new network, new dataset, new log section.
    fn new_geometry(&mut self, id: u32) {
        if !self.data.is_empty() {
            self.write_weights();
        }
        self.obstacle = id;
        self.net = Mlp::new(0x5EED_A1B2_C3D4_E5F6 ^ id as u64);
        self.data.clear();
        self.mean = [0.0; OUTPUTS];
        self.std = [1.0; OUTPUTS];
        self.loss = 0.0;
        self.last = None;
        self.cond = None;
        self.header_pending = true;
        self.restart_window();
    }

    fn add_sample(&mut self, sample: Sample) {
        self.data.push(sample);
        let n = self.data.len() as f32;
        for k in 0..OUTPUTS {
            let mean = self.data.iter().map(|s| s.y[k]).sum::<f32>() / n;
            let var = self.data.iter().map(|s| (s.y[k] - mean).powi(2)).sum::<f32>() / n;
            self.mean[k] = mean;
            // Floor the scale so a handful of near-identical samples can't
            // blow the standardized targets up.
            self.std[k] = var.sqrt().max(0.05);
        }
    }

    fn rand(&mut self) -> f32 {
        uniform(&mut self.rng)
    }

    fn open_log(&mut self) -> Option<&mut BufWriter<File>> {
        if self.log.is_none() {
            let path = PathBuf::from("logs").join(format!("aero_{}.txt", self.stamp));
            let file = fs::create_dir_all("logs").and_then(|_| File::create(&path));
            match file {
                Ok(f) => {
                    let mut w = BufWriter::new(f);
                    let _ = writeln!(w, "# RustFlow aero log, started {} UTC", pretty_stamp(&self.stamp));
                    let _ = writeln!(
                        w,
                        "# One row per settled sample. pred_* are the surrogate network's predictions,\n\
                         # made before it trained on that row. Coefficients use frontal area; cl < 0 is\n\
                         # downforce; underbody = mean air speed under the body / freestream.\n\
                         # These numbers describe this solver, not real-world aerodynamics."
                    );
                    info!("Aero log: {}", path.display());
                    self.log_path = Some(path);
                    self.log = Some(w);
                }
                Err(e) => {
                    error!("Could not create aero log: {e}");
                    self.enabled = false;
                }
            }
        }
        self.log.as_mut()
    }

    fn write_header(&mut self, name: &str, grid: &Grid3D) {
        // Mean open rows between the ground and the body, over the columns
        // that have body above them.
        let (mut gap, mut cols) = (0usize, 0usize);
        for z in 0..grid.depth {
            for x in 0..grid.width {
                if let Some(y) = (1..grid.height).find(|&y| grid.solid[grid.index(x, y, z)]) {
                    gap += y - 1;
                    cols += 1;
                }
            }
        }
        let gap = if cols > 0 { gap as f32 / cols as f32 } else { 0.0 };
        let (w, h, d, cell) = (grid.width, grid.height, grid.depth, grid.cell);
        let Some(log) = self.open_log() else {
            return;
        };
        let _ = writeln!(
            log,
            "#\n# geometry: {name}\n# grid {w}x{h}x{d}, cell {:.3} x {:.3} (w x h), \
             underbody gap {gap:.1} rows (>= {UNDERBODY_ROWS} kept open)\n\
             # {:>8} {:>8} {:>7} {:>7} {:>5} {:>5} {:>4} {:>8} {:>8} {:>9} {:>8} {:>8} {:>9} {:>10}",
            cell.x,
            cell.y,
            "time_s",
            "speed_ms",
            "ride_mm",
            "yaw_deg",
            "turb",
            "visc",
            "road",
            "cd",
            "cl",
            "underbody",
            "pred_cd",
            "pred_cl",
            "pred_ub",
            "train_loss",
        );
        let _ = log.flush();
    }

    fn write_row(&mut self, t: f32, c: Conditions, y: [f32; OUTPUTS], pred: [f32; OUTPUTS]) {
        let loss = self.loss;
        let Some(log) = self.open_log() else {
            return;
        };
        let _ = writeln!(
            log,
            "  {t:>8.1} {:>8.2} {:>7.1} {:>7.1} {:>5.2} {:>5.2} {:>4} {:>8.4} {:>8.4} {:>9.4} {:>8.4} {:>8.4} {:>9.4} {loss:>10.5}",
            c.speed,
            c.ride_mm,
            c.yaw_deg,
            c.turbulence,
            c.viscosity,
            c.rolling_road as u8,
            y[0],
            y[1],
            y[2],
            pred[0],
            pred[1],
            pred[2],
        );
        let _ = log.flush();
    }

    /// Dump the network (architecture, scaling, weights) as plain text.
    fn write_weights(&mut self) {
        let path = PathBuf::from("logs").join(format!("aero_{}_weights.txt", self.stamp));
        let mut out = String::new();
        out += &format!(
            "# RustFlow aero surrogate: MLP {INPUTS}-{HIDDEN}-{HIDDEN}-{OUTPUTS}, tanh hidden, linear output\n\
             # samples {}, adam steps {}, train loss {:.5}\n\
             # inputs: speed_ms/103, (ride_mm-20)/130, sin(yaw), cos(yaw), turbulence/5, viscosity/5, rolling_road\n\
             # outputs: {:?}, de-standardized as y = out * std + mean\n\
             mean {:?}\nstd {:?}\n",
            self.data.len(),
            self.net.t,
            self.loss,
            OUTPUT_NAMES,
            self.mean,
            self.std,
        );
        for (l, layer) in self.net.layers.iter().enumerate() {
            out += &format!("\nlayer {l} weights {}x{} (row = output unit)\n", layer.out, layer.inp);
            for row in layer.w.chunks(layer.inp) {
                let cells: Vec<String> = row.iter().map(|v| format!("{v:>9.5}")).collect();
                out += &format!("{}\n", cells.join(" "));
            }
            let bias: Vec<String> = layer.b.iter().map(|v| format!("{v:>9.5}")).collect();
            out += &format!("layer {l} bias\n{}\n", bias.join(" "));
        }
        if let Err(e) = fs::create_dir_all("logs").and_then(|_| fs::write(&path, out)) {
            error!("Could not write surrogate weights: {e}");
        }
    }
}

/// After each solver step: track condition changes, average the settled flow
/// over a window, and turn each window into a logged training sample.
pub fn collect_samples(
    mut s: ResMut<Surrogate>,
    mut sim: ResMut<FluidSim>,
    mut config: ResMut<Config>,
    grid: Res<Grid3D>,
    obstacle: Res<ObstacleInfo>,
    time: Res<Time>,
) {
    if obstacle.id != s.obstacle {
        s.new_geometry(obstacle.id);
    }
    if sim.epoch != s.epoch {
        s.epoch = sim.epoch;
        s.restart_window();
    }
    if sim.revision == s.revision {
        return; // no new solver step this frame
    }
    s.revision = sim.revision;
    if !s.enabled || !grid.has_obstacle() {
        return;
    }

    let cond = Conditions::current(&sim, &config);
    if s.cond != Some(cond) {
        s.cond = Some(cond);
        s.restart_window();
        return;
    }

    // Distance the freestream moved this step, in cells.
    let dist = sim.wind_speed * INFLOW_GAIN * sim.last_dt;
    let length = grid.width as f32;
    s.travel += dist;
    if s.travel < SETTLE_FLOWS * length {
        return;
    }
    let a = sim.aero;
    for (acc, v) in s.acc.iter_mut().zip([a.cd, a.cl, a.underbody]) {
        *acc += v as f64;
    }
    s.acc_n += 1;
    s.window_travel += dist;
    if s.window_travel < WINDOW_FLOWS * length || s.acc_n < MIN_WINDOW_STEPS {
        return;
    }

    let n = s.acc_n as f64;
    let y: [f32; OUTPUTS] = std::array::from_fn(|k| (s.acc[k] / n) as f32);
    s.window_travel = 0.0;
    s.acc = [0.0; OUTPUTS];
    s.acc_n = 0;
    if !y.iter().all(|v| v.is_finite()) {
        return;
    }

    let x = cond.features();
    let pred = s.predict(&x);
    if s.header_pending {
        s.header_pending = false;
        s.write_header(&obstacle.name, &grid);
    }
    s.add_sample(Sample { x, y });
    s.last = Some((y, pred));
    s.write_row(time.elapsed_secs(), cond, y, pred);
    if s.data.len().is_multiple_of(WEIGHTS_EVERY) {
        s.write_weights();
    }

    if s.sweep {
        sim.wind_speed = 10.0 + s.rand() * 90.0;
        config.ride_height_mm = 20.0 + s.rand() * 130.0;
    }
}

/// A few Adam minibatches per frame on the collected samples.
pub fn train_surrogate(mut s: ResMut<Surrogate>) {
    if !s.enabled || s.data.is_empty() {
        return;
    }
    let s = &mut *s;
    let mut batch = Vec::with_capacity(BATCH);
    for _ in 0..STEPS_PER_FRAME {
        batch.clear();
        for _ in 0..BATCH {
            let k = ((uniform(&mut s.rng) * s.data.len() as f32) as usize).min(s.data.len() - 1);
            let smp = s.data[k];
            let y = std::array::from_fn(|o| (smp.y[o] - s.mean[o]) / s.std[o]);
            batch.push((smp.x, y));
        }
        let loss = s.net.train(&batch);
        s.loss = if s.net.t <= 1 { loss } else { 0.98 * s.loss + 0.02 * loss };
    }
}

/// Uniform float in [0, 1) from a xorshift64 state.
fn uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng >> 40) as f32 / (1u64 << 24) as f32
}

/// Current UTC time as `YYYYMMDD_HHMMSS`, without a date/time crate.
fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}_{:02}{:02}{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// `YYYYMMDD_HHMMSS` -> `YYYY-MM-DD HH:MM:SS`.
fn pretty_stamp(s: &str) -> String {
    if s.len() != 15 {
        return s.to_string();
    }
    format!("{}-{}-{} {}:{}:{}", &s[0..4], &s[4..6], &s[6..8], &s[9..11], &s[11..13], &s[13..15])
}
