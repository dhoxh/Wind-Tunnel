use bevy::prelude::*;

pub const GRID_WIDTH: usize = 48;
pub const GRID_HEIGHT: usize = 32;
pub const GRID_DEPTH: usize = 32;
/// Default (initial) cell size in world units, before the grid is fitted to an
/// object. Once an obstacle exists the grid shrinks to wrap it, so the working
/// cell size is usually much smaller (and stored in `Grid3D::cell`).
pub const CELL_SIZE: f32 = 0.6;

/// Inflow speed in cells/second per (m/s) of wind. Kept independent of the
/// (now dynamic) cell size so the solver's CFL behavior is stable regardless of
/// how tightly the grid is wrapped around the car.
pub const INFLOW_GAIN: f32 = 1.667;

/// Nominal full height (mm) that ride height is expressed against, so "40 mm"
/// reads like real ground clearance relative to the object's own height.
pub const REF_HEIGHT_MM: f32 = 1200.0;

/// Fluid rows directly above the ground that voxelization always keeps open,
/// so the underbody gap is resolved by at least this many cells. Row 0 itself
/// is the ground layer (below `y = 0`), so rows `1..=UNDERBODY_ROWS` are clear.
pub const UNDERBODY_ROWS: usize = 2;

/// Adaptive occupancy + scalar density grid for the wind tunnel domain.
///
/// The grid's world placement (`origin`) and resolution (`cell`) are *fitted*
/// around whatever obstacle is present (see [`Grid3D::fit_to`]) so the fixed
/// cell budget concentrates detail on the car and no work is spent simulating
/// empty tunnel far away.
///
/// Cells may be shorter than they are wide (`cell.y <= cell.x == cell.z`):
/// cars are long and low, so the vertical axis is refined to resolve the
/// underbody gap without paying for the same resolution along the wake.
///
/// Row `y = 0` is the ground layer: it sits just below the floor (`y = 0` in
/// world space) and the solver drives it as a rolling road / solid wall.
#[derive(Resource)]
pub struct Grid3D {
    pub width: usize,
    pub height: usize,
    pub depth: usize,

    /// World size of one cell per axis (`x == z`; `y` may be finer).
    pub cell: Vec3,
    /// World position of cell (0,0,0)'s center.
    pub origin: Vec3,

    /// Smoke / dye density used for the optional density visualization.
    pub density: Vec<f32>,
    /// Marks cells occupied by an obstacle (the seeded cube or an imported model).
    pub solid: Vec<bool>,
}

impl Grid3D {
    pub fn new(width: usize, height: usize, depth: usize) -> Self {
        let size = width * height * depth;
        let mut g = Self {
            width,
            height,
            depth,
            cell: Vec3::splat(CELL_SIZE),
            origin: Vec3::ZERO,
            density: vec![0.0; size],
            solid: vec![false; size],
        };
        g.origin = g.default_origin();
        g
    }

    fn default_origin(&self) -> Vec3 {
        Vec3::new(
            -(self.width as f32 * self.cell.x) / 2.0,
            -self.cell.y * 0.5,
            -(self.depth as f32 * self.cell.z) / 2.0,
        )
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        z * self.width * self.height + y * self.width + x
    }

    /// Vertical refinement: how many rows fit in one horizontal cell width.
    /// Velocities are stored in horizontal cells/s, so the solver scales every
    /// y-derivative by this.
    #[inline]
    pub fn ky(&self) -> f32 {
        self.cell.x / self.cell.y
    }

    /// World-space position of cell (0,0,0)'s center.
    pub fn world_origin(&self) -> Vec3 {
        self.origin
    }

    /// Center of the given cell in world-space.
    pub fn cell_to_world(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin + Vec3::new(x as f32, y as f32, z as f32) * self.cell
    }

    /// World-space size of the whole domain.
    pub fn world_size(&self) -> Vec3 {
        Vec3::new(self.width as f32, self.height as f32, self.depth as f32) * self.cell
    }

    /// World-space AABB of the fluid region (excludes the ground layer).
    pub fn world_bounds(&self) -> (Vec3, Vec3) {
        let min = self.origin - 0.5 * self.cell;
        let max = min + self.world_size();
        (Vec3::new(min.x, min.y + self.cell.y, min.z), max)
    }

    /// Continuous grid coordinates (in cell units) for a world position.
    pub fn world_to_grid(&self, p: Vec3) -> Vec3 {
        (p - self.origin) / self.cell
    }

    /// True if the (rounded) world position lands inside a solid cell.
    pub fn is_solid_world(&self, p: Vec3) -> bool {
        let g = self.world_to_grid(p);
        let (x, y, z) = (g.x.round(), g.y.round(), g.z.round());
        if x < 0.0 || y < 0.0 || z < 0.0 {
            return false;
        }
        let (x, y, z) = (x as usize, y as usize, z as usize);
        if x >= self.width || y >= self.height || z >= self.depth {
            return false;
        }
        self.solid[self.index(x, y, z)]
    }

    /// Any obstacle present?
    pub fn has_obstacle(&self) -> bool {
        self.solid.iter().any(|s| *s)
    }

    /// Fit the grid tightly around an obstacle's world-space AABB, with room
    /// upstream, a wake downstream, and the floor anchored at `y = 0`.
    ///
    /// The vertical cell size is tied to the object's height (≈
    /// `TARGET_H_CELLS` rows tall) so the underbody gap and ground effect are
    /// resolved; the horizontal cell is as fine as the X/Z cell counts allow
    /// but never more than `MAX_REFINE` times coarser than the vertical one.
    /// Total cells are capped for performance, and the solid/density buffers
    /// are reallocated to the new size.
    pub fn fit_to(&mut self, bmin: Vec3, bmax: Vec3) {
        const TARGET_H_CELLS: f32 = 22.0;
        const MAX_CELLS: usize = 150_000;
        const MAX_REFINE: f32 = 3.0;

        let size = (bmax - bmin).max(Vec3::splat(0.1));
        let up = size.x * 0.5;
        let down = size.x * 1.4;
        let side = size.z * 0.6;
        let top = size.y * 0.7;

        let r0 = Vec3::new(bmin.x - up, 0.0, bmin.z - side);
        let r1 = Vec3::new(bmax.x + down, bmax.y + top, bmax.z + side);
        let ext = (r1 - r0).max(Vec3::splat(0.2));

        // `h` includes the ground layer row below the floor.
        let dims = |hx: f32, hy: f32| {
            let w = ((ext.x / hx).ceil() as usize).clamp(16, 112);
            let h = ((ext.y / hy).ceil() as usize + 1).clamp(16, 48);
            let d = ((ext.z / hx).ceil() as usize).clamp(16, 72);
            (w, h, d)
        };

        let mut hx = (size.y / TARGET_H_CELLS).max(ext.x / 112.0).max(ext.z / 72.0);
        let mut hy = (size.y / TARGET_H_CELLS).max(hx / MAX_REFINE).max(ext.y / 47.0);
        let (mut w, mut h, mut d) = dims(hx, hy);
        while w * h * d > MAX_CELLS {
            hx *= 1.08;
            hy *= 1.08;
            (w, h, d) = dims(hx, hy);
        }

        // Cells that exactly cover the region within the chosen counts.
        let hx = (ext.x / w as f32).max(ext.z / d as f32);
        let hy = ext.y / (h - 1) as f32;

        self.width = w;
        self.height = h;
        self.depth = d;
        self.cell = Vec3::new(hx, hy, hx);

        let cov = Vec3::new(w as f32, 0.0, d as f32) * hx;
        let sx = r0.x - (cov.x - ext.x) * 0.5;
        let sz = r0.z - (cov.z - ext.z) * 0.5;
        self.origin = Vec3::new(sx + 0.5 * hx, -0.5 * hy, sz + 0.5 * hx);

        let n = w * h * d;
        self.solid = vec![false; n];
        self.density = vec![0.0; n];
    }

    /// Fill the enclosed interior of surface-voxelized shells: any non-solid
    /// cell the open tunnel can't reach (flood fill from the domain faces) is
    /// marked solid, so the solver and force integration see a solid body
    /// rather than a hollow skin with trapped air inside.
    pub fn fill_interior(&mut self) {
        let (w, h, d) = (self.width, self.height, self.depth);
        let mut reached = vec![false; self.solid.len()];
        let mut stack = Vec::new();
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let face = x == 0 || y == 0 || z == 0 || x == w - 1 || y == h - 1 || z == d - 1;
                    let i = self.index(x, y, z);
                    if face && !self.solid[i] {
                        reached[i] = true;
                        stack.push((x, y, z));
                    }
                }
            }
        }
        while let Some((x, y, z)) = stack.pop() {
            let mut visit = |nx: usize, ny: usize, nz: usize| {
                let j = self.index(nx, ny, nz);
                if !reached[j] && !self.solid[j] {
                    reached[j] = true;
                    stack.push((nx, ny, nz));
                }
            };
            if x > 0 {
                visit(x - 1, y, z);
            }
            if x + 1 < w {
                visit(x + 1, y, z);
            }
            if y > 0 {
                visit(x, y - 1, z);
            }
            if y + 1 < h {
                visit(x, y + 1, z);
            }
            if z > 0 {
                visit(x, y, z - 1);
            }
            if z + 1 < d {
                visit(x, y, z + 1);
            }
        }
        for (s, r) in self.solid.iter_mut().zip(&reached) {
            *s = *s || !*r;
        }
    }

    /// Reset to the default placement (used when no obstacle is present).
    pub fn reset_placement(&mut self) {
        self.cell = Vec3::splat(CELL_SIZE);
        self.origin = self.default_origin();
    }

    /// Clears any imported / seeded obstacle so a new model can be loaded.
    pub fn clear_solids(&mut self) {
        for s in self.solid.iter_mut() {
            *s = false;
        }
        for d in self.density.iter_mut() {
            *d = 0.0;
        }
    }
}
