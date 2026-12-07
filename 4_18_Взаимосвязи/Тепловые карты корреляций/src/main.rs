use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::sync::Arc;

use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use minifb::{Key, Window, WindowOptions};
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;

macro_rules! ensure_valid_matrix {
    ($matrix:expr, $names:expr) => {
        if $matrix.nrows() != $names.len() || $matrix.ncols() != $names.len() {
            return Err("Размерность корреляционной матрицы не совпадает с числом столбцов".into());
        }
    };
}

macro_rules! draw_centered_label {
    ($area:expr, $text:expr, $x:expr, $y:expr, $size:expr) => {{
        let style = TextStyle::from(("sans-serif", $size).into_font())
            .color(&BLACK)
            .pos(plotters::style::text_anchor::Pos::new(
                plotters::style::text_anchor::HPos::Center,
                plotters::style::text_anchor::VPos::Center,
            ));
        $area.draw_text($text, &style, ($x, $y))?;
    }};
}

#[derive(Debug, Clone)]
pub struct WatchDataset {
    pub weekdays: Vec<String>,
    pub feature_names: Vec<String>,
    pub numeric_data: Array2<f64>,
}

#[derive(Debug, Clone)]
pub struct CorrelationResult {
    pub labels: Vec<String>,
    pub matrix: Array2<f64>,
}

pub trait DataLoader {
    fn load(&self, path: &str) -> Result<WatchDataset, Box<dyn Error>>;
}

pub trait CorrelationEngine: Send + Sync {
    fn compute(&self, dataset: &WatchDataset) -> Result<CorrelationResult, Box<dyn Error>>;
}

pub trait HeatmapVisualizer {
    fn render_and_show(&self, result: &CorrelationResult) -> Result<(), Box<dyn Error>>;
}

pub type DynLoader = Box<dyn DataLoader>;
pub type DynEngine = Arc<dyn CorrelationEngine>;
pub type DynVisualizer = Box<dyn HeatmapVisualizer>;
pub type AppResult<T> = Result<T, Box<dyn Error>>;

pub struct CsvWatchLoader {
    ignored_column: String,
}

impl CsvWatchLoader {
    pub fn new(ignored_column: &str) -> Self {
        Self {
            ignored_column: ignored_column.to_string(),
        }
    }
}

impl DataLoader for CsvWatchLoader {
    fn load(&self, path: &str) -> AppResult<WatchDataset> {
        let file = File::open(path)?;
        let mut reader = ReaderBuilder::new().has_headers(true).from_reader(file);

        let headers = reader.headers()?.clone();
        let mut weekday_idx = None;
        let mut numeric_indices = Vec::new();
        let mut feature_names = Vec::new();

        for (idx, header) in headers.iter().enumerate() {
            if header.trim().eq_ignore_ascii_case(&self.ignored_column) {
                weekday_idx = Some(idx);
            } else {
                numeric_indices.push(idx);
                feature_names.push(header.trim().to_string());
            }
        }

        let mut weekdays = Vec::new();
        let mut rows_flat = Vec::new();
        let mut row_count = 0;

        for result in reader.records() {
            let record = result?;
            if let Some(w_idx) = weekday_idx {
                weekdays.push(record.get(w_idx).unwrap_or("").to_string());
            }

            for &n_idx in &numeric_indices {
                let val: f64 = record
                    .get(n_idx)
                    .ok_or("Отсутствует значение")?
                    .trim()
                    .parse()?;
                rows_flat.push(val);
            }
            row_count += 1;
        }

        let col_count = feature_names.len();
        let numeric_data = Array2::from_shape_vec((row_count, col_count), rows_flat)?;

        Ok(WatchDataset {
            weekdays,
            feature_names,
            numeric_data,
        })
    }
}

pub struct MlParallelCorrelationEngine;

impl MlParallelCorrelationEngine {
    fn standardize(col: &Array1<f64>) -> Array1<f64> {
        let mean = col.mean().unwrap_or(0.0);
        let std = col.std(0.0);
        if std.abs() < f64::EPSILON {
            Array1::zeros(col.len())
        } else {
            (col - mean) / std
        }
    }

    fn fit_pair_correlation(x_std: &Array1<f64>, y_std: &Array1<f64>) -> f64 {
        let n = x_std.len();
        let records = match x_std.clone().into_shape((n, 1)) {
            Ok(r) => r,
            Err(_) => return 0.0,
        };
        let dataset = Dataset::new(records, y_std.clone());

        match LinearRegression::default().with_intercept(false).fit(&dataset) {
            Ok(model) => model.params()[0].clamp(-1.0, 1.0),
            Err(_) => 0.0,
        }
    }
}

impl CorrelationEngine for MlParallelCorrelationEngine {
    fn compute(&self, dataset: &WatchDataset) -> AppResult<CorrelationResult> {
        let k = dataset.feature_names.len();

        let standardized_cols: Vec<Array1<f64>> = (0..k)
            .into_par_iter()
            .map(|j| {
                let col = dataset.numeric_data.column(j).to_owned();
                Self::standardize(&col)
            })
            .collect();

        let pairs: Vec<(usize, usize)> = (0..k)
            .flat_map(|i| (i..k).map(move |j| (i, j)))
            .collect();

        let computed_pairs: HashMap<(usize, usize), f64> = pairs
            .into_par_iter()
            .map(|(i, j)| {
                let r = if i == j {
                    1.0
                } else {
                    Self::fit_pair_correlation(&standardized_cols[i], &standardized_cols[j])
                };
                ((i, j), r)
            })
            .collect();

        let mut matrix = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in i..k {
                let val = *computed_pairs.get(&(i, j)).unwrap_or(&0.0);
                matrix[[i, j]] = val;
                matrix[[j, i]] = val;
            }
        }

        ensure_valid_matrix!(matrix, dataset.feature_names);

        Ok(CorrelationResult {
            labels: dataset.feature_names.clone(),
            matrix,
        })
    }
}

pub struct CoolwarmPlotterVisualizer {
    title: String,
    width: u32,
    height: u32,
}

impl CoolwarmPlotterVisualizer {
    pub fn new(title: &str, width: u32, height: u32) -> Self {
        Self {
            title: title.to_string(),
            width,
            height,
        }
    }

    fn value_to_coolwarm_rgb(val: f64) -> RGBColor {
        let t = (val.clamp(-1.0, 1.0) + 1.0) * 0.5;
        let stops: [(f64, [f64; 3]); 9] = [
            (0.000, [59.0, 76.0, 192.0]),
            (0.125, [98.0, 130.0, 234.0]),
            (0.250, [141.0, 176.0, 254.0]),
            (0.375, [184.0, 208.0, 249.0]),
            (0.500, [221.0, 221.0, 221.0]),
            (0.625, [245.0, 196.0, 173.0]),
            (0.750, [244.0, 154.0, 123.0]),
            (0.875, [222.0, 96.0, 77.0]),
            (1.000, [180.0, 4.0, 38.0]),
        ];

        for window in stops.windows(2) {
            let (t0, c0) = window[0];
            let (t1, c1) = window[1];
            if t >= t0 && t <= t1 {
                let u = (t - t0) / (t1 - t0);
                let r = (c0[0] + u * (c1[0] - c0[0])).round() as u8;
                let g = (c0[1] + u * (c1[1] - c0[1])).round() as u8;
                let b = (c0[2] + u * (c1[2] - c0[2])).round() as u8;
                return RGBColor(r, g, b);
            }
        }
        RGBColor(180, 4, 38)
    }
}

impl HeatmapVisualizer for CoolwarmPlotterVisualizer {
    fn render_and_show(&self, result: &CorrelationResult) -> AppResult<()> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut buffer = vec![255u8; w * h * 3];

        {
            let root = BitMapBackend::with_buffer(&mut buffer, (self.width, self.height))
                .into_drawing_area();
            root.fill(&WHITE)?;

            let n = result.labels.len();
            let margin_left = 140i32;
            let margin_right = 130i32;
            let margin_top = 60i32;
            let margin_bottom = 110i32;

            let grid_w = (self.width as i32 - margin_left - margin_right).max(100);
            let grid_h = (self.height as i32 - margin_top - margin_bottom).max(100);
            let cell_w = grid_w as f64 / n as f64;
            let cell_h = grid_h as f64 / n as f64;

            draw_centered_label!(
                root,
                &self.title,
                margin_left + grid_w / 2,
                margin_top / 2,
                22
            );

            for row in 0..n {
                for col in 0..n {
                    let val = result.matrix[[row, col]];
                    let color = Self::value_to_coolwarm_rgb(val);

                    let x0 = margin_left + (col as f64 * cell_w).round() as i32;
                    let y0 = margin_top + (row as f64 * cell_h).round() as i32;
                    let x1 = margin_left + ((col + 1) as f64 * cell_w).round() as i32;
                    let y1 = margin_top + ((row + 1) as f64 * cell_h).round() as i32;

                    root.draw(&Rectangle::new([(x0, y0), (x1, y1)], color.filled()))?;
                }
            }

            root.draw(&Rectangle::new(
                [
                    (margin_left, margin_top),
                    (margin_left + grid_w, margin_top + grid_h),
                ],
                BLACK.stroke_width(1),
            ))?;

            for i in 0..n {
                let tick_y = margin_top + ((i as f64 + 0.5) * cell_h).round() as i32;
                let tick_x = margin_left + ((i as f64 + 0.5) * cell_w).round() as i32;

                root.draw(&PathElement::new(
                    vec![(margin_left - 5, tick_y), (margin_left, tick_y)],
                    BLACK.stroke_width(1),
                ))?;
                let y_style = TextStyle::from(("sans-serif", 13).into_font())
                    .color(&BLACK)
                    .pos(plotters::style::text_anchor::Pos::new(
                        plotters::style::text_anchor::HPos::Right,
plotters::style::text_anchor::VPos::Center,
));
root.draw_text(&result.labels[i], &y_style, (margin_left - 10, tick_y))?;
root.draw(&PathElement::new(
vec![
(tick_x, margin_top + grid_h),
(tick_x, margin_top + grid_h + 5),
],
BLACK.stroke_width(1),
))?;
draw_centered_label!(
root,
&result.labels[i],
tick_x,
margin_top + grid_h + 22,
13
);
}
let cb_x0 = margin_left + grid_w + 25;
let cb_w = 22;
let steps = grid_h;
for step in 0..steps {
let frac = 1.0 - (step as f64 / (steps - 1).max(1) as f64);
let val = -1.0 + 2.0 * frac;
let color = Self::value_to_coolwarm_rgb(val);
let y = margin_top + step;
root.draw(&Rectangle::new(
[(cb_x0, y), (cb_x0 + cb_w, y + 1)],
color.filled(),
))?;
}
root.draw(&Rectangle::new(
[(cb_x0, margin_top), (cb_x0 + cb_w, margin_top + grid_h)],
BLACK.stroke_width(1),
))?;
let cb_ticks = [1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0];
for &t_val in &cb_ticks {
let frac = (1.0 - t_val) / 2.0;
let ty = margin_top + (frac * grid_h as f64).round() as i32;
root.draw(&PathElement::new(
vec![(cb_x0 + cb_w, ty), (cb_x0 + cb_w + 5, ty)],
BLACK.stroke_width(1),
))?;
let label = format!("{:.2}", t_val);
let cb_style = TextStyle::from(("sans-serif", 12).into_font())
.color(&BLACK)
.pos(plotters::style::text_anchor::Pos::new(
plotters::style::text_anchor::HPos::Left,
plotters::style::text_anchor::VPos::Center,
));
root.draw_text(&label, &cb_style, (cb_x0 + cb_w + 9, ty))?;
}
root.present()?;
}
let mut fb = Vec::with_capacity(w * h);
for chunk in buffer.chunks_exact(3) {
let pixel = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
fb.push(pixel);
}
let mut window = Window::new(&self.title, w, h, WindowOptions::default())?;
window.set_target_fps(30);
while window.is_open() && !window.is_key_down(Key::Escape) {
window.update_with_buffer(&fb, w, h)?;
}
Ok(())
}
}
pub struct WatchAnalyticsPipeline {
loader: DynLoader,
engine: DynEngine,
visualizer: DynVisualizer,
}
impl WatchAnalyticsPipeline {
pub fn new(loader: DynLoader, engine: DynEngine, visualizer: DynVisualizer) -> Self {
Self {
loader,
engine,
visualizer,
}
}
pub fn run(&self, csv_path: &str) -> AppResult<()> {
let dataset = self.loader.load(csv_path)?;
let corr_result = self.engine.compute(&dataset)?;
self.visualizer.render_and_show(&corr_result)?;
Ok(())
}
}
fn main() -> AppResult<()> {
let pipeline = WatchAnalyticsPipeline::new(
Box::new(CsvWatchLoader::new("weekday")),
Arc::new(MlParallelCorrelationEngine),
Box::new(CoolwarmPlotterVisualizer::new("Watch Data", 820, 680)),
);
pipeline.run("watch.csv")
}
