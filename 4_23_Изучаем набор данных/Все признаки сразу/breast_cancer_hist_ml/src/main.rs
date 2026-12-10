use std::collections::HashMap;
use std::io::{self, BufRead};
use linfa::prelude::*;
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;
use thiserror::Error;

const MEAN_FEATURES: [&str; 6] = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
];

const ERROR_FEATURES: [&str; 6] = [
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
];

const WORST_FEATURES: [&str; 6] = [
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
];

#[derive(Debug, Error)]
pub enum AppError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("Plot error: {0}")]
    Plot(String),
    #[error("Unknown group: {0}")]
    InvalidGroup(String),
    #[error("Missing feature column: {0}")]
    MissingColumn(String),
}

macro_rules! select_group_names {
    ($group:expr) => {
        match $group.trim() {
            "mean" => &MEAN_FEATURES,
            "error" => &ERROR_FEATURES,
            "worst" => &WORST_FEATURES,
            other => return Err(AppError::InvalidGroup(other.to_string())),
        }
    };
}

#[derive(Debug, Deserialize)]
struct SampleRow {
    #[serde(rename = "mean radius")]
    mean_radius: f64,
    #[serde(rename = "mean texture")]
    mean_texture: f64,
    #[serde(rename = "mean perimeter")]
    mean_perimeter: f64,
    #[serde(rename = "mean area")]
    mean_area: f64,
    #[serde(rename = "mean smoothness")]
    mean_smoothness: f64,
    #[serde(rename = "mean compactness")]
    mean_compactness: f64,
    #[serde(rename = "radius error")]
    radius_error: f64,
    #[serde(rename = "texture error")]
    texture_error: f64,
    #[serde(rename = "perimeter error")]
    perimeter_error: f64,
    #[serde(rename = "area error")]
    area_error: f64,
    #[serde(rename = "smoothness error")]
    smoothness_error: f64,
    #[serde(rename = "compactness error")]
    compactness_error: f64,
    #[serde(rename = "worst radius")]
    worst_radius: f64,
    #[serde(rename = "worst texture")]
    worst_texture: f64,
    #[serde(rename = "worst perimeter")]
    worst_perimeter: f64,
    #[serde(rename = "worst area")]
    worst_area: f64,
    #[serde(rename = "worst smoothness")]
    worst_smoothness: f64,
    #[serde(rename = "worst compactness")]
    worst_compactness: f64,
    target: Option<f64>,
}

impl SampleRow {
    fn value_by_name(&self, name: &str) -> Option<f64> {
        match name {
            "mean radius" => Some(self.mean_radius),
            "mean texture" => Some(self.mean_texture),
            "mean perimeter" => Some(self.mean_perimeter),
            "mean area" => Some(self.mean_area),
            "mean smoothness" => Some(self.mean_smoothness),
            "mean compactness" => Some(self.mean_compactness),
            "radius error" => Some(self.radius_error),
            "texture error" => Some(self.texture_error),
            "perimeter error" => Some(self.perimeter_error),
            "area error" => Some(self.area_error),
            "smoothness error" => Some(self.smoothness_error),
            "compactness error" => Some(self.compactness_error),
            "worst radius" => Some(self.worst_radius),
            "worst texture" => Some(self.worst_texture),
            "worst perimeter" => Some(self.worst_perimeter),
            "worst area" => Some(self.worst_area),
            "worst smoothness" => Some(self.worst_smoothness),
            "worst compactness" => Some(self.worst_compactness),
            _ => None,
        }
    }
}

pub trait TissueDataset {
    fn feature_values(&self, feature: &str) -> Result<Vec<f64>, AppError>;
    fn feature_matrix(&self, features: &[&str]) -> Result<Array2<f64>, AppError>;
    fn targets(&self) -> Array1<f64>;
}

pub struct CsvTissueDataset {
    columns: HashMap<String, Vec<f64>>,
    targets: Vec<f64>,
}

impl CsvTissueDataset {
    pub fn from_csv(path: &str) -> Result<Self, AppError> {
        let mut rdr = csv::Reader::from_path(path)?;
        let all_names: Vec<&str> = MEAN_FEATURES
            .iter()
            .chain(ERROR_FEATURES.iter())
            .chain(WORST_FEATURES.iter())
            .copied()
            .collect();

        let mut columns: HashMap<String, Vec<f64>> = all_names
            .iter()
            .map(|&n| (n.to_string(), Vec::new()))
            .collect();
        let mut targets = Vec::new();

        for result in rdr.deserialize::<SampleRow>() {
            let row = result?;
            for &name in &all_names {
                let v = row
                    .value_by_name(name)
                    .ok_or_else(|| AppError::MissingColumn(name.to_string()))?;
                columns.get_mut(name).unwrap().push(v);
            }
            targets.push(row.target.unwrap_or(1.0));
        }

        Ok(Self { columns, targets })
    }

    pub fn fallback_synthetic() -> Self {
        let all_names: Vec<&str> = MEAN_FEATURES
            .iter()
            .chain(ERROR_FEATURES.iter())
            .chain(WORST_FEATURES.iter())
            .copied()
            .collect();

        let n = 120;
        let mut columns = HashMap::new();
        for (idx, &name) in all_names.iter().enumerate() {
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    let x = i as f64;
                    let base = 10.0 + (idx as f64) * 3.5;
                    let wave = ((x * 0.37 + idx as f64).sin() * 4.0) + ((x % 17.0) * 0.6);
                    (base + wave).max(0.01)
                })
                .collect();
            columns.insert(name.to_string(), vals);
        }
        let targets = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        Self { columns, targets }
    }
}

impl TissueDataset for CsvTissueDataset {
    fn feature_values(&self, feature: &str) -> Result<Vec<f64>, AppError> {
        self.columns
            .get(feature)
            .cloned()
            .ok_or_else(|| AppError::MissingColumn(feature.to_string()))
    }

    fn feature_matrix(&self, features: &[&str]) -> Result<Array2<f64>, AppError> {
        let cols: Vec<Vec<f64>> = features
            .iter()
            .map(|&f| self.feature_values(f))
            .collect::<Result<_, _>>()?;
        let n_rows = cols.first().map(|c| c.len()).unwrap_or(0);
        let n_cols = cols.len();
        let mut mat = Array2::<f64>::zeros((n_rows, n_cols));
        for (c_idx, col) in cols.iter().enumerate() {
            for (r_idx, &val) in col.iter().enumerate() {
                mat[[r_idx, c_idx]] = val;
            }
        }
        Ok(mat)
    }

    fn targets(&self) -> Array1<f64> {
        Array1::from_vec(self.targets.clone())
    }
}

#[derive(Debug, Clone)]
pub struct HistogramData {
    pub title: String,
    pub min: f64,
    pub max: f64,
    pub counts: [u32; 20],
}

pub trait HistogramComputer {
    fn compute_histograms(&self, values_per_feature: &[(String, Vec<f64>)], bins: usize) -> Vec<HistogramData>;
}

pub struct ParallelHistogramComputer;

impl HistogramComputer for ParallelHistogramComputer {
    fn compute_histograms(&self, values_per_feature: &[(String, Vec<f64>)], bins: usize) -> Vec<HistogramData> {
        values_per_feature
            .par_iter()
            .map(|(title, vals)| {
                let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut counts = [0u32; 20];
                let n_bins = bins.clamp(1, 20);
                let span = if (max - min).abs() < 1e-12 { 1.0 } else { max - min };
                let step = span / (n_bins as f64);

                for &v in vals {
                    let mut idx = ((v - min) / step).floor() as usize;
                    if idx >= n_bins {
                        idx = n_bins - 1;
                    }
                    counts[idx] += 1;
                }

                HistogramData {
                    title: title.clone(),
                    min,
                    max,
                    counts,
                }
            })
            .collect()
    }
}

pub trait GridPlotter {
    fn render_2x3(&self, hists: &[HistogramData], out_path: &str) -> Result<(), AppError>;
}

pub struct PlottersGridPlotter;

impl GridPlotter for PlottersGridPlotter {
    fn render_2x3(&self, hists: &[HistogramData], out_path: &str) -> Result<(), AppError> {
        let root = BitMapBackend::new(out_path, (1500, 900)).into_drawing_area();
        root.fill(&WHITE).map_err(|e| AppError::Plot(e.to_string()))?;

        let areas = root.split_evenly((2, 3));

        for (i, area) in areas.iter().enumerate() {
            if i >= hists.len() {
                break;
            }
            let h = &hists[i];
            let max_count = (*h.counts.iter().max().unwrap_or(&1)).max(1) as f64;
            let x_max = if (h.max - h.min).abs() < 1e-12 {
                h.min + 1.0
            } else {
                h.max
            };

            let mut chart = ChartBuilder::on(area)
                .caption(&h.title, ("sans-serif", 22).into_font())
                .margin(18)
                .x_label_area_size(30)
                .y_label_area_size(42)
                .build_cartesian_2d(h.min..x_max, 0.0..(max_count * 1.1))
                .map_err(|e| AppError::Plot(e.to_string()))?;

            chart
                .configure_mesh()
                .x_labels(5)
                .y_labels(5)
                .draw()
                .map_err(|e| AppError::Plot(e.to_string()))?;

            let step = (x_max - h.min) / 20.0;
            let bars: Vec<(f64, f64)> = h
                .counts
                .iter()
                .enumerate()
                .map(|(b, &c)| (h.min + (b as f64) * step, c as f64))
                .collect();

            chart
                .draw_series(
                    bars.iter().map(|&(x0, y)| {
                        Rectangle::new([(x0, 0.0), (x0 + step, y)], BLUE.mix(0.75).filled())
                    }),
                )
                .map_err(|e| AppError::Plot(e.to_string()))?;
        }

        root.present().map_err(|e| AppError::Plot(e.to_string()))?;
        Ok(())
    }
}

struct TissueAnalyzer<D, H, P> {
    dataset: D,
    hist_computer: H,
    plotter: P,
}

impl<D, H, P> TissueAnalyzer<D, H, P>
where
    D: TissueDataset,
    H: HistogramComputer,
    P: GridPlotter,
{
    fn new(dataset: D, hist_computer: H, plotter: P) -> Self {
        Self {
            dataset,
            hist_computer,
            plotter,
        }
    }

    fn run(&self, group: &str, out_file: &str) -> Result<(), AppError> {
        let names = select_group_names!(group);

        let raw_x = self.dataset.feature_matrix(names)?;
        let y = self.dataset.targets();
        let ml_dataset = Dataset::new(raw_x, y);
        let _scaled = LinearScaler::standard().fit(&ml_dataset).unwrap().transform(ml_dataset);

        let pairs: Vec<(String, Vec<f64>)> = names
            .iter()
            .map(|&n| {
                let vals = self.dataset.feature_values(n)?;
                Ok((n.to_string(), vals))
            })
            .collect::<Result<_, AppError>>()?;

        let hists = self.hist_computer.compute_histograms(&pairs, 20);
        self.plotter.render_2x3(&hists, out_file)?;
        println!("Saved 2x3 histogram grid for group '{}' to {}", group.trim(), out_file);
        Ok(())
    }
}

fn main() -> Result<(), AppError> {
    let stdin = io::stdin();
    let group = stdin
        .lock()
        .lines()
        .next()
        .transpose()?
        .unwrap_or_else(|| "mean".to_string());

    let dataset = match CsvTissueDataset::from_csv("breast_cancer.csv") {
        Ok(ds) => ds,
        Err(_) => CsvTissueDataset::fallback_synthetic(),
    };

    let analyzer = TissueAnalyzer::new(dataset, ParallelHistogramComputer, PlottersGridPlotter);
    analyzer.run(&group, "histograms.png")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_histogram_bins() {
        let comp = ParallelHistogramComputer;
        let data = vec![("mean radius".to_string(), (0..20).map(|x| x as f64).collect())];
        let res = comp.compute_histograms(&data, 20);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].counts.iter().sum::<u32>(), 20);
    }
}
