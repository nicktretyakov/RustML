use linfa::prelude::*;
use linfa_trees::DecisionTree;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LiftError {
    #[error("IO/CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("Plot error: {0}")]
    Plot(String),
    #[error("Model error: {0}")]
    Model(String),
}

macro_rules! lift_names {
    () => {
        ["Red", "Green", "Blue"]
    };
}

macro_rules! collect_groups {
    ($records:expr, $names:expr) => {{
        $names
            .par_iter()
            .map(|&name| {
                let values: Vec<f64> = $records
                    .iter()
                    .filter(|r| r.lift.trim() == name)
                    .map(|r| r.minutes)
                    .collect();
                (name.to_string(), values)
            })
            .collect::<Vec<(String, Vec<f64>)>>()
    }};
}

#[derive(Debug, Deserialize, Clone)]
pub struct RideRecord {
    pub lift: String,
    pub minutes: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuartileSummary {
    pub min: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub max: f64,
}

impl QuartileSummary {
    pub fn from_values(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let min = sorted[0];
        let max = *sorted.last().unwrap();
        let median = Self::percentile(&sorted, 0.50);
        let q1 = Self::percentile(&sorted, 0.25);
        let q3 = Self::percentile(&sorted, 0.75);

        Some(Self {
            min,
            q1,
            median,
            q3,
            max,
        })
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        if sorted.len() == 1 {
            return sorted[0];
        }
        let pos = p * (sorted.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

pub trait RideRepository {
    fn load_rides(&self, path: &Path) -> Result<Vec<RideRecord>, LiftError>;
}

pub trait GroupAnalyzer {
    fn group_by_lift(&self, records: &[RideRecord], names: &[&str]) -> Vec<(String, Vec<f64>)>;
    fn compute_quartiles(&self, groups: &[(String, Vec<f64>)]) -> Vec<(String, QuartileSummary)>;
}

pub trait LiftClassifier {
    fn fit_predict(&self, records: &[RideRecord]) -> Result<f64, LiftError>;
}

pub trait BoxplotRenderer {
    fn render(
        &self,
        output_path: &Path,
        title: &str,
        x_label: &str,
        y_label: &str,
        groups: &[(String, Vec<f64>)],
    ) -> Result<(), LiftError>;
}

pub struct CsvRideRepository;

impl RideRepository for CsvRideRepository {
    fn load_rides(&self, path: &Path) -> Result<Vec<RideRecord>, LiftError> {
        let mut reader = csv::Reader::from_path(path)?;
        let mut out = Vec::new();
        for row in reader.deserialize() {
            let rec: RideRecord = row?;
            out.push(rec);
        }
        Ok(out)
    }
}

pub struct ParallelGroupAnalyzer;

impl GroupAnalyzer for ParallelGroupAnalyzer {
    fn group_by_lift(&self, records: &[RideRecord], names: &[&str]) -> Vec<(String, Vec<f64>)> {
        collect_groups!(records, names)
    }

    fn compute_quartiles(&self, groups: &[(String, Vec<f64>)]) -> Vec<(String, QuartileSummary)> {
        groups
            .par_iter()
            .filter_map(|(name, vals)| {
                QuartileSummary::from_values(vals).map(|q| (name.clone(), q))
            })
            .collect()
    }
}

pub struct DecisionTreeLiftClassifier;

impl LiftClassifier for DecisionTreeLiftClassifier {
    fn fit_predict(&self, records: &[RideRecord]) -> Result<f64, LiftError> {
        if records.is_empty() {
            return Err(LiftError::Model("No records to train classifier".into()));
        }

        let label_map: HashMap<&str, usize> = [("Red", 0), ("Green", 1), ("Blue", 2)]
            .into_iter()
            .collect();

        let features = Array2::from_shape_vec(
            (records.len(), 1),
            records.iter().map(|r| r.minutes).collect(),
        )
        .map_err(|e| LiftError::Model(e.to_string()))?;

        let targets: Array1<usize> = Array1::from_vec(
            records
                .iter()
                .map(|r| *label_map.get(r.lift.trim()).unwrap_or(&0))
                .collect(),
        );

        let dataset = Dataset::new(features, targets.clone());
        let model = DecisionTree::params()
            .fit(&dataset)
            .map_err(|e| LiftError::Model(e.to_string()))?;
        let preds = model.predict(&dataset);

        let correct = preds
            .iter()
            .zip(targets.iter())
            .filter(|(p, t)| p == t)
            .count();

        Ok((correct as f64 / targets.len() as f64) * 100.0)
    }
}

pub struct PlottersBoxplotRenderer;

impl BoxplotRenderer for PlottersBoxplotRenderer {
    fn render(
        &self,
        output_path: &Path,
        title: &str,
        x_label: &str,
        y_label: &str,
        groups: &[(String, Vec<f64>)],
    ) -> Result<(), LiftError> {
        let root = BitMapBackend::new(output_path, (800, 600)).into_drawing_area();
        root.fill(&WHITE).map_err(|e| LiftError::Plot(e.to_string()))?;

        let all_vals: Vec<f64> = groups
            .iter()
            .flat_map(|(_, vals)| vals.iter().copied())
            .collect();
        let min_y = (all_vals.iter().copied().fold(f64::INFINITY, f64::min).floor() - 1.0) as f32;
        let max_y = (all_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil() + 1.0) as f32;

        let tick_labels: Vec<String> = groups.iter().map(|(name, _)| name.clone()).collect();

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 28).into_font())
            .margin(15)
            .x_label_area_size(50)
            .y_label_area_size(60)
            .build_cartesian_2d(0f64..(groups.len() as f64), min_y..max_y)
            .map_err(|e| LiftError::Plot(e.to_string()))?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .x_labels(groups.len())
            .x_label_formatter(&|x| {
                let idx = x.floor() as usize;
                let center_diff = (*x - (idx as f64 + 0.5)).abs();
                if center_diff < 0.25 && idx < tick_labels.len() {
                    tick_labels[idx].clone()
                } else {
                    String::new()
                }
            })
            .draw()
            .map_err(|e| LiftError::Plot(e.to_string()))?;

        let box_elements: Vec<_> = groups
            .iter()
            .enumerate()
            .map(|(idx, (_, vals))| {
                let center_x = idx as f64 + 0.5;
                let q = Quartiles::new(vals);
                Boxplot::new_vertical(center_x, &q)
            })
            .collect();

        chart
            .draw_series(box_elements)
            .map_err(|e| LiftError::Plot(e.to_string()))?;

        root.present().map_err(|e| LiftError::Plot(e.to_string()))?;
        Ok(())
    }
}

pub struct LiftPipeline<R, A, C, P> {
    repo: R,
    analyzer: A,
    classifier: C,
    renderer: P,
}

impl<R, A, C, P> LiftPipeline<R, A, C, P>
where
    R: RideRepository,
    A: GroupAnalyzer,
    C: LiftClassifier,
    P: BoxplotRenderer,
{
    pub fn new(repo: R, analyzer: A, classifier: C, renderer: P) -> Self {
        Self {
            repo,
            analyzer,
            classifier,
            renderer,
        }
    }

    pub fn run(&self, csv_path: &Path, out_png: &Path) -> Result<(), LiftError> {
        let names = lift_names!();
        let records = self.repo.load_rides(csv_path)?;
        let groups = self.analyzer.group_by_lift(&records, &names);
        let quartiles = self.analyzer.compute_quartiles(&groups);

        for ((name, vals), (_, q)) in groups.iter().zip(quartiles.iter()) {
            println!(
                "{}: {} trips -> min={:.2}, Q1={:.2}, median={:.2}, Q3={:.2}, max={:.2}",
                name,
                vals.len(),
                q.min,
                q.q1,
                q.median,
                q.q3,
                q.max
            );
        }

        let acc = self.classifier.fit_predict(&records)?;
        println!("DecisionTree train accuracy: {:.1}%", acc);

        self.renderer
            .render(out_png, "Lift Times", "Lift", "Minutes", &groups)?;
        println!("Saved boxplot to {}", out_png.display());
        Ok(())
    }
}

fn main() -> Result<(), LiftError> {
    let pipeline = LiftPipeline::new(
        CsvRideRepository,
        ParallelGroupAnalyzer,
        DecisionTreeLiftClassifier,
        PlottersBoxplotRenderer,
    );
    pipeline.run(Path::new("lifts.csv"), Path::new("lift_times.png"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_group_by_lift_preserves_order_and_counts() {
        let repo = CsvRideRepository;
        let records = repo.load_rides(Path::new("lifts.csv")).expect("CSV should load");
        assert_eq!(records.len(), 36);

        let analyzer = ParallelGroupAnalyzer;
        let groups = analyzer.group_by_lift(&records, &lift_names!());

        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].0, "Red");
        assert_eq!(groups[1].0, "Green");
        assert_eq!(groups[2].0, "Blue");
        assert_eq!(groups[0].1.len(), 12);
        assert_eq!(groups[1].1.len(), 12);
        assert_eq!(groups[2].1.len(), 12);
    }

    #[test]
    fn test_quartile_summary() {
        let q = QuartileSummary::from_values(&[10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
        assert!((q.min - 10.0).abs() < 1e-6);
        assert!((q.q1 - 20.0).abs() < 1e-6);
        assert!((q.median - 30.0).abs() < 1e-6);
        assert!((q.q3 - 40.0).abs() < 1e-6);
        assert!((q.max - 50.0).abs() < 1e-6);
    }

    #[test]
    fn test_decision_tree_accuracy() {
        let repo = CsvRideRepository;
        let records = repo.load_rides(Path::new("lifts.csv")).unwrap();
        let classifier = DecisionTreeLiftClassifier;
        let acc = classifier.fit_predict(&records).unwrap();
        assert!(acc >= 90.0);
    }

    #[test]
    fn test_boxplot_rendering_creates_file() {
        let repo = CsvRideRepository;
        let records = repo.load_rides(Path::new("lifts.csv")).unwrap();
        let analyzer = ParallelGroupAnalyzer;
        let groups = analyzer.group_by_lift(&records, &lift_names!());

        let out_path = Path::new("target/test_lift_times.png");
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).unwrap();
        }

        let renderer = PlottersBoxplotRenderer;
        renderer
            .render(out_path, "Lift Times", "Lift", "Minutes", &groups)
            .unwrap();

        let meta = fs::metadata(out_path).unwrap();
        assert!(meta.len() > 0);
        let _ = fs::remove_file(out_path);
    }
}
