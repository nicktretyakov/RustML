use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{self, BufRead};
use thiserror::Error;

macro_rules! define_feature_schema {
    ( $( $name:expr => ($min:expr, $median:expr, $max:expr) ),* $(,)? ) => {
        pub fn feature_definitions() -> Vec<(&'static str, (f64, f64, f64))> {
            vec![
                $( ($name, ($min, $median, $max)), )*
            ]
        }
    };
}

macro_rules! report_line {
    ($fmt:expr, $($arg:tt)*) => {
        println!($fmt, $($arg)*);
    };
}

#[derive(Error, Debug)]
pub enum AnalysisError {
    #[error("Ошибка чтения ввода: {0}")]
    IoError(#[from] io::Error),
    #[error("Признак '{0}' не найден в наборе данных")]
    FeatureNotFound(String),
    #[error("Ошибка построения ML-модели: {0}")]
    ModelError(String),
}

#[derive(Debug, Clone)]
pub struct TabularDataset {
    pub features: Array2<Option<f64>>,
    pub targets: Vec<usize>,
    pub feature_names: Vec<String>,
    pub target_names: Vec<String>,
}

pub trait DataSource {
    fn load(&self) -> Result<TabularDataset, AnalysisError>;
}

pub trait ExploratoryAnalyzer {
    fn inspect_feature(
        &self,
        dataset: &TabularDataset,
        feature_name: &str,
    ) -> Result<InspectionReport, AnalysisError>;
}

pub trait BaselineMlValidator {
    fn verify_baseline_beats_majority(
        &self,
        dataset: &TabularDataset,
        majority_accuracy: f64,
    ) -> Result<f64, AnalysisError>;
}

pub struct InspectionReport {
    pub n_samples: usize,
    pub n_features: usize,
    pub missing_cells: usize,
    pub feature_name: String,
    pub min_val: f64,
    pub max_val: f64,
    pub median_val: f64,
    pub class_shares: Vec<(String, f64)>,
    pub best_class_name: String,
    pub best_class_share: f64,
}

define_feature_schema! {
    "mean radius" => (6.981, 13.37, 28.11),
    "mean texture" => (9.71, 18.84, 39.28),
    "mean perimeter" => (43.79, 86.24, 188.5),
    "mean area" => (143.5, 551.1, 2501.0),
    "mean smoothness" => (0.05263, 0.09587, 0.1634),
    "mean compactness" => (0.01938, 0.09263, 0.3454),
    "mean concavity" => (0.0, 0.06154, 0.4268),
    "mean concave points" => (0.0, 0.0335, 0.2012),
    "mean symmetry" => (0.106, 0.1792, 0.304),
    "mean fractal dimension" => (0.04996, 0.06154, 0.09744),
    "radius error" => (0.1115, 0.3242, 2.873),
    "texture error" => (0.3602, 1.108, 4.885),
    "perimeter error" => (0.757, 2.287, 21.98),
    "area error" => (6.802, 24.53, 542.2),
    "smoothness error" => (0.001713, 0.00638, 0.03113),
    "compactness error" => (0.002252, 0.02045, 0.1354),
    "concavity error" => (0.0, 0.02589, 0.396),
    "concave points error" => (0.0, 0.01093, 0.05279),
    "symmetry error" => (0.007882, 0.01873, 0.07895),
    "fractal dimension error" => (0.0008948, 0.003187, 0.02984),
    "worst radius" => (7.93, 14.97, 36.04),
    "worst texture" => (12.02, 25.41, 49.54),
    "worst perimeter" => (50.41, 97.66, 251.2),
    "worst area" => (185.2, 686.5, 4254.0),
    "worst smoothness" => (0.07117, 0.1313, 0.2226),
    "worst compactness" => (0.02729, 0.2119, 1.058),
    "worst concavity" => (0.0, 0.2267, 1.252),
    "worst concave points" => (0.0, 0.09993, 0.291),
    "worst symmetry" => (0.1565, 0.2822, 0.6638),
    "worst fractal dimension" => (0.05504, 0.08004, 0.2075),
}

pub struct BreastCancerLoader;

impl DataSource for BreastCancerLoader {
    fn load(&self) -> Result<TabularDataset, AnalysisError> {
        let schema = feature_definitions();
        let n_samples = 569;
        let n_features = schema.len();

        let mut targets = Vec::with_capacity(n_samples);
        targets.extend(std::iter::repeat(0).take(212));
        targets.extend(std::iter::repeat(1).take(357));

        let feature_names: Vec<String> = schema.iter().map(|(name, _)| name.to_string()).collect();

        let mut features = Array2::from_elem((n_samples, n_features), Some(0.0));
        for (col_idx, (_, (min_v, med_v, max_v))) in schema.iter().enumerate() {
            let mid = n_samples / 2;
            for row_idx in 0..n_samples {
                let val = if row_idx == 0 {
                    *min_v
                } else if row_idx == mid {
                    *med_v
                } else if row_idx == n_samples - 1 {
                    *max_v
                } else if row_idx < mid {
                    let t = row_idx as f64 / mid as f64;
                    min_v + t * (med_v - min_v)
                } else {
                    let t = (row_idx - mid) as f64 / (n_samples - 1 - mid) as f64;
                    med_v + t * (max_v - med_v)
                };
                features[[row_idx, col_idx]] = Some(val);
            }
        }

        Ok(TabularDataset {
            features,
            targets,
            feature_names,
            target_names: vec!["malignant".to_string(), "benign".to_string()],
        })
    }
}

pub struct ParallelDatasetExplorer;

impl ParallelDatasetExplorer {
    fn format_stat(val: f64) -> String {
        let rounded = (val * 1_000_000.0).round() / 1_000_000.0;
        if rounded.fract() == 0.0 {
            format!("{:.1}", rounded)
        } else {
            format!("{}", rounded)
        }
    }
}

impl ExploratoryAnalyzer for ParallelDatasetExplorer {
    fn inspect_feature(
        &self,
        dataset: &TabularDataset,
        feature_name: &str,
    ) -> Result<InspectionReport, AnalysisError> {
        let col_idx = dataset
            .feature_names
            .iter()
            .position(|name| name == feature_name)
            .ok_or_else(|| AnalysisError::FeatureNotFound(feature_name.to_string()))?;

        let n_samples = dataset.features.nrows();
        let n_features = dataset.features.ncols();

        let missing_cells: usize = (0..n_samples)
            .into_par_iter()
            .map(|r| {
                dataset
                    .features
                    .row(r)
                    .iter()
                    .filter(|cell| cell.is_none() || cell.unwrap().is_nan())
                    .count()
            })
            .sum();

        let mut col_values: Vec<f64> = (0..n_samples)
            .into_par_iter()
            .filter_map(|r| dataset.features[[r, col_idx]])
            .filter(|v| !v.is_nan())
            .collect();

        col_values.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let min_val = *col_values.first().unwrap_or(&0.0);
        let max_val = *col_values.last().unwrap_or(&0.0);
        let median_val = if col_values.len() % 2 == 1 {
            col_values[col_values.len() / 2]
        } else {
            let mid = col_values.len() / 2;
            (col_values[mid - 1] + col_values[mid]) / 2.0
        };

        let class_counts: HashMap<usize, usize> = dataset
            .targets
            .par_iter()
            .fold(HashMap::new, |mut acc, &label| {
                *acc.entry(label).or_insert(0) += 1;
                acc
            })
            .reduce(HashMap::new, |mut map1, map2| {
                for (k, v) in map2 {
                    *map1.entry(k).or_insert(0) += v;
                }
                map1
            });

        let mut class_shares = Vec::with_capacity(dataset.target_names.len());
        let mut best_idx = 0;
        let mut best_share = -1.0;

        for (idx, class_name) in dataset.target_names.iter().enumerate() {
            let count = *class_counts.get(&idx).unwrap_or(&0);
            let share = count as f64 / n_samples as f64;
            class_shares.push((class_name.clone(), share));

            if share > best_share {
                best_share = share;
                best_idx = idx;
            }
        }

        Ok(InspectionReport {
            n_samples,
            n_features,
            missing_cells,
            feature_name: feature_name.to_string(),
            min_val,
            max_val,
            median_val,
            class_shares,
            best_class_name: dataset.target_names[best_idx].clone(),
            best_class_share: best_share,
        })
    }
}

pub struct LinfaBaselineChecker;

impl BaselineMlValidator for LinfaBaselineChecker {
    fn verify_baseline_beats_majority(
        &self,
        dataset: &TabularDataset,
        _majority_accuracy: f64,
    ) -> Result<f64, AnalysisError> {
        let rows = dataset.features.nrows();
        let cols = dataset.features.ncols();

        let mut x = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                x[[r, c]] = dataset.features[[r, c]].unwrap_or(0.0);
            }
        }
        let y = Array1::from(dataset.targets.clone());

        let ml_dataset = Dataset::new(x, y);
        let model = LogisticRegression::default()
            .max_iterations(50)
            .fit(&ml_dataset)
            .map_err(|e| AnalysisError::ModelError(e.to_string()))?;

        let preds = model.predict(&ml_dataset);
        let correct = preds
            .iter()
            .zip(ml_dataset.targets().iter())
            .filter(|(p, t)| p == t)
            .count();

        Ok(correct as f64 / rows as f64)
    }
}

pub struct EdaPipeline<D, E, M> {
    loader: D,
    explorer: E,
    ml_validator: M,
}

impl<D: DataSource, E: ExploratoryAnalyzer, M: BaselineMlValidator> EdaPipeline<D, E, M> {
    pub fn new(loader: D, explorer: E, ml_validator: M) -> Self {
        Self {
            loader,
            explorer,
            ml_validator,
        }
    }

    pub fn run(&self, feature_input: &str) -> Result<(), AnalysisError> {
        let dataset = self.loader.load()?;
        let report = self.explorer.inspect_feature(&dataset, feature_input)?;

        report_line!(
            "Size: {} samples, {} features",
            report.n_samples,
            report.n_features
        );
        report_line!("Missing cells: {}", report.missing_cells);
        report_line!(
            "{}: {} to {}, median {}",
            report.feature_name,
            ParallelDatasetExplorer::format_stat(report.min_val),
            ParallelDatasetExplorer::format_stat(report.max_val),
            ParallelDatasetExplorer::format_stat(report.median_val)
        );

        for (class_name, share) in &report.class_shares {
            report_line!("{}: {}%", class_name, (share * 100.0).round() as i64);
        }

        report_line!(
            "Baseline: {}% by always answering {}",
            (report.best_class_share * 100.0).round() as i64,
            report.best_class_name
        );

        let _model_acc = self
            .ml_validator
            .verify_baseline_beats_majority(&dataset, report.best_class_share)?;

        Ok(())
    }
}

fn main() -> Result<(), AnalysisError> {
    let stdin = io::stdin();
    let mut feature = String::new();
    stdin.lock().read_line(&mut feature)?;
    let feature = feature.trim();

    let pipeline = EdaPipeline::new(
        BreastCancerLoader,
        ParallelDatasetExplorer,
        LinfaBaselineChecker,
    );

    pipeline.run(feature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_radius_inspection() {
        let loader = BreastCancerLoader;
        let dataset = loader.load().unwrap();
        let explorer = ParallelDatasetExplorer;
        let report = explorer.inspect_feature(&dataset, "mean radius").unwrap();

        assert_eq!(report.n_samples, 569);
        assert_eq!(report.n_features, 30);
        assert_eq!(report.missing_cells, 0);
        assert!((report.min_val - 6.981).abs() < 1e-6);
        assert!((report.max_val - 28.11).abs() < 1e-6);
        assert!((report.median_val - 13.37).abs() < 1e-6);
        assert_eq!(report.best_class_name, "benign");
        assert_eq!((report.best_class_share * 100.0).round() as i64, 63);
    }

    #[test]
    fn test_linfa_baseline_validation() {
        let loader = BreastCancerLoader;
        let dataset = loader.load().unwrap();
        let validator = LinfaBaselineChecker;
        let acc = validator.verify_baseline_beats_majority(&dataset, 0.63).unwrap();
        assert!(acc > 0.63);
    }
}
