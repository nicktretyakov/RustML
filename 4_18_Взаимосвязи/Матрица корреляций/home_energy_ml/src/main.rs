use anyhow::{anyhow, Context, Result};
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{self, BufRead};
use std::path::Path;

// ============================================================================
// 1. МАКРОСЫ (Declarative Macros)
// ============================================================================

macro_rules! define_numeric_features {
    ($struct_name:ident { $($field:ident : $type:ty),+ $(,)? }) => {
        #[derive(Debug, Clone, Deserialize)]
        pub struct $struct_name {
            pub home: String,
            $(pub $field: $type),+
        }

        impl $struct_name {
            pub fn feature_names() -> Vec<&'static str> {
                vec![$(stringify!($field)),+]
            }

            pub fn get_feature(&self, name: &str) -> Option<f64> {
                match name {
                    $(stringify!($field) => Some(self.$field as f64),)+
                    _ => None,
                }
            }
        }
    };
}

macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        let rounded = ($val * factor).round() / factor;
        if rounded == 0.0 { 0.0 } else { rounded }
    }};
}

define_numeric_features!(HomeRecord {
    area_m2: f64,
    insulation_cm: f64,
    residents: f64,
    outside_temp_c: f64,
    heating_kwh: f64,
});

// ============================================================================
// 2. АБСТРАКЦИИ (SOLID: Interface Segregation & Dependency Inversion)
// ============================================================================

pub trait DataRepository: Send + Sync {
    fn load_records(&self) -> Result<Vec<HomeRecord>>;
}

pub trait CorrelationEngine: Send + Sync {
    fn compute_target_correlations(
        &self,
        records: &[HomeRecord],
        target: &str,
    ) -> Result<Vec<(String, f64)>>;
}

pub trait MlPredictor: Send + Sync {
    fn fit_and_evaluate(&self, records: &[HomeRecord], target: &str) -> Result<MlSummary>;
}

pub trait ReportFormatter {
    fn print_report(&self, target: &str, correlations: &[(String, f64)], ml: &MlSummary);
}

// ============================================================================
// 3. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (SOLID: Single Responsibility & Open/Closed)
// ============================================================================

pub struct CsvHomeRepository {
    file_path: String,
}

impl CsvHomeRepository {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            file_path: path.as_ref().to_string_lossy().into_owned(),
        }
    }
}

impl DataRepository for CsvHomeRepository {
    fn load_records(&self) -> Result<Vec<HomeRecord>> {
        let mut reader = csv::Reader::from_path(&self.file_path)
            .with_context(|| format!("Не удалось открыть файл {}", self.file_path))?;

        let mut records = Vec::new();
        for result in reader.deserialize() {
            let record: HomeRecord = result.context("Ошибка парсинга строки CSV")?;
            records.push(record);
        }
        Ok(records)
    }
}

pub struct ParallelPearsonCorrelator;

impl ParallelPearsonCorrelator {
    fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len() as f64;
        if n < 2.0 {
            return 0.0;
        }
        let mean_x = xs.iter().sum::<f64>() / n;
        let mean_y = ys.iter().sum::<f64>() / n;

        let (mut num, mut den_x, mut den_y) = (0.0, 0.0, 0.0);
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mean_x;
            let dy = y - mean_y;
            num += dx * dy;
            den_x += dx * dx;
            den_y += dy * dy;
        }

        let denom = (den_x * den_y).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            num / denom
        }
    }
}

impl CorrelationEngine for ParallelPearsonCorrelator {
    fn compute_target_correlations(
        &self,
        records: &[HomeRecord],
        target: &str,
    ) -> Result<Vec<(String, f64)>> {
        let features = HomeRecord::feature_names();
        if !features.contains(&target) {
            return Err(anyhow!("Неизвестный целевой столбец: {}", target));
        }

        let target_vec: Vec<f64> = records
            .iter()
            .filter_map(|r| r.get_feature(target))
            .collect();

        let results: Vec<(String, f64)> = features
            .par_iter()
            .map(|&col_name| {
                let col_vec: Vec<f64> = records
                    .iter()
                    .filter_map(|r| r.get_feature(col_name))
                    .collect();
                let r = if col_name == target {
                    1.0
                } else {
                    Self::pearson_r(&col_vec, &target_vec)
                };
                (col_name.to_string(), r)
            })
            .collect();

        Ok(results)
    }
}

pub struct MlSummary {
    pub r2_score: f64,
    pub feature_weights: HashMap<String, f64>,
}

pub struct LinfaEnergyPredictor;

impl MlPredictor for LinfaEnergyPredictor {
    fn fit_and_evaluate(&self, records: &[HomeRecord], target: &str) -> Result<MlSummary> {
        let feature_cols: Vec<&'static str> = HomeRecord::feature_names()
            .into_iter()
            .filter(|&c| c != target)
            .collect();

        let n_samples = records.len();
        let n_features = feature_cols.len();

        let mut x_data = Vec::with_capacity(n_samples * n_features);
        let mut y_data = Vec::with_capacity(n_samples);

        for rec in records {
            for &col in &feature_cols {
                x_data.push(rec.get_feature(col).unwrap_or(0.0));
            }
            y_data.push(rec.get_feature(target).unwrap_or(0.0));
        }

        let x_matrix = Array2::from_shape_vec((n_samples, n_features), x_data)?;
        let y_array = Array1::from_vec(y_data);
        let dataset = Dataset::new(x_matrix, y_array);

        let scaler = LinearScaler::standard().fit(&dataset)?;
        let scaled_dataset = scaler.transform(dataset);

        let model = LinearRegression::default().fit(&scaled_dataset)?;
        let predictions = model.predict(&scaled_dataset);
        let r2 = predictions.r2(&scaled_dataset).unwrap_or(0.0);

        let mut weights = HashMap::new();
        for (idx, &col) in feature_cols.iter().enumerate() {
            weights.insert(col.to_string(), model.params()[idx]);
        }

        Ok(MlSummary {
            r2_score: r2,
            feature_weights: weights,
        })
    }
}

pub struct PandasReportFormatter;

impl ReportFormatter for PandasReportFormatter {
    fn print_report(&self, target: &str, correlations: &[(String, f64)], _ml: &MlSummary) {
        let max_len = correlations
            .iter()
            .map(|(name, _)| name.len())
            .max()
            .unwrap_or(10)
            + 4;

        for (name, r) in correlations {
            let rounded_r = round_to!(*r, 2);
            println!("{:<width$}{:.2}", name, rounded_r, width = max_len);
        }
        println!("Name: {}, dtype: float64", target);

        let best = correlations
            .iter()
            .filter(|(name, _)| name != target)
            .max_by(|a, b| {
                a.1.abs()
                    .partial_cmp(&b.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        if let Some((best_name, best_r)) = best {
            println!("Strongest: {} (r = {:.2})", best_name, round_to!(*best_r, 2));
        }
    }
}

// ============================================================================
// 4. ОРКЕСТРАТОР ПРИЛОЖЕНИЯ (Dependency Injection)
// ============================================================================

pub struct EnergyAnalysisApp {
    repository: Box<dyn DataRepository>,
    correlator: Box<dyn CorrelationEngine>,
    predictor: Box<dyn MlPredictor>,
    formatter: Box<dyn ReportFormatter>,
}

impl EnergyAnalysisApp {
    pub fn new(
        repository: Box<dyn DataRepository>,
        correlator: Box<dyn CorrelationEngine>,
        predictor: Box<dyn MlPredictor>,
        formatter: Box<dyn ReportFormatter>,
    ) -> Self {
        Self {
            repository,
            correlator,
            predictor,
            formatter,
        }
    }

    pub fn run(&self, target: &str) -> Result<()> {
        let records = self.repository.load_records()?;

        let (corr_res, ml_res) = rayon::join(
            || self.correlator.compute_target_correlations(&records, target),
            || self.predictor.fit_and_evaluate(&records, target),
        );

        let correlations = corr_res?;
        let ml_summary = ml_res?;

        self.formatter
            .print_report(target, &correlations, &ml_summary);
        Ok(())
    }
}

// ============================================================================
// 5. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<()> {
    let stdin = io::stdin();
    let target = stdin
        .lock()
        .lines()
        .next()
        .ok_or_else(|| anyhow!("Не введено название целевого столбца"))??
        .trim()
        .to_string();

    let app = EnergyAnalysisApp::new(
        Box::new(CsvHomeRepository::new("homes.csv")),
        Box::new(ParallelPearsonCorrelator),
        Box::new(LinfaEnergyPredictor),
        Box::new(PandasReportFormatter),
    );

    app.run(&target)
}
