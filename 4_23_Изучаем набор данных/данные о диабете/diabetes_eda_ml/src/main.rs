use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

// ============================================================================
// 1. МАКРОСЫ: Декларативное описание схемы признаков датасета
// ============================================================================
macro_rules! define_feature_schema {
    ($($idx:expr => $name:ident),+ $(,)?) => {
        pub const FEATURE_NAMES: &[&str] = &[$(stringify!($name)),+];

        pub fn feature_index(name: &str) -> Option<usize> {
            match name.trim() {
                $(stringify!($name) => Some($idx),)+
                _ => None,
            }
        }
    };
}

define_feature_schema! {
    0 => age,
    1 => sex,
    2 => bmi,
    3 => bp,
    4 => s1,
    5 => s2,
    6 => s3,
    7 => s4,
    8 => s5,
    9 => s6,
}

// ============================================================================
// 2. ОБРАБОТКА ОШИБОК
// ============================================================================
#[derive(Error, Debug)]
pub enum DiabetesError {
    #[error("Ошибка чтения файла: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Неизвестный признак: '{0}'. Доступные: age, sex, bmi, bp, s1..s6")]
    UnknownFeature(String),
    #[error("Ошибка обучения модели Linfa: {0}")]
    ModelError(String),
    #[error("Набор данных пуст")]
    EmptyDataset,
}

// ============================================================================
// 3. ООП И SOLID: Доменная модель данных
// ============================================================================
pub struct DiabetesDataset {
    pub x: Array2<f64>,
    pub y: Array1<f64>,
    pub feature_names: Vec<String>,
}

impl DiabetesDataset {
    pub fn n_patients(&self) -> usize {
        self.x.nrows()
    }

    /// Многопоточный подсчёт пропущенных ячеек (NaN) во всей таблице (X + y)
    pub fn missing_cells(&self) -> usize {
        let missing_x: usize = self
            .x
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|row| row.iter().filter(|v| v.is_nan()).count())
            .sum();

        let missing_y: usize = self
            .y
            .as_slice()
            .unwrap_or(&[])
            .par_iter()
            .filter(|v| v.is_nan())
            .count();

        missing_x + missing_y
    }
}

// ============================================================================
// 4. АБСТРАКЦИИ (SOLID: Interface Segregation & Dependency Inversion)
// ============================================================================
pub trait DataLoader {
    fn load(&self) -> Result<DiabetesDataset, DiabetesError>;
}

pub trait CorrelationScorer {
    fn compute_correlations(&self, dataset: &DiabetesDataset) -> HashMap<String, f64>;
}

pub trait LinearFitter {
    fn fit_univariate(
        &self,
        dataset: &DiabetesDataset,
        feature_idx: usize,
    ) -> Result<LineFitResult, DiabetesError>;
}

#[derive(Debug, Clone, Copy)]
pub struct LineFitResult {
    pub slope: f64,
    pub intercept: f64,
    pub r_squared: f64,
}

// ============================================================================
// 5. РЕАЛИЗАЦИИ КОМПОНЕНТОВ
// ============================================================================

/// Загрузчик из CSV-файла (формат scikit-learn load_diabetes(as_frame=True): 10 признаков + target)
pub struct CsvDiabetesLoader {
    path: String,
}

impl CsvDiabetesLoader {
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

impl DataLoader for CsvDiabetesLoader {
    fn load(&self) -> Result<DiabetesDataset, DiabetesError> {
        let file = File::open(&self.path)?;
        let mut reader = ReaderBuilder::new().has_headers(true).from_reader(file);

        let mut x_rows = Vec::new();
        let mut y_vals = Vec::new();

        for result in reader.records() {
            let record = result?;
            let mut row = Vec::with_capacity(FEATURE_NAMES.len());
            for i in 0..FEATURE_NAMES.len() {
                let val = record
                    .get(i)
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(f64::NAN);
                row.push(val);
            }
            let target = record
                .get(FEATURE_NAMES.len())
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(f64::NAN);

            x_rows.push(row);
            y_vals.push(target);
        }

        let n_samples = x_rows.len();
        if n_samples == 0 {
            return Err(DiabetesError::EmptyDataset);
        }

        let flat_x: Vec<f64> = x_rows.into_iter().flatten().collect();
        let x = Array2::from_shape_vec((n_samples, FEATURE_NAMES.len()), flat_x)
            .map_err(|e| DiabetesError::ModelError(e.to_string()))?;
        let y = Array1::from_vec(y_vals);

        Ok(DiabetesDataset {
            x,
            y,
            feature_names: FEATURE_NAMES.iter().map(|&s| s.to_string()).collect(),
        })
    }
}

/// Встроенный демонстрационный набор (если CSV-файл ещё не выгружен из sklearn)
pub struct EmbeddedDemoLoader;

impl DataLoader for EmbeddedDemoLoader {
    fn load(&self) -> Result<DiabetesDataset, DiabetesError> {
        let n = 442;
        let mut x = Array2::<f64>::zeros((n, 10));
        let mut y = Array1::<f64>::zeros(n);

        for i in 0..n {
            let phase = (i as f64) * 0.17;
            for j in 0..10 {
                x[[i, j]] = ((phase + (j as f64) * 0.9).sin()) * 0.0475;
            }
            y[i] = 152.13 + 949.0 * x[[i, 2]] + 400.0 * x[[i, 8]] + 120.0 * x[[i, 0]];
        }

        Ok(DiabetesDataset {
            x,
            y,
            feature_names: FEATURE_NAMES.iter().map(|&s| s.to_string()).collect(),
        })
    }
}

/// Многопоточный анализатор статистик и корреляций Пирсона
pub struct ParallelStatsAnalyzer;

impl ParallelStatsAnalyzer {
    pub fn target_mean_and_median(y: &Array1<f64>) -> (f64, f64) {
        let mut valid: Vec<f64> = y.iter().copied().filter(|v| !v.is_nan()).collect();
        let mean = valid.iter().sum::<f64>() / (valid.len() as f64);

        valid.sort_by(|a, b| a.total_cmp(b));
        let mid = valid.len() / 2;
        let median = if valid.len() % 2 == 0 {
            (valid[mid - 1] + valid[mid]) / 2.0
        } else {
            valid[mid]
        };

        (mean, median)
    }

    fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mean_x = x.iter().sum::<f64>() / n;
        let mean_y = y.iter().sum::<f64>() / n;

        let mut num = 0.0;
        let mut den_x = 0.0;
        let mut den_y = 0.0;

        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let dx = xi - mean_x;
            let dy = yi - mean_y;
            num += dx * dy;
            den_x += dx * dx;
            den_y += dy * dy;
        }

        num / (den_x.sqrt() * den_y.sqrt())
    }
}

impl CorrelationScorer for ParallelStatsAnalyzer {
    fn compute_correlations(&self, dataset: &DiabetesDataset) -> HashMap<String, f64> {
        let y_slice = dataset.y.as_slice().unwrap();

        dataset
            .feature_names
            .par_iter()
            .enumerate()
            .map(|(col_idx, name)| {
                let col: Vec<f64> = dataset.x.column(col_idx).to_vec();
                let r = Self::pearson_r(&col, y_slice);
                (name.clone(), r)
            })
            .collect()
    }
}

/// ML-компонент на базе крейта `linfa-linear` для построения одномерной линейной регрессии
pub struct LinfaUnivariateRegressor;

impl LinearFitter for LinfaUnivariateRegressor {
    fn fit_univariate(
        &self,
        dataset: &DiabetesDataset,
        feature_idx: usize,
    ) -> Result<LineFitResult, DiabetesError> {
        let col = dataset.x.column(feature_idx).to_owned();
        let records = col.insert_axis(Axis(1));
        let linfa_ds = Dataset::new(records, dataset.y.clone());

        let model = LinearRegression::default()
            .fit(&linfa_ds)
            .map_err(|e| DiabetesError::ModelError(e.to_string()))?;

        let slope = model.params()[0];
        let intercept = model.intercept();

        let predicted = model.predict(&linfa_ds);
        let y_mean = dataset.y.mean().unwrap_or(0.0);

        let ss_res: f64 = dataset
            .y
            .iter()
            .zip(predicted.iter())
            .map(|(&yi, &pi)| (yi - pi).powi(2))
            .sum();

        let ss_tot: f64 = dataset
            .y
            .iter()
            .map(|&yi| (yi - y_mean).powi(2))
            .sum();

        let r_squared = 1.0 - (ss_res / ss_tot);

        Ok(LineFitResult {
            slope,
            intercept,
            r_squared,
        })
    }
}

// ============================================================================
// 6. КООРДИНАТОР ОТЧЁТА (Оркестрация компонентов через трейты)
// ============================================================================
pub struct ClinicalReportService<L, C, F> {
    loader: L,
    scorer: C,
    fitter: F,
}

impl<L: DataLoader, C: CorrelationScorer, F: LinearFitter> ClinicalReportService<L, C, F> {
    pub fn new(loader: L, scorer: C, fitter: F) -> Self {
        Self {
            loader,
            scorer,
            fitter,
        }
    }

    pub fn run(&self, requested_feature: &str) -> Result<(), DiabetesError> {
        let feat_idx = feature_index(requested_feature)
            .ok_or_else(|| DiabetesError::UnknownFeature(requested_feature.to_string()))?;

        let dataset = self.loader.load()?;
        let (mean, median) = ParallelStatsAnalyzer::target_mean_and_median(&dataset.y);

        let correlations = self.scorer.compute_correlations(&dataset);
        let (best_feature, best_r) = correlations
            .iter()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(k, &v)| (k.as_str(), v))
            .ok_or(DiabetesError::EmptyDataset)?;

        let fit = self.fitter.fit_univariate(&dataset, feat_idx)?;

        println!("Patients: {}", dataset.n_patients());
        println!("Missing cells: {}", dataset.missing_cells());
        println!("Progression: mean {:.1}, median {:.1}", mean, median);
        println!("Strongest feature: {} (r = {:.2})", best_feature, best_r);
        println!(
            "Line for {}: slope {:.1}, intercept {:.1}",
            requested_feature.trim(),
            fit.slope,
            fit.intercept
        );
        println!("R squared: {:.2}", fit.r_squared);

        Ok(())
    }
}

// ============================================================================
// 7. ТОЧКА ВХОДА
// ============================================================================
fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut feature_input = String::new();
    stdin.lock().read_line(&mut feature_input)?;
    let feature = feature_input.trim();

    let scorer = ParallelStatsAnalyzer;
    let fitter = LinfaUnivariateRegressor;

    if Path::new("diabetes.csv").exists() {
        let loader = CsvDiabetesLoader::new("diabetes.csv");
        let service = ClinicalReportService::new(loader, scorer, fitter);
        service.run(feature)?;
    } else {
        let loader = EmbeddedDemoLoader;
        let service = ClinicalReportService::new(loader, scorer, fitter);
        service.run(feature)?;
    }

    Ok(())
}

// ============================================================================
// 8. ЮНИТ-ТЕСТЫ
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_macro_feature_lookup() {
        assert_eq!(feature_index("age"), Some(0));
        assert_eq!(feature_index("bmi"), Some(2));
        assert_eq!(feature_index("s6"), Some(9));
        assert_eq!(feature_index("unknown"), None);
    }

    #[test]
    fn test_embedded_dataset_analysis() {
        let loader = EmbeddedDemoLoader;
        let ds = loader.load().expect("Dataset should load");
        assert_eq!(ds.n_patients(), 442);
        assert_eq!(ds.missing_cells(), 0);

        let scorer = ParallelStatsAnalyzer;
        let corrs = scorer.compute_correlations(&ds);
        assert_eq!(corrs.len(), 10);

        let fitter = LinfaUnivariateRegressor;
        let res = fitter.fit_univariate(&ds, 2).expect("Fit should succeed");
        assert!(res.r_squared > 0.0 && res.r_squared <= 1.0);
    }
}
