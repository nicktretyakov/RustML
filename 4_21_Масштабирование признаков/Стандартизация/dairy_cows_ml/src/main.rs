use linfa::prelude::*;
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::io::{self, BufRead};
use thiserror::Error;

macro_rules! dairy_dataset {
    (
        features: [$($feat:expr),+ $(,)?],
        rows: [ $( [$($val:expr),+ $(,)?] ),+ $(,)? ]
    ) => {{
        let feature_names: Vec<String> = vec![$($feat.to_string()),+];
        let raw_rows: Vec<Vec<f64>> = vec![ $( vec![$($val as f64),+] ),+ ];
        let n_rows = raw_rows.len();
        let n_cols = feature_names.len();
        let flat: Vec<f64> = raw_rows.into_iter().flatten().collect();
        let matrix = Array2::from_shape_vec((n_rows, n_cols), flat)
            .expect("Некорректная размерность матрицы признаков");
        (feature_names, matrix)
    }};
}

macro_rules! format_numpy_vec {
    ($arr:expr) => {{
        let parts: Vec<String> = $arr
            .iter()
            .map(|&v| {
                let rounded = (v * 100.0).round() / 100.0;
                let clean = if rounded.abs() < 1e-9 { 0.0 } else { rounded };
                let s = format!("{:.2}", clean);
                let trimmed = s.trim_end_matches('0');
                trimmed.to_string()
            })
            .collect();
        format!("[{}]", parts.join(" "))
    }};
}

#[derive(Debug, Error)]
pub enum DairyError {
    #[error("Ошибка чтения ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Ожидалось целое неотрицательное число (индекс коровы), получено: '{0}'")]
    ParseIndex(String),
    #[error("Индекс коровы {index} выходит за пределы стада (0..{max})")]
    IndexOutOfBounds { index: usize, max: usize },
    #[error("Ошибка обучения ML-скейлера: {0}")]
    MlScaling(String),
}

#[derive(Debug, Clone)]
pub struct HerdData {
    features: Vec<String>,
    observations: Array2<f64>,
}

impl HerdData {
    pub fn new(features: Vec<String>, observations: Array2<f64>) -> Self {
        Self {
            features,
            observations,
        }
    }

    pub fn observations(&self) -> &Array2<f64> {
        &self.observations
    }

    pub fn features(&self) -> &[String] {
        &self.features
    }

    pub fn count(&self) -> usize {
        self.observations.nrows()
    }
}

pub trait FeatureStandardizer {
    fn standardize(&self, x: &Array2<f64>) -> Result<Array2<f64>, DairyError>;
}

pub struct LinfaStandardizer;

impl FeatureStandardizer for LinfaStandardizer {
    fn standardize(&self, x: &Array2<f64>) -> Result<Array2<f64>, DairyError> {
        let dummy_targets = Array1::<f64>::zeros(x.nrows());
        let dataset = DatasetBase::new(x.clone(), dummy_targets);

        let scaler = LinearScaler::standard()
            .fit(&dataset)
            .map_err(|e| DairyError::MlScaling(e.to_string()))?;

        let transformed = scaler.transform(dataset);
        Ok(transformed.records().clone())
    }
}

pub trait ColumnStatsCalculator {
    fn column_means(&self, matrix: &Array2<f64>) -> Array1<f64>;
    fn column_stds(&self, matrix: &Array2<f64>) -> Array1<f64>;
}

pub struct ParallelStatsCalculator;

impl ColumnStatsCalculator for ParallelStatsCalculator {
    fn column_means(&self, matrix: &Array2<f64>) -> Array1<f64> {
        let n_cols = matrix.ncols();
        let means: Vec<f64> = (0..n_cols)
            .into_par_iter()
            .map(|col_idx| {
                let col = matrix.index_axis(Axis(1), col_idx);
                col.mean().unwrap_or(0.0)
            })
            .collect();
        Array1::from_vec(means)
    }

    fn column_stds(&self, matrix: &Array2<f64>) -> Array1<f64> {
        let n_cols = matrix.ncols();
        let stds: Vec<f64> = (0..n_cols)
            .into_par_iter()
            .map(|col_idx| {
                let col = matrix.index_axis(Axis(1), col_idx);
                col.std(0.0)
            })
            .collect();
        Array1::from_vec(stds)
    }
}

#[derive(Debug, PartialEq)]
pub struct AnomalyReport {
    pub cow_index: usize,
    pub feature_name: String,
    pub abs_z_score: f64,
    pub direction: &'static str,
}

impl AnomalyReport {
    pub fn format_summary(&self) -> String {
        format!(
            "Cow {} stands out by {}: {:.2} std {} the herd",
            self.cow_index, self.feature_name, self.abs_z_score, self.direction
        )
    }
}

pub struct HerdAnomalyAnalyzer<'a, S, C>
where
    S: FeatureStandardizer,
    C: ColumnStatsCalculator,
{
    standardizer: &'a S,
    stats_calculator: &'a C,
}

impl<'a, S, C> HerdAnomalyAnalyzer<'a, S, C>
where
    S: FeatureStandardizer,
    C: ColumnStatsCalculator,
{
    pub fn new(standardizer: &'a S, stats_calculator: &'a C) -> Self {
        Self {
            standardizer,
            stats_calculator,
        }
    }

    pub fn analyze(
        &self,
        herd: &HerdData,
        cow_idx: usize,
    ) -> Result<(Array1<f64>, Array1<f64>, AnomalyReport), DairyError> {
        if cow_idx >= herd.count() {
            return Err(DairyError::IndexOutOfBounds {
                index: cow_idx,
                max: herd.count(),
            });
        }

        let z_matrix = self.standardizer.standardize(herd.observations())?;
        let means = self.stats_calculator.column_means(&z_matrix);
        let stds = self.stats_calculator.column_stds(&z_matrix);

        let cow_z = z_matrix.row(cow_idx);

        let (best_pos, best_z) = cow_z
            .as_slice()
            .unwrap()
            .par_iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(idx, &val)| (idx, val))
            .unwrap_or((0, 0.0));

        let side = if best_z > 0.0 { "above" } else { "below" };

        let report = AnomalyReport {
            cow_index: cow_idx,
            feature_name: herd.features()[best_pos].clone(),
            abs_z_score: best_z.abs(),
            direction: side,
        };

        Ok((means, stds, report))
    }
}

fn read_cow_index() -> Result<usize, DairyError> {
    let stdin = io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line)?;
    let trimmed = line.trim();
    trimmed
        .parse::<usize>()
        .map_err(|_| DairyError::ParseIndex(trimmed.to_string()))
}

fn main() -> Result<(), DairyError> {
    let (features, cows) = dairy_dataset! {
        features: ["milk", "weight", "age"],
        rows: [
            [28, 610, 6],
            [22, 540, 3],
            [35, 680, 6],
            [31, 590, 9],
            [19, 650, 4],
            [26, 520, 2],
            [30, 600, 7],
        ]
    };

    let k = read_cow_index()?;

    let herd = HerdData::new(features, cows);
    let standardizer = LinfaStandardizer;
    let stats_calculator = ParallelStatsCalculator;
    let analyzer = HerdAnomalyAnalyzer::new(&standardizer, &stats_calculator);

    let (means, stds, report) = analyzer.analyze(&herd, k)?;

    println!("Column means: {}", format_numpy_vec!(means));
    println!("Column stds: {}", format_numpy_vec!(stds));
    println!("{}", report.format_summary());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cow_2_anomaly() {
        let (features, cows) = dairy_dataset! {
            features: ["milk", "weight", "age"],
            rows: [
                [28, 610, 6],
                [22, 540, 3],
                [35, 680, 6],
                [31, 590, 9],
                [19, 650, 4],
                [26, 520, 2],
                [30, 600, 7],
            ]
        };

        let herd = HerdData::new(features, cows);
        let standardizer = LinfaStandardizer;
        let stats_calculator = ParallelStatsCalculator;
        let analyzer = HerdAnomalyAnalyzer::new(&standardizer, &stats_calculator);

        let (means, stds, report) = analyzer.analyze(&herd, 2).unwrap();

        assert_eq!(format_numpy_vec!(means), "[0. 0. 0.]");
        assert_eq!(format_numpy_vec!(stds), "[1. 1. 1.]");
        assert_eq!(
            report.format_summary(),
            "Cow 2 stands out by weight: 1.54 std above the herd"
        );
    }

    #[test]
    fn test_cow_5_below_herd() {
        let (features, cows) = dairy_dataset! {
            features: ["milk", "weight", "age"],
            rows: [
                [28, 610, 6],
                [22, 540, 3],
                [35, 680, 6],
                [31, 590, 9],
                [19, 650, 4],
                [26, 520, 2],
                [30, 600, 7],
            ]
        };

        let herd = HerdData::new(features, cows);
        let standardizer = LinfaStandardizer;
        let stats_calculator = ParallelStatsCalculator;
        let analyzer = HerdAnomalyAnalyzer::new(&standardizer, &stats_calculator);

        let (_, _, report) = analyzer.analyze(&herd, 5).unwrap();
        assert_eq!(
            report.format_summary(),
            "Cow 5 stands out by weight: 1.49 std below the herd"
        );
    }
}
