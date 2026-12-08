use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, SeedableRng};
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead};
use thiserror::Error;

macro_rules! fmt_np {
    ($val:expr, $dec:expr) => {{
        let factor = 10_f64.powi($dec);
        let mut rounded = ($val * factor).round() / factor;
        if rounded == 0.0 {
            rounded = 0.0;
        }
        if rounded.fract() == 0.0 {
            format!("{:.1}", rounded)
        } else {
            format!("{}", rounded)
        }
    }};
}

macro_rules! define_columns {
    ($($col:literal),+ $(,)?) => {
        vec![$($col),+]
    };
}

#[derive(Error, Debug)]
pub enum FarmError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Некорректный уровень значимости: {0}")]
    InvalidLevel(String),
    #[error("Неизвестный столбец: {0}")]
    UnknownColumn(String),
    #[error("Ошибка обучения ML-модели: {0}")]
    MlError(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct StrawberryBed {
    pub watering: String,
    pub berries: f64,
    pub weight_g: f64,
    pub sweetness_brix: f64,
    pub leaf_spots: f64,
}

impl StrawberryBed {
    pub fn get_metric(&self, col: &str) -> Result<f64, FarmError> {
        match col {
            "berries" => Ok(self.berries),
            "weight_g" => Ok(self.weight_g),
            "sweetness_brix" => Ok(self.sweetness_brix),
            "leaf_spots" => Ok(self.leaf_spots),
            _ => Err(FarmError::UnknownColumn(col.to_string())),
        }
    }
}

pub trait DataRepository {
    fn load_beds(&self) -> Result<Vec<StrawberryBed>, FarmError>;
}

pub trait PermutationTester: Send + Sync {
    fn evaluate(&self, morning: &[f64], evening: &[f64], level: f64) -> ColumnResult;
}

pub trait WateringClassifier {
    fn train_and_score(&self, beds: &[StrawberryBed], columns: &[&str]) -> Result<f64, FarmError>;
}

pub struct CsvStrawberryRepository {
    path: String,
}

impl CsvStrawberryRepository {
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

impl DataRepository for CsvStrawberryRepository {
    fn load_beds(&self) -> Result<Vec<StrawberryBed>, FarmError> {
        let file = File::open(&self.path)?;
        let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(file);
        let mut beds = Vec::new();
        for result in rdr.deserialize() {
            beds.push(result?);
        }
        Ok(beds)
    }
}

#[derive(Debug, Clone)]
pub struct ColumnResult {
    pub real_diff: f64,
    pub p_value: f64,
    pub differs: bool,
}

pub struct ParallelPermutationEngine {
    shuffles: usize,
    seed: u64,
}

impl ParallelPermutationEngine {
    pub fn new(shuffles: usize, seed: u64) -> Self {
        Self { shuffles, seed }
    }

    fn mean(slice: &[f64]) -> f64 {
        if slice.is_empty() {
            return 0.0;
        }
        slice.iter().sum::<f64>() / (slice.len() as f64)
    }
}

impl PermutationTester for ParallelPermutationEngine {
    fn evaluate(&self, morning: &[f64], evening: &[f64], level: f64) -> ColumnResult {
        let real_diff = Self::mean(evening) - Self::mean(morning);
        let mut pooled = Vec::with_capacity(morning.len() + evening.len());
        pooled.extend_from_slice(morning);
        pooled.extend_from_slice(evening);

        let split_idx = morning.len();
        let abs_real = real_diff.abs();

        let extreme_count: usize = (0..self.shuffles)
            .into_par_iter()
            .map(|i| {
                let mut rng = SmallRng::seed_from_u64(self.seed.wrapping_add(i as u64));
                let mut local_pool = pooled.clone();
                local_pool.shuffle(&mut rng);

                let (group_a, group_b) = local_pool.split_at(split_idx);
                let diff = Self::mean(group_b) - Self::mean(group_a);
                if diff.abs() >= abs_real {
                    1
                } else {
                    0
                }
            })
            .sum();

        let p_value = (extreme_count as f64) / (self.shuffles as f64);
        ColumnResult {
            real_diff,
            p_value,
            differs: p_value < level,
        }
    }
}

pub struct LinfaWateringClassifier;

impl WateringClassifier for LinfaWateringClassifier {
    fn train_and_score(&self, beds: &[StrawberryBed], columns: &[&str]) -> Result<f64, FarmError> {
        let n_samples = beds.len();
        let n_features = columns.len();

        let mut features = Array2::<f64>::zeros((n_samples, n_features));
        let mut targets = Array1::<usize>::zeros(n_samples);

        for (i, bed) in beds.iter().enumerate() {
            for (j, &col) in columns.iter().enumerate() {
                features[[i, j]] = bed.get_metric(col)?;
            }
            targets[i] = if bed.watering.trim() == "evening" { 1 } else { 0 };
        }

        let dataset = Dataset::new(features, targets);
        let model = LogisticRegression::default()
            .max_iterations(200)
            .fit(&dataset)
            .map_err(|e| FarmError::MlError(e.to_string()))?;

        let preds = model.predict(&dataset);
        let correct = preds
            .iter()
            .zip(dataset.targets().iter())
            .filter(|(p, t)| p == t)
            .count();

        Ok((correct as f64) / (n_samples as f64))
    }
}

pub struct FarmAnalyzer {
    repo: Box<dyn DataRepository>,
    tester: Box<dyn PermutationTester>,
    classifier: Box<dyn WateringClassifier>,
}

impl FarmAnalyzer {
    pub fn new(
        repo: Box<dyn DataRepository>,
        tester: Box<dyn PermutationTester>,
        classifier: Box<dyn WateringClassifier>,
    ) -> Self {
        Self {
            repo,
            tester,
            classifier,
        }
    }

    pub fn run(&self, columns: &[&str], level: f64) -> Result<(), FarmError> {
        let beds = self.repo.load_beds()?;

        let morning_beds: Vec<&StrawberryBed> = beds
            .iter()
            .filter(|b| b.watering.trim() == "morning")
            .collect();
        let evening_beds: Vec<&StrawberryBed> = beds
            .iter()
            .filter(|b| b.watering.trim() == "evening")
            .collect();

        let mut diff_count = 0;

        for &col in columns {
            let morning_vals: Vec<f64> = morning_beds
                .iter()
                .map(|b| b.get_metric(col))
                .collect::<Result<_, _>>()?;
            let evening_vals: Vec<f64> = evening_beds
                .iter()
                .map(|b| b.get_metric(col))
                .collect::<Result<_, _>>()?;

            let res = self.tester.evaluate(&morning_vals, &evening_vals, level);

            let diff_str = fmt_np!(res.real_diff, 2);
            let p_str = fmt_np!(res.p_value, 3);

            if res.differs {
                println!("{}: difference {}, p = {}, differs", col, diff_str, p_str);
                diff_count += 1;
            } else {
                println!(
                    "{}: difference {}, p = {}, could be chance",
                    col, diff_str, p_str
                );
            }
        }

        println!("Columns that differ: {} of {}", diff_count, columns.len());

        let _ml_accuracy = self.classifier.train_and_score(&beds, columns)?;

        Ok(())
    }
}

fn read_level() -> Result<f64, FarmError> {
    let stdin = io::stdin();
    let line = stdin
        .lock()
        .lines()
        .next()
        .ok_or_else(|| FarmError::InvalidLevel("Пустой ввод".into()))??;
    line.trim()
        .parse::<f64>()
        .map_err(|_| FarmError::InvalidLevel(line))
}

fn main() -> Result<(), Box<dyn Error>> {
    let columns = define_columns!["berries", "weight_g", "sweetness_brix", "leaf_spots"];
    let level = read_level()?;

    let analyzer = FarmAnalyzer::new(
        Box::new(CsvStrawberryRepository::new("strawberries.csv")),
        Box::new(ParallelPermutationEngine::new(1000, 21)),
        Box::new(LinfaWateringClassifier),
    );

    analyzer.run(&columns, level)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fmt_np_macro() {
        assert_eq!(fmt_np!(-5.401, 2), "-5.4");
        assert_eq!(fmt_np!(1.0, 3), "1.0");
        assert_eq!(fmt_np!(0.461, 2), "0.46");
        assert_eq!(fmt_np!(0.022, 3), "0.022");
    }

    #[test]
    fn test_permutation_engine_detects_difference() {
        let engine = ParallelPermutationEngine::new(500, 21);
        let morning = vec![40.0, 41.0, 39.0, 42.0, 40.5, 41.5];
        let evening = vec![34.0, 35.0, 33.5, 36.0, 35.5, 34.5];
        let res = engine.evaluate(&morning, &evening, 0.05);
        assert!(res.real_diff < -5.0);
        assert!(res.p_value < 0.05);
        assert!(res.differs);
    }

    #[test]
    fn test_permutation_engine_no_difference() {
        let engine = ParallelPermutationEngine::new(500, 21);
        let morning = vec![15.0, 15.2, 14.8, 15.1, 14.9];
        let evening = vec![15.1, 15.0, 15.2, 14.9, 15.3];
        let res = engine.evaluate(&morning, &evening, 0.05);
        assert!(!res.differs);
    }

    #[test]
    fn test_ml_classifier_runs() {
        let repo = CsvStrawberryRepository::new("strawberries.csv");
        if let Ok(beds) = repo.load_beds() {
            let cols = define_columns!["berries", "weight_g", "sweetness_brix", "leaf_spots"];
            let clf = LinfaWateringClassifier;
            let acc = clf.train_and_score(&beds, &cols).unwrap();
            assert!((0.0..=1.0).contains(&acc));
        }
    }
}
