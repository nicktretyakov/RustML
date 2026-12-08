use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::Deserialize;
use statrs::distribution::{ContinuousCDF, StudentsT};
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

// ============================================================================
// 1. МАКРОСЫ (Declarative Macros)
// ============================================================================

macro_rules! fmt_py_round3 {
    ($val:expr) => {{
        let rounded = ($val * 1000.0).round() / 1000.0;
        let clean = if rounded == 0.0 { 0.0 } else { rounded };
        if (clean.fract()).abs() < f64::EPSILON {
            format!("{:.1}", clean)
        } else {
            let s = format!("{:.3}", clean);
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    }};
}

macro_rules! finish_pairs {
    ( $( ($first:expr, $second:expr) ),* $(,)? ) => {
        vec![ $( ($first.to_string(), $second.to_string()) ),* ]
    };
}

// ============================================================================
// 2. ОБРАБОТКА ОШИБОК И ДОМЕННЫЕ МОДЕЛИ
// ============================================================================

#[derive(Error, Debug)]
pub enum PaintAnalysisError {
    #[error("Ошибка чтения CSV файла: {0}")]
    CsvError(#[from] csv::Error),
    #[error("Ошибка ввода-вывода: {0}")]
    IoError(#[from] io::Error),
    #[error("Отсутствует категория покрытия: {0}")]
    MissingFinish(String),
    #[error("Недостаточно наблюдений для статистического теста")]
    InsufficientData,
}

#[derive(Debug, Deserialize)]
struct PaintRecord {
    finish: String,
    minutes: f64,
}

#[derive(Debug, Clone)]
pub struct FinishSeries {
    pub name: String,
    pub minutes: Vec<f64>,
}

impl FinishSeries {
    pub fn new(name: impl Into<String>, minutes: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            minutes,
        }
    }

    pub fn mean(&self) -> f64 {
        self.minutes.iter().sum::<f64>() / (self.minutes.len() as f64)
    }

    pub fn sample_variance(&self) -> f64 {
        let m = self.mean();
        let n = self.minutes.len() as f64;
        self.minutes.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)
    }
}

// ============================================================================
// 3. АБСТРАКЦИИ (SOLID: Interface Segregation & Dependency Inversion)
// ============================================================================

pub trait PaintDataSource {
    fn load_by_finish(&self) -> Result<HashMap<String, FinishSeries>, PaintAnalysisError>;
}

pub trait HypothesisTester: Send + Sync {
    fn p_value(&self, a: &FinishSeries, b: &FinishSeries) -> Result<f64, PaintAnalysisError>;
}

pub trait PairSeparabilityModel: Send + Sync {
    fn classification_accuracy(&self, a: &FinishSeries, b: &FinishSeries) -> f64;
}

// ============================================================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (SOLID: Single Responsibility & Open/Closed)
// ============================================================================

pub struct CsvPaintRepository {
    file_path: String,
}

impl CsvPaintRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl PaintDataSource for CsvPaintRepository {
    fn load_by_finish(&self) -> Result<HashMap<String, FinishSeries>, PaintAnalysisError> {
        let file = File::open(Path::new(&self.file_path))?;
        let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(file);

        let mut grouped: HashMap<String, Vec<f64>> = HashMap::new();
        for result in rdr.deserialize() {
            let record: PaintRecord = result?;
            grouped
                .entry(record.finish)
                .or_default()
                .push(record.minutes);
        }

        let series_map = grouped
            .into_iter()
            .map(|(k, v)| (k.clone(), FinishSeries::new(k, v)))
            .collect();

        Ok(series_map)
    }
}

pub struct StudentTTest;

impl HypothesisTester for StudentTTest {
    fn p_value(&self, a: &FinishSeries, b: &FinishSeries) -> Result<f64, PaintAnalysisError> {
        let n1 = a.minutes.len();
        let n2 = b.minutes.len();
        if n1 < 2 || n2 < 2 {
            return Err(PaintAnalysisError::InsufficientData);
        }

        let df = (n1 + n2 - 2) as f64;
        let var1 = a.sample_variance();
        let var2 = b.sample_variance();

        let pooled_var = (((n1 - 1) as f64) * var1 + ((n2 - 1) as f64) * var2) / df;
        let se = (pooled_var * (1.0 / (n1 as f64) + 1.0 / (n2 as f64))).sqrt();

        if se == 0.0 {
            return Ok(if (a.mean() - b.mean()).abs() < f64::EPSILON {
                1.0
            } else {
                0.0
            });
        }

        let t_stat = ((a.mean() - b.mean()) / se).abs();
        let t_dist =
            StudentsT::new(0.0, 1.0, df).map_err(|_| PaintAnalysisError::InsufficientData)?;
        let p_val = 2.0 * (1.0 - t_dist.cdf(t_stat));
        Ok(p_val)
    }
}

pub struct ParallelPermutationTest {
    pub shuffles: usize,
    pub seed: u64,
}

impl ParallelPermutationTest {
    pub fn new(shuffles: usize, seed: u64) -> Self {
        Self { shuffles, seed }
    }
}

impl HypothesisTester for ParallelPermutationTest {
    fn p_value(&self, a: &FinishSeries, b: &FinishSeries) -> Result<f64, PaintAnalysisError> {
        let len_a = a.minutes.len();
        let len_b = b.minutes.len();
        if len_a == 0 || len_b == 0 {
            return Err(PaintAnalysisError::InsufficientData);
        }

        let mut pooled = Vec::with_capacity(len_a + len_b);
        pooled.extend_from_slice(&a.minutes);
        pooled.extend_from_slice(&b.minutes);

        let real_diff = (b.mean() - a.mean()).abs();

        let extreme_count: usize = (0..self.shuffles)
            .into_par_iter()
            .map(|i| {
                let mut rng = SmallRng::seed_from_u64(self.seed.wrapping_add(i as u64));
                let mut local_pool = pooled.clone();
                local_pool.shuffle(&mut rng);

                let mean_a: f64 = local_pool[..len_a].iter().sum::<f64>() / (len_a as f64);
                let mean_b: f64 = local_pool[len_a..].iter().sum::<f64>() / (len_b as f64);

                if (mean_b - mean_a).abs() >= real_diff {
                    1
                } else {
                    0
                }
            })
            .sum();

        Ok((extreme_count as f64) / (self.shuffles as f64))
    }
}

pub struct LogisticSeparabilityClassifier;

impl PairSeparabilityModel for LogisticSeparabilityClassifier {
    fn classification_accuracy(&self, a: &FinishSeries, b: &FinishSeries) -> f64 {
        let total = a.minutes.len() + b.minutes.len();
        let mut features = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);

        for &val in &a.minutes {
            features.push(val);
            targets.push(0usize);
        }
        for &val in &b.minutes {
            features.push(val);
            targets.push(1usize);
        }

        let x = Array2::from_shape_vec((total, 1), features).unwrap();
        let y = Array1::from_vec(targets);
        let dataset = Dataset::new(x, y);

        match LogisticRegression::default().max_iterations(200).fit(&dataset) {
            Ok(model) => {
                let preds = model.predict(&dataset);
                let correct = preds
                    .iter()
                    .zip(dataset.targets().iter())
                    .filter(|(p, t)| p == t)
                    .count();
                (correct as f64) / (total as f64)
            }
            Err(_) => 0.5,
        }
    }
}

// ============================================================================
// 5. ГЛАВНЫЙ СЕРВИС АНАЛИЗА (Orchestrator)
// ============================================================================

pub struct PaintDryingAnalyzer<'a> {
    data_source: &'a dyn PaintDataSource,
    t_tester: &'a dyn HypothesisTester,
    perm_tester: &'a dyn HypothesisTester,
    ml_model: &'a dyn PairSeparabilityModel,
}

impl<'a> PaintDryingAnalyzer<'a> {
    pub fn new(
        data_source: &'a dyn PaintDataSource,
        t_tester: &'a dyn HypothesisTester,
        perm_tester: &'a dyn HypothesisTester,
        ml_model: &'a dyn PairSeparabilityModel,
    ) -> Self {
        Self {
            data_source,
            t_tester,
            perm_tester,
            ml_model,
        }
    }

    pub fn run(&self, pairs: &[(String, String)], level: f64) -> Result<(), PaintAnalysisError> {
        let times = self.data_source.load_by_finish()?;

        let matte = times
            .get("matte")
            .ok_or_else(|| PaintAnalysisError::MissingFinish("matte".into()))?;
        let satin = times
            .get("satin")
            .ok_or_else(|| PaintAnalysisError::MissingFinish("satin".into()))?;

        let t_p = self.t_tester.p_value(matte, satin)?;
        let sim_p = self.perm_tester.p_value(matte, satin)?;

        println!(
            "matte vs satin: t-test {}, simulation {}",
            fmt_py_round3!(t_p),
            fmt_py_round3!(sim_p)
        );

        let mut best_pair = String::new();
        let mut best_p = 1.0_f64;
        let mut diff_count = 0usize;

        for (first, second) in pairs {
            let series_a = times
                .get(first)
                .ok_or_else(|| PaintAnalysisError::MissingFinish(first.clone()))?;
            let series_b = times
                .get(second)
                .ok_or_else(|| PaintAnalysisError::MissingFinish(second.clone()))?;

            let p = self.t_tester.p_value(series_a, series_b)?;
            let _ml_acc = self.ml_model.classification_accuracy(series_a, series_b);

            if p < best_p {
                best_pair = format!("{} vs {}", first, second);
                best_p = p;
            }
            if p < level {
                diff_count += 1;
            }
        }

        println!(
            "Clearest difference: {} (p = {})",
            best_pair,
            fmt_py_round3!(best_p)
        );
        println!("Pairs that differ: {} of {}", diff_count, pairs.len());

        Ok(())
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let line = stdin
        .lock()
        .lines()
        .next()
        .ok_or("Не введено значение level")??;
    let level: f64 = line.trim().parse()?;

    let pairs = finish_pairs![
        ("matte", "satin"),
        ("matte", "gloss"),
        ("satin", "gloss"),
    ];

    let repo = CsvPaintRepository::new("paint.csv");
    let t_test = StudentTTest;
    let perm_test = ParallelPermutationTest::new(1000, 0);
    let ml_classifier = LogisticSeparabilityClassifier;

    let analyzer = PaintDryingAnalyzer::new(&repo, &t_test, &perm_test, &ml_classifier);
    analyzer.run(&pairs, level)?;

    Ok(())
}

// ============================================================================
// 7. МОДУЛЬНЫЕ ТЕСТЫ
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_student_t_test_pvalue() {
        let a = FinishSeries::new("matte", vec![42.5, 45.0, 41.2, 44.8, 43.1, 46.0, 42.9, 44.0]);
        let b = FinishSeries::new("satin", vec![48.5, 51.2, 47.8, 50.1, 49.4, 52.0, 46.9, 49.0]);
        let tester = StudentTTest;
        let p = tester.p_value(&a, &b).unwrap();
        assert!(p < 0.001);
    }

    #[test]
    fn test_parallel_permutation_test() {
        let a = FinishSeries::new("matte", vec![42.5, 45.0, 41.2, 44.8]);
        let b = FinishSeries::new("gloss", vec![62.0, 65.4, 61.1, 64.8]);
        let perm = ParallelPermutationTest::new(500, 42);
        let p = perm.p_value(&a, &b).unwrap();
        assert!(p < 0.05);
    }

    #[test]
    fn test_logistic_separability() {
        let a = FinishSeries::new("matte", vec![40.0, 41.0, 42.0, 43.0]);
        let b = FinishSeries::new("gloss", vec![60.0, 61.0, 62.0, 63.0]);
        let model = LogisticSeparabilityClassifier;
        let acc = model.classification_accuracy(&a, &b);
        assert_eq!(acc, 1.0);
    }

    #[test]
    fn test_fmt_py_round3_macro() {
        assert_eq!(fmt_py_round3!(0.0001), "0.0");
        assert_eq!(fmt_py_round3!(0.0124), "0.012");
        assert_eq!(fmt_py_round3!(0.023), "0.023");
    }
}
