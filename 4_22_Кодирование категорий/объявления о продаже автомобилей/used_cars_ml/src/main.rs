use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

macro_rules! format_py_round {
    ($val:expr) => {{
        let rounded = ($val * 100.0).round() / 100.0;
        if (rounded.fract()).abs() < 1e-9 {
            format!("{:.1}", rounded)
        } else {
            format!("{:.2}", rounded)
        }
    }};
}

macro_rules! map_condition_score {
    ($cond:expr, { $($key:literal => $score:literal),+ $(,)? }) => {
        match $cond.trim().to_lowercase().as_str() {
            $($key => Ok($score),)+
            other => Err(AppError::UnknownCondition(other.to_string())),
        }
    };
}

macro_rules! cut_mileage {
    ($km:expr, [ $( ($low:expr, $high:expr) => $label:expr ),+ $(,)? ]) => {
        match $km {
            $( x if x > $low && x <= $high => Ok($label), )+
            other => Err(AppError::MileageOutOfBounds(other)),
        }
    };
}

#[derive(Error, Debug)]
pub enum AppError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Неизвестное состояние автомобиля: {0}")]
    UnknownCondition(String),
    #[error("Пробег вне допустимых границ (0, 300000]: {0}")]
    MileageOutOfBounds(f64),
    #[error("Топливо '{0}' отсутствует в обучающей таблице")]
    UnknownFuel(String),
    #[error("Ошибка размерности матрицы признаков: {0}")]
    Shape(#[from] ndarray::ShapeError),
    #[error("Ошибка обучения ML-модели: {0}")]
    MlError(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawCarListing {
    pub fuel: String,
    pub condition: String,
    pub km: f64,
    pub price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MileageTier {
    Low,
    Mid,
    High,
}

impl MileageTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            MileageTier::Low => "low",
            MileageTier::Mid => "mid",
            MileageTier::High => "high",
        }
    }

    pub fn all_ordered() -> [MileageTier; 3] {
        [MileageTier::Low, MileageTier::Mid, MileageTier::High]
    }
}

#[derive(Debug, Clone)]
pub struct EnrichedCarListing {
    pub raw: RawCarListing,
    pub condition_score: i32,
    pub mileage: MileageTier,
    pub fuel_one_hot: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct CarsDataFrame {
    pub rows: Vec<EnrichedCarListing>,
    pub fuel_categories: Vec<String>,
    pub base_columns_count: usize,
}

impl CarsDataFrame {
    pub fn shape(&self) -> (usize, usize) {
        let cols = self.base_columns_count + self.fuel_categories.len();
        (self.rows.len(), cols)
    }
}

pub trait ListingRepository {
    fn load(&self) -> Result<Vec<RawCarListing>, AppError>;
}

pub struct CsvListingRepository {
    file_path: String,
}

impl CsvListingRepository {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            file_path: path.as_ref().to_string_lossy().to_string(),
        }
    }
}

impl ListingRepository for CsvListingRepository {
    fn load(&self) -> Result<Vec<RawCarListing>, AppError> {
        let file = File::open(&self.file_path)?;
        let mut reader = csv::Reader::from_reader(file);
        let mut records = Vec::new();
        for result in reader.deserialize() {
            records.push(result?);
        }
        Ok(records)
    }
}

pub trait FeatureEngineer: Send + Sync {
    fn transform(&self, raw_data: Vec<RawCarListing>) -> Result<CarsDataFrame, AppError>;
}

pub struct ParallelCarFeatureEngineer;

impl FeatureEngineer for ParallelCarFeatureEngineer {
    fn transform(&self, raw_data: Vec<RawCarListing>) -> Result<CarsDataFrame, AppError> {
        let fuel_set: BTreeSet<String> = raw_data
            .par_iter()
            .map(|r| r.fuel.trim().to_string())
            .collect();
        let fuel_categories: Vec<String> = fuel_set.into_iter().collect();

        let rows: Result<Vec<EnrichedCarListing>, AppError> = raw_data
            .into_par_iter()
            .map(|raw| {
                let condition_score = map_condition_score!(raw.condition, {
                    "fair" => 1,
                    "good" => 2,
                    "excellent" => 3,
                })?;

                let mileage = cut_mileage!(raw.km, [
                    (0.0, 50_000.0) => MileageTier::Low,
                    (50_000.0, 120_000.0) => MileageTier::Mid,
                    (120_000.0, 300_000.0) => MileageTier::High,
                ])?;

                let trimmed_fuel = raw.fuel.trim();
                let fuel_one_hot: Vec<i32> = fuel_categories
                    .iter()
                    .map(|cat| if cat == trimmed_fuel { 1 } else { 0 })
                    .collect();

                Ok(EnrichedCarListing {
                    raw,
                    condition_score,
                    mileage,
                    fuel_one_hot,
                })
            })
            .collect();

        Ok(CarsDataFrame {
            rows: rows?,
            fuel_categories,
            base_columns_count: 5,
        })
    }
}

pub trait PriceRegressor {
    fn fit_and_evaluate(&self, df: &CarsDataFrame) -> Result<f64, AppError>;
}

pub struct LinfaPriceModel;

impl PriceRegressor for LinfaPriceModel {
    fn fit_and_evaluate(&self, df: &CarsDataFrame) -> Result<f64, AppError> {
        let n_samples = df.rows.len();
        let n_features = 2 + df.fuel_categories.len();

        let mut flat_features = Vec::with_capacity(n_samples * n_features);
        let mut targets = Vec::with_capacity(n_samples);

        for row in &df.rows {
            flat_features.push(row.raw.km / 100_000.0);
            flat_features.push(row.condition_score as f64);
            for &oh in &row.fuel_one_hot {
                flat_features.push(oh as f64);
            }
            targets.push(row.raw.price);
        }

        let x = Array2::from_shape_vec((n_samples, n_features), flat_features)?;
        let y = Array1::from_vec(targets);
        let dataset = Dataset::new(x, y);

        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| AppError::MlError(e.to_string()))?;

        let preds = model.predict(&dataset);
        let r2 = preds
            .r2(&dataset)
            .map_err(|e| AppError::MlError(e.to_string()))?;

        Ok(r2)
    }
}

pub struct SummaryReport {
    pub shape: (usize, usize),
    pub mileage_counts: Vec<(&'static str, usize)>,
    pub selected_fuel: String,
    pub fuel_count: usize,
    pub mean_price: f64,
    pub mean_condition: f64,
    pub model_r2: f64,
}

pub struct UsedCarPipeline<R, E, M> {
    repository: R,
    engineer: E,
    model: M,
}

impl<R: ListingRepository, E: FeatureEngineer, M: PriceRegressor> UsedCarPipeline<R, E, M> {
    pub fn new(repository: R, engineer: E, model: M) -> Self {
        Self {
            repository,
            engineer,
            model,
        }
    }

    pub fn run(&self, target_fuel: &str) -> Result<SummaryReport, AppError> {
        let raw = self.repository.load()?;
        let df = self.engineer.transform(raw)?;

        let mileage_counts: Vec<(&'static str, usize)> = MileageTier::all_ordered()
            .iter()
            .map(|&tier| {
                let count = df.rows.par_iter().filter(|r| r.mileage == tier).count();
                (tier.as_str(), count)
            })
            .collect();

        let fuel_idx = df
            .fuel_categories
            .iter()
            .position(|f| f == target_fuel)
            .ok_or_else(|| AppError::UnknownFuel(target_fuel.to_string()))?;

        let chosen: Vec<&EnrichedCarListing> = df
            .rows
            .par_iter()
            .filter(|r| r.fuel_one_hot[fuel_idx] == 1)
            .collect();

        let fuel_count = chosen.len();
        let (sum_price, sum_cond) = chosen
            .par_iter()
            .map(|r| (r.raw.price, r.condition_score as f64))
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        let mean_price = if fuel_count > 0 {
            sum_price / fuel_count as f64
        } else {
            0.0
        };

        let mean_condition = if fuel_count > 0 {
            sum_cond / fuel_count as f64
        } else {
            0.0
        };

        let model_r2 = self.model.fit_and_evaluate(&df)?;

        Ok(SummaryReport {
            shape: df.shape(),
            mileage_counts,
            selected_fuel: target_fuel.to_string(),
            fuel_count,
            mean_price,
            mean_condition,
            model_r2,
        })
    }
}

fn main() -> Result<(), AppError> {
    let stdin = io::stdin();
    let mut fuel_input = String::new();
    stdin.lock().read_line(&mut fuel_input)?;
    let target_fuel = fuel_input.trim();

    let pipeline = UsedCarPipeline::new(
        CsvListingRepository::new("listings.csv"),
        ParallelCarFeatureEngineer,
        LinfaPriceModel,
    );

    let report = pipeline.run(target_fuel)?;

    println!("Shape: ({}, {})", report.shape.0, report.shape.1);
    println!("mileage");
    for (label, count) in &report.mileage_counts {
        println!("{:<8}{}", label, count);
    }
    println!("Name: count, dtype: int64");
    println!("{} listings: {}", report.selected_fuel, report.fuel_count);
    println!("Mean price: {}", format_py_round!(report.mean_price));
    println!("Mean condition: {}", format_py_round!(report.mean_condition));

    eprintln!(
        "[ML Price Model] LinearRegression R² score: {:.4}",
        report.model_r2
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRepository;

    impl ListingRepository for MockRepository {
        fn load(&self) -> Result<Vec<RawCarListing>, AppError> {
            Ok(vec![
                RawCarListing {
                    fuel: "hybrid".into(),
                    condition: "good".into(),
                    km: 42_000.0,
                    price: 11_500.0,
                },
                RawCarListing {
                    fuel: "hybrid".into(),
                    condition: "fair".into(),
                    km: 85_000.0,
                    price: 9_000.0,
                },
                RawCarListing {
                    fuel: "hybrid".into(),
                    condition: "excellent".into(),
                    km: 110_000.0,
                    price: 11_000.0,
                },
                RawCarListing {
                    fuel: "petrol".into(),
                    condition: "good".into(),
                    km: 95_000.0,
                    price: 8_200.0,
                },
                RawCarListing {
                    fuel: "diesel".into(),
                    condition: "fair".into(),
                    km: 180_000.0,
                    price: 6_500.0,
                },
            ])
        }
    }

    #[test]
    fn test_hybrid_pipeline_matches_pandas_output() {
        let pipeline = UsedCarPipeline::new(
            MockRepository,
            ParallelCarFeatureEngineer,
            LinfaPriceModel,
        );

        let report = pipeline.run("hybrid").expect("Pipeline should succeed");

        assert_eq!(report.shape, (5, 8));
        assert_eq!(
            report.mileage_counts,
            vec![("low", 1), ("mid", 3), ("high", 1)]
        );
        assert_eq!(report.fuel_count, 3);
        assert_eq!(format_py_round!(report.mean_price), "10500.0");
        assert_eq!(format_py_round!(report.mean_condition), "2.0");
    }
}
