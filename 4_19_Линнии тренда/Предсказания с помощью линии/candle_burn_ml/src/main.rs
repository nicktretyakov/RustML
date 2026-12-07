use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::io::{self, BufRead};
use std::sync::Arc;
use thiserror::Error;

/// Макрос для декларативного создания обучающего набора данных из срезов признаков и целей.
macro_rules! candle_dataset {
    ($x:expr, $y:expr) => {{
        let features: Vec<f64> = $x.to_vec();
        let targets: Vec<f64> = $y.to_vec();
        CandleMeasurements::new(features, targets)
    }};
}

/// Макрос для параллельного вычисления границ (min и max) с помощью Rayon.
macro_rules! parallel_bounds {
    ($slice:expr) => {{
        let min_val = $slice
            .par_iter()
            .cloned()
            .reduce(|| f64::INFINITY, f64::min);
        let max_val = $slice
            .par_iter()
            .cloned()
            .reduce(|| f64::NEG_INFINITY, f64::max);
        (min_val, max_val)
    }};
}

/// Кастомные ошибки приложения (SRP).
#[derive(Error, Debug)]
pub enum PredictionError {
    #[error("Ошибка чтения ввода: {0}")]
    IoError(#[from] io::Error),
    #[error("Некорректный формат числа: {0}")]
    ParseError(#[from] std::num::ParseFloatError),
    #[error("Ошибка обучения модели: {0}")]
    ModelError(String),
}

/// Структура хранения измерений свечи (Инкапсуляция данных).
#[derive(Debug, Clone)]
pub struct CandleMeasurements {
    hours: Vec<f64>,
    heights: Vec<f64>,
}

impl CandleMeasurements {
    pub fn new(hours: Vec<f64>, heights: Vec<f64>) -> Self {
        assert_eq!(
            hours.len(),
            heights.len(),
            "Количество часов и измерений высоты должно совпадать"
        );
        Self { hours, heights }
    }

    pub fn hours(&self) -> &[f64] {
        &self.hours
    }

    pub fn heights(&self) -> &[f64] {
        &self.heights
    }
}

/// Абстракция модели прогнозирования (ISP & DIP).
pub trait HeightPredictor: Send + Sync {
    fn predict(&self, hour: f64) -> f64;
}

/// Абстракция проверки попадания значения в диапазон данных (ISP & DIP).
pub trait RangeValidator: Send + Sync {
    fn is_inside(&self, hour: f64) -> bool;
}

/// Реализация модели на базе линейной регрессии из крейта `linfa-linear` (OCP).
pub struct LinfaCandleRegressor {
    slope: f64,
    intercept: f64,
}

impl LinfaCandleRegressor {
    pub fn fit(data: &CandleMeasurements) -> Result<Self, PredictionError> {
        let n = data.hours().len();
        let x = Array2::from_shape_vec((n, 1), data.hours().to_vec())
            .map_err(|e| PredictionError::ModelError(e.to_string()))?;
        let y = Array1::from_vec(data.heights().to_vec());

        let dataset = Dataset::new(x, y);
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| PredictionError::ModelError(e.to_string()))?;

        let slope = model.params()[0];
        let intercept = model.intercept();

        Ok(Self { slope, intercept })
    }
}

impl HeightPredictor for LinfaCandleRegressor {
    fn predict(&self, hour: f64) -> f64 {
        self.slope * hour + self.intercept
    }
}

/// Валидатор диапазона значений с многопоточным поиском минимума и максимума (SRP).
pub struct ParallelRangeValidator {
    min_hour: f64,
    max_hour: f64,
}

impl ParallelRangeValidator {
    pub fn new(hours: &[f64]) -> Self {
        let (min_hour, max_hour) = parallel_bounds!(hours);
        Self { min_hour, max_hour }
    }
}

impl RangeValidator for ParallelRangeValidator {
    fn is_inside(&self, hour: f64) -> bool {
        hour >= self.min_hour && hour <= self.max_hour
    }
}

/// Сервис-оркестратор для выполнения прогноза и валидации (DIP).
pub struct CandleAnalysisService {
    predictor: Arc<dyn HeightPredictor>,
    validator: Arc<dyn RangeValidator>,
}

impl CandleAnalysisService {
    pub fn new(predictor: Arc<dyn HeightPredictor>, validator: Arc<dyn RangeValidator>) -> Self {
        Self {
            predictor,
            validator,
        }
    }

    /// Выполняет прогноз и проверку диапазона параллельно в пуле потоков Rayon.
    pub fn evaluate(&self, new_hours: f64) -> (f64, bool) {
        let predictor = Arc::clone(&self.predictor);
        let validator = Arc::clone(&self.validator);

        rayon::join(
            move || predictor.predict(new_hours),
            move || validator.is_inside(new_hours),
        )
    }
}

/// Чтение входного числа с консоли (SRP).
fn read_new_hours() -> Result<f64, PredictionError> {
    let stdin = io::stdin();
    let line = stdin
        .lock()
        .lines()
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "Пустой ввод"))??;
    let value = line.trim().parse::<f64>()?;
    Ok(value)
}

fn main() -> Result<(), PredictionError> {
    let measurements = candle_dataset!(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [20.0, 18.4, 17.1, 15.3, 13.9, 12.2, 10.8]
    );

    let regressor = Arc::new(LinfaCandleRegressor::fit(&measurements)?);
    let validator = Arc::new(ParallelRangeValidator::new(measurements.hours()));
    let service = CandleAnalysisService::new(regressor, validator);

    let new_hours = read_new_hours()?;
    let (predicted, is_inside) = service.evaluate(new_hours);

    let status = if is_inside { "yes" } else { "no" };
    println!("Predicted height: {:.2} cm", predicted);
    println!("Inside the data: {}", status);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_service() -> CandleAnalysisService {
        let measurements = candle_dataset!(
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [20.0, 18.4, 17.1, 15.3, 13.9, 12.2, 10.8]
        );
        let regressor = Arc::new(LinfaCandleRegressor::fit(&measurements).unwrap());
        let validator = Arc::new(ParallelRangeValidator::new(measurements.hours()));
        CandleAnalysisService::new(regressor, validator)
    }

    #[test]
    fn test_prediction_inside_bounds() {
        let service = build_service();
        let (predicted, is_inside) = service.evaluate(4.5);
        assert_eq!(format!("{:.2}", predicted), "13.07");
        assert!(is_inside);
    }

    #[test]
    fn test_prediction_boundaries_inclusive() {
        let service = build_service();
        let (_, inside_min) = service.evaluate(0.0);
        let (_, inside_max) = service.evaluate(6.0);
        assert!(inside_min);
        assert!(inside_max);
    }

    #[test]
    fn test_prediction_outside_bounds() {
        let service = build_service();
        let (_, inside_below) = service.evaluate(-0.5);
        let (_, inside_above) = service.evaluate(7.5);
        assert!(!inside_below);
        assert!(!inside_above);
    }
}
