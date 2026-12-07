use anyhow::{Context, Result};
use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

// ============================================================================
// 1. МАКРОСЫ (DRY и декларативное форматирование/валидация)
// ============================================================================

/// Макрос для определения строгих типов-обёрток (Newtype) над числовыми признаками
macro_rules! define_metric {
    ($name:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Deserialize)]
        pub struct $name(pub f64);

        impl $name {
            pub fn value(self) -> f64 {
                self.0
            }
        }
    };
}

/// Макрос для округления числа до заданного количества знаков после запятой
macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        let rounded = ($val * factor).round() / factor;
        if rounded == 0.0 {
            0.0
        } else {
            rounded
        }
    }};
}

/// Макрос для формирования списка анализируемых столбцов
macro_rules! feature_columns {
    ($($col:expr),+ $(,)?) => {
        vec![$($col.to_string()),+]
    };
}

// ============================================================================
// 2. ДОМЕННЫЕ МОДЕЛИ (ООП: инкапсуляция данных полёта и результатов ML)
// ============================================================================

define_metric!(PayloadGrams);
define_metric!(WindKmh);
define_metric!(FlightMinutes);

/// Запись об одном испытательном полёте дрона
#[derive(Debug, Clone, Deserialize)]
pub struct FlightRecord {
    pub payload_g: PayloadGrams,
    pub wind_kmh: WindKmh,
    pub flight_min: FlightMinutes,
}

/// Табличный датасет с индексированными числовыми столбцами
#[derive(Debug, Clone)]
pub struct FlightDataset {
    columns: HashMap<String, Array1<f64>>,
    target: Array1<f64>,
    target_name: String,
}

impl FlightDataset {
    pub fn from_records(records: &[FlightRecord], target_name: &str) -> Result<Self> {
        anyhow::ensure!(!records.is_empty(), "Набор данных drones.csv пуст");

        let payload = Array1::from_iter(records.iter().map(|r| r.payload_g.value()));
        let wind = Array1::from_iter(records.iter().map(|r| r.wind_kmh.value()));
        let flight = Array1::from_iter(records.iter().map(|r| r.flight_min.value()));

        let mut columns = HashMap::new();
        columns.insert("payload_g".to_string(), payload);
        columns.insert("wind_kmh".to_string(), wind);

        Ok(Self {
            columns,
            target: flight,
            target_name: target_name.to_string(),
        })
    }

    pub fn feature(&self, name: &str) -> Result<&Array1<f64>> {
        self.columns
            .get(name)
            .with_context(|| format!("Столбец '{name}' не найден в датасете"))
    }

    pub fn target(&self) -> &Array1<f64> {
        &self.target
    }

    pub fn target_name(&self) -> &str {
        &self.target_name
    }
}

/// Результат обучения одномерной линейной регрессии для конкретного признака
#[derive(Debug, Clone)]
pub struct LinearFitResult {
    pub feature_name: String,
    pub target_name: String,
    pub slope: f64,
    pub intercept: f64,
    pub ssr: f64,
}

impl LinearFitResult {
    /// Форматирует строку вывода строго по спецификации задачи:
    /// наклон — 3 знака, свободный член и SSR — 2 знака
    pub fn format_summary(&self) -> String {
        let slope_r = round_to!(self.slope, 3);
        let intercept_r = round_to!(self.intercept, 2);
        let ssr_r = round_to!(self.ssr, 2);

        format!(
            "{}: {} = {:.3} * {} + {:.2}, SSR {:.2}",
            self.feature_name,
            self.target_name,
            slope_r,
            self.feature_name,
            intercept_r,
            ssr_r
        )
    }
}

// ============================================================================
// 3. АБСТРАКЦИИ SOLID (ISP & DIP)
// ============================================================================

/// Single Responsibility & Interface Segregation: интерфейс загрузки данных
pub trait FlightRepository: Send + Sync {
    fn load(&self) -> Result<FlightDataset>;
}

/// Интерфейс стратегии вычисления функции потерь (Open/Closed Principle)
pub trait LossMetric: Send + Sync {
    fn compute(&self, x: &Array1<f64>, y: &Array1<f64>, slope: f64, intercept: f64) -> f64;
}

/// Интерфейс ML-регрессора для одномерного признака (Dependency Inversion)
pub trait UnivariateRegressor: Send + Sync {
    fn fit_evaluate(
        &self,
        feature_name: &str,
        target_name: &str,
        x: &Array1<f64>,
        y: &Array1<f64>,
        loss: &dyn LossMetric,
    ) -> Result<LinearFitResult>;
}

// ============================================================================
// 4. КОНКРЕТНЫЕ РЕАЛИЗАЦИИ КОМПОНЕНТОВ
// ============================================================================

/// Загрузчик данных из CSV-файла
pub struct CsvFlightRepository {
    file_path: String,
    target_column: String,
}

impl CsvFlightRepository {
    pub fn new(file_path: impl Into<String>, target_column: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
            target_column: target_column.into(),
        }
    }
}

impl FlightRepository for CsvFlightRepository {
    fn load(&self) -> Result<FlightDataset> {
        let path = Path::new(&self.file_path);
        let file = File::open(path)
            .with_context(|| format!("Не удалось открыть файл '{}'", self.file_path))?;

        let mut reader = ReaderBuilder::new().has_headers(true).from_reader(file);
        let mut records = Vec::new();

        for result in reader.deserialize::<FlightRecord>() {
            let record = result.context("Ошибка парсинга строки CSV")?;
            records.push(record);
        }

        FlightDataset::from_records(&records, &self.target_column)
    }
}

/// Вычисление суммы квадратов остатков: sum((y - (slope * x + intercept))^2)
pub struct SumSquaredResiduals;

impl LossMetric for SumSquaredResiduals {
    fn compute(&self, x: &Array1<f64>, y: &Array1<f64>, slope: f64, intercept: f64) -> f64 {
        let predictions = x.mapv(|xi| slope * xi + intercept);
        let residuals = y - &predictions;
        residuals.mapv(|r| r.powi(2)).sum()
    }
}

/// ML-регрессор на базе крейта `linfa-linear` (OLS Linear Regression)
pub struct LinfaOlsRegressor;

impl UnivariateRegressor for LinfaOlsRegressor {
    fn fit_evaluate(
        &self,
        feature_name: &str,
        target_name: &str,
        x: &Array1<f64>,
        y: &Array1<f64>,
        loss: &dyn LossMetric,
    ) -> Result<LinearFitResult> {
        let n_samples = x.len();
        let x_matrix: Array2<f64> = x
            .clone()
            .into_shape((n_samples, 1))
            .context("Ошибка преобразования вектора признаков в матрицу (N, 1)")?;

        let dataset = Dataset::new(x_matrix, y.clone());
        let model = LinearRegression::default()
            .fit(&dataset)
            .context("Ошибка обучения модели линейной регрессии linfa")?;

        let slope = model.params()[0];
        let intercept = model.intercept();
        let ssr = loss.compute(x, y, slope, intercept);

        Ok(LinearFitResult {
            feature_name: feature_name.to_string(),
            target_name: target_name.to_string(),
            slope,
            intercept,
            ssr,
        })
    }
}

// ============================================================================
// 5. МНОГОПОТОЧНЫЙ ОРКЕСТРАТОР (Rayon + SOLID DIP)
// ============================================================================

/// Сервис параллельного отбора лучшего предиктора
pub struct PredictorSelectorService {
    repository: Arc<dyn FlightRepository>,
    regressor: Arc<dyn UnivariateRegressor>,
    loss_metric: Arc<dyn LossMetric>,
}

impl PredictorSelectorService {
    pub fn new(
        repository: Arc<dyn FlightRepository>,
        regressor: Arc<dyn UnivariateRegressor>,
        loss_metric: Arc<dyn LossMetric>,
    ) -> Self {
        Self {
            repository,
            regressor,
            loss_metric,
        }
    }

    /// Параллельно обучает регрессию для каждого признака и выбирает столбец с минимальным SSR
    pub fn evaluate_columns(&self, columns: &[String]) -> Result<(Vec<LinearFitResult>, String)> {
        let dataset = self.repository.load()?;
        let target_name = dataset.target_name();
        let y = dataset.target();

        let results: Vec<LinearFitResult> = columns
            .par_iter()
            .map(|col| {
                let x = dataset.feature(col)?;
                self.regressor
                    .fit_evaluate(col, target_name, x, y, self.loss_metric.as_ref())
            })
            .collect::<Result<Vec<_>>>()?;

        let best = results
            .iter()
            .min_by(|a, b| a.ssr.total_cmp(&b.ssr))
            .context("Список столбцов для оценки пуст")?;

        let best_name = best.feature_name.clone(); Ok((results, best_name))
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<()> {
    let repository = Arc::new(CsvFlightRepository::new("drones.csv", "flight_min"));
    let regressor = Arc::new(LinfaOlsRegressor);
    let loss_metric = Arc::new(SumSquaredResiduals);

    let service = PredictorSelectorService::new(repository, regressor, loss_metric);
    let columns = feature_columns!["payload_g", "wind_kmh"];

    let (results, best_predictor) = service.evaluate_columns(&columns)?;

    for res in &results {
        println!("{}", res.format_summary());
    }
    println!("Better predictor: {}", best_predictor);

    Ok(())
}

// ============================================================================
// 7. МОДУЛЬНЫЕ ТЕСТЫ
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRepo {
        dataset: FlightDataset,
    }

    impl FlightRepository for MockRepo {
        fn load(&self) -> Result<FlightDataset> {
            Ok(self.dataset.clone())
        }
    }

    #[test]
    fn test_ssr_and_predictor_selection() -> Result<()> {
        let records = vec![
            FlightRecord { payload_g: PayloadGrams(100.0), wind_kmh: WindKmh(5.0),  flight_min: FlightMinutes(25.7) },
            FlightRecord { payload_g: PayloadGrams(500.0), wind_kmh: WindKmh(10.0), flight_min: FlightMinutes(23.3) },
            FlightRecord { payload_g: PayloadGrams(200.0), wind_kmh: WindKmh(15.0), flight_min: FlightMinutes(20.9) },
            FlightRecord { payload_g: PayloadGrams(800.0), wind_kmh: WindKmh(20.0), flight_min: FlightMinutes(18.5) },
            FlightRecord { payload_g: PayloadGrams(300.0), wind_kmh: WindKmh(8.0),  flight_min: FlightMinutes(24.3) },
            FlightRecord { payload_g: PayloadGrams(900.0), wind_kmh: WindKmh(12.0), flight_min: FlightMinutes(22.4) },
            FlightRecord { payload_g: PayloadGrams(150.0), wind_kmh: WindKmh(25.0), flight_min: FlightMinutes(16.1) },
            FlightRecord { payload_g: PayloadGrams(650.0), wind_kmh: WindKmh(18.0), flight_min: FlightMinutes(19.5) },
            FlightRecord { payload_g: PayloadGrams(400.0), wind_kmh: WindKmh(7.0),  flight_min: FlightMinutes(24.8) },
            FlightRecord { payload_g: PayloadGrams(750.0), wind_kmh: WindKmh(22.0), flight_min: FlightMinutes(17.5) },
            FlightRecord { payload_g: PayloadGrams(250.0), wind_kmh: WindKmh(14.0), flight_min: FlightMinutes(21.4) },
            FlightRecord { payload_g: PayloadGrams(850.0), wind_kmh: WindKmh(9.0),  flight_min: FlightMinutes(23.8) },
            FlightRecord { payload_g: PayloadGrams(350.0), wind_kmh: WindKmh(19.0), flight_min: FlightMinutes(19.0) },
            FlightRecord { payload_g: PayloadGrams(600.0), wind_kmh: WindKmh(11.0), flight_min: FlightMinutes(22.8) },
            FlightRecord { payload_g: PayloadGrams(450.0), wind_kmh: WindKmh(16.0), flight_min: FlightMinutes(20.4) },
        ];

        let dataset = FlightDataset::from_records(&records, "flight_min")?;
        let service = PredictorSelectorService::new(
            Arc::new(MockRepo { dataset }),
            Arc::new(LinfaOlsRegressor),
            Arc::new(SumSquaredResiduals),
        );

        let cols = feature_columns!["payload_g", "wind_kmh"];
        let (results, best) = service.evaluate_columns(&cols)?;

        assert_eq!(results.len(), 2);
        assert_eq!(best, "wind_kmh");
        assert!(results[1].ssr < results[0].ssr);
        Ok(())
    }
}
