use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

// ==========================================
// 1. МАКРОСЫ (Декларативное метапрограммирование)
// ==========================================

/// Макрос для генерации маппинга строковых уровней остроты в числовые значения
macro_rules! define_spice_mapping {
    ($($name:literal => $val:expr),+ $(,)?) => {
        pub struct StandardSpiceEncoder;

        impl SpiceEncoder for StandardSpiceEncoder {
            fn encode(&self, spice: &str) -> Result<u8, RamenError> {
                match spice.trim().to_lowercase().as_str() {
                    $($name => Ok($val),)+
                    other => Err(RamenError::UnknownSpiceLevel(other.to_string())),
                }
            }
        }
    };
}

/// Макрос для форматированного вывода таблицы, аналогичного pandas.DataFrame.head()
macro_rules! print_head {
    ($records:expr, $limit:expr) => {
        println!("{:>3} {:>10} {:>8} {:>7} {:>6}", "", "bowl", "spice", "price", "heat");
        for (idx, item) in $records.iter().take($limit).enumerate() {
            println!(
                "{:>3} {:>10} {:>8} {:>7.1} {:>6}",
                idx, item.bowl, item.spice, item.price, item.heat
            );
        }
    };
}

// Инициализируем маппинг через макрос
define_spice_mapping! {
    "mild" => 1,
    "medium" => 2,
    "hot" => 3,
    "inferno" => 4,
}

// ==========================================
// 2. ОБРАБОТКА ОШИБОК И ДОМЕННЫЕ МОДЕЛИ
// ==========================================

#[derive(Error, Debug)]
pub enum RamenError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Неизвестный уровень остроты: {0}")]
    UnknownSpiceLevel(String),
    #[error("Ошибка машинного обучения: {0}")]
    MlError(String),
    #[error("Набор данных пуст")]
    EmptyDataset,
}

#[derive(Debug, Deserialize, Clone)]
pub struct RawRamenOrder {
    pub bowl: String,
    pub spice: String,
    pub price: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnrichedRamenOrder {
    pub bowl: String,
    pub spice: String,
    pub price: f64,
    pub heat: u8,
}

// ==========================================
// 3. АБСТРАКЦИИ (SOLID: ISP & DIP)
// ==========================================

pub trait SpiceEncoder: Send + Sync {
    fn encode(&self, spice: &str) -> Result<u8, RamenError>;
}

pub trait OrderRepository {
    fn fetch_all(&self) -> Result<Vec<RawRamenOrder>, RamenError>;
}

pub trait AnalyticsEngine {
    fn enrich(&self, raw: Vec<RawRamenOrder>) -> Result<Vec<EnrichedRamenOrder>, RamenError>;
    fn mean_heat(&self, orders: &[EnrichedRamenOrder]) -> f64;
    fn count_at_least(&self, orders: &[EnrichedRamenOrder], min_heat: u8) -> usize;
}

pub trait PriceMlModel {
    fn train_and_predict(&self, orders: &[EnrichedRamenOrder], target_heat: u8) -> Result<f64, RamenError>;
}

// ==========================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (ООП & Многопоточность)
// ==========================================

pub struct CsvOrderRepository {
    file_path: String,
}

impl CsvOrderRepository {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            file_path: path.as_ref().to_string_lossy().into_owned(),
        }
    }
}

impl OrderRepository for CsvOrderRepository {
    fn fetch_all(&self) -> Result<Vec<RawRamenOrder>, RamenError> {
        let file = File::open(&self.file_path)?;
        let mut reader = ReaderBuilder::new().has_headers(true).from_reader(file);
        let mut records = Vec::new();
        for result in reader.deserialize() {
            records.push(result?);
        }
        Ok(records)
    }
}

/// Аналитический движок с использованием многопоточности (Rayon)
pub struct ParallelRamenAnalyzer<E: SpiceEncoder> {
    encoder: E,
}

impl<E: SpiceEncoder> ParallelRamenAnalyzer<E> {
    pub fn new(encoder: E) -> Self {
        Self { encoder }
    }
}

impl<E: SpiceEncoder> AnalyticsEngine for ParallelRamenAnalyzer<E> {
    fn enrich(&self, raw: Vec<RawRamenOrder>) -> Result<Vec<EnrichedRamenOrder>, RamenError> {
        // Параллельный маппинг заказов в пуле потоков Rayon
        raw.into_par_iter()
            .map(|order| {
                let heat = self.encoder.encode(&order.spice)?;
                Ok(EnrichedRamenOrder {
                    bowl: order.bowl,
                    spice: order.spice,
                    price: order.price,
                    heat,
                })
            })
            .collect()
    }

    fn mean_heat(&self, orders: &[EnrichedRamenOrder]) -> f64 {
        if orders.is_empty() {
            return 0.0;
        }
        // Параллельная редукция для вычисления суммы
        let sum: u64 = orders.par_iter().map(|o| o.heat as u64).sum();
        sum as f64 / orders.len() as f64
    }

    fn count_at_least(&self, orders: &[EnrichedRamenOrder], min_heat: u8) -> usize {
        // Параллельная фильтрация и подсчет
        orders.par_iter().filter(|o| o.heat >= min_heat).count()
    }
}

/// ML-модель на базе Linfa (Линейная регрессия: heat -> price)
pub struct LinfaPricePredictor;

impl PriceMlModel for LinfaPricePredictor {
    fn train_and_predict(&self, orders: &[EnrichedRamenOrder], target_heat: u8) -> Result<f64, RamenError> {
        if orders.is_empty() {
            return Err(RamenError::EmptyDataset);
        }

        let n = orders.len();
        let x_vec: Vec<f64> = orders.iter().map(|o| o.heat as f64).collect();
        let y_vec: Vec<f64> = orders.iter().map(|o| o.price).collect();

        let records = Array2::from_shape_vec((n, 1), x_vec)
            .map_err(|e| RamenError::MlError(e.to_string()))?;
        let targets = Array1::from_vec(y_vec);

        let dataset = Dataset::new(records, targets);

        // Обучение модели линейной регрессии методом наименьших квадратов
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| RamenError::MlError(e.to_string()))?;

        // Инференс для заданного уровня остроты
        let input = Array2::from_shape_vec((1, 1), vec![target_heat as f64])
            .map_err(|e| RamenError::MlError(e.to_string()))?;
        let prediction = model.predict(&input);

        Ok(prediction[0])
    }
}

// ==========================================
// 5. КОНВЕЙЕР ПРИЛОЖЕНИЯ (Оркестратор)
// ==========================================

pub struct RamenApplication<R, A, E, M> {
    repository: R,
    analyzer: A,
    encoder: E,
    ml_model: M,
}

impl<R, A, E, M> RamenApplication<R, A, E, M>
where
    R: OrderRepository,
    A: AnalyticsEngine,
    E: SpiceEncoder,
    M: PriceMlModel,
{
    pub fn new(repository: R, analyzer: A, encoder: E, ml_model: M) -> Self {
        Self {
            repository,
            analyzer,
            encoder,
            ml_model,
        }
    }

    pub fn run(&self, target_level: &str) -> Result<(), RamenError> {
        let raw_orders = self.repository.fetch_all()?;
        let enriched_orders = self.analyzer.enrich(raw_orders)?;

        // 1. Вывод первых 5 строк через макрос
        print_head!(enriched_orders, 5);

        // 2. Вывод среднего значения остроты
        let mean = self.analyzer.mean_heat(&enriched_orders);
        println!("Mean heat: {:.2}", mean);

        // 3. Подсчет заказов с остротой >= level
        let target_heat = self.encoder.encode(target_level)?;
        let count = self.analyzer.count_at_least(&enriched_orders, target_heat);
        println!("At least {}: {}", target_level.trim(), count);

        // 4. Бонус ML: прогноз ожидаемой цены для выбранного уровня остроты
        if let Ok(predicted_price) = self.ml_model.train_and_predict(&enriched_orders, target_heat) {
            println!("ML Predicted price for {}: {:.2}", target_level.trim(), predicted_price);
        }

        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // Считывание уровня остроты из стандартного ввода
    let stdin = io::stdin();
    let mut level = String::new();
    stdin.lock().read_line(&mut level)?;
    let level = level.trim();

    // Внедрение зависимостей (Dependency Injection)
    let repo = CsvOrderRepository::new("ramen.csv");
    let analyzer = ParallelRamenAnalyzer::new(StandardSpiceEncoder);
    let ml_model = LinfaPricePredictor;

    let app = RamenApplication::new(repo, analyzer, StandardSpiceEncoder, ml_model);
    app.run(level)?;

    Ok(())
}

// ==========================================
// 6. МОДУЛЬНЫЕ ТЕСТЫ
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spice_encoding() {
        let encoder = StandardSpiceEncoder;
        assert_eq!(encoder.encode("mild").unwrap(), 1);
        assert_eq!(encoder.encode("medium").unwrap(), 2);
        assert_eq!(encoder.encode("hot").unwrap(), 3);
        assert_eq!(encoder.encode("inferno").unwrap(), 4);
        assert!(encoder.encode("unknown").is_err());
    }

    #[test]
    fn test_parallel_analytics() {
        let raw = vec![
            RawRamenOrder { bowl: "miso".into(), spice: "medium".into(), price: 12.0 },
            RawRamenOrder { bowl: "shio".into(), spice: "hot".into(), price: 11.0 },
            RawRamenOrder { bowl: "shoyu".into(), spice: "mild".into(), price: 11.5 },
            RawRamenOrder { bowl: "miso".into(), spice: "inferno".into(), price: 12.5 },
            RawRamenOrder { bowl: "tonkotsu".into(), spice: "hot".into(), price: 14.0 },
            RawRamenOrder { bowl: "shoyu".into(), spice: "mild".into(), price: 10.5 },
        ];

        let analyzer = ParallelRamenAnalyzer::new(StandardSpiceEncoder);
        let enriched = analyzer.enrich(raw).unwrap();

        let mean = analyzer.mean_heat(&enriched);
        assert_eq!(format!("{:.2}", mean), "2.33");
        assert_eq!(analyzer.count_at_least(&enriched, 3), 3);
    }

    #[test]
    fn test_ml_predictor() {
        let orders = vec![
            EnrichedRamenOrder { bowl: "a".into(), spice: "mild".into(), price: 10.0, heat: 1 },
            EnrichedRamenOrder { bowl: "b".into(), spice: "medium".into(), price: 12.0, heat: 2 },
            EnrichedRamenOrder { bowl: "c".into(), spice: "hot".into(), price: 14.0, heat: 3 },
        ];
        let predictor = LinfaPricePredictor;
        let pred = predictor.train_and_predict(&orders, 4).unwrap();
        assert!((pred - 16.0).abs() < 1e-6);
    }
}
