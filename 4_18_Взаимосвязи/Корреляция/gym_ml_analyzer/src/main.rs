use csv::Reader;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::io::{self, BufRead};
use std::sync::Arc;
use thiserror::Error;

// ============================================================================
// 1. МАКРОСЫ (DRY и метапрограммирование)
// ============================================================================

/// Декларативный макрос для динамического извлечения числового столбца из записи.
macro_rules! extract_column {
    ($records:expr, $col_name:expr, $( $field:ident ),+ ) => {
        match $col_name {
            $(
                stringify!($field) => Ok(
                    $records
                        .par_iter() // Многопоточный сбор признаков через Rayon
                        .map(|r| r.$field)
                        .collect::<Vec<f64>>()
                ),
            )+
            _ => Err(AnalysisError::UnknownColumn($col_name.to_string())),
        }
    };
}

// ============================================================================
// 2. ОБРАБОТКА ОШИБОК И МОДЕЛИ ДАННЫХ (SRP - Single Responsibility)
// ============================================================================

#[derive(Error, Debug)]
pub enum AnalysisError {
    #[error("Ошибка чтения CSV файла: {0}")]
    CsvError(#[from] csv::Error),
    #[error("Ошибка ввода-вывода: {0}")]
    IoError(#[from] io::Error),
    #[error("Столбец '{0}' не найден в наборе данных")]
    UnknownColumn(String),
    #[error("Недостаточно данных для обучения модели")]
    InsufficientData,
    #[error("Ошибка обучения модели Linfa: {0}")]
    ModelError(String),
}

/// Структура одной строки из gym.csv (процедурный макрос Deserialize)
#[derive(Debug, Deserialize, Clone)]
pub struct GymRecord {
    pub visits: f64,
    pub classes: f64,
    pub minutes_per_visit: f64,
    pub age: f64,
    pub weight_change_kg: f64,
}

/// Результат статистического и ML-анализа
pub struct CorrelationReport {
    pub first_col: String,
    pub second_col: String,
    pub r_value: f64,
    pub direction: Direction,
}

#[derive(Debug, PartialEq)]
pub enum Direction {
    Positive,
    Negative,
    None,
}

impl Direction {
    pub fn from_r(r: f64) -> Self {
        if r > 0.3 {
            Direction::Positive
        } else if r < -0.3 {
            Direction::Negative
        } else {
            Direction::None
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Direction::Positive => "positive",
            Direction::Negative => "negative",
            Direction::None => "none",
        }
    }
}

// ============================================================================
// 3. АБСТРАКЦИИ И ИНТЕРФЕЙСЫ (OCP, LSP, ISP - Open/Closed, Interface Segregation)
// ============================================================================

/// Источник данных (Repository pattern)
pub trait DataRepository: Send + Sync {
    fn load_column(&self, column_name: &str) -> Result<Vec<f64>, AnalysisError>;
}

/// Интерфейс ML-анализатора зависимостей между признаками
pub trait DependencyAnalyzer: Send + Sync {
    fn compute_correlation(&self, x: &[f64], y: &[f64]) -> Result<f64, AnalysisError>;
}

/// Интерфейс форматирования вывода
pub trait ReportPresenter {
    fn present(&self, report: &CorrelationReport);
}

// ============================================================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ
// ============================================================================

/// CSV-репозиторий с многопоточным извлечением признаков
pub struct CsvGymRepository {
    records: Vec<GymRecord>,
}

impl CsvGymRepository {
    pub fn from_file(path: &str) -> Result<Self, AnalysisError> {
        let mut reader = Reader::from_path(path)?;
        let mut records = Vec::with_capacity(20);
        for result in reader.deserialize() {
            records.push(result?);
        }
        Ok(Self { records })
    }
}

impl DataRepository for CsvGymRepository {
    fn load_column(&self, column_name: &str) -> Result<Vec<f64>, AnalysisError> {
        extract_column!(
            self.records,
            column_name,
            visits,
            classes,
            minutes_per_visit,
            age,
            weight_change_kg
        )
    }
}

/// Реализация анализатора на базе машинного обучения (Линейная регрессия Linfa)
/// и параллельных вычислений (Rayon).
/// Связь между линейной регрессией y = w*x + b и корреляцией Пирсона:
/// r = w * (std_x / std_y)
pub struct LinfaMlAnalyzer;

impl LinfaMlAnalyzer {
    /// Параллельный расчет среднего и стандартного отклонения
    fn parallel_stats(data: &[f64]) -> (f64, f64) {
        let n = data.len() as f64;
        let mean = data.par_iter().sum::<f64>() / n;
        let variance = data
            .par_iter()
            .map(|&val| (val - mean).powi(2))
            .sum::<f64>()
            / n;
        (mean, variance.sqrt())
    }
}

impl DependencyAnalyzer for LinfaMlAnalyzer {
    fn compute_correlation(&self, x: &[f64], y: &[f64]) -> Result<f64, AnalysisError> {
        if x.len() != y.len() || x.len() < 2 {
            return Err(AnalysisError::InsufficientData);
        }

        // Параллельно считаем статистики для X и Y в двух потоках через rayon::join
        let ((_, std_x), (_, std_y)) =
            rayon::join(|| Self::parallel_stats(x), || Self::parallel_stats(y));

        if std_x == 0.0 || std_y == 0.0 {
            return Ok(0.0);
        }

        // Формируем матрицу признаков X (N x 1) и вектор целей Y (N) для Linfa
        let features = Array2::from_shape_vec((x.len(), 1), x.to_vec())
            .map_err(|e| AnalysisError::ModelError(e.to_string()))?;
        let targets = Array1::from_vec(y.to_vec());
        let dataset = Dataset::new(features, targets);

        // Обучаем модель линейной регрессии (OLS)
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| AnalysisError::ModelError(e.to_string()))?;

        // Получаем коэффициент наклона (вес признака w) из обученной модели
        let slope_w = model.params()[0];

        // Вычисляем коэффициент корреляции Пирсона r через наклон регрессии
        let r = slope_w * (std_x / std_y);

        // Защита от погрешностей float за пределами [-1.0, 1.0]
        Ok(r.clamp(-1.0, 1.0))
    }
}

/// Консольный презентер для строгого соответствия формату вывода
pub struct ConsolePresenter;

impl ReportPresenter for ConsolePresenter {
    fn present(&self, report: &CorrelationReport) {
        // Округление до 2 знаков после запятой (как np.round(r, 2))
        let rounded_r = (report.r_value * 100.0).round() / 100.0;
        // Убираем "-0.00" при отрицательном нуле после округления
        let clean_r = if rounded_r == 0.0 { 0.0 } else { rounded_r };

        println!(
            "{} and {}: r = {:.2}",
            report.first_col, report.second_col, clean_r
        );
        println!("Direction: {}", report.direction.as_str());
    }
}

// ============================================================================
// 5. СЕРВИС ПРИЛОЖЕНИЯ (DIP - Dependency Inversion Principle)
// ============================================================================

/// Сервис зависит только от абстракций (трейтов), а не от конкретных структур
pub struct GymAnalyticsService {
    repository: Arc<dyn DataRepository>,
    analyzer: Arc<dyn DependencyAnalyzer>,
    presenter: Box<dyn ReportPresenter>,
}

impl GymAnalyticsService {
    pub fn new(
        repository: Arc<dyn DataRepository>,
        analyzer: Arc<dyn DependencyAnalyzer>,
        presenter: Box<dyn ReportPresenter>,
    ) -> Self {
        Self {
            repository,
            analyzer,
            presenter,
        }
    }

    pub fn analyze_columns(&self, first: &str, second: &str) -> Result<(), AnalysisError> {
        let repo_1 = Arc::clone(&self.repository);
        let repo_2 = Arc::clone(&self.repository);

        // Многопоточная загрузка обоих столбцов одновременно
        let (col1_res, col2_res) =
            rayon::join(|| repo_1.load_column(first), || repo_2.load_column(second));

        let x = col1_res?;
        let y = col2_res?;

        // Обучение ML-модели и расчет корреляции
        let r_value = self.analyzer.compute_correlation(&x, &y)?;
        let direction = Direction::from_r(r_value);

        let report = CorrelationReport {
            first_col: first.to_string(),
            second_col: second.to_string(),
            r_value,
            direction,
        };

        self.presenter.present(&report);
        Ok(())
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<(), Box<dyn Error>> {
    // Считываем два названия столбцов из стандартного ввода
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    let first = lines
        .next()
        .ok_or("Не введено название первого столбца")??
        .trim()
        .to_string();

    let second = lines
        .next()
        .ok_or("Не введено название второго столбца")??
        .trim()
        .to_string();

    // Внедрение зависимостей (Dependency Injection)
    let repository = Arc::new(CsvGymRepository::from_file("gym.csv")?);
    let analyzer = Arc::new(LinfaMlAnalyzer);
    let presenter = Box::new(ConsolePresenter);

    let service = GymAnalyticsService::new(repository, analyzer, presenter);
    service.analyze_columns(&first, &second)?;

    Ok(())
}
