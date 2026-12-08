use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::io::{self, BufRead};
use thiserror::Error;

// ============================================================================
// Макросы
// ============================================================================

/// Макрос для параллельного извлечения числового столбца из среза записей
macro_rules! extract_column_parallel {
    ($records:expr, $col_name:expr, { $($arm_name:literal => $field:ident),+ $(,)? }) => {
        match $col_name.trim() {
            $(
                $arm_name => Ok($records.par_iter().map(|r| r.$field).collect::<Vec<f64>>()),
            )+
            other => Err(AppError::UnknownColumn(other.to_string())),
        }
    };
}

/// Макрос для округления по правилам Python/NumPy (до N знаков)
macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        (($val * factor).round()) / factor
    }};
}

// ============================================================================
// Обработка ошибок и модели данных
// ============================================================================

#[derive(Debug, Error)]
pub enum AppError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Неизвестный числовой столбец: '{0}'. Ожидалось 'score' или 'sets'")]
    UnknownColumn(String),
    #[error("Некорректное значение приложения: '{0}'. Ожидалось 'algo' или 'numo'")]
    UnknownApp(String),
    #[error("Недостаточно данных для обеих групп (algo и numo)")]
    InsufficientData,
    #[error("Ошибка обучения ML-модели: {0}")]
    MlError(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct StudentRecord {
    pub app: String,
    pub score: f64,
    pub sets: f64,
}

#[derive(Debug, Clone)]
pub struct ComparisonResult {
    pub column: String,
    pub leader: String,
    pub runner_up: String,
    pub diff: f64,
    pub leader_mean: f64,
    pub runner_up_mean: f64,
}

// ============================================================================
// Абстракции (SOLID: ISP & DIP)
// ============================================================================

pub trait StudentRepository: Send + Sync {
    fn load_all(&self) -> Result<Vec<StudentRecord>, AppError>;
}

pub trait GroupMeanModel: Send + Sync {
    /// Возвращает пару средних значений: (mean_algo, mean_numo)
    fn estimate_group_means(&self, apps: &[String], values: &[f64]) -> Result<(f64, f64), AppError>;
}

pub trait ResultFormatter {
    fn format(&self, result: &ComparisonResult) -> String;
}

// ============================================================================
// Реализации (SOLID: SRP & OCP)
// ============================================================================

pub struct CsvStudentRepository {
    file_path: String,
}

impl CsvStudentRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl StudentRepository for CsvStudentRepository {
    fn load_all(&self) -> Result<Vec<StudentRecord>, AppError> {
        let mut reader = ReaderBuilder::new()
            .has_headers(true)
            .from_path(&self.file_path)?;

        let mut records = Vec::new();
        for result in reader.deserialize() {
            let record: StudentRecord = result?;
            records.push(record);
        }
        Ok(records)
    }
}

/// ML-оценщик на базе Linfa LinearRegression.
/// Кодирует `app` в признак `is_numo` (0.0 для algo, 1.0 для numo).
pub struct LinfaGroupMeanEstimator;

impl GroupMeanModel for LinfaGroupMeanEstimator {
    fn estimate_group_means(&self, apps: &[String], values: &[f64]) -> Result<(f64, f64), AppError> {
        if apps.len() != values.len() || apps.is_empty() {
            return Err(AppError::InsufficientData);
        }

        let encoded_features: Result<Vec<f64>, AppError> = apps
            .par_iter()
            .map(|app| match app.trim() {
                "algo" => Ok(0.0),
                "numo" => Ok(1.0),
                other => Err(AppError::UnknownApp(other.to_string())),
            })
            .collect();

        let encoded = encoded_features?;
        let has_algo = encoded.par_iter().any(|&x| x == 0.0);
        let has_numo = encoded.par_iter().any(|&x| x == 1.0);

        if !has_algo || !has_numo {
            return Err(AppError::InsufficientData);
        }

        let n = encoded.len();
        let x = Array2::from_shape_vec((n, 1), encoded)
            .map_err(|e| AppError::MlError(e.to_string()))?;
        let y = Array1::from_vec(values.to_vec());

        let dataset = Dataset::new(x, y);
        let model = LinearRegression::default()
            .with_intercept(true)
            .fit(&dataset)
            .map_err(|e| AppError::MlError(e.to_string()))?;

        let probe = Array2::from_shape_vec((2, 1), vec![0.0, 1.0])
            .map_err(|e| AppError::MlError(e.to_string()))?;
        let predictions = model.predict(&probe);

        let mean_algo = predictions[0];
        let mean_numo = predictions[1];

        Ok((mean_algo, mean_numo))
    }
}

/// Форматирование результата в точном соответствии с эталонным скриптом Python
pub struct PythonCompatibleFormatter;

impl PythonCompatibleFormatter {
    fn format_np_round(val: f64) -> String {
        let rounded = round_to!(val, 2);
        let clean = if rounded == 0.0 { 0.0 } else { rounded };
        if (clean.fract()).abs() < 1e-9 {
            format!("{:.1}", clean)
        } else {
            let s = format!("{:.2}", clean);
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    }
}

impl ResultFormatter for PythonCompatibleFormatter {
    fn format(&self, res: &ComparisonResult) -> String {
        let diff_str = Self::format_np_round(res.diff);
        let leader_str = Self::format_np_round(res.leader_mean);
        let runner_up_str = Self::format_np_round(res.runner_up_mean);

        format!(
            "{} is ahead on {} by {} ({} vs {})",
            res.leader, res.column, diff_str, leader_str, runner_up_str
        )
    }
}

// ============================================================================
// Сервис-оркестратор (SOLID: DIP)
// ============================================================================

pub struct AppPerformanceService<'a> {
    repository: &'a dyn StudentRepository,
    model: &'a dyn GroupMeanModel,
    formatter: &'a dyn ResultFormatter,
}

impl<'a> AppPerformanceService<'a> {
    pub fn new(
        repository: &'a dyn StudentRepository,
        model: &'a dyn GroupMeanModel,
        formatter: &'a dyn ResultFormatter,
    ) -> Self {
        Self {
            repository,
            model,
            formatter,
        }
    }

    pub fn analyze_column(&self, column: &str) -> Result<String, AppError> {
        let records = self.repository.load_all()?;

        let (apps, values) = rayon::join(
            || records.par_iter().map(|r| r.app.clone()).collect::<Vec<_>>(),
            || {
                extract_column_parallel!(records, column, {
                    "score" => score,
                    "sets" => sets,
                })
            },
        );

        let values = values?;
        let (mean_algo, mean_numo) = self.model.estimate_group_means(&apps, &values)?;

        let diff = mean_numo - mean_algo;
        let comparison = if diff > 0.0 {
            ComparisonResult {
                column: column.trim().to_string(),
                leader: "numo".to_string(),
                runner_up: "algo".to_string(),
                diff,
                leader_mean: mean_numo,
                runner_up_mean: mean_algo,
            }
        } else {
            ComparisonResult {
                column: column.trim().to_string(),
                leader: "algo".to_string(),
                runner_up: "numo".to_string(),
                diff: -diff,
                leader_mean: mean_algo,
                runner_up_mean: mean_numo,
            }
        };

        Ok(self.formatter.format(&comparison))
    }
}

// ============================================================================
// Точка входа
// ============================================================================

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut column = String::new();
    stdin.lock().read_line(&mut column)?;

    let repository = CsvStudentRepository::new("math_apps.csv");
    let model = LinfaGroupMeanEstimator;
    let formatter = PythonCompatibleFormatter;

    let service = AppPerformanceService::new(&repository, &model, &formatter);
    let output = service.analyze_column(&column)?;

    println!("{}", output);
    Ok(())
}

// ============================================================================
// Юнит-тесты
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRepo(Vec<StudentRecord>);

    impl StudentRepository for MockRepo {
        fn load_all(&self) -> Result<Vec<StudentRecord>, AppError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn test_algo_ahead_on_score() {
        let repo = MockRepo(vec![
            StudentRecord { app: "algo".into(), score: 150.0, sets: 10.0 },
            StudentRecord { app: "algo".into(), score: 152.0, sets: 12.0 },
            StudentRecord { app: "numo".into(), score: 146.0, sets: 14.0 },
            StudentRecord { app: "numo".into(), score: 148.0, sets: 16.0 },
        ]);
        let model = LinfaGroupMeanEstimator;
        let formatter = PythonCompatibleFormatter;
        let service = AppPerformanceService::new(&repo, &model, &formatter);

        let res = service.analyze_column("score").unwrap();
        assert_eq!(res, "algo is ahead on score by 4.0 (151.0 vs 147.0)");
    }

    #[test]
    fn test_numo_ahead_on_sets() {
        let repo = MockRepo(vec![
            StudentRecord { app: "algo".into(), score: 150.0, sets: 10.0 },
            StudentRecord { app: "algo".into(), score: 152.0, sets: 11.0 },
            StudentRecord { app: "numo".into(), score: 146.0, sets: 14.25 },
            StudentRecord { app: "numo".into(), score: 148.0, sets: 15.25 },
        ]);
        let model = LinfaGroupMeanEstimator;
        let formatter = PythonCompatibleFormatter;
        let service = AppPerformanceService::new(&repo, &model, &formatter);

        let res = service.analyze_column("sets").unwrap();
        assert_eq!(res, "numo is ahead on sets by 4.25 (14.75 vs 10.5)");
    }
}
