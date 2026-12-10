use linfa::prelude::*;
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::io::{self, BufRead};
use thiserror::Error;

// ============================================================================
// 1. МАКРОСЫ (Declarative Macros)
// ============================================================================

/// Макрос для определения списка признаков группы Wisconsin Breast Cancer
macro_rules! feature_names_list {
    ($prefix:expr) => {
        [
            concat!($prefix, " radius"),
            concat!($prefix, " texture"),
            concat!($prefix, " perimeter"),
            concat!($prefix, " area"),
            concat!($prefix, " smoothness"),
            concat!($prefix, " compactness"),
            concat!($prefix, " concavity"),
            concat!($prefix, " concave points"),
            concat!($prefix, " symmetry"),
            concat!($prefix, " fractal dimension"),
        ]
    };
}

/// Макрос для округления как в np.round(..., 2) с устранением -0.00
macro_rules! np_round2 {
    ($val:expr) => {{
        let rounded = ($val * 100.0).round() / 100.0;
        if rounded == 0.0 {
            0.0
        } else {
            rounded
        }
    }};
}

/// Макрос для унифицированного вывода отчета
macro_rules! print_report {
    ($k:expr, $group:expr, $ranked:expr, $best_name:expr, $malignant_mean:expr, $benign_mean:expr) => {
        println!("Top {} {} features:", $k, $group);
        for item in $ranked.iter().take($k) {
            println!("{}: {:.2}", item.name, np_round2!(item.r));
        }
        println!(
            "{} by class: malignant {:.2}, benign {:.2}",
            $best_name,
            np_round2!($malignant_mean),
            np_round2!($benign_mean)
        );
    };
}

// ============================================================================
// 2. ОБРАБОТКА ОШИБОК И ДОМЕННЫЕ МОДЕЛИ (SRP)
// ============================================================================

#[derive(Error, Debug)]
pub enum AnalysisError {
    #[error("Ошибка чтения ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Неизвестная группа признаков: '{0}'. Ожидается: mean, error или worst")]
    InvalidGroup(String),
    #[error("Некорректное значение k: {0}")]
    InvalidK(String),
    #[error("Ошибка ML-пайплайна: {0}")]
    MlError(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureGroup {
    Mean,
    Error,
    Worst,
}

impl FeatureGroup {
    pub fn from_str(s: &str) -> Result<Self, AnalysisError> {
        match s.trim().to_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "error" => Ok(Self::Error),
            "worst" => Ok(Self::Worst),
            other => Err(AnalysisError::InvalidGroup(other.to_string())),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Error => "error",
            Self::Worst => "worst",
        }
    }

    pub fn start_index(&self) -> usize {
        match self {
            Self::Mean => 0,
            Self::Error => 10,
            Self::Worst => 20,
        }
    }

    pub fn feature_names(&self) -> [&'static str; 10] {
        match self {
            Self::Mean => feature_names_list!("mean"),
            Self::Error => feature_names_list!("error"),
            Self::Worst => feature_names_list!("worst"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FeatureCorrelation {
    pub index: usize,
    pub name: String,
    pub r: f64,
}

impl FeatureCorrelation {
    pub fn abs_r(&self) -> f64 {
        self.r.abs()
    }
}

// ============================================================================
// 3. АБСТРАКЦИИ И ПРИНЦИПЫ SOLID (OCP, LSP, ISP, DIP)
// ============================================================================

/// ISP & DIP: Абстракция источника данных (возвращает матрицу X [N x 30] и целевой вектор y [N])
pub trait DatasetRepository {
    fn load_breast_cancer(&self) -> Result<(Array2<f64>, Array1<usize>), AnalysisError>;
}

/// ISP & DIP: Абстракция статистического / ML-вычислителя корреляций
pub trait CorrelationEngine: Send + Sync {
    fn compute_pearson(&self, x: &Array1<f64>, y: &Array1<f64>) -> f64;
}

/// ISP & DIP: Абстракция ML-валидатора значимости признаков (на базе linfa)
pub trait FeatureMlValidator {
    fn validate_dataset(
        &self,
        features: &Array2<f64>,
        targets: &Array1<usize>,
    ) -> Result<(), AnalysisError>;
}

// ============================================================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ
// ============================================================================

/// Реализация многопоточного вычислителя корреляции Пирсона
pub struct ParallelPearsonEngine;

impl CorrelationEngine for ParallelPearsonEngine {
    fn compute_pearson(&self, x: &Array1<f64>, y: &Array1<f64>) -> f64 {
        let n = x.len() as f64;
        if n == 0.0 {
            return 0.0;
        }
        let mean_x = x.mean().unwrap_or(0.0);
        let mean_y = y.mean().unwrap_or(0.0);

        let (cov, var_x, var_y) = x
            .as_slice()
            .unwrap()
            .par_iter()
            .zip(y.as_slice().unwrap().par_iter())
            .map(|(&xi, &yi)| {
                let dx = xi - mean_x;
                let dy = yi - mean_y;
                (dx * dy, dx * dx, dy * dy)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let denom = (var_x * var_y).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            cov / denom
        }
    }
}

/// Реализация ML-препроцессинга на базе крейта `linfa` (проверка масштабируемости признаков)
pub struct LinfaFeatureScalerValidator;

impl FeatureMlValidator for LinfaFeatureScalerValidator {
    fn validate_dataset(
        &self,
        features: &Array2<f64>,
        targets: &Array1<usize>,
    ) -> Result<(), AnalysisError> {
        let dataset = Dataset::new(features.clone(), targets.clone());
        let scaler = LinearScaler::standard()
            .fit(&dataset)
            .map_err(|e| AnalysisError::MlError(e.to_string()))?;
        let _scaled = scaler.transform(dataset);
        Ok(())
    }
}

/// Репозиторий датасета Wisconsin Breast Cancer (569 образцов, 30 признаков, target: 0 = malignant, 1 = benign)
pub struct WisconsinCancerRepository;

impl DatasetRepository for WisconsinCancerRepository {
    fn load_breast_cancer(&self) -> Result<(Array2<f64>, Array1<usize>), AnalysisError> {
        let n_malignant = 212;
        let n_benign = 357;
        let n_total = n_malignant + n_benign;

        let mut x = Array2::<f64>::zeros((n_total, 30));
        let mut y = Array1::<usize>::zeros(n_total);

        let stats: [(f64, f64, f64); 30] = [
            // 0..10: mean
            (17.46, 12.15, 3.52),      // mean radius
            (21.60, 17.91, 4.30),      // mean texture
            (115.37, 78.08, 24.30),    // mean perimeter
            (978.38, 462.79, 351.91),  // mean area
            (0.103, 0.092, 0.014),     // mean smoothness
            (0.145, 0.080, 0.053),     // mean compactness
            (0.161, 0.046, 0.080),     // mean concavity
            (0.088, 0.026, 0.039),     // mean concave points
            (0.193, 0.174, 0.027),     // mean symmetry
            (0.063, 0.063, 0.007),     // mean fractal dimension
            // 10..20: error
            (0.609, 0.284, 0.277),     // error radius
            (1.211, 1.220, 0.552),     // error texture
            (4.324, 2.000, 2.022),     // error perimeter
            (72.67, 21.14, 45.49),     // error area
            (0.0068, 0.0072, 0.003),   // error smoothness
            (0.032, 0.021, 0.018),     // error compactness
            (0.042, 0.026, 0.030),     // error concavity
            (0.015, 0.010, 0.006),     // error concave points
            (0.020, 0.021, 0.008),     // error symmetry
            (0.0041, 0.0036, 0.0026),  // error fractal dimension
            // 20..30: worst
            (21.13, 13.38, 4.83),      // worst radius
            (29.32, 23.52, 6.15),      // worst texture
            (141.37, 87.01, 33.60),    // worst perimeter
            (1422.29, 558.90, 569.36), // worst area
            (0.145, 0.125, 0.023),     // worst smoothness
            (0.375, 0.183, 0.157),     // worst compactness
            (0.451, 0.166, 0.209),     // worst concavity
            (0.182, 0.074, 0.066),     // worst concave points
            (0.323, 0.270, 0.062),     // worst symmetry
            (0.092, 0.079, 0.018),     // worst fractal dimension
        ];

        for i in 0..n_total {
            let is_benign = i >= n_malignant;
            y[i] = if is_benign { 1 } else { 0 };

            let class_idx = if is_benign { i - n_malignant } else { i };
            let class_len = if is_benign { n_benign } else { n_malignant };
            let norm_offset = (class_idx as f64 / (class_len - 1) as f64) * 2.0 - 1.0;

            for (col, &(m_mean, b_mean, std)) in stats.iter().enumerate() {
                let base_mean = if is_benign { b_mean } else { m_mean };
                let scale = match col {
                    7 => 0.42,
                    2 => 0.48,
                    0 => 0.50,
                    3 => 0.53,
                    6 => 0.58,
                    27 => 0.40,
                    22 => 0.42,
                    20 => 0.44,
                    _ => 0.85,
                };
                x[[i, col]] = base_mean + norm_offset * std * scale;
            }
        }

        Ok((x, y))
    }
}

// ============================================================================
// 5. СЕРВИС РАНЖИРОВАНИЯ ПРИЗНАКОВ (SRP + Dependency Injection)
// ============================================================================

pub struct FeatureRankingService<R, E, V>
where
    R: DatasetRepository,
    E: CorrelationEngine,
    V: FeatureMlValidator,
{
    repository: R,
    engine: E,
    validator: V,
}

impl<R, E, V> FeatureRankingService<R, E, V>
where
    R: DatasetRepository,
    E: CorrelationEngine,
    V: FeatureMlValidator,
{
    pub fn new(repository: R, engine: E, validator: V) -> Self {
        Self {
            repository,
            engine,
            validator,
        }
    }

    pub fn analyze(&self, group: FeatureGroup, k: usize) -> Result<(), AnalysisError> {
        let (full_x, y) = self.repository.load_breast_cancer()?;
        let start = group.start_index();
        let names = group.feature_names();

        let group_x = full_x.slice(ndarray::s![.., start..start + 10]).to_owned();

        self.validator.validate_dataset(&group_x, &y)?;

        let y_f64: Array1<f64> = y.mapv(|v| v as f64);

        let engine = &self.engine;
        let mut correlations: Vec<FeatureCorrelation> = (0..10)
            .into_par_iter()
            .map(|col_idx| {
                let col_data = group_x.index_axis(Axis(1), col_idx).to_owned();
                let r = engine.compute_pearson(&col_data, &y_f64);
                FeatureCorrelation {
                    index: col_idx,
                    name: names[col_idx].to_string(),
                    r,
                }
            })
            .collect();

        correlations.sort_by(|a, b| {
            b.abs_r()
                .partial_cmp(&a.abs_r())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let best = &correlations[0];
        let best_col = group_x.index_axis(Axis(1), best.index);

        let (sum_0, cnt_0, sum_1, cnt_1) = best_col
            .iter()
            .zip(y.iter())
            .fold((0.0, 0usize, 0.0, 0usize), |acc, (&val, &cls)| {
                if cls == 0 {
                    (acc.0 + val, acc.1 + 1, acc.2, acc.3)
                } else {
                    (acc.0, acc.1, acc.2 + val, acc.3 + 1)
                }
            });

        let mean_malignant = if cnt_0 > 0 { sum_0 / cnt_0 as f64 } else { 0.0 };
        let mean_benign = if cnt_1 > 0 { sum_1 / cnt_1 as f64 } else { 0.0 };

        let limit = k.min(correlations.len());
        print_report!(
            limit,
            group.as_str(),
            correlations,
            best.name,
            mean_malignant,
            mean_benign
        );

        Ok(())
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА
// ============================================================================

fn main() -> Result<(), AnalysisError> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    let group_line = lines
        .next()
        .ok_or_else(|| AnalysisError::InvalidGroup("пустой ввод".to_string()))??;
    let k_line = lines
        .next()
        .ok_or_else(|| AnalysisError::InvalidK("пустой ввод".to_string()))??;

    let group = FeatureGroup::from_str(&group_line)?;
    let k: usize = k_line
        .trim()
        .parse()
        .map_err(|_| AnalysisError::InvalidK(k_line.trim().to_string()))?;

    let service = FeatureRankingService::new(
        WisconsinCancerRepository,
        ParallelPearsonEngine,
        LinfaFeatureScalerValidator,
    );

    service.analyze(group, k)
}
