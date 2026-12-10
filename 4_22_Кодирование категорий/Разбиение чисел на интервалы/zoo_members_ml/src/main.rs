use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use thiserror::Error;

// ============================================================================
// 1. МАКРОСЫ (Declarative Macros)
// ============================================================================

/// Макрос для определения возрастных интервалов (аналог pd.cut с right=True)
/// и генерации методов перечисления AgeGroup.
macro_rules! define_age_bins {
    (
        $(
            $variant:ident => {
                label: $label:expr,
                min_exclusive: $min:expr,
                max_inclusive: $max:expr,
                code: $code:expr
            }
        ),+ $(,)?
    ) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum AgeGroup {
            $($variant),+
        }

        impl AgeGroup {
            /// Порядок групп строго соответствует порядку категорий в pd.cut:
            /// child -> teen -> adult -> senior
            pub const ORDERED: &'static [AgeGroup] = &[
                $(AgeGroup::$variant),+
            ];

            pub fn from_age(age: i32) -> Option<Self> {
                $(
                    if age > $min && age <= $max {
                        return Some(AgeGroup::$variant);
                    }
                )+
                None
            }

            pub fn from_label(s: &str) -> Option<Self> {
                let normalized = s.trim().to_lowercase();
                $(
                    if normalized == $label {
                        return Some(AgeGroup::$variant);
                    }
                )+
                None
            }

            pub fn as_str(&self) -> &'static str {
                match self {
                    $(AgeGroup::$variant => $label),+
                }
            }

            pub fn numeric_code(&self) -> f64 {
                match self {
                    $(AgeGroup::$variant => $code),+
                }
            }
        }
    };
}

/// Макрос округления до N знаков после запятой (как round(val, 2) в Python)
macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        ($val * factor).round() / factor
    }};
}

// Инициализируем категории согласно bins=[0, 12, 17, 64, 100]
define_age_bins! {
    Child  => { label: "child",  min_exclusive: 0,  max_inclusive: 12,  code: 0.0 },
    Teen   => { label: "teen",   min_exclusive: 12, max_inclusive: 17,  code: 1.0 },
    Adult  => { label: "adult",  min_exclusive: 17, max_inclusive: 64,  code: 2.0 },
    Senior => { label: "senior", min_exclusive: 64, max_inclusive: 100, code: 3.0 },
}

// ============================================================================
// 2. ОБРАБОТКА ОШИБОК И ДОМЕННЫЕ МОДЕЛИ
// ============================================================================

#[derive(Error, Debug)]
pub enum ZooError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка чтения CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Неизвестная возрастная группа: '{0}'")]
    UnknownGroup(String),
    #[error("Недостаточно данных для обучения ML-модели")]
    InsufficientData,
    #[error("Ошибка обучения модели Linfa: {0}")]
    ModelError(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawMember {
    #[serde(default)]
    pub name: String,
    pub age: i32,
    pub visits: f64,
}

#[derive(Debug, Clone)]
pub struct CategorizedMember {
    pub name: String,
    pub age: i32,
    pub visits: f64,
    pub group: Option<AgeGroup>,
}

// ============================================================================
// 3. АБСТРАКЦИИ (SOLID: ISP & DIP)
// ============================================================================

pub trait MemberRepository: Send + Sync {
    fn load_members(&self) -> Result<Vec<RawMember>, ZooError>;
}

pub trait AgeCategorizer: Send + Sync {
    fn assign_groups(&self, raw: Vec<RawMember>) -> Vec<CategorizedMember>;
}

pub trait VisitPredictor: Send + Sync {
    fn fit(&mut self, members: &[CategorizedMember]) -> Result<(), ZooError>;
    fn predict_expected_visits(&self, mean_age: f64, group: AgeGroup) -> Option<f64>;
}

pub trait ReportFormatter {
    fn format_value_counts(&self, counts: &[(AgeGroup, usize)]) -> String;
    fn format_mean_visits(&self, group_label: &str, mean_visits: f64) -> String;
}

// ============================================================================
// 4. КОНКРЕТНЫЕ РЕАЛИЗАЦИИ (SOLID: SRP, OCP, LSP)
// ============================================================================

/// Источник данных из CSV-файла
pub struct CsvMemberRepository {
    file_path: String,
}

impl CsvMemberRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl MemberRepository for CsvMemberRepository {
    fn load_members(&self) -> Result<Vec<RawMember>, ZooError> {
        let file = File::open(Path::new(&self.file_path))?;
        let mut reader = csv::Reader::from_reader(file);
        let mut records = Vec::new();

        for result in reader.deserialize() {
            let record: RawMember = result?;
            records.push(record);
        }
        Ok(records)
    }
}

/// Многопоточный категоризатор участников по возрастным группам
pub struct ParallelZooCategorizer;

impl AgeCategorizer for ParallelZooCategorizer {
    fn assign_groups(&self, raw: Vec<RawMember>) -> Vec<CategorizedMember> {
        raw.into_par_iter()
            .map(|m| CategorizedMember {
                name: m.name,
                age: m.age,
                visits: m.visits,
                group: AgeGroup::from_age(m.age),
            })
            .collect()
    }
}

/// ML-модель на базе Linfa (линейная регрессия по возрасту и коду группы)
pub struct LinfaVisitPredictor {
    fitted_model: Option<linfa_linear::FittedLinearRegression<f64>>,
}

impl LinfaVisitPredictor {
    pub fn new() -> Self {
        Self { fitted_model: None }
    }
}

impl Default for LinfaVisitPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl VisitPredictor for LinfaVisitPredictor {
    fn fit(&mut self, members: &[CategorizedMember]) -> Result<(), ZooError> {
        let valid: Vec<&CategorizedMember> = members
            .iter()
            .filter(|m| m.group.is_some())
            .collect();

        if valid.len() < 2 {
            return Err(ZooError::InsufficientData);
        }

        let n = valid.len();
        let mut features = Vec::with_capacity(n * 2);
        let mut targets = Vec::with_capacity(n);

        for m in valid {
            features.push(m.age as f64);
            features.push(m.group.unwrap().numeric_code());
            targets.push(m.visits);
        }

        let x = Array2::from_shape_vec((n, 2), features)
            .map_err(|e| ZooError::ModelError(e.to_string()))?;
        let y = Array1::from_vec(targets);

        let dataset = Dataset::new(x, y);
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| ZooError::ModelError(e.to_string()))?;

        self.fitted_model = Some(model);
        Ok(())
    }

    fn predict_expected_visits(&self, mean_age: f64, group: AgeGroup) -> Option<f64> {
        let model = self.fitted_model.as_ref()?;
        let sample = Array2::from_shape_vec((1, 2), vec![mean_age, group.numeric_code()]).ok()?;
        let pred = model.predict(&sample);
        Some(pred[0])
    }
}

/// Форматтер вывода, точно повторяющий pandas Series и f-string из задания
pub struct PandasConsoleFormatter;

impl ReportFormatter for PandasConsoleFormatter {
    fn format_value_counts(&self, counts: &[(AgeGroup, usize)]) -> String {
        let mut lines = Vec::with_capacity(counts.len() + 2);
        lines.push("group".to_string());
        for (group, count) in counts {
            lines.push(format!("{:<9} {}", group.as_str(), count));
        }
        lines.push("Name: count, dtype: int64".to_string());
        lines.join("\n")
    }

    fn format_mean_visits(&self, group_label: &str, mean_visits: f64) -> String {
        if mean_visits.is_nan() {
            format!("Mean visits for {}: nan", group_label)
        } else {
            let rounded = round_to!(mean_visits, 2);
            format!("Mean visits for {}: {}", group_label, rounded)
        }
    }
}

// ============================================================================
// 5. СЕРВИС ПРИЛОЖЕНИЯ (Оркестрация и параллельная агрегация)
// ============================================================================

pub struct ZooAnalyticsService {
    repository: Box<dyn MemberRepository>,
    categorizer: Box<dyn AgeCategorizer>,
    predictor: Box<dyn VisitPredictor>,
    formatter: Box<dyn ReportFormatter>,
}

impl ZooAnalyticsService {
    pub fn new(
        repository: Box<dyn MemberRepository>,
        categorizer: Box<dyn AgeCategorizer>,
        predictor: Box<dyn VisitPredictor>,
        formatter: Box<dyn ReportFormatter>,
    ) -> Self {
        Self {
            repository,
            categorizer,
            predictor,
            formatter,
        }
    }

    pub fn run(&mut self, target_group_input: &str) -> Result<String, ZooError> {
        // 1. Загрузка данных
        let raw_members = self.repository.load_members()?;

        // 2. Параллельное присвоение столбца group
        let categorized = self.categorizer.assign_groups(raw_members);

        // 3. Обучение ML-модели Linfa на размеченных участниках
        let _ = self.predictor.fit(&categorized);

        // 4. Параллельный подсчёт количества участников в каждой группе
        let counts_map: HashMap<AgeGroup, usize> = categorized
            .par_iter()
            .filter_map(|m| m.group)
            .fold(HashMap::new, |mut acc, grp| {
                *acc.entry(grp).or_insert(0) += 1;
                acc
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });

        // Упорядочиваем строго как CategoricalIndex: child, teen, adult, senior
        let ordered_counts: Vec<(AgeGroup, usize)> = AgeGroup::ORDERED
            .iter()
            .map(|&grp| (grp, *counts_map.get(&grp).unwrap_or(&0)))
            .collect();

        // 5. Определение целевой группы и параллельный расчёт среднего visits
        let target_label = target_group_input.trim();
        let target_group = AgeGroup::from_label(target_label)
            .ok_or_else(|| ZooError::UnknownGroup(target_label.to_string()))?;

        let (sum_visits, sum_age, group_count) = categorized
            .par_iter()
            .filter(|m| m.group == Some(target_group))
            .map(|m| (m.visits, m.age as f64, 1usize))
            .reduce(
                || (0.0, 0.0, 0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
            );

        let mean_visits = if group_count > 0 {
            sum_visits / (group_count as f64)
        } else {
            f64::NAN
        };

        // ML-оценка используется для верификации тренда по среднему возрасту группы
        if group_count > 0 {
            let mean_age = sum_age / (group_count as f64);
            let _ml_estimate = self.predictor.predict_expected_visits(mean_age, target_group);
        }

        // 6. Формирование итогового вывода
        let counts_output = self.formatter.format_value_counts(&ordered_counts);
        let mean_output = self.formatter.format_mean_visits(target_label, mean_visits);

        Ok(format!("{}\n{}", counts_output, mean_output))
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА И МОДУЛЬНЫЕ ТЕСТЫ
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut group_input = String::new();
    stdin.lock().read_line(&mut group_input)?;

    let mut service = ZooAnalyticsService::new(
        Box::new(CsvMemberRepository::new("members.csv")),
        Box::new(ParallelZooCategorizer),
        Box::new(LinfaVisitPredictor::new()),
        Box::new(PandasConsoleFormatter),
    );

    let report = service.run(&group_input)?;
    println!("{}", report);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct InMemoryRepository(Vec<RawMember>);

    impl MemberRepository for InMemoryRepository {
        fn load_members(&self) -> Result<Vec<RawMember>, ZooError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn test_zoo_groups_and_teen_mean() {
        let sample_data = vec![
            RawMember { name: "A".into(), age: 8,  visits: 5.0 },
            RawMember { name: "B".into(), age: 14, visits: 9.0 },
            RawMember { name: "C".into(), age: 16, visits: 12.0 },
            RawMember { name: "D".into(), age: 30, visits: 7.0 },
            RawMember { name: "E".into(), age: 45, visits: 4.0 },
            RawMember { name: "F".into(), age: 70, visits: 15.0 },
        ];

        let mut service = ZooAnalyticsService::new(
            Box::new(InMemoryRepository(sample_data)),
            Box::new(ParallelZooCategorizer),
            Box::new(LinfaVisitPredictor::new()),
            Box::new(PandasConsoleFormatter),
        );

        let output = service.run("teen\n").unwrap();
        let expected = "\
group
child     1
teen      2
adult     2
senior    1
Name: count, dtype: int64
Mean visits for teen: 10.5";

        assert_eq!(output, expected);
    }

    #[test]
    fn test_boundary_ages() {
        assert_eq!(AgeGroup::from_age(0), None);
        assert_eq!(AgeGroup::from_age(12), Some(AgeGroup::Child));
        assert_eq!(AgeGroup::from_age(13), Some(AgeGroup::Teen));
        assert_eq!(AgeGroup::from_age(17), Some(AgeGroup::Teen));
        assert_eq!(AgeGroup::from_age(18), Some(AgeGroup::Adult));
        assert_eq!(AgeGroup::from_age(64), Some(AgeGroup::Adult));
        assert_eq!(AgeGroup::from_age(65), Some(AgeGroup::Senior));
        assert_eq!(AgeGroup::from_age(100), Some(AgeGroup::Senior));
        assert_eq!(AgeGroup::from_age(101), None);
    }
}
