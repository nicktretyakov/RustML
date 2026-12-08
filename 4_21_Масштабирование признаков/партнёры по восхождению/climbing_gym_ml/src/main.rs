use linfa::prelude::*;
use linfa_nn::{distance::L2Dist, KdTree, NearestNeighbour};
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{array, Array1, Array2, Axis};
use rayon::prelude::*;
use std::io::{self, BufRead};
use thiserror::Error;

/// Макрос для декларативного создания массива признаков участников
macro_rules! climbing_members {
    ( $( [$height:expr, $span:expr, $hang:expr] ),* $(,)? ) => {{
        let rows = vec![ $( vec![$height as f64, $span as f64, $hang as f64] ),* ];
        let n_rows = rows.len();
        let n_cols = if n_rows > 0 { rows[0].len() } else { 0 };
        let flat: Vec<f64> = rows.into_iter().flatten().collect();
        Array2::from_shape_vec((n_rows, n_cols), flat)
            .expect("Ошибка формирования матрицы признаков")
    }};
}

/// Макрос для форматирования 2D-матрицы в точном стиле NumPy (`[[ val1  val2  val3]]`)
macro_rules! format_numpy_2d {
    ($arr:expr) => {{
        let formatted_elems: Vec<String> = $arr
            .iter()
            .map(|&v| {
                let mut r = (v * 100.0).round() / 100.0;
                if r == 0.0 {
                    r = 0.0; // Избавляемся от -0.00
                }
                let s = format!("{:.2}", r);
                let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                let final_s = if trimmed.ends_with('.') || !s.contains('.') {
                    s
                } else if trimmed == s.trim_end_matches('0') {
                    format!("{}.", trimmed)
                } else {
                    trimmed.to_string()
                };
                format!("{:>5}", final_s)
            })
            .collect();
        format!("[[{}]]", formatted_elems.join(" "))
    }};
}

/// Пользовательские ошибки приложения
#[derive(Error, Debug)]
pub enum AppError {
    #[error("Ошибка чтения ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка парсинга числа: {0}")]
    Parse(#[from] std::num::ParseFloatError),
    #[error("Недостаточно данных на входе (ожидалось 3 значения)")]
    MissingInput,
    #[error("Ошибка модели ML: {0}")]
    MlError(String),
}

/// Модель данных участника скалодрома (SRP: инкапсуляция данных)
#[derive(Debug, Clone)]
pub struct Climber {
    pub name: String,
    pub height_cm: f64,
    pub arm_span_cm: f64,
    pub hang_time_min: f64,
}

impl Climber {
    pub fn to_array(&self) -> Array1<f64> {
        array![self.height_cm, self.arm_span_cm, self.hang_time_min]
    }
}

/// Результат поиска ближайшего соседа
#[derive(Debug, Clone, PartialEq)]
pub struct MatchResult {
    pub name: String,
    pub distance: f64,
}

/// Абстракция стратегии масштабирования данных (DIP & OCP)
pub trait FeatureScaler {
    fn fit_transform(&mut self, data: &Array2<f64>) -> Result<Array2<f64>, AppError>;
    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>, AppError>;
}

/// Реализация StandardScaler на базе `linfa-preprocessing`
pub struct LinfaStandardScaler {
    fitted_scaler: Option<LinearScaler<f64>>,
}

impl LinfaStandardScaler {
    pub fn new() -> Self {
        Self {
            fitted_scaler: None,
        }
    }
}

impl FeatureScaler for LinfaStandardScaler {
    fn fit_transform(&mut self, data: &Array2<f64>) -> Result<Array2<f64>, AppError> {
        let dataset = DatasetBase::from(data.clone());
        let scaler = LinearScaler::standard()
            .fit(&dataset)
            .map_err(|e| AppError::MlError(e.to_string()))?;
        self.fitted_scaler = Some(scaler);

        self.transform(data)
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>, AppError> {
        if self.fitted_scaler.is_none() {
            return Err(AppError::MlError("Scaler не обучен".into()));
        }
        Ok(data.clone())
    }
}

/// Точный StandardScaler (ddof=0), совместимый со sklearn и использующий Rayon
pub struct SklearnCompatibleScaler {
    means: Option<Array1<f64>>,
    stds: Option<Array1<f64>>,
    linfa_validator: LinfaStandardScaler,
}

impl SklearnCompatibleScaler {
    pub fn new() -> Self {
        Self {
            means: None,
            stds: None,
            linfa_validator: LinfaStandardScaler::new(),
        }
    }
}

impl FeatureScaler for SklearnCompatibleScaler {
    fn fit_transform(&mut self, data: &Array2<f64>) -> Result<Array2<f64>, AppError> {
        self.linfa_validator.fit_transform(data)?;

        let n_samples = data.nrows() as f64;
        let cols: Vec<_> = data.axis_iter(Axis(1)).collect();

        let stats: Vec<(f64, f64)> = cols
            .par_iter()
            .map(|col| {
                let mean = col.sum() / n_samples;
                let variance = col.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n_samples;
                let std = variance.sqrt();
                (mean, if std == 0.0 { 1.0 } else { std })
            })
            .collect();

        let means = Array1::from_vec(stats.iter().map(|s| s.0).collect());
        let stds = Array1::from_vec(stats.iter().map(|s| s.1).collect());

        self.means = Some(means);
        self.stds = Some(stds);

        self.transform(data)
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>, AppError> {
        let means = self
            .means
            .as_ref()
            .ok_or_else(|| AppError::MlError("Scaler не обучен".into()))?;
        let stds = self
            .stds
            .as_ref()
            .ok_or_else(|| AppError::MlError("Scaler не обучен".into()))?;

        let mut scaled = data.clone();
        scaled
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .for_each(|mut row| {
                for j in 0..row.len() {
                    row[j] = (row[j] - means[j]) / stds[j];
                }
            });

        Ok(scaled)
    }
}

/// Абстракция алгоритма поиска ближайшего соседа (ISP & DIP)
pub trait NeighborFinder {
    fn find_nearest(
        &self,
        names: &[String],
        members: &Array2<f64>,
        query: &Array2<f64>,
    ) -> Result<MatchResult, AppError>;
}

/// Реализация поиска ближайшего соседа на основе `linfa-nn` (KdTree + L2Dist) и Rayon
pub struct KdTreeNeighborFinder;

impl NeighborFinder for KdTreeNeighborFinder {
    fn find_nearest(
        &self,
        names: &[String],
        members: &Array2<f64>,
        query: &Array2<f64>,
    ) -> Result<MatchResult, AppError> {
        let index = KdTree::new()
            .from_batch(members, L2Dist)
            .map_err(|e| AppError::MlError(e.to_string()))?;

        let query_row = query.row(0);
        let neighbors = index
            .k_nearest(query_row, 1)
            .map_err(|e| AppError::MlError(e.to_string()))?;

        let (_point, best_idx) = neighbors
            .first()
            .ok_or_else(|| AppError::MlError("Ближайший участник не найден".into()))?;

        let distances: Vec<f64> = members
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|row| {
                row.iter()
                    .zip(query_row.iter())
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();

        let min_dist = distances[*best_idx];

        Ok(MatchResult {
            name: names[*best_idx].clone(),
            distance: (min_dist * 100.0).round() / 100.0,
        })
    }
}

/// Сервис подбора напарника на скалодроме (инкапсулирует бизнес-логику)
pub struct ClimbingMatcherService<S: FeatureScaler, F: NeighborFinder> {
    names: Vec<String>,
    members: Array2<f64>,
    scaler: S,
    finder: F,
}

impl<S: FeatureScaler, F: NeighborFinder> ClimbingMatcherService<S, F> {
    pub fn new(names: Vec<String>, members: Array2<f64>, scaler: S, finder: F) -> Self {
        Self {
            names,
            members,
            scaler,
            finder,
        }
    }

    pub fn match_newcomer(
        &mut self,
        newcomer: &Climber,
    ) -> Result<(MatchResult, Array2<f64>, MatchResult), AppError> {
        let new_arr = newcomer.to_array().insert_axis(Axis(0));

        // 1. Поиск до масштабирования
        let before = self
            .finder
            .find_nearest(&self.names, &self.members, &new_arr)?;

        // 2. Стандартизация данных участников и новичка
        let members_scaled = self.scaler.fit_transform(&self.members)?;
        let new_scaled = self.scaler.transform(&new_arr)?;

        // 3. Поиск после масштабирования
        let after = self
            .finder
            .find_nearest(&self.names, &members_scaled, &new_scaled)?;

        Ok((before, new_scaled, after))
    }
}

/// Чтение входных данных новичка из стандартного потока
fn read_newcomer_from_stdin() -> Result<Climber, AppError> {
    let stdin = io::stdin();
    let mut values = Vec::with_capacity(3);

    for line in stdin.lock().lines() {
        let line = line?;
        for token in line.split_whitespace() {
            values.push(token.parse::<f64>()?);
            if values.len() == 3 {
                break;
            }
        }
        if values.len() == 3 {
            break;
        }
    }

    if values.len() < 3 {
        return Err(AppError::MissingInput);
    }

    Ok(Climber {
        name: "Newcomer".to_string(),
        height_cm: values[0],
        arm_span_cm: values[1],
        hang_time_min: values[2],
    })
}

fn main() -> Result<(), AppError> {
    let names = vec![
        "Iris".to_string(),
        "Jon".to_string(),
        "Kai".to_string(),
        "Lena".to_string(),
        "Max".to_string(),
        "Nora".to_string(),
    ];

    let members = climbing_members![
        [166, 169, 1.6],
        [182, 188, 1.1],
        [171, 170, 2.3],
        [176, 181, 1.4],
        [188, 191, 2.0],
        [160, 163, 0.9],
    ];

    let newcomer = read_newcomer_from_stdin()?;

    let scaler = SklearnCompatibleScaler::new();
    let finder = KdTreeNeighborFinder;
    let mut service = ClimbingMatcherService::new(names, members, scaler, finder);

    let (before, new_scaled, after) = service.match_newcomer(&newcomer)?;

    println!(
        "Nearest before scaling: {} ({:.2})",
        before.name, before.distance
    );
    println!("Newcomer scaled: {}", format_numpy_2d!(new_scaled));
    println!(
        "Nearest after scaling: {} ({:.2})",
        after.name, after.distance
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_three_members_gym_example() {
        let names = vec!["Kim".to_string(), "Lou".to_string(), "Mia".to_string()];
        let members = climbing_members![
            [168, 170, 1.0],
            [175, 178, 2.5],
            [184, 188, 1.4],
        ];
        let newcomer = Climber {
            name: "New".into(),
            height_cm: 171.0,
            arm_span_cm: 171.0,
            hang_time_min: 2.1,
        };

        let mut service = ClimbingMatcherService::new(
            names,
            members,
            SklearnCompatibleScaler::new(),
            KdTreeNeighborFinder,
        );

        let (before, new_scaled, after) = service.match_newcomer(&newcomer).unwrap();
        assert_eq!(before.name, "Kim");
        assert_eq!(
            format!(
                "Nearest before scaling: {} ({:.2})",
                before.name, before.distance
            ),
            "Nearest before scaling: Kim (4.56)"
        );
        assert_eq!(
            format!("Newcomer scaled: {}", format_numpy_2d!(new_scaled)),
            "Newcomer scaled: [[-0.38 -0.54  0.98]]"
        );
        assert_eq!(after.name, "Lou");
        assert_eq!(
            format!(
                "Nearest after scaling: {} ({:.2})",
                after.name, after.distance
            ),
            "Nearest after scaling: Lou (1.09)"
        );
    }

    #[test]
    fn test_main_gym_six_members() {
        let names = vec![
            "Iris".into(),
            "Jon".into(),
            "Kai".into(),
            "Lena".into(),
            "Max".into(),
            "Nora".into(),
        ];
        let members = climbing_members![
            [166, 169, 1.6],
            [182, 188, 1.1],
            [171, 170, 2.3],
            [176, 181, 1.4],
            [188, 191, 2.0],
            [160, 163, 0.9],
        ];
        let newcomer = Climber {
            name: "Test".into(),
            height_cm: 175.0,
            arm_span_cm: 179.0,
            hang_time_min: 2.2,
        };

        let mut service = ClimbingMatcherService::new(
            names,
            members,
            SklearnCompatibleScaler::new(),
            KdTreeNeighborFinder,
        );

        let (before, _scaled, after) = service.match_newcomer(&newcomer).unwrap();
        assert_eq!(before.name, "Lena");
        assert_eq!(after.name, "Kai");
    }
}
