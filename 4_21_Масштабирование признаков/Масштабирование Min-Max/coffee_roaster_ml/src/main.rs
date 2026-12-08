use linfa::prelude::*;
use linfa_nn::distance::{Distance, L2Dist};
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView1};
use std::io::{self, BufRead};
use thiserror::Error;

/// Ошибки приложения
#[derive(Debug, Error)]
pub enum CoffeeError {
    #[error("Ошибка чтения ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Некорректный индекс: {0}")]
    InvalidInput(String),
    #[error("Индекс {index} выходит за пределы датасета (0..{len})")]
    IndexOutOfBounds { index: usize, len: usize },
    #[error("Ошибка ML-препроцессинга: {0}")]
    Preprocessing(String),
}

/// Макрос для удобного создания 2D-матрицы признаков из табличных строк
macro_rules! coffee_matrix {
    ( $( [ $( $val:expr ),* $(,)? ] ),* $(,)? ) => {{
        let rows: Vec<Vec<f64>> = vec![
            $( vec![ $( $val as f64 ),* ] ),*
        ];
        let nrows = rows.len();
        let ncols = if nrows > 0 { rows[0].len() } else { 0 };
        let flat: Vec<f64> = rows.into_iter().flatten().collect();
        Array2::from_shape_vec((nrows, ncols), flat)
            .expect("Все строки матрицы кофе должны иметь одинаковую длину")
    }};
}

/// Макрос для округления числа до заданного количества знаков после запятой
macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        ($val * factor).round() / factor
    }};
}

/// Абстракция масштабирования признаков (ISP / DIP)
pub trait FeatureScaler: Send + Sync {
    fn fit_transform(&self, data: &Array2<f64>) -> Result<Array2<f64>, CoffeeError>;
}

/// Абстракция вычисления расстояния между образцами (ISP / DIP)
pub trait DistanceMetric: Send + Sync {
    fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64;
}

/// Реализация Min-Max масштабирования на базе `linfa_preprocessing::linear_scaling::LinearScaler`
pub struct LinfaMinMaxScaler;

impl FeatureScaler for LinfaMinMaxScaler {
    fn fit_transform(&self, data: &Array2<f64>) -> Result<Array2<f64>, CoffeeError> {
        let dataset = DatasetBase::from(data.clone());
        let scaler = LinearScaler::min_max()
            .fit(&dataset)
            .map_err(|e| CoffeeError::Preprocessing(e.to_string()))?;
        let transformed = scaler.transform(dataset);
        Ok(transformed.records().to_owned())
    }
}

/// Реализация евклидова расстояния на базе `linfa-nn` (`L2Dist`)
pub struct LinfaEuclideanMetric;

impl DistanceMetric for LinfaEuclideanMetric {
    fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
        L2Dist.distance(a, b)
    }
}

/// Доменная модель набора сортов кофе (SRP)
pub struct CoffeeDataset {
    features: Array2<f64>,
}

impl CoffeeDataset {
    pub fn new(features: Array2<f64>) -> Self {
        Self { features }
    }

    pub fn len(&self) -> usize {
        self.features.nrows()
    }

    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    pub fn features(&self) -> &Array2<f64> {
        &self.features
    }

    pub fn validate_index(&self, idx: usize) -> Result<(), CoffeeError> {
        if idx >= self.len() {
            return Err(CoffeeError::IndexOutOfBounds {
                index: idx,
                len: self.len(),
            });
        }
        Ok(())
    }
}

/// Результат анализа схожести двух сортов кофе
pub struct ComparisonReport {
    pub i: usize,
    pub j: usize,
    pub scaled_matrix: Array2<f64>,
    pub distance_before: f64,
    pub distance_after: f64,
}

/// Сервис анализа кофе (DIP: зависит от трейтов FeatureScaler и DistanceMetric)
pub struct CoffeeSimilarityAnalyzer<S: FeatureScaler, M: DistanceMetric> {
    scaler: S,
    metric: M,
}

impl<S: FeatureScaler, M: DistanceMetric> CoffeeSimilarityAnalyzer<S, M> {
    pub fn new(scaler: S, metric: M) -> Self {
        Self { scaler, metric }
    }

    pub fn analyze(
        &self,
        dataset: &CoffeeDataset,
        i: usize,
        j: usize,
    ) -> Result<ComparisonReport, CoffeeError> {
        dataset.validate_index(i)?;
        dataset.validate_index(j)?;

        let raw = dataset.features();
        let scaled = self.scaler.fit_transform(raw)?;

        // Параллельный расчёт расстояний до и после масштабирования через Rayon
        let (dist_before, dist_after) = rayon::join(
            || self.metric.distance(raw.row(i), raw.row(j)),
            || self.metric.distance(scaled.row(i), scaled.row(j)),
        );

        Ok(ComparisonReport {
            i,
            j,
            scaled_matrix: scaled,
            distance_before: round_to!(dist_before, 2),
            distance_after: round_to!(dist_after, 2),
        })
    }
}

/// Форматирование вывода в стиле NumPy (SRP)
pub struct NumpyStyleFormatter;

impl NumpyStyleFormatter {
    pub fn print_report(report: &ComparisonReport) {
        println!("Every column from 0 to 1:");

        // Параллельное форматирование строк матрицы с сохранением порядка (ndarray + rayon)
        let formatted_rows: Vec<String> = report
            .scaled_matrix
            .outer_iter()
            .into_par_iter()
            .map(|row| {
                let cols: Vec<String> = row
                    .iter()
                    .map(|&v| {
                        let rounded = round_to!(v, 2);
                        let clean = if rounded == 0.0 { 0.0 } else { rounded };
                        Self::format_numpy_float(clean)
                    })
                    .collect();
                format!("[{}]", cols.join(" "))
            })
            .collect();

        let last_idx = formatted_rows.len().saturating_sub(1);
        for (idx, row_str) in formatted_rows.iter().enumerate() {
            let prefix = if idx == 0 { "[" } else { " " };
            let suffix = if idx == last_idx { "]" } else { "" };
            println!("{}{}{}", prefix, row_str, suffix);
        }

        println!(
            "Coffees {} and {}: {} apart before scaling, {} after",
            report.i, report.j, report.distance_before, report.distance_after
        );
    }

    /// Повторяет форматирование np.round(..., 2) при печати массива (убирает хвостовые нули после точки)
    fn format_numpy_float(val: f64) -> String {
        let s = format!("{:.2}", val);
        let trimmed = s.trim_end_matches('0');
        format!("{:<4}", trimmed)
    }
}

fn read_usize<R: BufRead>(reader: &mut R) -> Result<usize, CoffeeError> {
    let mut line = String::new();
    let bytes = reader.read_line(&mut line)?;
    if bytes == 0 {
        return Err(CoffeeError::InvalidInput("Ожидалось целое число".into()));
    }
    line.trim()
        .parse::<usize>()
        .map_err(|_| CoffeeError::InvalidInput(format!("Некорректное число: '{}'", line.trim())))
}

fn main() -> Result<(), CoffeeError> {
    // Одна строка на каждый кофе: температура воды в C, время заваривания в секундах, кофеин в mg
    let beans = coffee_matrix![
        [88, 120, 60],
        [96, 300, 30],
        [86, 90, 70],
        [94, 240, 120],
        [90, 180, 90],
        [84, 60, 50],
    ];

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let i = read_usize(&mut reader)?;
    let j = read_usize(&mut reader)?;

    let dataset = CoffeeDataset::new(beans);
    let analyzer = CoffeeSimilarityAnalyzer::new(LinfaMinMaxScaler, LinfaEuclideanMetric);
    let report = analyzer.analyze(&dataset, i, j)?;

    NumpyStyleFormatter::print_report(&report);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coffee_similarity_0_and_1() {
        let beans = coffee_matrix![
            [88, 120, 60],
            [96, 300, 30],
            [86, 90, 70],
            [94, 240, 120],
            [90, 180, 90],
            [84, 60, 50],
        ];
        let dataset = CoffeeDataset::new(beans);
        let analyzer = CoffeeSimilarityAnalyzer::new(LinfaMinMaxScaler, LinfaEuclideanMetric);
        let report = analyzer.analyze(&dataset, 0, 1).unwrap();

        assert_eq!(report.distance_before, 182.66);
        assert_eq!(report.distance_after, 1.06);
        assert_eq!(round_to!(report.scaled_matrix[[0, 0]], 2), 0.33);
        assert_eq!(round_to!(report.scaled_matrix[[1, 1]], 2), 1.0);
    }

    #[test]
    fn test_three_other_beans_from_prompt() {
        let beans = coffee_matrix![
            [95, 240, 80],
            [90, 180, 40],
            [85, 120, 100],
        ];
        let dataset = CoffeeDataset::new(beans);
        let analyzer = CoffeeSimilarityAnalyzer::new(LinfaMinMaxScaler, LinfaEuclideanMetric);
        let report = analyzer.analyze(&dataset, 0, 1).unwrap();

        assert_eq!(report.distance_before, 72.28);
        assert_eq!(report.distance_after, 0.97);
    }
}
