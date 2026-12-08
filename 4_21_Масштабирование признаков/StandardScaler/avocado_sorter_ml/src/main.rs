use linfa::prelude::*;
use linfa_preprocessing::linear_scaling::LinearScaler;
use ndarray::{Array2, Axis};
use rayon::prelude::*;
use std::io::{self, BufRead};
use thiserror::Error;

/// Макрос для удобного создания матрицы обучающей выборки (аналог np.array([[...], ...]))
macro_rules! feature_matrix {
    ( $( [ $( $x:expr ),* $(,)? ] ),* $(,)? ) => {{
        let rows: Vec<Vec<f64>> = vec![ $( vec![ $( $x as f64 ),* ] ),* ];
        let n_rows = rows.len();
        let n_cols = if n_rows > 0 { rows[0].len() } else { 0 };
        let flat: Vec<f64> = rows.into_iter().flatten().collect();
        Array2::from_shape_vec((n_rows, n_cols), flat)
            .expect("Все строки матрицы должны иметь одинаковую длину")
    }};
}

/// Макрос для форматирования чисел в стиле numpy print(np.round(arr, 2))
macro_rules! format_np_row {
    ($row:expr) => {{
        let formatted: Vec<String> = $row
            .iter()
            .map(|&val| {
                let mut r = (val * 100.0).round() / 100.0;
                if r == 0.0 {
                    r = 0.0;
                }
                let s = format!("{:.2}", r);
                let trimmed = s.trim_end_matches('0');
                format!("{:<4}", trimmed)
            })
            .collect();
        format!("[[{}]]", formatted.join(" "))
    }};
}

/// Обработка ошибок приложения (Single Responsibility)
#[derive(Error, Debug)]
pub enum SorterError {
    #[error("Ошибка чтения из стандартного ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Ожидалось 3 числовых значения (вес, твёрдость, дни), получено меньше")]
    NotEnoughInputs,
    #[error("Ошибка парсинга числа: {0}")]
    ParseFloat(#[from] std::num::ParseFloatError),
    #[error("Ошибка обучения ML-скейлера: {0}")]
    Preprocessing(#[from] linfa_preprocessing::PreprocessingError),
}

/// Доменная модель авокадо (инкапсуляция параметров)
#[derive(Debug, Clone)]
pub struct AvocadoSample {
    pub weight: f64,
    pub firmness: f64,
    pub days: f64,
}

impl AvocadoSample {
    pub fn new(weight: f64, firmness: f64, days: f64) -> Self {
        Self {
            weight,
            firmness,
            days,
        }
    }

    pub fn to_single_row_matrix(&self) -> Array2<f64> {
        feature_matrix![[self.weight, self.firmness, self.days]]
    }
}

/// SOLID (Interface Segregation & Dependency Inversion):
/// Абстракция источника данных для чтения параметров нового авокадо
pub trait SampleReader {
    fn read_sample(&self) -> Result<AvocadoSample, SorterError>;
}

/// Конкретная реализация чтения с конвейера через stdin
pub struct StdinAvocadoReader;

impl SampleReader for StdinAvocadoReader {
    fn read_sample(&self) -> Result<AvocadoSample, SorterError> {
        let stdin = io::stdin();
        let mut values = Vec::with_capacity(3);

        for line in stdin.lock().lines() {
            let line = line?;
            for token in line.split_whitespace() {
                values.push(token.parse::<f64>()?);
                if values.len() == 3 {
                    return Ok(AvocadoSample::new(values[0], values[1], values[2]));
                }
            }
        }

        Err(SorterError::NotEnoughInputs)
    }
}

/// SOLID (Interface Segregation): Абстракция ML-модели масштабирования
pub trait FeatureScaler {
    fn fit_transform_sample(
        &self,
        x_train: &Array2<f64>,
        new_sample: &AvocadoSample,
    ) -> Result<Array2<f64>, SorterError>;
}

/// Реализация стандартизации (Z-score) поверх библиотеки linfa-preprocessing
pub struct LinfaStandardScaler;

impl FeatureScaler for LinfaStandardScaler {
    fn fit_transform_sample(
        &self,
        x_train: &Array2<f64>,
        new_sample: &AvocadoSample,
    ) -> Result<Array2<f64>, SorterError> {
        let train_dataset = DatasetBase::from(x_train.clone());
        let fitted_scaler = LinearScaler::standard().fit(&train_dataset)?;

        let new_matrix = new_sample.to_single_row_matrix();
        let new_dataset = DatasetBase::from(new_matrix);
        let scaled_dataset = fitted_scaler.transform(new_dataset);

        Ok(scaled_dataset.records().clone())
    }
}

/// SOLID (Open/Closed): Анализатор аномалий с поддержкой многопоточности (Rayon)
pub struct OutlierDetector {
    std_threshold: f64,
}

impl OutlierDetector {
    pub fn new(std_threshold: f64) -> Self {
        Self { std_threshold }
    }

    pub fn count_outliers(&self, scaled_matrix: &Array2<f64>) -> usize {
        scaled_matrix
            .as_slice()
            .unwrap_or(&[])
            .par_iter()
            .filter(|&&z_score| z_score.abs() > self.std_threshold)
            .count()
    }
}

/// Оркестратор конвейера сортировки (Dependency Injection через обобщения)
pub struct AvocadoSorterPipeline<R: SampleReader, S: FeatureScaler> {
    x_train: Array2<f64>,
    reader: R,
    scaler: S,
    detector: OutlierDetector,
}

impl<R: SampleReader, S: FeatureScaler> AvocadoSorterPipeline<R, S> {
    pub fn new(x_train: Array2<f64>, reader: R, scaler: S, std_threshold: f64) -> Self {
        Self {
            x_train,
            reader,
            scaler,
            detector: OutlierDetector::new(std_threshold),
        }
    }

    pub fn run(&self) -> Result<(), SorterError> {
        let new_avocado = self.reader.read_sample()?;
        let scaled = self
            .scaler
            .fit_transform_sample(&self.x_train, &new_avocado)?;

        let row = scaled.index_axis(Axis(0), 0);
        let total_features = row.len();
        let far = self.detector.count_outliers(&scaled);

        println!("New avocado: {}", format_np_row!(row));
        println!(
            "{} of {} measurements are more than 2 std from the training avocados",
            far, total_features
        );

        Ok(())
    }
}

fn main() -> Result<(), SorterError> {
    let x_train = feature_matrix![
        [210, 8, 2],
        [185, 5, 6],
        [240, 7, 3],
        [170, 3, 9],
        [225, 6, 5],
        [195, 4, 7]
    ];

    let pipeline = AvocadoSorterPipeline::new(
        x_train,
        StdinAvocadoReader,
        LinfaStandardScaler,
        2.0,
    );

    pipeline.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avocado_scaling_and_outliers() {
        let x_train = feature_matrix![
            [210, 8, 2],
            [185, 5, 6],
            [240, 7, 3],
            [170, 3, 9],
            [225, 6, 5],
            [195, 4, 7]
        ];

        let sample = AvocadoSample::new(273.0, 5.5, 5.54);
        let scaler = LinfaStandardScaler;
        let scaled = scaler.fit_transform_sample(&x_train, &sample).unwrap();

        let detector = OutlierDetector::new(2.0);
        assert_eq!(detector.count_outliers(&scaled), 1);

        let formatted = format_np_row!(scaled.index_axis(Axis(0), 0));
        assert_eq!(formatted, "[[2.98 0.   0.09]]");
    }
}
