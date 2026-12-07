use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::io::{self, BufRead};

// Макрос для декларативного создания датасета (DRY)
macro_rules! moving_dataset {
    (boxes: [$($x:expr),* $(,)?], hours: [$($y:expr),* $(,)?]) => {
        MovingDataset::new(
            Array1::from_vec(vec![$($x as f64),*]),
            Array1::from_vec(vec![$($y as f64),*]),
        )
    };
}

// Макрос для последовательного считывания чисел из stdin
macro_rules! read_inputs {
    ($lines:expr, $($var:ident : $t:ty),+ $(,)?) => {
        $(
            let $var: $t = $lines
                .next()
                .expect("Недостаточно входных данных")
                .expect("Ошибка чтения строки")
                .trim()
                .parse()
                .expect("Некорректный числовой формат");
        )+
    };
}

// Single Responsibility: хранение данных о переездах
#[derive(Debug, Clone)]
pub struct MovingDataset {
    pub boxes: Array1<f64>,
    pub hours: Array1<f64>,
}

impl MovingDataset {
    pub fn new(boxes: Array1<f64>, hours: Array1<f64>) -> Self {
        assert_eq!(boxes.len(), hours.len(), "Размеры выборок должны совпадать");
        Self { boxes, hours }
    }
}

// Interface Segregation & Dependency Inversion: абстракция регрессионной модели
pub trait RegressionModel: Sync + Send {
    fn name(&self) -> &str;
    fn predict(&self, x: &Array1<f64>) -> Array1<f64>;
}

// Open/Closed: линейная гипотеза (y = slope * x + intercept)
#[derive(Debug, Clone)]
pub struct LinearHypothesis {
    name: String,
    slope: f64,
    intercept: f64,
}

impl LinearHypothesis {
    pub fn new(name: impl Into<String>, slope: f64, intercept: f64) -> Self {
        Self {
            name: name.into(),
            slope,
            intercept,
        }
    }

    pub fn slope(&self) -> f64 {
        self.slope
    }

    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl RegressionModel for LinearHypothesis {
    fn name(&self) -> &str {
        &self.name
    }

    fn predict(&self, x: &Array1<f64>) -> Array1<f64> {
        x.mapv(|val| self.slope * val + self.intercept)
    }
}

// Компонент оценки метрик качества моделей
pub trait LossMetric: Sync + Send {
    fn compute(&self, y_true: &Array1<f64>, y_pred: &Array1<f64>) -> f64;
}

pub struct SumOfSquaredResiduals;

impl LossMetric for SumOfSquaredResiduals {
    fn compute(&self, y_true: &Array1<f64>, y_pred: &Array1<f64>) -> f64 {
        let diff = y_true - y_pred;
        diff.mapv(|e| e.powi(2)).sum()
    }
}

// Оценщик гипотез с многопоточным выполнением через Rayon
pub struct ModelEvaluator<M: LossMetric> {
    metric: M,
}

impl<M: LossMetric> ModelEvaluator<M> {
    pub fn new(metric: M) -> Self {
        Self { metric }
    }

    pub fn evaluate_parallel(
        &self,
        dataset: &MovingDataset,
        models: &[Box<dyn RegressionModel>],
    ) -> Vec<(String, f64)> {
        models
            .par_iter()
            .map(|model| {
                let preds = model.predict(&dataset.boxes);
                let score = self.metric.compute(&dataset.hours, &preds);
                (model.name().to_string(), score)
            })
            .collect()
    }
}

// ML-компонент на базе Linfa для обучения оптимальной регрессии (OLS)
pub struct OptimalMlTrainer;

impl OptimalMlTrainer {
    pub fn fit_ols(dataset: &MovingDataset) -> LinearHypothesis {
        let n = dataset.boxes.len();
        let x_matrix = Array2::from_shape_vec((n, 1), dataset.boxes.to_vec())
            .expect("Ошибка формирования матрицы признаков");
        let linfa_ds = Dataset::new(x_matrix, dataset.hours.clone());

        let model = LinearRegression::default()
            .fit(&linfa_ds)
            .expect("Ошибка обучения линейной регрессии");

        let slope = model.params()[0];
        let intercept = model.intercept();
        LinearHypothesis::new("optimal_ml", slope, intercept)
    }
}

// Форматирование округления как в Python/NumPy (убираем лишние .00 или .10)
fn format_rounded(val: f64) -> String {
    let rounded = (val * 100.0).round() / 100.0;
    let s = format!("{:.2}", rounded);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn main() {
    let dataset = moving_dataset!(
        boxes: [10, 18, 25, 32, 40, 47, 55, 60],
        hours: [2.5, 3.5, 5.0, 5.5, 7.0, 8.0, 9.5, 10.0]
    );

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    read_inputs!(
        lines,
        slope1: f64,
        intercept1: f64,
        slope2: f64,
        intercept2: f64
    );

    let models: Vec<Box<dyn RegressionModel>> = vec![
        Box::new(LinearHypothesis::new("line 1", slope1, intercept1)),
        Box::new(LinearHypothesis::new("line 2", slope2, intercept2)),
    ];

    let evaluator = ModelEvaluator::new(SumOfSquaredResiduals);
    let results = evaluator.evaluate_parallel(&dataset, &models);

    let (name1, ssr1) = &results[0];
    let (name2, ssr2) = &results[1];

    println!("Line 1 SSR: {}", format_rounded(*ssr1));
    println!("Line 2 SSR: {}", format_rounded(*ssr2));

    let best_name = if ssr1 < ssr2 { name1 } else { name2 };
    println!("Better: {}", best_name);

    // Обучаем ML-модель (Linfa OLS) для проверки минимально возможного SSR
    let _ml_optimal = OptimalMlTrainer::fit_ols(&dataset);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssr_evaluation_and_best_line() {
        let dataset = moving_dataset!(
            boxes: [10, 18, 25, 32, 40, 47, 55, 60],
            hours: [2.5, 3.5, 5.0, 5.5, 7.0, 8.0, 9.5, 10.0]
        );

        let models: Vec<Box<dyn RegressionModel>> = vec![
            Box::new(LinearHypothesis::new("line 1", 0.16, 0.8)),
            Box::new(LinearHypothesis::new("line 2", 0.12, 2.5)),
        ];

        let evaluator = ModelEvaluator::new(SumOfSquaredResiduals);
        let results = evaluator.evaluate_parallel(&dataset, &models);

        assert_eq!(format_rounded(results[0].1), "0.57");
        assert_eq!(format_rounded(results[1].1), "4.1");
        assert!(results[0].1 < results[1].1);
    }

    #[test]
    fn test_linfa_ols_reduces_ssr() {
        let dataset = moving_dataset!(
            boxes: [10, 18, 25, 32, 40, 47, 55, 60],
            hours: [2.5, 3.5, 5.0, 5.5, 7.0, 8.0, 9.5, 10.0]
        );

        let ml_model = OptimalMlTrainer::fit_ols(&dataset);
        let metric = SumOfSquaredResiduals;
        let ml_ssr = metric.compute(&dataset.hours, &ml_model.predict(&dataset.boxes));

        assert!(ml_ssr < 0.57);
    }
}
