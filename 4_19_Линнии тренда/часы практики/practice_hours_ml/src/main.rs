use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

// ==========================================
// 1. МАКРОСЫ (Declarative Macros)
// ==========================================

macro_rules! domain_error {
    ($msg:expr) => {
        AppError::Domain($msg.to_string())
    };
    ($fmt:expr, $($arg:tt)*) => {
        AppError::Domain(format!($fmt, $($arg)*))
    };
}

macro_rules! ensure {
    ($cond:expr, $msg:expr) => {
        if !$cond {
            return Err(domain_error!($msg));
        }
    };
}

macro_rules! parallel_sum_sq {
    ($iter:expr, $expr:expr) => {
        $iter.par_iter().map($expr).sum::<f64>()
    };
}

// ==========================================
// 2. ОБРАБОТКА ОШИБОК И МОДЕЛЬ ДАННЫХ (ООП)
// ==========================================

#[derive(Error, Debug)]
pub enum AppError {
    #[error("Ошибка ввода-вывода: {0}")]
    Io(#[from] io::Error),
    #[error("Ошибка чтения CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("Ошибка ML-модели: {0}")]
    Ml(String),
    #[error("Ошибка графики: {0}")]
    Plot(String),
    #[error("Ошибка предметной области: {0}")]
    Domain(String),
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct LearnerRecord {
    pub hours: f64,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct RegressionResult {
    pub slope: f64,
    pub intercept: f64,
    pub r_squared: f64,
    pub needed_hours: f64,
    pub min_hours: f64,
    pub max_hours: f64,
}

impl RegressionResult {
    pub fn predict(&self, hours: f64) -> f64 {
        self.slope * hours + self.intercept
    }

    pub fn is_outside_range(&self) -> bool {
        self.needed_hours < self.min_hours || self.needed_hours > self.max_hours
    }
}

// ==========================================
// 3. АБСТРАКЦИИ (SOLID: ISP, DIP)
// ==========================================

pub trait DataRepository {
    fn load_records(&self) -> Result<Vec<LearnerRecord>, AppError>;
}

pub trait ScorePredictor {
    fn fit_and_evaluate(
        &self,
        records: &[LearnerRecord],
        target_score: f64,
    ) -> Result<RegressionResult, AppError>;
}

pub trait ChartVisualizer {
    fn render(
        &self,
        records: &[LearnerRecord],
        result: &RegressionResult,
        target_score: i64,
        output_path: &str,
    ) -> Result<(), AppError>;
}

// ==========================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (SOLID: SRP, OCP)
// ==========================================

pub struct CsvPracticeRepository {
    file_path: String,
}

impl CsvPracticeRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl DataRepository for CsvPracticeRepository {
    fn load_records(&self) -> Result<Vec<LearnerRecord>, AppError> {
        let path = Path::new(&self.file_path);
        ensure!(path.exists(), "Файл practice.csv не найден");

        let file = File::open(path)?;
        let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(file);

        let mut records = Vec::new();
        for result in rdr.deserialize() {
            let record: LearnerRecord = result?;
            records.push(record);
        }

        ensure!(!records.is_empty(), "Набор данных пуст");
        Ok(records)
    }
}

pub struct LinfaScorePredictor;

impl ScorePredictor for LinfaScorePredictor {
    fn fit_and_evaluate(
        &self,
        records: &[LearnerRecord],
        target_score: f64,
    ) -> Result<RegressionResult, AppError> {
        let n = records.len();
        ensure!(n >= 2, "Недостаточно записей для построения регрессии");

        let (hours_vec, scores_vec): (Vec<f64>, Vec<f64>) =
            records.par_iter().map(|r| (r.hours, r.score)).unzip();

        let x = Array2::from_shape_vec((n, 1), hours_vec.clone())
            .map_err(|e| AppError::Ml(e.to_string()))?;
        let y = Array1::from_vec(scores_vec.clone());

        let dataset = Dataset::new(x, y);
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| AppError::Ml(e.to_string()))?;

        let slope = model.params()[0];
        let intercept = model.intercept();

        ensure!(
            slope.abs() > f64::EPSILON,
            "Наклон прямой равен нулю, невозможно вычислить часы"
        );

        let mean_y = scores_vec.par_iter().sum::<f64>() / (n as f64);
        let ss_res = parallel_sum_sq!(records, |r| {
            let pred = slope * r.hours + intercept;
            (r.score - pred).powi(2)
        });
        let ss_tot = parallel_sum_sq!(scores_vec, |&score| (score - mean_y).powi(2));

        let r_squared = if ss_tot > 0.0 {
            1.0 - (ss_res / ss_tot)
        } else {
            1.0
        };

        let needed_hours = (target_score - intercept) / slope;

        let min_hours = hours_vec
            .par_iter()
            .cloned()
            .reduce(|| f64::INFINITY, f64::min);
        let max_hours = hours_vec
            .par_iter()
            .cloned()
            .reduce(|| f64::NEG_INFINITY, f64::max);

        Ok(RegressionResult {
            slope,
            intercept,
            r_squared,
            needed_hours,
            min_hours,
            max_hours,
        })
    }
}

pub struct PlottersVisualizer;

impl ChartVisualizer for PlottersVisualizer {
    fn render(
        &self,
        records: &[LearnerRecord],
        result: &RegressionResult,
        target_score: i64,
        output_path: &str,
    ) -> Result<(), AppError> {
        let root = BitMapBackend::new(output_path, (900, 600)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| AppError::Plot(e.to_string()))?;

        let target_f64 = target_score as f64;

        let x_min = result.min_hours.min(result.needed_hours);
        let x_max = result.max_hours.max(result.needed_hours);
        let x_pad = (x_max - x_min).max(1.0) * 0.1;

        let y_min = records
            .iter()
            .map(|r| r.score)
            .fold(target_f64, f64::min);
        let y_max = records
            .iter()
            .map(|r| r.score)
            .fold(target_f64, f64::max);
        let y_pad = (y_max - y_min).max(5.0) * 0.1;

        let title = format!("Practice for a Score of {}", target_score);

        let mut chart = ChartBuilder::on(&root)
            .caption(&title, ("sans-serif", 24).into_font())
            .margin(20)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(
                (x_min - x_pad)..(x_max + x_pad),
                (y_min - y_pad)..(y_max + y_pad),
            )
            .map_err(|e| AppError::Plot(e.to_string()))?;

        chart
            .configure_mesh()
            .x_desc("Hours practiced")
            .y_desc("Score")
            .draw()
            .map_err(|e| AppError::Plot(e.to_string()))?;

        chart
            .draw_series(
                records
                    .iter()
                    .map(|r| Circle::new((r.hours, r.score), 5, BLUE.filled())),
            )
            .map_err(|e| AppError::Plot(e.to_string()))?
            .label("Learners")
            .legend(|(x, y)| Circle::new((x + 10, y), 5, BLUE.filled()));

        let steps = 50;
        let step_size = (result.max_hours - result.min_hours) / ((steps - 1) as f64);
        let fit_points: Vec<(f64, f64)> = (0..steps)
            .into_par_iter()
            .map(|i| {
                let x = result.min_hours + (i as f64) * step_size;
                (x, result.predict(x))
            })
            .collect();

        chart
            .draw_series(LineSeries::new(fit_points, &RED))
            .map_err(|e| AppError::Plot(e.to_string()))?
            .label("Fit")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));

        chart
            .draw_series(std::iter::once(Circle::new(
                (result.needed_hours, target_f64),
                6,
                GREEN.filled(),
            )))
            .map_err(|e| AppError::Plot(e.to_string()))?
            .label("Needed")
            .legend(|(x, y)| Circle::new((x + 10, y), 6, GREEN.filled()));

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()
            .map_err(|e| AppError::Plot(e.to_string()))?;

        root.present()
            .map_err(|e| AppError::Plot(e.to_string()))?;

        Ok(())
    }
}

// ==========================================
// 5. СЕРВИС-КООРДИНАТОР (SOLID: DIP)
// ==========================================

pub struct PracticeAnalysisService<R, P, V> {
    repository: R,
    predictor: P,
    visualizer: V,
}

impl<R, P, V> PracticeAnalysisService<R, P, V>
where
    R: DataRepository,
    P: ScorePredictor,
    V: ChartVisualizer,
{
    pub fn new(repository: R, predictor: P, visualizer: V) -> Self {
        Self {
            repository,
            predictor,
            visualizer,
        }
    }

    pub fn run(&self, target: i64, chart_path: &str) -> Result<RegressionResult, AppError> {
        let records = self.repository.load_records()?;
        let res = self.predictor.fit_and_evaluate(&records, target as f64)?;

        println!(
            "The line explains {:.1}% of the scores",
            res.r_squared * 100.0
        );
        println!("Hours for a score of {}: {:.2}", target, res.needed_hours);

        if res.is_outside_range() {
            println!(
                "Warning: outside the data, which runs from {:.1} to {:.1} hours",
                res.min_hours, res.max_hours
            );
        }

        self.visualizer
            .render(&records, &res, target, chart_path)?;

        Ok(res)
    }
}

// ==========================================
// 6. ТОЧКА ВХОДА
// ==========================================

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line)?;

    let target: i64 = line
        .trim()
        .parse()
        .map_err(|_| domain_error!("Ожидалось целое число для target"))?;

    let service = PracticeAnalysisService::new(
        CsvPracticeRepository::new("practice.csv"),
        LinfaScorePredictor,
        PlottersVisualizer,
    );

    service.run(target, "practice_plot.png")?;

    Ok(())
}

// ==========================================
// 7. ЮНИТ-ТЕСТЫ
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct MockRepository {
        data: Vec<LearnerRecord>,
    }

    impl DataRepository for MockRepository {
        fn load_records(&self) -> Result<Vec<LearnerRecord>, AppError> {
            Ok(self.data.clone())
        }
    }

    struct MockVisualizer;

    impl ChartVisualizer for MockVisualizer {
        fn render(
            &self,
            _records: &[LearnerRecord],
            _result: &RegressionResult,
            _target_score: i64,
            _output_path: &str,
        ) -> Result<(), AppError> {
            Ok(())
        }
    }

    #[test]
    fn test_exact_linear_regression_and_in_range() {
        // y = 10 * x + 20
        let records = vec![
            LearnerRecord { hours: 1.0, score: 30.0 },
            LearnerRecord { hours: 2.0, score: 40.0 },
            LearnerRecord { hours: 3.0, score: 50.0 },
            LearnerRecord { hours: 4.0, score: 60.0 },
        ];

        let predictor = LinfaScorePredictor;
        let res = predictor.fit_and_evaluate(&records, 55.0).unwrap();

        assert!((res.slope - 10.0).abs() < 1e-6);
        assert!((res.intercept - 20.0).abs() < 1e-6);
        assert!((res.r_squared - 1.0).abs() < 1e-6);
        assert!((res.needed_hours - 3.5).abs() < 1e-6);
        assert!(!res.is_outside_range());
    }

    #[test]
    fn test_outside_range_warning_trigger() {
        let records = vec![
            LearnerRecord { hours: 0.5, score: 35.0 },
            LearnerRecord { hours: 8.0, score: 86.0 },
        ];

        let predictor = LinfaScorePredictor;
        let res = predictor.fit_and_evaluate(&records, 95.0).unwrap();

        assert!(res.is_outside_range());
        assert!(res.needed_hours > 8.0);
    }

    #[test]
    fn test_csv_repository_reads_sample_file() {
        let repo = CsvPracticeRepository::new("practice.csv");
        let records = repo.load_records().expect("practice.csv должен читаться");
        assert_eq!(records.len(), 20);
        assert_eq!(records[0].hours, 0.5);
        assert_eq!(records[19].hours, 8.0);
    }

    #[test]
    fn test_service_and_plot_generation() {
        let repo = MockRepository {
            data: vec![
                LearnerRecord { hours: 1.0, score: 40.0 },
                LearnerRecord { hours: 5.0, score: 80.0 },
            ],
        };
        let service = PracticeAnalysisService::new(repo, LinfaScorePredictor, PlottersVisualizer);
        let test_png = "temp_test_plot.png";

        let res = service.run(95, test_png).unwrap();
        assert!(res.is_outside_range());
        assert!(Path::new(test_png).exists());

        let _ = fs::remove_file(test_png);
    }

    #[test]
    fn test_service_with_mock_visualizer() {
        let repo = MockRepository {
            data: vec![
                LearnerRecord { hours: 2.0, score: 50.0 },
                LearnerRecord { hours: 6.0, score: 70.0 },
            ],
        };
        let service = PracticeAnalysisService::new(repo, LinfaScorePredictor, MockVisualizer);
        let res = service.run(60, "unused.png").unwrap();

        assert!((res.needed_hours - 4.0).abs() < 1e-6);
        assert!(!res.is_outside_range());
    }
}
