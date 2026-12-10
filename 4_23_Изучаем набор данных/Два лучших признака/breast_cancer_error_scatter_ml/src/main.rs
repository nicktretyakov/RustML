use anyhow::{Context, Result};
use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::path::Path;
use thiserror::Error;

// ============================================================================
// 1. Ошибки и декларативные макросы
// ============================================================================

#[derive(Error, Debug)]
pub enum AnalysisError {
    #[error("Файл датасета пуст или повреждён")]
    EmptyDataset,
    #[error("Недостаточно признаков error: найдено {0}, требуется минимум 2")]
    InsufficientFeatures(usize),
    #[error("Столбец '{0}' не найден в заголовке CSV")]
    MissingColumn(String),
    #[error("Нулевая дисперсия при расчёте корреляции Пирсона")]
    ZeroVariance,
    #[error("Ошибка отрисовки графика: {0}")]
    PlotError(String),
}

macro_rules! error_feature_names {
    ($($name:expr),+ $(,)?) => {
        vec![$($name.to_string()),+]
    };
}

macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        ($val * factor).round() / factor
    }};
}

// ============================================================================
// 2. Модели предметной области (ООП)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BreastCancerDataset {
    pub features: Array2<f64>,
    pub targets: Array1<usize>,
    pub feature_names: Vec<String>,
    pub target_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct RankedFeature {
    pub index: usize,
    pub name: String,
    pub abs_corr_with_target: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScatterAxesConfig {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
}

// ============================================================================
// 3. Интерфейсы (SOLID: ISP & DIP)
// ============================================================================

pub trait DataLoader {
    fn load(&self) -> Result<BreastCancerDataset>;
}

pub trait CorrelationCalculator: Sync {
    fn pearson_r(&self, x: &[f64], y: &[f64]) -> Result<f64>;
}

pub trait ScatterRenderer {
    fn render(
        &self,
        output_path: &str,
        dataset: &BreastCancerDataset,
        first_idx: usize,
        second_idx: usize,
        config: &ScatterAxesConfig,
    ) -> Result<()>;
}

// ============================================================================
// 4. Реализации компонентов
// ============================================================================

/// Загрузчик реального CSV-файла датасета Breast Cancer Wisconsin (столбцы 10..20)
pub struct CsvBreastCancerLoader {
    path: String,
}

impl CsvBreastCancerLoader {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            path: path.as_ref().to_string_lossy().into_owned(),
        }
    }
}

impl DataLoader for CsvBreastCancerLoader {
    fn load(&self) -> Result<BreastCancerDataset> {
        let feature_names = error_feature_names![
            "radius error",
            "texture error",
            "perimeter error",
            "area error",
            "smoothness error",
            "compactness error",
            "concavity error",
            "concave points error",
            "symmetry error",
            "fractal dimension error",
        ];

        // В sklearn: 0 -> malignant, 1 -> benign
        let target_names = vec!["malignant".to_string(), "benign".to_string()];

        let mut reader = ReaderBuilder::new()
            .has_headers(true)
            .from_path(&self.path)
            .with_context(|| format!("Не удалось открыть CSV-файл: {}", self.path))?;

        let headers = reader
            .headers()
            .context("Не удалось прочитать заголовки CSV")?
            .clone();

        let mut col_indices = Vec::with_capacity(feature_names.len());
        for fname in &feature_names {
            let pos = headers
                .iter()
                .position(|h| h == fname)
                .ok_or_else(|| AnalysisError::MissingColumn(fname.clone()))?;
            col_indices.push(pos);
        }

        let target_idx = headers
            .iter()
            .position(|h| h == "target")
            .ok_or_else(|| AnalysisError::MissingColumn("target".to_string()))?;

        let mut rows_x: Vec<Vec<f64>> = Vec::new();
        let mut rows_y: Vec<usize> = Vec::new();

        for result in reader.records() {
            let record = result.context("Ошибка чтения строки CSV")?;
            let mut row_vals = Vec::with_capacity(col_indices.len());
            for &idx in &col_indices {
                let val: f64 = record[idx]
                    .trim()
                    .parse()
                    .with_context(|| format!("Некорректное число в столбце {}", idx))?;
                row_vals.push(val);
            }
            let target_val: usize = record[target_idx]
                .trim()
                .parse()
                .context("Некорректное значение столбца target")?;

            rows_x.push(row_vals);
            rows_y.push(target_val);
        }

        let n_samples = rows_x.len();
        if n_samples == 0 {
            return Err(AnalysisError::EmptyDataset.into());
        }

        let n_features = feature_names.len();
        let mut features = Array2::<f64>::zeros((n_samples, n_features));
        for (i, row) in rows_x.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                features[[i, j]] = val;
            }
        }
        let targets = Array1::from_vec(rows_y);

        Ok(BreastCancerDataset {
            features,
            targets,
            feature_names,
            target_names,
        })
    }
}

/// Многопоточный вычислитель коэффициента корреляции Пирсона
pub struct ParallelPearsonCalculator;

impl CorrelationCalculator for ParallelPearsonCalculator {
    fn pearson_r(&self, x: &[f64], y: &[f64]) -> Result<f64> {
        let n = x.len() as f64;
        let mean_x = x.par_iter().sum::<f64>() / n;
        let mean_y = y.par_iter().sum::<f64>() / n;

        let (num, den_x, den_y) = x
            .par_iter()
            .zip(y.par_iter())
            .map(|(&xi, &yi)| {
                let dx = xi - mean_x;
                let dy = yi - mean_y;
                (dx * dy, dx * dx, dy * dy)
            })
            .reduce(
                || (0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
            );

        let denom = (den_x * den_y).sqrt();
        if denom == 0.0 {
            return Err(AnalysisError::ZeroVariance.into());
        }
        Ok(num / denom)
    }
}

/// Отрисовщик диаграммы рассеяния через чистый Rust крейт plotters
pub struct PlottersScatterRenderer;

impl ScatterRenderer for PlottersScatterRenderer {
    fn render(
        &self,
        output_path: &str,
        dataset: &BreastCancerDataset,
        first_idx: usize,
        second_idx: usize,
        config: &ScatterAxesConfig,
    ) -> Result<()> {
        let root = BitMapBackend::new(output_path, (900, 650)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| AnalysisError::PlotError(e.to_string()))?;

        let x_col = dataset.features.column(first_idx);
        let y_col = dataset.features.column(second_idx);

        let x_min = x_col.iter().cloned().fold(f64::INFINITY, f64::min);
        let x_max = x_col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let y_min = y_col.iter().cloned().fold(f64::INFINITY, f64::min);
        let y_max = y_col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        let x_pad = (x_max - x_min) * 0.05;
        let y_pad = (y_max - y_min) * 0.05;

        let mut chart = ChartBuilder::on(&root)
            .caption(&config.title, ("sans-serif", 24).into_font())
            .margin(20)
            .x_label_area_size(45)
            .y_label_area_size(60)
            .build_cartesian_2d(
                (x_min - x_pad)..(x_max + x_pad),
                (y_min - y_pad)..(y_max + y_pad),
            )
            .map_err(|e| AnalysisError::PlotError(e.to_string()))?;

        chart
            .configure_mesh()
            .x_desc(&config.x_label)
            .y_desc(&config.y_label)
            .draw()
            .map_err(|e| AnalysisError::PlotError(e.to_string()))?;

        let colors = [RGBColor(31, 119, 180), RGBColor(255, 127, 14)];

        for class_idx in 0..dataset.target_names.len() {
            let color = colors[class_idx % colors.len()];
            let label_name = &dataset.target_names[class_idx];

            let points: Vec<(f64, f64)> = (0..dataset.targets.len())
                .filter(|&row| dataset.targets[row] == class_idx)
                .map(|row| (x_col[row], y_col[row]))
                .collect();

            chart
                .draw_series(
                    points
                        .into_iter()
                        .map(|pt| Circle::new(pt, 4, color.filled())),
                )
                .map_err(|e| AnalysisError::PlotError(e.to_string()))?
                .label(label_name)
                .legend(move |(x, y)| Circle::new((x + 10, y), 5, color.filled()));
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .position(SeriesLabelPosition::UpperLeft)
            .draw()
            .map_err(|e| AnalysisError::PlotError(e.to_string()))?;

        root.present()
            .map_err(|e| AnalysisError::PlotError(e.to_string()))?;

        Ok(())
    }
}

// ============================================================================
// 5. Оркестратор анализа и ML-оценки разделимости классов
// ============================================================================

pub struct ErrorFeatureAnalyzer<L, C, R>
where
    L: DataLoader,
    C: CorrelationCalculator,
    R: ScatterRenderer,
{
    loader: L,
    calculator: C,
    renderer: R,
}

#[derive(Debug, Clone)]
pub struct AnalysisSummary {
    pub first_feature: String,
    pub second_feature: String,
    pub r_between: f64,
    pub ml_accuracy: f64,
}

impl<L, C, R> ErrorFeatureAnalyzer<L, C, R>
where
    L: DataLoader,
    C: CorrelationCalculator,
    R: ScatterRenderer,
{
    pub fn new(loader: L, calculator: C, renderer: R) -> Self {
        Self {
            loader,
            calculator,
            renderer,
        }
    }

    /// Аналог функции label(ax) из стартового кода Python
    pub fn label(first: &str, second: &str) -> ScatterAxesConfig {
        ScatterAxesConfig {
            title: "Error Features".to_string(),
            x_label: first.to_string(),
            y_label: second.to_string(),
        }
    }

    pub fn run(&self, plot_file: &str) -> Result<AnalysisSummary> {
        let dataset = self.loader.load()?;
        let n_features = dataset.feature_names.len();
        if n_features < 2 {
            return Err(AnalysisError::InsufficientFeatures(n_features).into());
        }

        let target_f64: Vec<f64> = dataset.targets.iter().map(|&t| t as f64).collect();

        // Параллельно вычисляем |corr(X_i, y)| для всех 10 признаков error
        let calculator = &self.calculator;
        let mut ranked: Vec<RankedFeature> = (0..n_features)
            .into_par_iter()
            .map(|idx| {
                let col: Vec<f64> = dataset.features.column(idx).to_vec();
                let r = calculator.pearson_r(&col, &target_f64)?;
                Ok(RankedFeature {
                    index: idx,
                    name: dataset.feature_names[idx].clone(),
                    abs_corr_with_target: r.abs(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Сортируем по убыванию силы связи
        ranked.sort_by(|a, b| {
            b.abs_corr_with_target
                .partial_cmp(&a.abs_corr_with_target)
                .unwrap_or(Ordering::Equal)
        });

        let first = &ranked[0];
        let second = &ranked[1];

        let first_col: Vec<f64> = dataset.features.column(first.index).to_vec();
        let second_col: Vec<f64> = dataset.features.column(second.index).to_vec();
        let r_between = self.calculator.pearson_r(&first_col, &second_col)?;
        let r_rounded = round_to!(r_between, 2);

        println!("r between them: {:.2}", r_rounded);

        // Машинное обучение (linfa-logistic): проверяем разделимость классов по паре (first, second)
        let two_features = dataset
            .features
            .select(ndarray::Axis(1), &[first.index, second.index]);
        let linfa_ds = Dataset::new(two_features, dataset.targets.clone());
        let model = LogisticRegression::default()
            .max_iterations(200)
            .fit(&linfa_ds)
            .context("Ошибка обучения логистической регрессии linfa")?;
        let preds = model.predict(&linfa_ds);
        let cm = preds.confusion_matrix(&linfa_ds)?;
        let ml_accuracy = cm.accuracy() as f64;

        println!(
            "ML-проверка разделимости классов ({} vs {}): точность = {:.1}%",
            first.name,
            second.name,
            ml_accuracy * 100.0
        );

        // Задаём подписи графика через label(ax) и строим диаграмму рассеяния
        let axes_config = Self::label(&first.name, &second.name);
        self.renderer.render(
            plot_file,
            &dataset,
            first.index,
            second.index,
            &axes_config,
        )?;
        println!("Диаграмма рассеяния сохранена в файл: {}", plot_file);

        Ok(AnalysisSummary {
            first_feature: first.name.clone(),
            second_feature: second.name.clone(),
            r_between: r_rounded,
            ml_accuracy,
        })
    }
}

fn main() -> Result<()> {
    let csv_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/breast_cancer.csv".to_string());
    let plot_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "error_features_scatter.png".to_string());

    let analyzer = ErrorFeatureAnalyzer::new(
        CsvBreastCancerLoader::new(csv_path),
        ParallelPearsonCalculator,
        PlottersScatterRenderer,
    );

    analyzer.run(&plot_path)?;
    Ok(())
}

// ============================================================================
// 6. Юнит-тесты
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct NoOpRenderer;
    impl ScatterRenderer for NoOpRenderer {
        fn render(
            &self,
            _output_path: &str,
            _dataset: &BreastCancerDataset,
            _first_idx: usize,
            _second_idx: usize,
            _config: &ScatterAxesConfig,
        ) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_real_dataset_ranking_and_correlation() -> Result<()> {
        let analyzer = ErrorFeatureAnalyzer::new(
            CsvBreastCancerLoader::new("data/breast_cancer.csv"),
            ParallelPearsonCalculator,
            NoOpRenderer,
        );
        let summary = analyzer.run("unused.png")?;

        // В реальном датасете Breast Cancer Wisconsin два сильнейших error-признака:
        // radius error (|r| ~ 0.567) и perimeter error (|r| ~ 0.556), а r между ними = 0.97
        assert_eq!(summary.first_feature, "radius error");
        assert_eq!(summary.second_feature, "perimeter error");
        assert!((summary.r_between - 0.97).abs() < 1e-6);
        assert!(summary.ml_accuracy > 0.80);
        Ok(())
    }

    #[test]
    fn test_label_configuration() {
        let cfg = ErrorFeatureAnalyzer::<
            CsvBreastCancerLoader,
            ParallelPearsonCalculator,
            NoOpRenderer,
        >::label("radius error", "perimeter error");

        assert_eq!(cfg.title, "Error Features");
        assert_eq!(cfg.x_label, "radius error");
        assert_eq!(cfg.y_label, "perimeter error");
    }

    #[test]
    fn test_pearson_correlation_exact() -> Result<()> {
        let calc = ParallelPearsonCalculator;
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [2.0, 4.0, 6.0, 8.0, 10.0];
        let r = calc.pearson_r(&x, &y)?;
        assert!((r - 1.0).abs() < 1e-12);
        Ok(())
    }
}
