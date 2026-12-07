use anyhow::{bail, Context, Result};
use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::io::{self, BufRead};
use std::sync::Arc;

// ============================================================================
// 1. МАКРОСЫ (Metaprogramming)
// ============================================================================

/// Макрос для декларативного создания доменных ошибок с реализацией std::error::Error
macro_rules! define_domain_error {
    ($name:ident { $($variant:ident($msg:expr)),* $(,)? }) => {
        #[derive(Debug, Clone)]
        pub enum $name {
            $($variant(String)),*
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Self::$variant(detail) => write!(f, "{}: {}", $msg, detail)),*
                }
            }
        }

        impl Error for $name {}
    };
}

/// Макрос для точного округления коэффициента r до 2 знаков (как np.round(r, 2))
macro_rules! round_r {
    ($val:expr) => {{
        let v = ($val * 100.0_f64).round() / 100.0_f64;
        if v == -0.0 { 0.0 } else { v }
    }};
}

/// Макрос для логирования этапов пайплайна в stderr
macro_rules! log_step {
    ($stage:expr, $($arg:tt)*) => {
        eprintln!("[{}] {}", $stage, format!($($arg)*));
    };
}

define_domain_error!(AnalyticsError {
    ColumnNotFound("Указанный числовой столбец не найден в таблице"),
    InsufficientColumns("Недостаточно числовых столбцов для анализа пар"),
    EmptyDataset("Набор данных пуст или содержит некорректные значения"),
});

// ============================================================================
// 2. МОДЕЛИ ДАННЫХ (Domain Entities)
// ============================================================================

#[derive(Debug, Clone)]
pub struct NumericTable {
    pub headers: Vec<String>,
    pub columns: Vec<Array1<f64>>,
}

impl NumericTable {
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    pub fn len(&self) -> usize {
        self.headers.len()
    }
}

#[derive(Debug, Clone)]
pub struct CorrelationMatrix {
    pub names: Vec<String>,
    pub matrix: Array2<f64>,
}

#[derive(Debug, Clone)]
pub struct CorrelationReport {
    pub target_column: String,
    pub most_related_column: String,
    pub most_related_r: f64,
    pub strongest_pair: (String, String),
    pub strongest_pair_r: f64,
    pub matrix: CorrelationMatrix,
}

// ============================================================================
// 3. АБСТРАКЦИИ (SOLID: Interface Segregation & Dependency Inversion)
// ============================================================================

pub trait DatasetRepository: Send + Sync {
    fn load_numeric_table(&self) -> Result<NumericTable>;
}

pub trait CorrelationEngine: Send + Sync {
    fn compute_matrix(&self, table: &NumericTable) -> Result<CorrelationMatrix>;
}

pub trait HeatmapRenderer: Send + Sync {
    fn render(&self, corr: &CorrelationMatrix, title: &str, output_path: &str) -> Result<()>;
}

// ============================================================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (SOLID: Single Responsibility & Open-Closed)
// ============================================================================

/// Загрузчик CSV, автоматически отбирающий только числовые столбцы (игнорируя `date`)
pub struct CsvDatasetRepository {
    file_path: String,
}

impl CsvDatasetRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl DatasetRepository for CsvDatasetRepository {
    fn load_numeric_table(&self) -> Result<NumericTable> {
        let mut reader = ReaderBuilder::new()
            .has_headers(true)
            .from_path(&self.file_path)
            .with_context(|| format!("Не удалось открыть файл {}", self.file_path))?;

        let raw_headers = reader.headers()?.clone();
        let mut rows: Vec<Vec<String>> = Vec::new();

        for record in reader.records() {
            let rec = record?;
            rows.push(rec.iter().map(|s| s.trim().to_string()).collect());
        }

        if rows.is_empty() {
            return Err(AnalyticsError::EmptyDataset(self.file_path.clone()).into());
        }

        let mut numeric_headers = Vec::new();
        let mut numeric_columns = Vec::new();

        for (col_idx, header) in raw_headers.iter().enumerate() {
            let mut parsed_values = Vec::with_capacity(rows.len());
            let mut is_numeric = true;

            for row in &rows {
                if let Some(cell) = row.get(col_idx) {
                    match cell.parse::<f64>() {
                        Ok(val) if val.is_finite() => parsed_values.push(val),
                        _ => {
                            is_numeric = false;
                            break;
                        }
                    }
                } else {
                    is_numeric = false;
                    break;
                }
            }

            if is_numeric && !parsed_values.is_empty() {
                numeric_headers.push(header.trim().to_string());
                numeric_columns.push(Array1::from_vec(parsed_values));
            }
        }

        if numeric_headers.len() < 2 {
            return Err(AnalyticsError::InsufficientColumns(
                "Требуется минимум 2 числовых столбца".into(),
            )
            .into());
        }

        Ok(NumericTable {
            headers: numeric_headers,
            columns: numeric_columns,
        })
    }
}

/// Движок машинного обучения (Linfa LinearRegression) с многопоточностью (Rayon).
/// Коэффициент корреляции r вычисляется как угловой коэффициент линейной регрессии
/// на стандартизированных признаках (Z-score), где slope(Z_x, Z_y) == r(X, Y).
pub struct LinfaCorrelationEngine;

impl LinfaCorrelationEngine {
    pub fn new() -> Self {
        Self
    }

    fn standardize(series: &Array1<f64>) -> Result<Array1<f64>> {
        let mean = series.mean().unwrap_or(0.0);
        let std = series.std(0.0);
        if std.abs() < f64::EPSILON {
            bail!("Нулевая дисперсия столбца");
        }
        Ok((series - mean) / std)
    }

    fn ml_pearson_r(z_x: &Array1<f64>, z_y: &Array1<f64>) -> Result<f64> {
        let features = z_x.clone().insert_axis(ndarray::Axis(1));
        let dataset = Dataset::new(features, z_y.clone());

        let model = LinearRegression::default()
            .with_intercept(false)
            .fit(&dataset)
            .context("Ошибка обучения модели LinearRegression из крейта linfa")?;

        let r = model.params()[0];
        Ok(r.clamp(-1.0, 1.0))
    }
}

impl CorrelationEngine for LinfaCorrelationEngine {
    fn compute_matrix(&self, table: &NumericTable) -> Result<CorrelationMatrix> {
        let n = table.len();

        let standardized: Vec<Array1<f64>> = table
            .columns
            .par_iter()
            .map(Self::standardize)
            .collect::<Result<Vec<_>>>()?;

        let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                pairs.push((i, j));
            }
        }

        let computed_pairs: Vec<((usize, usize), f64)> = pairs
            .par_iter()
            .map(|&(i, j)| {
                let r = Self::ml_pearson_r(&standardized[i], &standardized[j])?;
                Ok(((i, j), r))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut matrix = Array2::<f64>::eye(n);
        for ((i, j), r) in computed_pairs {
            matrix[[i, j]] = r;
            matrix[[j, i]] = r;
        }

        Ok(CorrelationMatrix {
            names: table.headers.clone(),
            matrix,
        })
    }
}

/// Анализатор корреляций, реализующий бизнес-правила поиска
pub struct CorrelationAnalyzer;

impl CorrelationAnalyzer {
    pub fn analyze(corr: CorrelationMatrix, target_col: &str) -> Result<CorrelationReport> {
        let target_idx = corr
            .names
            .iter()
            .position(|name| name == target_col)
            .ok_or_else(|| AnalyticsError::ColumnNotFound(target_col.to_string()))?;

        // 1. Наиболее тесно связанный другой столбец (знак не учитывается)
        let mut best_other_idx = None;
        let mut best_other_abs = -1.0_f64;

        for (j, _) in corr.names.iter().enumerate() {
            if j == target_idx {
                continue;
            }
            let abs_r = corr.matrix[[target_idx, j]].abs();
            if abs_r > best_other_abs {
                best_other_abs = abs_r;
                best_other_idx = Some(j);
            }
        }

        let other_idx = best_other_idx
            .ok_or_else(|| AnalyticsError::InsufficientColumns("Нет других столбцов".into()))?;
        let most_related_r = corr.matrix[[target_idx, other_idx]];

        // 2. Самая сильная пара разных столбцов (проверка 1 раз в порядке таблицы: i < j)
        let mut strongest_r = 0.0_f64;
        let mut strongest_pair = (String::new(), String::new());
        let mut found_any = false;

        let n = corr.names.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let r = corr.matrix[[i, j]];
                if !found_any || r.abs() > strongest_r.abs() {
                    found_any = true;
                    strongest_r = r;
                    strongest_pair = (corr.names[i].clone(), corr.names[j].clone());
                }
            }
        }

        Ok(CorrelationReport {
            target_column: target_col.to_string(),
            most_related_column: corr.names[other_idx].clone(),
            most_related_r,
            strongest_pair,
            strongest_pair_r: strongest_r,
            matrix: corr,
        })
    }
}

/// Визуализатор тепловой карты с палитрой `coolwarm` от -1 до 1 и цветовой шкалой (colorbar)
pub struct CoolwarmHeatmapRenderer;

impl CoolwarmHeatmapRenderer {
    pub fn new() -> Self {
        Self
    }

    fn coolwarm_color(val: f64) -> RGBColor {
        let t = ((val.clamp(-1.0, 1.0) + 1.0) / 2.0) as f32;
        let stops: [(f32, (f32, f32, f32)); 5] = [
            (0.00, (59.0, 76.0, 192.0)),
            (0.25, (141.0, 176.0, 254.0)),
            (0.50, (221.0, 221.0, 221.0)),
            (0.75, (244.0, 154.0, 123.0)),
            (1.00, (180.0, 4.0, 38.0)),
        ];

        for w in stops.windows(2) {
            let (t0, c0) = w[0];
            let (t1, c1) = w[1];
            if t >= t0 && t <= t1 {
                let local_t = if (t1 - t0).abs() < f32::EPSILON {
                    0.0
                } else {
                    (t - t0) / (t1 - t0)
                };
                let r = (c0.0 + (c1.0 - c0.0) * local_t).round() as u8;
                let g = (c0.1 + (c1.1 - c0.1) * local_t).round() as u8;
                let b = (c0.2 + (c1.2 - c0.2) * local_t).round() as u8;
                return RGBColor(r, g, b);
            }
        }
        RGBColor(221, 221, 221)
    }
}

impl HeatmapRenderer for CoolwarmHeatmapRenderer {
    fn render(&self, corr: &CorrelationMatrix, title: &str, output_path: &str) -> Result<()> {
        let n = corr.names.len();
        let root = BitMapBackend::new(output_path, (1050, 850)).into_drawing_area();
        root.fill(&WHITE)?;

        let (left_area, right_area) = root.split_horizontally(880);

        let mut chart = ChartBuilder::on(&left_area)
            .caption(title, ("sans-serif", 30).into_font().style(FontStyle::Bold))
            .margin(25)
            .x_label_area_size(90)
            .y_label_area_size(130)
            .build_cartesian_2d(0f64..(n as f64), (n as f64)..0f64)?;

        let labels_map: HashMap<usize, &String> = corr.names.iter().enumerate().collect();

        chart
            .configure_mesh()
            .disable_mesh()
            .x_labels(n)
            .y_labels(n)
            .x_label_offset(45)
            .y_label_offset(45)
            .x_label_formatter(&|v| {
                let idx = v.floor() as usize;
                labels_map.get(&idx).map(|s| s.as_str()).unwrap_or("").to_string()
            })
            .y_label_formatter(&|v| {
                let idx = v.floor() as usize;
                labels_map.get(&idx).map(|s| s.as_str()).unwrap_or("").to_string()
            })
            .label_style(("sans-serif", 16))
            .draw()?;

        for i in 0..n {
            for j in 0..n {
                let val = corr.matrix[[i, j]];
                let color = Self::coolwarm_color(val);

                chart.draw_series(std::iter::once(Rectangle::new(
                    [(j as f64, i as f64), ((j + 1) as f64, (i + 1) as f64)],
                    color.filled(),
                )))?;

                let text_color = if val.abs() > 0.65 { &WHITE } else { &BLACK };
                let label = format!("{:.2}", round_r!(val));
                chart.draw_series(std::iter::once(Text::new(
                    label,
                    (j as f64 + 0.5, i as f64 + 0.5),
                    ("sans-serif", 16).into_font().color(text_color),
                )))?;
            }
        }

        let mut cbar = ChartBuilder::on(&right_area)
            .margin_top(85)
            .margin_bottom(115)
            .margin_left(15)
            .margin_right(55)
            .y_label_area_size(45)
            .build_cartesian_2d(0f64..1f64, -1.0f64..1.0f64)?;

        cbar.configure_mesh()
            .disable_x_mesh()
            .disable_y_mesh()
            .disable_x_axis()
            .y_labels(9)
            .y_label_formatter(&|v| format!("{:.2}", v))
            .label_style(("sans-serif", 14))
            .draw()?;

        let steps = 200;
        let step_size = 2.0 / (steps as f64);
        for s in 0..steps {
            let y0 = -1.0 + (s as f64) * step_size;
            let y1 = y0 + step_size;
            let mid = (y0 + y1) / 2.0;
            cbar.draw_series(std::iter::once(Rectangle::new(
                [(0.0, y0), (1.0, y1)],
                Self::coolwarm_color(mid).filled(),
            )))?;
        }

        root.present()?;
        Ok(())
    }
}

// ============================================================================
// 5. ФАСАД ПРИЛОЖЕНИЯ (Dependency Injection)
// ============================================================================

pub struct KioskAnalyticsApp {
    repository: Arc<dyn DatasetRepository>,
    engine: Arc<dyn CorrelationEngine>,
    renderer: Arc<dyn HeatmapRenderer>,
}

impl KioskAnalyticsApp {
    pub fn new(
        repository: Arc<dyn DatasetRepository>,
        engine: Arc<dyn CorrelationEngine>,
        renderer: Arc<dyn HeatmapRenderer>,
    ) -> Self {
        Self {
            repository,
            engine,
            renderer,
        }
    }

    pub fn run(&self, target_column: &str, heatmap_output: &str) -> Result<CorrelationReport> {
        log_step!("LOAD", "Чтение числовых столбцов из kiosk.csv");
        let table = self.repository.load_numeric_table()?;

        log_step!("ML", "Параллельный расчёт матрицы корреляций через Linfa");
        let matrix = self.engine.compute_matrix(&table)?;

        log_step!("ANALYZE", "Поиск ближайшего столбца и сильнейшей пары");
        let report = CorrelationAnalyzer::analyze(matrix, target_column)?;

        log_step!("RENDER", "Построение тепловой карты -> {}", heatmap_output);
        self.renderer
            .render(&report.matrix, "Kiosk Correlations", heatmap_output)?;

        Ok(report)
    }
}

// ============================================================================
// 6. ТОЧКА ВХОДА И ТЕСТЫ
// ============================================================================

fn main() -> Result<()> {
    let stdin = io::stdin();
    let mut column = String::new();
    stdin
        .lock()
        .read_line(&mut column)
        .context("Не удалось прочитать имя столбца из stdin")?;
    let column = column.trim();

    let app = KioskAnalyticsApp::new(
        Arc::new(CsvDatasetRepository::new("kiosk.csv")),
        Arc::new(LinfaCorrelationEngine::new()),
        Arc::new(CoolwarmHeatmapRenderer::new()),
    );

    let report = app.run(column, "kiosk_correlations.png")?;

    println!(
        "Most related to {}: {} (r = {:.2})",
        report.target_column,
        report.most_related_column,
        round_r!(report.most_related_r)
    );
    println!(
        "Strongest pair: {} and {} (r = {:.2})",
        report.strongest_pair.0,
        report.strongest_pair.1,
        round_r!(report.strongest_pair_r)
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kiosk_sample_logic() -> Result<()> {
        let table = NumericTable {
            headers: vec![
                "temp_c".into(),
                "visitors".into(),
                "ice_creams".into(),
                "cold_drinks".into(),
            ],
            columns: vec![
                Array1::from_vec(vec![20.0, 22.0, 25.0, 28.0, 30.0, 32.0]),
                Array1::from_vec(vec![100.0, 120.0, 150.0, 190.0, 220.0, 250.0]),
                Array1::from_vec(vec![30.0, 45.0, 60.0, 95.0, 115.0, 130.0]),
                Array1::from_vec(vec![80.0, 75.0, 70.0, 65.0, 60.0, 50.0]),
            ],
        };

        let engine = LinfaCorrelationEngine::new();
        let matrix = engine.compute_matrix(&table)?;
        let report = CorrelationAnalyzer::analyze(matrix, "temp_c")?;

        assert_eq!(report.most_related_column, "visitors");
        assert_eq!(round_r!(report.most_related_r), 0.99);
        assert_eq!(
            report.strongest_pair,
            ("visitors".to_string(), "ice_creams".to_string())
        );
        assert_eq!(round_r!(report.strongest_pair_r), 0.99);

        Ok(())
    }

    #[test]
    fn test_load_40_days_csv() -> Result<()> {
        let repo = CsvDatasetRepository::new("kiosk.csv");
        let table = repo.load_numeric_table()?;
        assert_eq!(table.len(), 6);
        assert_eq!(table.columns[0].len(), 40);

        let engine = LinfaCorrelationEngine::new();
        let matrix = engine.compute_matrix(&table)?;
        let report = CorrelationAnalyzer::analyze(matrix, "temp_c")?;
        assert!(!report.most_related_column.is_empty());
        Ok(())
    }
}
