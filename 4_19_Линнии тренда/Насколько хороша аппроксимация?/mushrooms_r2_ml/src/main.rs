use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{self, BufRead};
use thiserror::Error;

#[derive(Debug, Error)]
enum FarmError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("Missing or invalid column '{0}'")]
    MissingColumn(String),
    #[error("Parse float error in column '{col}' row {row}: '{raw}'")]
    ParseFloat { col: String, row: usize, raw: String },
    #[error("Model error: {0}")]
    Model(String),
    #[error("Empty input for column name")]
    EmptyColumnInput,
}

macro_rules! round_1 {
    ($val:expr) => {
        (($val) * 10.0).round() / 10.0
    };
}

macro_rules! format_r2_report {
    ($col:expr, $r2:expr, $check_r2:expr) => {{
        let pct = round_1!(($r2) * 100.0);
        let check_pct = round_1!(($check_r2) * 100.0);
        format!(
            "{} explains {:.1}% of the harvest variation\nCheck with r squared: {:.1}%",
            $col, pct, check_pct
        )
    }};
}

struct BedDataset {
    columns: HashMap<String, Vec<f64>>,
}

impl BedDataset {
    fn from_csv(path: &str) -> Result<Self, FarmError> {
        let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path)?;
        let headers = rdr.headers()?.clone();

        let mut columns: HashMap<String, Vec<f64>> = HashMap::new();
        for h in headers.iter() {
            columns.insert(h.trim().to_string(), Vec::new());
        }

        let header_names: Vec<String> = headers.iter().map(|h| h.trim().to_string()).collect();

        for (row_idx, record_res) in rdr.records().enumerate() {
            let record = record_res?;
            for (col_idx, field) in record.iter().enumerate() {
                let col_name = &header_names[col_idx];
                let raw = field.trim();
                let val: f64 = raw.parse().map_err(|_| FarmError::ParseFloat {
                    col: col_name.clone(),
                    row: row_idx + 1,
                    raw: raw.to_string(),
                })?;
                if let Some(vec) = columns.get_mut(col_name) {
                    vec.push(val);
                }
            }
        }

        Ok(Self { columns })
    }

    fn series(&self, name: &str) -> Result<&[f64], FarmError> {
        let s = self
            .columns
            .get(name.trim())
            .ok_or_else(|| FarmError::MissingColumn(name.to_string()))?;
        if s.is_empty() {
            return Err(FarmError::MissingColumn(name.to_string()));
        }
        Ok(s.as_slice())
    }
}

trait LinearPredictor {
    fn fit_predict(&self, x: &[f64], y: &[f64]) -> Result<Vec<f64>, FarmError>;
}

struct LinfaLinearRegressor;

impl LinearPredictor for LinfaLinearRegressor {
    fn fit_predict(&self, x: &[f64], y: &[f64]) -> Result<Vec<f64>, FarmError> {
        let n = x.len();
        let x_mat = Array2::from_shape_vec((n, 1), x.to_vec())
            .map_err(|e| FarmError::Model(e.to_string()))?;
        let y_vec = Array1::from_vec(y.to_vec());

        let dataset = Dataset::new(x_mat, y_vec);
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| FarmError::Model(e.to_string()))?;

        let preds = model.predict(&dataset);
        Ok(preds.to_vec())
    }
}

struct R2Evaluator;

impl R2Evaluator {
    fn r_squared(y: &[f64], predicted: &[f64]) -> f64 {
        let n = y.len() as f64;
        let mean_y = y.par_iter().sum::<f64>() / n;

        let (ss_res, ss_tot) = y
            .par_iter()
            .zip(predicted.par_iter())
            .map(|(&yi, &pi)| {
                let res = yi - pi;
                let tot = yi - mean_y;
                (res * res, tot * tot)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        if ss_tot == 0.0 {
            return 0.0;
        }
        1.0 - (ss_res / ss_tot)
    }

    fn pearson_r_squared(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mean_x = x.par_iter().sum::<f64>() / n;
        let mean_y = y.par_iter().sum::<f64>() / n;

        let (cov_xy, var_x, var_y) = x
            .par_iter()
            .zip(y.par_iter())
            .map(|(&xi, &yi)| {
                let dx = xi - mean_x;
                let dy = yi - mean_y;
                (dx * dy, dx * dx, dy * dy)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let denom = (var_x * var_y).sqrt();
        if denom == 0.0 {
            return 0.0;
        }
        let r = cov_xy / denom;
        r * r
    }
}

struct ReportFormatter;

impl ReportFormatter {
    fn print_report(column: &str, r2: f64, check_r2: f64) {
        println!("{}", format_r2_report!(column, r2, check_r2));
    }
}

fn read_column_name() -> Result<String, FarmError> {
    let stdin = io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line)?;
    let col = line.trim().to_string();
    if col.is_empty() {
        return Err(FarmError::EmptyColumnInput);
    }
    Ok(col)
}

fn run() -> Result<(), FarmError> {
    let column = read_column_name()?;
    let dataset = BedDataset::from_csv("mushrooms.csv")?;

    let x = dataset.series(&column)?;
    let y = dataset.series("harvest_kg")?;

    let predictor = LinfaLinearRegressor;
    let predicted = predictor.fit_predict(x, y)?;

    let r2 = R2Evaluator::r_squared(y, &predicted);
    let check_r2 = R2Evaluator::pearson_r_squared(x, y);

    ReportFormatter::print_report(&column, r2, check_r2);
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_r_squared_matches_pearson_r_squared() {
        let x = vec![72.0, 75.0, 78.0, 80.0, 82.0, 85.0];
        let y = vec![12.4, 13.1, 14.8, 15.2, 16.5, 17.0];

        let predictor = LinfaLinearRegressor;
        let predicted = predictor.fit_predict(&x, &y).unwrap();

        let r2 = R2Evaluator::r_squared(&y, &predicted);
        let check_r2 = R2Evaluator::pearson_r_squared(&x, &y);

        assert!((r2 - check_r2).abs() < 1e-10);
    }

    #[test]
    fn test_format_report_macro() {
        let output = format_r2_report!("humidity", 0.2704, 0.2704);
        assert_eq!(
            output,
            "humidity explains 27.0% of the harvest variation\nCheck with r squared: 27.0%"
        );
    }
}
