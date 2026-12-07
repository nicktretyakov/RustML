use anyhow::{Context, Result};
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::sync::Arc;
use std::thread;

#[macro_export]
macro_rules! tea_dataset {
    ($name:expr, $x:expr, $y:expr) => {
        $crate::TeaDataset::new($name, &$x, &$y)
    };
}

#[macro_export]
macro_rules! print_metric {
    ($label:expr, $val:expr) => {{
        let rounded = ($val * 100.0).round() / 100.0;
        let clean = if rounded.abs() < 1e-9 { 0.0 } else { rounded };
        println!("{}: {:.2}", $label, clean);
    }};
}

#[derive(Debug, Clone)]
pub struct TeaDataset {
    name: String,
    features: Array1<f64>,
    targets: Array1<f64>,
}

impl TeaDataset {
    pub fn new(name: impl Into<String>, x: &[f64], y: &[f64]) -> Result<Self> {
        anyhow::ensure!(
            x.len() == y.len() && x.len() >= 2,
            "Выборки должны быть одинаковой длины (минимум 2 элемента)"
        );
        Ok(Self {
            name: name.into(),
            features: Array1::from_vec(x.to_vec()),
            targets: Array1::from_vec(y.to_vec()),
        })
    }

    pub fn with_extra_cup(&self, new_name: impl Into<String>, x_val: f64, y_val: f64) -> Self {
        let mut x_vec = self.features.to_vec();
        let mut y_vec = self.targets.to_vec();
        x_vec.push(x_val);
        y_vec.push(y_val);

        Self {
            name: new_name.into(),
            features: Array1::from_vec(x_vec),
            targets: Array1::from_vec(y_vec),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn features(&self) -> &Array1<f64> {
        &self.features
    }

    pub fn targets(&self) -> &Array1<f64> {
        &self.targets
    }
}

pub trait CorrelationEngine: Send + Sync {
    fn compute_r(&self, dataset: &TeaDataset) -> Result<f64>;
}

pub struct StandardizedLinfaEngine;

impl StandardizedLinfaEngine {
    fn parallel_z_score(arr: &Array1<f64>) -> Result<Array1<f64>> {
        let slice = arr.as_slice().context("Массив не является непрерывным")?;
        let n = slice.len() as f64;

        let sum: f64 = slice.par_iter().sum();
        let mean = sum / n;

        let variance_sum: f64 = slice.par_iter().map(|&v| (v - mean).powi(2)).sum();
        let std_dev = (variance_sum / n).sqrt();

        anyhow::ensure!(std_dev > 1e-12, "Нулевая дисперсия признака");

        let standardized: Vec<f64> = slice.par_iter().map(|&v| (v - mean) / std_dev).collect();
        Ok(Array1::from_vec(standardized))
    }
}

impl CorrelationEngine for StandardizedLinfaEngine {
    fn compute_r(&self, dataset: &TeaDataset) -> Result<f64> {
        let z_x = Self::parallel_z_score(dataset.features())?;
        let z_y = Self::parallel_z_score(dataset.targets())?;

        let n_samples = z_x.len();
        let records = Array2::from_shape_vec((n_samples, 1), z_x.to_vec())?;
        let ml_dataset = Dataset::new(records, z_y);

        let model = LinearRegression::default()
            .with_intercept(false)
            .fit(&ml_dataset)
            .context("Ошибка обучения модели LinearRegression")?;

        Ok(model.params()[0])
    }
}

pub struct TeaHouseAnalyzer {
    engine: Arc<dyn CorrelationEngine>,
}

impl TeaHouseAnalyzer {
    pub fn new(engine: Arc<dyn CorrelationEngine>) -> Self {
        Self { engine }
    }

    pub fn analyze_batch(&self, datasets: Vec<TeaDataset>) -> Result<Vec<(String, f64)>> {
        let mut handles = Vec::with_capacity(datasets.len());

        for ds in datasets {
            let engine_clone = Arc::clone(&self.engine);
            let handle = thread::spawn(move || -> Result<(String, f64)> {
                let r = engine_clone.compute_r(&ds)?;
                Ok((ds.name().to_string(), r))
            });
            handles.push(handle);
        }

        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let res = handle
                .join()
                .map_err(|_| anyhow::anyhow!("Паника в рабочем потоке анализатора"))??;
            results.push(res);
        }

        Ok(results)
    }
}
