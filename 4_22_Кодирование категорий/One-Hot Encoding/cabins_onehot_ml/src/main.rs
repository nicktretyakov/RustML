use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::error::Error;
use std::io::{self, BufRead};
use std::path::Path;
use thiserror::Error;

// ==========================================
// 1. МАКРОСЫ (Генерация моделей и валидации)
// ==========================================

/// Декларативный макрос для генерации структур ошибок приложения
macro_rules! define_app_errors {
    ($($variant:ident($msg:expr)),* $(,)?) => {
        #[derive(Error, Debug)]
        pub enum CabinError {
            $(
                #[error($msg)]
                $variant(String),
            )*
            #[error("Ошибка ввода-вывода: {0}")]
            Io(#[from] std::io::Error),
            #[error("Ошибка парсинга CSV: {0}")]
            Csv(#[from] csv::Error),
        }
    };
}

define_app_errors! {
    UnknownColumn("Неизвестный столбец '{0}'. Ожидается 'area' или 'heat'"),
    EmptyDataset("Набор данных cabins.csv пуст: {0}"),
    ModelError("Ошибка обучения ML-модели: {0}")
}

/// Макрос для удобного извлечения категориального значения по имени столбца
macro_rules! extract_category {
    ($record:expr, $col:expr, [ $( $name:literal => $field:ident ),+ $(,)? ]) => {
        match $col {
            $( $name => Ok($record.$field.clone()), )+
            other => Err(CabinError::UnknownColumn(other.to_string())),
        }
    };
}

// ==========================================
// 2. МОДЕЛИ ДАННЫХ И РЕЗУЛЬТАТОВ
// ==========================================

#[derive(Debug, Clone, Deserialize)]
pub struct CabinRecord {
    pub cabin: String,
    pub area: String,
    pub heat: String,
    pub price: f64,
}

#[derive(Debug, Clone)]
pub struct EncodedBatch {
    pub column_names: Vec<String>,
    /// Матрица признаков (N домиков x K one-hot столбцов) с типом f64 для ML и подсчёта
    pub matrix: Array2<f64>,
}

#[derive(Debug, Clone)]
pub struct ColumnSummary {
    pub name: String,
    pub count: usize,
}

// ==========================================
// 3. АБСТРАКЦИИ (SOLID: ISP & DIP)
// ==========================================

pub trait CabinRepository: Send + Sync {
    fn load_all(&self) -> Result<Vec<CabinRecord>, CabinError>;
}

pub trait CategoricalEncoder: Send + Sync {
    fn encode(&self, records: &[CabinRecord], target_col: &str) -> Result<EncodedBatch, CabinError>;
}

pub trait PricePredictor: Send + Sync {
    fn fit_and_score(&self, features: &Array2<f64>, prices: &Array1<f64>) -> Result<f64, CabinError>;
}

// ==========================================
// 4. РЕАЛИЗАЦИИ КОМПОНЕНТОВ (SOLID: SRP & OCP)
// ==========================================

/// Загрузчик данных из CSV-файла
pub struct CsvCabinRepository {
    file_path: String,
}

impl CsvCabinRepository {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }
}

impl CabinRepository for CsvCabinRepository {
    fn load_all(&self) -> Result<Vec<CabinRecord>, CabinError> {
        let mut reader = ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_path(Path::new(&self.file_path))?;

        let mut records = Vec::new();
        for result in reader.deserialize() {
            let record: CabinRecord = result?;
            records.push(record);
        }

        if records.is_empty() {
            return Err(CabinError::EmptyDataset(self.file_path.clone()));
        }

        Ok(records)
    }
}

/// Многопоточный One-Hot кодировщик на базе Rayon и ndarray
pub struct ParallelOneHotEncoder;

impl ParallelOneHotEncoder {
    fn get_cell_value(record: &CabinRecord, col: &str) -> Result<String, CabinError> {
        extract_category!(record, col, [
            "area" => area,
            "heat" => heat,
        ])
    }
}

impl CategoricalEncoder for ParallelOneHotEncoder {
    fn encode(&self, records: &[CabinRecord], target_col: &str) -> Result<EncodedBatch, CabinError> {
        // Извлекаем значения целевого столбца параллельно
        let values: Vec<String> = records
            .par_iter()
            .map(|rec| Self::get_cell_value(rec, target_col))
            .collect::<Result<Vec<_>, _>>()?;

        // BTreeSet автоматически сортирует уникальные категории в алфавитном порядке (как pd.get_dummies)
        let unique_categories: Vec<String> = values
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let n_rows = records.len();
        let n_cols = unique_categories.len();

        let column_names: Vec<String> = unique_categories
            .iter()
            .map(|cat| format!("{}_{}", target_col, cat))
            .collect();

        // Параллельно формируем строки матрицы 0.0 и 1.0
        let flat_data: Vec<f64> = values
            .par_iter()
            .flat_map(|val| {
                unique_categories
                    .iter()
                    .map(|cat| if val == cat { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>()
            })
            .collect();

        let matrix = Array2::from_shape_vec((n_rows, n_cols), flat_data)
            .map_err(|e| CabinError::ModelError(e.to_string()))?;

        Ok(EncodedBatch {
            column_names,
            matrix,
        })
    }
}

/// ML-компонент на базе Linfa: проверяет объяснённую дисперсию цены (R²) после One-Hot кодирования
pub struct LinfaPriceRegressor;

impl PricePredictor for LinfaPriceRegressor {
    fn fit_and_score(&self, features: &Array2<f64>, prices: &Array1<f64>) -> Result<f64, CabinError> {
        let dataset = Dataset::new(features.clone(), prices.clone());
        let model = LinearRegression::default()
            .fit(&dataset)
            .map_err(|e| CabinError::ModelError(e.to_string()))?;

        let predictions = model.predict(&dataset);
        let r2 = predictions
            .r2(&dataset)
            .map_err(|e| CabinError::ModelError(e.to_string()))?;

        Ok(r2)
    }
}

// ==========================================
// 5. ОРКЕСТРАТОР ПАЙПЛАЙНА (ООП + DI)
// ==========================================

pub struct CabinAnalysisPipeline<R, E, M>
where
    R: CabinRepository,
    E: CategoricalEncoder,
    M: PricePredictor,
{
    repository: R,
    encoder: E,
    ml_model: M,
}

impl<R, E, M> CabinAnalysisPipeline<R, E, M>
where
    R: CabinRepository,
    E: CategoricalEncoder,
    M: PricePredictor,
{
    pub fn new(repository: R, encoder: E, ml_model: M) -> Self {
        Self {
            repository,
            encoder,
            ml_model,
        }
    }

    pub fn run(&self, target_column: &str) -> Result<(Vec<ColumnSummary>, f64), CabinError> {
        let records = self.repository.load_all()?;
        let encoded = self.encoder.encode(&records, target_column)?;

        // Многопоточный подсчёт единиц в каждом новом столбце
        let summaries: Vec<ColumnSummary> = (0..encoded.column_names.len())
            .into_par_iter()
            .map(|col_idx| {
                let sum: f64 = encoded.matrix.column(col_idx).sum();
                ColumnSummary {
                    name: encoded.column_names[col_idx].clone(),
                    count: sum.round() as usize,
                }
            })
            .collect();

        // Подготовка целевой переменной цены и обучение ML-модели без искусственного ранжирования категорий
        let prices = Array1::from_vec(records.iter().map(|r| r.price).collect());
        let r2_score = self.ml_model.fit_and_score(&encoded.matrix, &prices)?;

        Ok((summaries, r2_score))
    }
}

// ==========================================
// 6. ТОЧКА ВХОДА
// ==========================================

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut input = String::new();
    stdin.lock().read_line(&mut input)?;
    let column = input.trim();

    let pipeline = CabinAnalysisPipeline::new(
        CsvCabinRepository::new("cabins.csv"),
        ParallelOneHotEncoder,
        LinfaPriceRegressor,
    );

    let (summaries, _r2_score) = pipeline.run(column)?;

    // Точный вывод в формате задания
    println!("{} became {} columns:", column, summaries.len());
    for item in &summaries {
        println!("{}: {} cabins", item.name, item.count);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_records() -> Vec<CabinRecord> {
        vec![
            CabinRecord { cabin: "Pine".into(), area: "forest".into(), heat: "gas".into(), price: 120.0 },
            CabinRecord { cabin: "Oak".into(), area: "lake".into(), heat: "wood".into(), price: 150.0 },
            CabinRecord { cabin: "Birch".into(), area: "forest".into(), heat: "gas".into(), price: 115.0 },
            CabinRecord { cabin: "Cedar".into(), area: "mountain".into(), heat: "wood".into(), price: 180.0 },
            CabinRecord { cabin: "Maple".into(), area: "lake".into(), heat: "gas".into(), price: 140.0 },
        ]
    }

    #[test]
    fn test_onehot_heat() {
        let encoder = ParallelOneHotEncoder;
        let encoded = encoder.encode(&sample_records(), "heat").unwrap();
        assert_eq!(encoded.column_names, vec!["heat_gas", "heat_wood"]);
        assert_eq!(encoded.matrix.column(0).sum().round() as usize, 3);
        assert_eq!(encoded.matrix.column(1).sum().round() as usize, 2);
    }

    #[test]
    fn test_onehot_area() {
        let encoder = ParallelOneHotEncoder;
        let encoded = encoder.encode(&sample_records(), "area").unwrap();
        assert_eq!(encoded.column_names, vec!["area_forest", "area_lake", "area_mountain"]);
        assert_eq!(encoded.matrix.column(0).sum().round() as usize, 2);
        assert_eq!(encoded.matrix.column(1).sum().round() as usize, 2);
        assert_eq!(encoded.matrix.column(2).sum().round() as usize, 1);
    }
}
