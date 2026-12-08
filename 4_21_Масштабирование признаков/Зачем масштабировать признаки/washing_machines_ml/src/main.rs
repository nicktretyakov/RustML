use linfa_nn::{
    distance::{Distance, L2Dist},
    KdTree, NearestNeighbour, NearestNeighbourIndex,
};
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::io::{self, BufRead};
use thiserror::Error;

/// Макрос для декларативного создания каталога признаков и матрицы объектов.
macro_rules! define_appliance_matrix {
    (
        features: [$($feat:expr),+ $(,)?],
        rows: [ $( [$($val:expr),+ $(,)?] ),+ $(,)? ]
    ) => {{
        let feature_names: Vec<String> = vec![$($feat.to_string()),+];
        let raw_rows: Vec<Vec<f64>> = vec![
            $( vec![$($val as f64),+] ),+
        ];
        let rows_count = raw_rows.len();
        let cols_count = feature_names.len();
        let flat: Vec<f64> = raw_rows.into_iter().flatten().collect();
        let matrix = Array2::from_shape_vec((rows_count, cols_count), flat)
            .expect("Ошибка размерности матрицы признаков");
        (feature_names, matrix)
    }};
}

/// Макрос для форматирования целочисленного среза в стиле NumPy: [2500 6400    1]
macro_rules! format_numpy_array {
    ($slice:expr) => {{
        let max_width = $slice
            .iter()
            .map(|v| v.to_string().len())
            .max()
            .unwrap_or(1);
        let formatted: Vec<String> = $slice
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                if idx == 0 {
                    v.to_string()
                } else {
                    format!("{:>width$}", v, width = max_width)
                }
            })
            .collect();
        format!("[{}]", formatted.join(" "))
    }};
}

#[derive(Error, Debug)]
pub enum AnalysisError {
    #[error("Ошибка чтения ввода: {0}")]
    Io(#[from] io::Error),
    #[error("Некорректный индекс: {0}")]
    ParseInt(#[from] std::num::ParseIntError),
    #[error("Индекс {index} выходит за пределы каталога (0..{len})")]
    IndexOutOfBounds { index: usize, len: usize },
}

/// Результат сравнения двух моделей стиральных машин.
#[derive(Debug, Clone)]
pub struct ComparisonResult {
    pub squared_gaps: Vec<i64>,
    pub distance: f64,
    pub dominant_feature: String,
    pub ml_verified_distance: f64,
}

/// ISP / DIP: Абстракция источника данных о технике.
pub trait CatalogProvider: Send + Sync {
    fn row(&self, index: usize) -> Result<Array1<f64>, AnalysisError>;
    fn feature_names(&self) -> &[String];
    fn matrix(&self) -> &Array2<f64>;
}

/// ISP / DIP: Абстракция движка сравнения объектов.
pub trait PairwiseComparator: Send + Sync {
    fn compare(
        &self,
        catalog: &dyn CatalogProvider,
        i: usize,
        j: usize,
    ) -> Result<ComparisonResult, AnalysisError>;
}

/// SRP: Хранилище признаков стиральных машин.
pub struct ApplianceCatalog {
    features: Vec<String>,
    data: Array2<f64>,
}

impl ApplianceCatalog {
    pub fn new(features: Vec<String>, data: Array2<f64>) -> Self {
        Self { features, data }
    }
}

impl CatalogProvider for ApplianceCatalog {
    fn row(&self, index: usize) -> Result<Array1<f64>, AnalysisError> {
        let len = self.data.nrows();
        if index >= len {
            return Err(AnalysisError::IndexOutOfBounds { index, len });
        }
        Ok(self.data.index_axis(Axis(0), index).to_owned())
    }

    fn feature_names(&self) -> &[String] {
        &self.features
    }

    fn matrix(&self) -> &Array2<f64> {
        &self.data
    }
}

/// SRP + ML: Компонент машинного обучения на базе KD-дерева (linfa-nn)
/// для индексации пространства признаков и расчёта L2-метрик.
pub struct MlMetricEngine<'a> {
    index: Box<dyn NearestNeighbourIndex<f64> + 'a>,
}

impl<'a> MlMetricEngine<'a> {
    pub fn fit(data: &'a Array2<f64>) -> Self {
        let index = KdTree::new()
            .from_batch(data, L2Dist)
            .expect("Не удалось построить KD-дерево признаков");
        Self { index }
    }

    /// Проверяет евклидово расстояние до целевого объекта через KD-дерево и L2Dist.
    pub fn query_distance(&self, query: &Array1<f64>, target_idx: usize, total: usize) -> f64 {
        let neighbors = self
            .index
            .k_nearest(query.view(), total)
            .expect("Ошибка поиска соседей в KD-дереве");
        neighbors
            .into_iter()
            .find(|(_, idx)| *idx == target_idx)
            .map(|(point, _)| L2Dist.distance(query.view(), point))
            .unwrap_or(0.0)
    }
}

/// SRP + Многопоточность (Rayon): Параллельный анализатор характеристик.
pub struct ParallelEuclideanComparator<'a> {
    ml_engine: MlMetricEngine<'a>,
}

impl<'a> ParallelEuclideanComparator<'a> {
    pub fn new(catalog: &'a dyn CatalogProvider) -> Self {
        let ml_engine = MlMetricEngine::fit(catalog.matrix());
        Self { ml_engine }
    }
}

impl<'a> PairwiseComparator for ParallelEuclideanComparator<'a> {
    fn compare(
        &self,
        catalog: &dyn CatalogProvider,
        i: usize,
        j: usize,
    ) -> Result<ComparisonResult, AnalysisError> {
        let row_i = catalog.row(i)?;
        let row_j = catalog.row(j)?;
        let features = catalog.feature_names();

        // Параллельное вычисление квадратов разностей по всем признакам через Rayon
        let squared_pairs: Vec<(usize, i64, f64)> = (0..features.len())
            .into_par_iter()
            .map(|idx| {
                let diff = row_i[idx] - row_j[idx];
                let sq = diff * diff;
                (idx, sq.round() as i64, sq)
            })
            .collect();

        let squared_gaps: Vec<i64> = squared_pairs.iter().map(|(_, sq_i, _)| *sq_i).collect();
        let sum_sq: f64 = squared_pairs.par_iter().map(|(_, _, sq_f)| *sq_f).sum();

        // Поиск доминирующего признака (при равенстве берётся первый индекс, как в np.argmax)
        let dominant_idx = squared_pairs
            .iter()
            .max_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            })
            .map(|(idx, _, _)| *idx)
            .unwrap_or(0);

        // Верификация евклидова расстояния через ML-модель (linfa-nn KDTree + L2Dist)
        let ml_verified_distance =
            self.ml_engine
                .query_distance(&row_i, j, catalog.matrix().nrows());

        let raw_distance = sum_sq.sqrt();
        let rounded_distance = (raw_distance * 100.0).round() / 100.0;

        Ok(ComparisonResult {
            squared_gaps,
            distance: rounded_distance,
            dominant_feature: features[dominant_idx].clone(),
            ml_verified_distance,
        })
    }
}

/// SRP: Отвечает исключительно за форматирование отчёта.
pub struct ReportPresenter;

impl ReportPresenter {
    pub fn print(result: &ComparisonResult) {
        println!("Squared gaps: {}", format_numpy_array!(&result.squared_gaps));
        println!("Distance: {:.2}", result.distance);
        println!("Dominant feature: {}", result.dominant_feature);
    }
}

/// DIP: Высокоуровневый пайплайн, зависящий от абстракций.
pub struct ComparisonPipeline<'a> {
    catalog: &'a dyn CatalogProvider,
    comparator: &'a dyn PairwiseComparator,
}

impl<'a> ComparisonPipeline<'a> {
    pub fn new(
        catalog: &'a dyn CatalogProvider,
        comparator: &'a dyn PairwiseComparator,
    ) -> Self {
        Self {
            catalog,
            comparator,
        }
    }

    pub fn run(&self, i: usize, j: usize) -> Result<(), AnalysisError> {
        let result = self.comparator.compare(self.catalog, i, j)?;
        ReportPresenter::print(&result);
        Ok(())
    }
}

fn read_indices<R: BufRead>(reader: &mut R) -> Result<(usize, usize), AnalysisError> {
    let mut tokens = Vec::with_capacity(2);
    for line in reader.lines() {
        let line = line?;
        for part in line.split_whitespace() {
            tokens.push(part.parse::<usize>()?);
            if tokens.len() == 2 {
                return Ok((tokens[0], tokens[1]));
            }
        }
    }
    Err(AnalysisError::Io(io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "Ожидалось два целых числа: i и j",
    )))
}

fn main() -> Result<(), AnalysisError> {
    let (features, matrix) = define_appliance_matrix! {
        features: ["price", "energy", "water"],
        rows: [
            [499, 160, 48],
            [349, 210, 55],
            [899, 120, 42],
            [529, 250, 50],
            [279, 230, 60],
            [749, 140, 45]
        ]
    };

    let catalog = ApplianceCatalog::new(features, matrix);
    let comparator = ParallelEuclideanComparator::new(&catalog);
    let pipeline = ComparisonPipeline::new(&catalog, &comparator);

    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let (i, j) = read_indices(&mut handle)?;

    pipeline.run(i, j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reference_example_rows_0_and_3() {
        let (features, matrix) = define_appliance_matrix! {
            features: ["price", "energy", "water"],
            rows: [
                [499, 160, 48],
                [349, 210, 55],
                [899, 120, 42],
                [529, 250, 50],
                [279, 230, 60],
                [749, 140, 45]
            ]
        };

        let catalog = ApplianceCatalog::new(features, matrix);
        let comparator = ParallelEuclideanComparator::new(&catalog);
        let res = comparator.compare(&catalog, 0, 3).unwrap();

        assert_eq!(res.squared_gaps, vec![900, 8100, 4]);
        assert_eq!(format_numpy_array!(&res.squared_gaps), "[900 8100    4]");
        assert_eq!(res.distance, 94.89);
        assert_eq!(res.dominant_feature, "energy");
        assert!((res.ml_verified_distance - 94.88940931421167).abs() < 1e-6);
    }

    #[test]
    fn test_example_rows_1_and_3() {
        let (features, matrix) = define_appliance_matrix! {
            features: ["price", "energy", "water"],
            rows: [
                [499, 160, 48],
                [349, 210, 55],
                [899, 120, 42],
                [529, 250, 50],
                [279, 230, 60],
                [749, 140, 45]
            ]
        };

        let catalog = ApplianceCatalog::new(features, matrix);
        let comparator = ParallelEuclideanComparator::new(&catalog);
        // [349, 210, 55] vs [529, 250, 50] -> diffs [-180, -40, 5] -> sq [32400, 1600, 25]
        let res = comparator.compare(&catalog, 1, 3).unwrap();

        assert_eq!(res.squared_gaps, vec![32400, 1600, 25]);
        assert_eq!(res.distance, 184.46);
        assert_eq!(res.dominant_feature, "price");
    }
}
