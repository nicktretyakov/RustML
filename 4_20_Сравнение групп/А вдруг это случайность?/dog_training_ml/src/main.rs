use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Макрос для округления числа f64 до заданного количества знаков после запятой
#[macro_export]
macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        let rounded = ($val * factor).round() / factor;
        if rounded == -0.0 {
            0.0
        } else {
            rounded
        }
    }};
}

/// Макрос для вывода результатов с точностью до 2 знаков (как в Python np.round)
#[macro_export]
macro_rules! print_metric {
    ($label:expr, $val:expr) => {{
        let r = round_to!($val, 2);
        let formatted = format!("{:.2}", r);
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        if trimmed.contains('.') {
            println!("{}: {}", $label, trimmed);
        } else {
            println!("{}: {}.0", $label, trimmed);
        }
    }};
}

/// Абстракция для вычисления среднего (Принцип разделения интерфейсов — ISP)
pub trait MeanEstimator {
    fn mean(&self) -> f64;
}

impl MeanEstimator for [f64] {
    fn mean(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.iter().sum::<f64>() / (self.len() as f64)
    }
}

/// Абстракция генератора перестановок (Принцип единственной ответственности — SRP)
pub trait PermutationGenerator {
    fn generate_shuffles(&mut self, pooled: &[f64], count: usize) -> Vec<Vec<f64>>;
}

pub struct SeededShuffler {
    rng: ChaCha8Rng,
}

impl SeededShuffler {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl PermutationGenerator for SeededShuffler {
    fn generate_shuffles(&mut self, pooled: &[f64], count: usize) -> Vec<Vec<f64>> {
        let mut all_shuffles = Vec::with_capacity(count);
        for _ in 0..count {
            let mut copy = pooled.to_vec();
            copy.shuffle(&mut self.rng);
            all_shuffles.push(copy);
        }
        all_shuffles
    }
}

/// Абстракция ML-классификатора для оценки разделимости методов дрессировки (DIP)
pub trait GroupClassifier {
    fn fit_and_score(&self, clicker: &[f64], treats: &[f64]) -> f64;
}

pub struct LogisticGroupClassifier;

impl GroupClassifier for LogisticGroupClassifier {
    fn fit_and_score(&self, clicker: &[f64], treats: &[f64]) -> f64 {
        let total_len = clicker.len() + treats.len();
        let mut features = Vec::with_capacity(total_len);
        let mut targets = Vec::with_capacity(total_len);

        for &val in clicker {
            features.push(val);
            targets.push(0usize);
        }
        for &val in treats {
            features.push(val);
            targets.push(1usize);
        }

        let x = Array2::from_shape_vec((total_len, 1), features)
            .expect("Ошибка создания матрицы признаков");
        let y = Array1::from_vec(targets);
        let dataset = Dataset::new(x, y);

        let model = LogisticRegression::default()
            .fit(&dataset)
            .expect("Ошибка обучения логистической регрессии");

        let predictions = model.predict(&dataset);
        let correct = predictions
            .iter()
            .zip(dataset.targets().iter())
            .filter(|(pred, actual)| pred == actual)
            .count();

        (correct as f64) / (total_len as f64)
    }
}

/// Структура-контейнер эксперимента
pub struct TrainingExperiment {
    clicker: Vec<f64>,
    treats: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct ExperimentReport {
    pub real_diff: f64,
    pub first_shuffle: f64,
    pub smallest_shuffled: f64,
    pub largest_shuffled: f64,
    pub ml_accuracy: f64,
}

impl TrainingExperiment {
    pub fn new(clicker: Vec<f64>, treats: Vec<f64>) -> Self {
        Self { clicker, treats }
    }

    /// Запуск перестановочного теста и ML-оценки (Принцип открытости/закрытости — OCP)
    pub fn run<G: PermutationGenerator, C: GroupClassifier>(
        &self,
        generator: &mut G,
        classifier: &C,
        shuffles: usize,
    ) -> ExperimentReport {
        let real_diff = self.treats.mean() - self.clicker.mean();

        // Объединяем clicker, затем treats
        let mut pooled = Vec::with_capacity(self.clicker.len() + self.treats.len());
        pooled.extend_from_slice(&self.clicker);
        pooled.extend_from_slice(&self.treats);

        let split_idx = self.clicker.len();

        // Генерируем перестановки строго последовательно для сохранения порядка
        let permutations = generator.generate_shuffles(&pooled, shuffles);

        // Многопоточно вычисляем разницы средних для каждой перестановки
        let diffs: Vec<f64> = permutations
            .par_iter()
            .map(|shuffled| {
                let fake_clicker = &shuffled[..split_idx];
                let fake_treats = &shuffled[split_idx..];
                fake_treats.mean() - fake_clicker.mean()
            })
            .collect();

        let first_shuffle = diffs.first().copied().unwrap_or(0.0);
        let smallest_shuffled = diffs
            .par_iter()
            .cloned()
            .reduce(|| f64::INFINITY, f64::min);
        let largest_shuffled = diffs
            .par_iter()
            .cloned()
            .reduce(|| f64::NEG_INFINITY, f64::max);

        let ml_accuracy = classifier.fit_and_score(&self.clicker, &self.treats);

        ExperimentReport {
            real_diff,
            first_shuffle,
            smallest_shuffled,
            largest_shuffled,
            ml_accuracy,
        }
    }
}

fn main() {
    let clicker = vec![9.0, 12.0, 8.0, 11.0, 10.0, 7.0, 13.0];
    let treats = vec![14.0, 11.0, 15.0, 12.0, 16.0, 13.0];

    let seed = 12;
    let shuffles = 1000;

    let experiment = TrainingExperiment::new(clicker, treats);
    let mut shuffler = SeededShuffler::new(seed);
    let ml_classifier = LogisticGroupClassifier;

    let report = experiment.run(&mut shuffler, &ml_classifier, shuffles);

    print_metric!("Real difference", report.real_diff);
    print_metric!("First shuffle", report.first_shuffle);
    print_metric!("Smallest shuffled", report.smallest_shuffled);
    print_metric!("Largest shuffled", report.largest_shuffled);
    println!(
        "ML Logistic Regression Accuracy: {:.1}%",
        report.ml_accuracy * 100.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockShuffler {
        predefined: Vec<Vec<f64>>,
    }

    impl PermutationGenerator for MockShuffler {
        fn generate_shuffles(&mut self, _pooled: &[f64], count: usize) -> Vec<Vec<f64>> {
            self.predefined.iter().take(count).cloned().collect()
        }
    }

    struct MockClassifier;

    impl GroupClassifier for MockClassifier {
        fn fit_and_score(&self, _clicker: &[f64], _treats: &[f64]) -> f64 {
            0.85
        }
    }

    #[test]
    fn test_mean_estimator() {
        let data = [9.0, 12.0, 8.0, 11.0, 10.0, 7.0, 13.0];
        assert!((data.mean() - 10.0).abs() < 1e-9);

        let empty: [f64; 0] = [];
        assert_eq!(empty.mean(), 0.0);
    }

    #[test]
    fn test_round_to_macro() {
        assert_eq!(round_to!(3.456, 2), 3.46);
        assert_eq!(round_to!(-3.3333, 2), -3.33);
        assert_eq!(round_to!(-0.0001, 2), 0.0);
    }

    #[test]
    fn test_seeded_shuffler_determinism() {
        let pooled = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mut s1 = SeededShuffler::new(12);
        let mut s2 = SeededShuffler::new(12);

        let res1 = s1.generate_shuffles(&pooled, 10);
        let res2 = s2.generate_shuffles(&pooled, 10);

        assert_eq!(res1, res2);
        assert_eq!(res1.len(), 10);
    }

    #[test]
    fn test_experiment_with_mocks_exact_order_and_splits() {
        let clicker = vec![9.0, 12.0, 8.0, 11.0, 10.0, 7.0, 13.0]; // mean = 10.0, len = 7
        let treats = vec![14.0, 11.0, 15.0, 12.0, 16.0, 13.0]; // mean = 13.5, len = 6

        // Первая перестановка: первые 7 элементов -> mean = 11.0, последние 6 -> mean = 12.3333...
        let perm1 = vec![
            14.0, 11.0, 15.0, 12.0, 9.0, 8.0, 8.0, // fake_clicker (sum = 77, mean = 11.0)
            16.0, 13.0, 12.0, 11.0, 10.0, 12.0, // fake_treats (sum = 74, mean = 12.3333...)
        ];
        // Вторая перестановка: первые 7 -> mean = 13.0, последние 6 -> mean = 10.0 (diff = -3.0)
        let perm2 = vec![
            14.0, 15.0, 16.0, 13.0, 12.0, 11.0, 10.0, // mean = 13.0
            9.0, 8.0, 7.0, 11.0, 12.0, 13.0, // mean = 10.0
        ];

        let mut mock_shuffler = MockShuffler {
            predefined: vec![perm1, perm2],
        };
        let mock_classifier = MockClassifier;

        let experiment = TrainingExperiment::new(clicker, treats);
        let report = experiment.run(&mut mock_shuffler, &mock_classifier, 2);

        assert_eq!(round_to!(report.real_diff, 2), 3.5);
        assert_eq!(round_to!(report.first_shuffle, 2), 1.33);
        assert_eq!(round_to!(report.smallest_shuffled, 2), -3.0);
        assert_eq!(round_to!(report.largest_shuffled, 2), 1.33);
        assert_eq!(report.ml_accuracy, 0.85);
    }

    #[test]
    fn test_logistic_group_classifier_integration() {
        let clicker = vec![9.0, 12.0, 8.0, 11.0, 10.0, 7.0, 13.0];
        let treats = vec![14.0, 11.0, 15.0, 12.0, 16.0, 13.0];

        let classifier = LogisticGroupClassifier;
        let accuracy = classifier.fit_and_score(&clicker, &treats);

        assert!(accuracy > 0.7 && accuracy <= 1.0);
    }
}
