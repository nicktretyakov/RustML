use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::io::{self, BufRead};
use std::path::Path;

const SEED: u64 = 3;
const SHUFFLES: usize = 1000;
const ALPHA: f64 = 0.05;

macro_rules! round_to {
    ($val:expr, $decimals:expr) => {{
        let factor = 10_f64.powi($decimals);
        ($val * factor).round() / factor
    }};
}

macro_rules! ensure_non_empty {
    ($slice:expr, $msg:expr) => {
        if $slice.is_empty() {
            return Err($msg.into());
        }
    };
}

#[derive(Debug, Clone, Deserialize)]
struct VisitRecord {
    version: String,
    seconds: f64,
    pages: f64,
}

impl VisitRecord {
    fn metric(&self, column: &str) -> Result<f64, Box<dyn Error>> {
        match column {
            "seconds" => Ok(self.seconds),
            "pages" => Ok(self.pages),
            _ => Err(format!("Неизвестный столбец: {}", column).into()),
        }
    }
}

#[derive(Debug, Clone)]
struct AbGroups {
    a: Vec<f64>,
    b: Vec<f64>,
}

#[derive(Debug, Clone)]
struct AbTestSummary {
    column: String,
    mean_a: f64,
    mean_b: f64,
    real_diff: f64,
    perm_p_value: f64,
    t_p_value: f64,
    ship_b: bool,
}

trait VisitRepository {
    fn load_visits(&self, path: &Path) -> Result<Vec<VisitRecord>, Box<dyn Error>>;
}

struct CsvVisitRepository;

impl VisitRepository for CsvVisitRepository {
    fn load_visits(&self, path: &Path) -> Result<Vec<VisitRecord>, Box<dyn Error>> {
        let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path)?;
        let mut rows = Vec::new();
        for result in rdr.deserialize() {
            let row: VisitRecord = result?;
            rows.push(row);
        }
        ensure_non_empty!(rows, "Файл ab.csv не содержит записей");
        Ok(rows)
    }
}

trait HypothesisTester {
    fn run_test(&self, column: &str, groups: &AbGroups) -> Result<AbTestSummary, Box<dyn Error>>;
}

struct ParallelAbTester {
    shuffles: usize,
    seed: u64,
    alpha: f64,
}

impl ParallelAbTester {
    fn new(shuffles: usize, seed: u64, alpha: f64) -> Self {
        Self {
            shuffles,
            seed,
            alpha,
        }
    }

    fn mean(slice: &[f64]) -> f64 {
        slice.iter().sum::<f64>() / (slice.len() as f64)
    }

    fn sample_variance(slice: &[f64], mean: f64) -> f64 {
        if slice.len() < 2 {
            return 0.0;
        }
        let sq_sum: f64 = slice.iter().map(|&x| (x - mean).powi(2)).sum();
        sq_sum / ((slice.len() - 1) as f64)
    }

    fn log_gamma(z: f64) -> f64 {
        let coeffs = [
            0.99999999999980993,
            676.5203681218851,
            -1259.1392167224028,
            771.32342877765313,
            -176.61502916214059,
            12.507343278686905,
            -0.13857109526572012,
            9.9843695780195716e-6,
            1.5056327351493116e-7,
        ];
        let g = 7.0;
        let z = z - 1.0;
        let mut x = coeffs[0];
        for (i, &c) in coeffs.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + g + 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }

    fn betacf(a: f64, b: f64, x: f64) -> f64 {
        let max_iter = 200;
        let eps = 3.0e-12;
        let fpmin = 1.0e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < fpmin {
            d = fpmin;
        }
        d = 1.0 / d;
        let mut h = d;

        for m in 1..=max_iter {
            let m_f = m as f64;
            let m2 = 2.0 * m_f;
            let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = 1.0 + aa / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            h *= d * c;

            let aa2 = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa2 * d;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = 1.0 + aa2 / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < eps {
                break;
            }
        }
        h
    }

    fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        let bt = (Self::log_gamma(a + b)
            - Self::log_gamma(a)
            - Self::log_gamma(b)
            + a * x.ln()
            + b * (1.0 - x).ln())
        .exp();
        if x < (a + 1.0) / (a + b + 2.0) {
            bt * Self::betacf(a, b, x) / a
        } else {
            1.0 - bt * Self::betacf(b, a, 1.0 - x) / b
        }
    }

    fn t_test_two_sided_p(a: &[f64], b: &[f64]) -> f64 {
        let n1 = a.len() as f64;
        let n2 = b.len() as f64;
        let mean1 = Self::mean(a);
        let mean2 = Self::mean(b);
        let var1 = Self::sample_variance(a, mean1);
        let var2 = Self::sample_variance(b, mean2);
        let df = n1 + n2 - 2.0;
        if df <= 0.0 {
            return 1.0;
        }
        let sp2 = ((n1 - 1.0) * var1 + (n2 - 1.0) * var2) / df;
        let denom = (sp2 * (1.0 / n1 + 1.0 / n2)).sqrt();
        if denom == 0.0 {
            return 1.0;
        }
        let t_stat = ((mean1 - mean2) / denom).abs();
        let x = df / (df + t_stat * t_stat);
        Self::regularized_incomplete_beta(x, df / 2.0, 0.5).clamp(0.0, 1.0)
    }
}

impl HypothesisTester for ParallelAbTester {
    fn run_test(&self, column: &str, groups: &AbGroups) -> Result<AbTestSummary, Box<dyn Error>> {
        ensure_non_empty!(groups.a, "Группа A пуста");
        ensure_non_empty!(groups.b, "Группа B пуста");

        let mean_a = Self::mean(&groups.a);
        let mean_b = Self::mean(&groups.b);
        let real_diff = mean_b - mean_a;

        let mut pooled = Vec::with_capacity(groups.a.len() + groups.b.len());
        pooled.extend_from_slice(&groups.a);
        pooled.extend_from_slice(&groups.b);

        let mut seed_rng = StdRng::seed_from_u64(self.seed);
        let seeds: Vec<u64> = (0..self.shuffles)
            .map(|_| {
                use rand::RngCore;
                seed_rng.next_u64()
            })
            .collect();

        let split_idx = groups.a.len();
        let diffs: Vec<f64> = seeds
            .into_par_iter()
            .map(|s| {
                let mut local = pooled.clone();
                let mut rng = StdRng::seed_from_u64(s);
                local.shuffle(&mut rng);
                let b_mean = Self::mean(&local[split_idx..]);
                let a_mean = Self::mean(&local[..split_idx]);
                b_mean - a_mean
            })
            .collect();

        let extreme_count = diffs
            .iter()
            .filter(|&&d| d.abs() >= real_diff.abs())
            .count();
        let perm_p_value = (extreme_count as f64) / (self.shuffles as f64);
        let t_p_value = Self::t_test_two_sided_p(&groups.a, &groups.b);
        let ship_b = perm_p_value < self.alpha && real_diff > 0.0;

        Ok(AbTestSummary {
            column: column.to_string(),
            mean_a,
            mean_b,
            real_diff,
            perm_p_value,
            t_p_value,
            ship_b,
        })
    }
}

struct LogisticAbClassifier;

impl LogisticAbClassifier {
    fn accuracy(rows: &[VisitRecord]) -> Result<f64, Box<dyn Error>> {
        if rows.len() < 4 {
            return Ok(0.0);
        }
        let features = Array2::from_shape_vec(
            (rows.len(), 2),
            rows.iter().flat_map(|r| [r.seconds, r.pages]).collect(),
        )?;
        let targets: Array1<i32> = Array1::from_iter(rows.iter().map(|r| {
            if r.version.trim() == "B" {
                1
            } else {
                0
            }
        }));

        let dataset = Dataset::new(features, targets);
        let model = LogisticRegression::default().fit(&dataset)?;
        let preds = model.predict(&dataset);
        let correct = preds
            .iter()
            .zip(dataset.targets().iter())
            .filter(|(p, t)| p == t)
            .count();
        Ok((correct as f64) / (rows.len() as f64))
    }
}

trait BoxplotChart {
    fn render(&self, path: &str, column: &str, groups: &AbGroups) -> Result<(), Box<dyn Error>>;
}

struct PlottersBoxplotChart;

impl PlottersBoxplotChart {
    fn quartiles(values: &[f64]) -> Quartiles {
        let mut sorted: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let min_v = *sorted.first().unwrap_or(&0.0);
        let max_v = *sorted.last().unwrap_or(&0.0);
        let q1 = Self::percentile(&sorted, 0.25);
        let med = Self::percentile(&sorted, 0.50);
        let q3 = Self::percentile(&sorted, 0.75);
        Quartiles::new(&[min_v, q1, med, q3, max_v])
    }

    fn percentile(sorted: &[f32], p: f32) -> f32 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = p * ((sorted.len() - 1) as f32);
        let lo = idx.floor() as usize;
        let hi = idx.ceil() as usize;
        if lo == hi {
            sorted[lo]
        } else {
            let frac = idx - (lo as f32);
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        }
    }
}

impl BoxplotChart for PlottersBoxplotChart {
    fn render(&self, path: &str, column: &str, groups: &AbGroups) -> Result<(), Box<dyn Error>> {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &v in groups.a.iter().chain(groups.b.iter()) {
            let v32 = v as f32;
            if v32 < min_y {
                min_y = v32;
            }
            if v32 > max_y {
                max_y = v32;
            }
        }
        let pad = ((max_y - min_y).abs() * 0.1).max(1.0);
        let y_range = (min_y - pad)..(max_y + pad);

        let root = BitMapBackend::new(path, (800, 600)).into_drawing_area();
        root.fill(&WHITE)?;

        let versions = ["A", "B"];
        let title = format!("A/B Test: {}", column);
        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 24).into_font())
            .margin(15)
            .x_label_area_size(45)
            .y_label_area_size(60)
            .build_cartesian_2d(versions.into_segmented(), y_range)?;

        chart
            .configure_mesh()
            .x_desc("Version")
            .y_desc(column)
            .draw()?;

        let qa = Self::quartiles(&groups.a);
        let qb = Self::quartiles(&groups.b);

        chart.draw_series(vec![
            Boxplot::new_vertical(SegmentValue::CenterOf(&"A"), &qa).style(BLUE.filled()),
            Boxplot::new_vertical(SegmentValue::CenterOf(&"B"), &qb).style(RED.filled()),
        ])?;

        root.present()?;
        Ok(())
    }
}

struct AbExperimentService<R: VisitRepository, T: HypothesisTester, C: BoxplotChart> {
    repo: R,
    tester: T,
    chart: C,
}

impl<R: VisitRepository, T: HypothesisTester, C: BoxplotChart> AbExperimentService<R, T, C> {
    fn new(repo: R, tester: T, chart: C) -> Self {
        Self { repo, tester, chart }
    }

    fn build_groups(rows: &[VisitRecord], column: &str) -> Result<AbGroups, Box<dyn Error>> {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for row in rows {
            let val = row.metric(column)?;
            match row.version.trim() {
                "A" => a.push(val),
                "B" => b.push(val),
                _ => {}
            }
        }
        Ok(AbGroups { a, b })
    }

    fn execute(&self, csv_path: &Path, column: &str, chart_path: &str) -> Result<AbTestSummary, Box<dyn Error>> {
        let rows = self.repo.load_visits(csv_path)?;
        let groups = Self::build_groups(&rows, column)?;
        let summary = self.tester.run_test(column, &groups)?;
        self.chart.render(chart_path, column, &groups)?;

        let ml_acc = LogisticAbClassifier::accuracy(&rows)?;
        eprintln!(
            "ML Logistic accuracy (seconds, pages -> version): {:.2}",
            round_to!(ml_acc, 2)
        );

        Ok(summary)
    }
}

fn print_summary(s: &AbTestSummary) {
    let mean_a = round_to!(s.mean_a, 2);
    let mean_b = round_to!(s.mean_b, 2);
    let diff = round_to!(s.real_diff, 2);
    let p_perm = round_to!(s.perm_p_value, 3);
    let p_t = round_to!(s.t_p_value, 3);

    println!("Mean {}: A {:.2}, B {:.2}", s.column, mean_a, mean_b);
    if s.ship_b {
        println!(
            "Ship version B: yes, {} up by {:.2} (p = {:.3}, t-test {:.3})",
            s.column, diff, p_perm, p_t
        );
    } else {
        println!(
            "Ship version B: no, {} changed by {:.2} (p = {:.3}, t-test {:.3})",
            s.column, diff, p_perm, p_t
        );
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line)?;
    let column = line.trim();

    let service = AbExperimentService::new(
        CsvVisitRepository,
        ParallelAbTester::new(SHUFFLES, SEED, ALPHA),
        PlottersBoxplotChart,
    );

    let summary = service.execute(Path::new("ab.csv"), column, "ab_boxplot.png")?;
    print_summary(&summary);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_permutation_and_t_test_groups() {
        let groups = AbGroups {
            a: vec![50.0, 52.0, 49.0, 51.0],
            b: vec![65.0, 67.0, 64.0, 66.0],
        };
        let tester = ParallelAbTester::new(200, SEED, ALPHA);
        let res = tester.run_test("seconds", &groups).unwrap();
        assert!((res.real_diff - 15.0).abs() < 1e-9);
        assert!(res.ship_b);
        assert!(res.perm_p_value < 0.05);
        assert!(res.t_p_value < 0.05);
    }
}
