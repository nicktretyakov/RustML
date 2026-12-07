use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};
use plotters::prelude::*;
use rayon::prelude::*;
use std::error::Error;

macro_rules! rides_from_pairs {
    ($( ($floors:expr, $seconds:expr) ),* $(,)?) => {
        vec![
            $( Ride { floors: $floors as f64, seconds: $seconds as f64 }, )*
        ]
    };
}

#[derive(Debug, Clone, Copy)]
struct Ride {
    floors: f64,
    seconds: f64,
}

trait RideSource {
    fn rides(&self) -> &[Ride];
}

trait LinearPredictor: Sync {
    fn fit(&mut self, rides: &[Ride]) -> Result<(), Box<dyn Error>>;
    fn predict(&self, floors: f64) -> f64;
    fn slope(&self) -> f64;
    fn intercept(&self) -> f64;
}

trait RidesPlotter {
    fn plot(
        &self,
        rides: &[Ride],
        predictor: &dyn LinearPredictor,
        output_path: &str,
    ) -> Result<(), Box<dyn Error>>;
}

struct ElevatorDataset {
    rides: Vec<Ride>,
}

impl ElevatorDataset {
    fn new(rides: Vec<Ride>) -> Self {
        Self { rides }
    }

    fn min_max_floors(&self) -> (f64, f64) {
        self.rides
            .par_iter()
            .map(|r| (r.floors, r.floors))
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY),
                |(min_a, max_a), (min_b, max_b)| (min_a.min(min_b), max_a.max(max_b)),
            )
    }
}

impl RideSource for ElevatorDataset {
    fn rides(&self) -> &[Ride] {
        &self.rides
    }
}

struct LinfaLinearRegressor {
    slope: f64,
    intercept: f64,
}

impl LinfaLinearRegressor {
    fn new() -> Self {
        Self {
            slope: 0.0,
            intercept: 0.0,
        }
    }
}

impl LinearPredictor for LinfaLinearRegressor {
    fn fit(&mut self, rides: &[Ride]) -> Result<(), Box<dyn Error>> {
        let n = rides.len();
        let x_data: Vec<f64> = rides.par_iter().map(|r| r.floors).collect();
        let y_data: Vec<f64> = rides.par_iter().map(|r| r.seconds).collect();

        let x = Array2::from_shape_vec((n, 1), x_data)?;
        let y = Array1::from_vec(y_data);
        let dataset = Dataset::new(x, y);

        let model = LinearRegression::default().fit(&dataset)?;
        self.slope = model.params()[0];
        self.intercept = model.intercept();
        Ok(())
    }

    fn predict(&self, floors: f64) -> f64 {
        self.slope * floors + self.intercept
    }

    fn slope(&self) -> f64 {
        self.slope
    }

    fn intercept(&self) -> f64 {
        self.intercept
    }
}

struct ElevatorChartRenderer;

impl RidesPlotter for ElevatorChartRenderer {
    fn plot(
        &self,
        rides: &[Ride],
        predictor: &dyn LinearPredictor,
        output_path: &str,
    ) -> Result<(), Box<dyn Error>> {
        let (min_x, max_x) = rides
            .par_iter()
            .map(|r| (r.floors, r.floors))
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY),
                |(min_a, max_a), (min_b, max_b)| (min_a.min(min_b), max_a.max(max_b)),
            );

        let xs: Vec<f64> = (0..50)
            .into_par_iter()
            .map(|i| min_x + (max_x - min_x) * (i as f64) / 49.0)
            .collect();
        let line_points: Vec<(f64, f64)> = xs
            .par_iter()
            .map(|&x| (x, predictor.predict(x)))
            .collect();

        let min_y = rides
            .par_iter()
            .map(|r| r.seconds)
            .chain(line_points.par_iter().map(|(_, y)| *y))
            .reduce(|| f64::INFINITY, f64::min);
        let max_y = rides
            .par_iter()
            .map(|r| r.seconds)
            .chain(line_points.par_iter().map(|(_, y)| *y))
            .reduce(|| f64::NEG_INFINITY, f64::max);

        let root = BitMapBackend::new(output_path, (800, 600)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption("Elevator Rides", ("sans-serif", 28).into_font())
            .margin(15)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(min_x - 0.5..max_x + 0.5, min_y - 2.0..max_y + 2.0)?;

        chart
            .configure_mesh()
            .x_desc("Floors")
            .y_desc("Seconds")
            .draw()?;

        chart
            .draw_series(
                rides
                    .iter()
                    .map(|r| Circle::new((r.floors, r.seconds), 5, BLUE.filled())),
            )?
            .label("Rides")
            .legend(|(x, y)| Circle::new((x + 10, y), 5, BLUE.filled()));

        chart
            .draw_series(LineSeries::new(line_points, &RED))?
            .label("Fit")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RED));

        chart
            .configure_series_labels()
            .background_style(&WHITE.mix(0.85))
            .border_style(&BLACK)
            .draw()?;

        root.present()?;
        Ok(())
    }
}

fn run_pipeline<S: RideSource, M: LinearPredictor, P: RidesPlotter>(
    source: &S,
    model: &mut M,
    plotter: &P,
    output_path: &str,
) -> Result<(), Box<dyn Error>> {
    model.fit(source.rides())?;
    println!(
        "Fit: seconds = {:.4} * floors + {:.4}",
        model.slope(),
        model.intercept()
    );
    plotter.plot(source.rides(), model, output_path)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let rides_vec = rides_from_pairs![
        (3, 15.3),
        (7, 27.0),
        (1, 12.4),
        (12, 36.0),
        (5, 19.5),
        (9, 28.8),
        (15, 44.9),
        (2, 12.7),
        (10, 33.2),
        (6, 19.4),
        (13, 41.7),
        (8, 27.0),
    ];

    let dataset = ElevatorDataset::new(rides_vec);
    let (min_f, max_f) = dataset.min_max_floors();
    println!("Floors range: {min_f}..={max_f}");

    let mut regressor = LinfaLinearRegressor::new();
    let plotter = ElevatorChartRenderer;
    let out_file = "elevator_rides.png";

    run_pipeline(&dataset, &mut regressor, &plotter, out_file)?;
    println!("Saved chart to {out_file}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_elevator_regression_fit() {
        let rides_vec = rides_from_pairs![
            (3, 15.3),
            (7, 27.0),
            (1, 12.4),
            (12, 36.0),
            (5, 19.5),
            (9, 28.8),
            (15, 44.9),
            (2, 12.7),
            (10, 33.2),
            (6, 19.4),
            (13, 41.7),
            (8, 27.0),
        ];
        let mut model = LinfaLinearRegressor::new();
        model.fit(&rides_vec).unwrap();
        assert!((model.slope() - 2.4464).abs() < 1e-3);
        assert!((model.intercept() - 7.9400).abs() < 1e-3);
    }
}
