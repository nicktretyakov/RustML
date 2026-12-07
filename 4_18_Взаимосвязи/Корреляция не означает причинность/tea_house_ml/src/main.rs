use anyhow::{Context, Result};
use std::io::{self, BufRead};
use std::sync::Arc;
use tea_house_ml::{print_metric, tea_dataset, StandardizedLinfaEngine, TeaDataset, TeaHouseAnalyzer};

fn read_extra_cup() -> Result<(f64, f64)> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    let sugar_line = lines
        .next()
        .context("Ожидался ввод количества кубиков сахара")??;
    let score_line = lines
        .next()
        .context("Ожидался ввод оценки дополнительной чашки")??;

    let extra_sugar: f64 = sugar_line
        .trim()
        .parse()
        .context("Некорректное число для количества сахара")?;
    let extra_score: f64 = score_line
        .trim()
        .parse()
        .context("Некорректное число для оценки")?;

    Ok((extra_sugar, extra_score))
}

fn main() -> Result<()> {
    let steep = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let taste = [3.1, 5.0, 6.6, 7.7, 8.1, 7.6, 6.5, 5.1, 3.4];

    let sugar = [0.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 3.0, 2.0, 1.0];
    let score = [6.5, 5.8, 7.4, 6.1, 5.9, 7.0, 6.2, 6.8, 6.4, 5.7];

    let (extra_sugar, extra_score) = read_extra_cup()?;

    let ds_steep = tea_dataset!("Steeping r", steep, taste)?;
    let ds_sugar = tea_dataset!("Sugar r", sugar, score)?;
    let ds_sugar_extra =
        ds_sugar.with_extra_cup("Sugar r with the extra cup", extra_sugar, extra_score);

    let ml_engine = Arc::new(StandardizedLinfaEngine);
    let analyzer = TeaHouseAnalyzer::new(ml_engine);

    let metrics = analyzer.analyze_batch(vec![ds_steep, ds_sugar, ds_sugar_extra])?;

    for (label, r_value) in metrics {
        print_metric!(label, r_value);
    }

    Ok(())
}
