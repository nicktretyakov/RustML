use std::sync::Arc;
use tea_house_ml::{tea_dataset, StandardizedLinfaEngine, TeaDataset, TeaHouseAnalyzer};

fn round2(val: f64) -> f64 {
    let r = (val * 100.0).round() / 100.0;
    if r.abs() < 1e-9 { 0.0 } else { r }
}

#[test]
fn test_tea_house_correlations_with_extra_cup() {
    let steep = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let taste = [3.1, 5.0, 6.6, 7.7, 8.1, 7.6, 6.5, 5.1, 3.4];

    let sugar = [0.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 3.0, 2.0, 1.0];
    let score = [6.5, 5.8, 7.4, 6.1, 5.9, 7.0, 6.2, 6.8, 6.4, 5.7];

    let ds_steep = tea_dataset!("Steeping r", steep, taste).unwrap();
    let ds_sugar = tea_dataset!("Sugar r", sugar, score).unwrap();
    let ds_sugar_extra = ds_sugar.with_extra_cup("Sugar r with the extra cup", 5.0, 4.0);

    let analyzer = TeaHouseAnalyzer::new(Arc::new(StandardizedLinfaEngine));
    let results = analyzer
        .analyze_batch(vec![ds_steep, ds_sugar, ds_sugar_extra])
        .unwrap();

    assert_eq!(results[0].0, "Steeping r");
    assert_eq!(round2(results[0].1), 0.05);

    assert_eq!(results[1].0, "Sugar r");
    assert_eq!(round2(results[1].1), -0.02);

    assert_eq!(results[2].0, "Sugar r with the extra cup");
    assert_eq!(round2(results[2].1), -0.60);
}

#[test]
fn test_invalid_dataset_validation() {
    let err_len = TeaDataset::new("Mismatch", &[1.0, 2.0], &[3.0]);
    assert!(err_len.is_err());

    let err_short = TeaDataset::new("Too short", &[1.0], &[3.0]);
    assert!(err_short.is_err());
}

#[test]
fn test_zero_variance_error() {
    let ds = TeaDataset::new("Constant", &[2.0, 2.0, 2.0], &[4.0, 5.0, 6.0]).unwrap();
    let analyzer = TeaHouseAnalyzer::new(Arc::new(StandardizedLinfaEngine));
    assert!(analyzer.analyze_batch(vec![ds]).is_err());
}
