#![cfg(feature = "native")]
use candlelighter::{
    native::{HuggingFaceArtifacts, NativeModel},
    NativeLfm3,
};
use serde_json::Value;
fn artifacts() -> HuggingFaceArtifacts {
    HuggingFaceArtifacts::from_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/lfm3")).unwrap()
}
#[test]
fn numpy_reference_matches_prefill_incremental_repeated_and_changed_prefixes() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("data/lfm3/expected.json")).unwrap();
    let mut model = NativeLfm3::load(&artifacts()).unwrap();
    for case in &cases {
        let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let expected: Vec<f32> = serde_json::from_value(case["logits"].clone()).unwrap();
        for id in ["shared", "fresh"] {
            if id == "fresh" {
                model.remove_sequence(id);
            }
            for _ in 0..2 {
                let actual = model.forward(id, &tokens, 0).unwrap();
                assert_eq!(actual.len(), expected.len());
                let error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    error < 2e-5,
                    "tokens={tokens:?}, sequence={id}, error={error}"
                );
            }
        }
    }
    model.remove_sequence("shared");
    assert!(model.forward("shared", &[], 0).is_err());
    assert!(model.forward("shared", &[99], 0).is_err());
}
#[test]
fn malformed_architecture_and_tensor_dimensions_fail_closed() {
    let mut a = artifacts();
    a.config.model_type = "llama".into();
    assert!(NativeLfm3::load(&a).is_err());
    let mut a = artifacts();
    a.config.hidden_size = 9;
    assert!(NativeLfm3::load(&a).is_err());
    let mut a = artifacts();
    a.config
        .extensions
        .insert("conv_bias".into(), Value::Bool(true));
    assert!(NativeLfm3::load(&a).is_err());
}
