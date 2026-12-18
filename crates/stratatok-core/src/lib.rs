pub mod codec;
pub mod pretokenizer;
pub mod trainer;

pub use codec::{StageThroughputBreakdown, StrataTokCodec};
pub use pretokenizer::{pretokenize, NumberMode, PreTokenCategory, PreTokenSpan};
pub use trainer::{align_vocab_128, compute_superword_score, is_superword_pair_allowed, train_two_stage, TrainerConfig};

// =========================================================================
// PyO3 PYTHON / PYTORCH BINDINGS (`cargo build --release --features python`)
// =========================================================================
#[cfg(feature = "python")]
mod py_bindings {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[cfg(feature = "parallel")]
    use rayon::prelude::*;

    #[pyclass(name = "StrataTok")]
    pub struct PyStrataTok {
        inner: StrataTokCodec,
    }

    #[pymethods]
    impl PyStrataTok {
        #[staticmethod]
        #[pyo3(signature = (path, allow_cross_newline=false))]
        fn from_file(path: &str, allow_cross_newline: bool) -> PyResult<Self> {
            let content = std::fs::read_to_string(path)
                .map_err(|e| PyValueError::new_err(format!("Failed reading {path}: {e}")))?;
            let inner = StrataTokCodec::from_hf_json_str(&content, allow_cross_newline)
                .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (json_str, allow_cross_newline=false))]
        fn from_json_str(json_str: &str, allow_cross_newline: bool) -> PyResult<Self> {
            let inner = StrataTokCodec::from_hf_json_str(json_str, allow_cross_newline)
                .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (text, allow_special=false))]
        fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
            self.inner.encode(text, allow_special)
        }

        #[pyo3(signature = (texts, allow_special=false))]
        fn encode_batch(&self, texts: Vec<String>, allow_special: bool) -> Vec<Vec<u32>> {
            #[cfg(feature = "parallel")]
            {
                texts.par_iter().map(|t| self.inner.encode(t, allow_special)).collect()
            }
            #[cfg(not(feature = "parallel"))]
            {
                texts.iter().map(|t| self.inner.encode(t, allow_special)).collect()
            }
        }

        #[pyo3(signature = (ids, skip_special=false))]
        fn decode(&self, ids: Vec<u32>, skip_special: bool) -> String {
            self.inner.decode(&ids, skip_special)
        }

        #[pyo3(signature = (payload, iterations=20))]
        fn benchmark_stages_json(&self, payload: &str, iterations: usize) -> PyResult<String> {
            let report = self.inner.benchmark_stages(payload, iterations);
            serde_json::to_string(&report).map_err(|e| PyValueError::new_err(e.to_string()))
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
    }

    #[pymodule]
    fn stratatok_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyStrataTok>()?;
        Ok(())
    }
}

// =========================================================================
// WASM BINDINGS (`wasm-pack build --target web --features wasm`)
// =========================================================================
#[cfg(feature = "wasm")]
mod wasm_bindings {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct WasmStrataTok {
        inner: StrataTokCodec,
    }

    #[wasm_bindgen]
    impl WasmStrataTok {
        #[wasm_bindgen(constructor)]
        pub fn new(hf_json_str: &str, allow_cross_newline: bool) -> Result<WasmStrataTok, JsValue> {
            let inner = StrataTokCodec::from_hf_json_str(hf_json_str, allow_cross_newline)
                .map_err(|e| JsValue::from_str(&e))?;
            Ok(Self { inner })
        }

        pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
            self.inner.encode(text, allow_special)
        }

        pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
            self.inner.decode(ids, skip_special)
        }

        pub fn benchmark_stages_json(&self, payload: &str, iterations: usize) -> String {
            let report = self.inner.benchmark_stages(payload, iterations);
            serde_json::to_string(&report).unwrap_or_default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtl3_and_curly_contraction_parity() {
        let spans = pretokenize("We don’t break 123456789012345678901234567890.", NumberMode::Rtl3, &[], false);
        assert!(spans.iter().any(|s| s.category == PreTokenCategory::Contraction && s.bytes == "’t".as_bytes()));
        let nums: Vec<&[u8]> = spans
            .iter()
            .filter(|s| s.category == PreTokenCategory::Number)
            .map(|s| s.bytes)
            .collect();
        assert_eq!(nums.len(), 10);
        assert!(nums.iter().all(|b| b.len() == 3));
    }

    #[test]
    fn roundtrip_train_and_reload() {
        let train = vec![
            "We don’t break UTF-8 bytes when encoding English prose and Python code.",
            "def merkle(items):\n    if not items:\n        return None\n",
        ];
        let val = vec!["It’s verified that return None works cleanly."];
        let mut cfg = TrainerConfig::default();
        cfg.target_vocab_size = 640;
        let (hf, _sha) = train_two_stage(&train, &val, &cfg);
        let codec = StrataTokCodec::from_hf_json(&hf, false).unwrap();
        let probe = "We don’t break UTF-8 🚀\r\n        return None <|system|>";
        let ids = codec.encode(probe, false);
        assert_eq!(codec.decode(&ids, false), probe);
    }
}
