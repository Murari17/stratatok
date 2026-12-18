use ahash::AHashMap;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::pretokenizer::{pretokenize, NumberMode, PreTokenCategory};

pub const BYTE_VOCAB_SIZE: u32 = 256;
pub const LEARNED_VOCAB_START: u32 = 512;

#[inline]
pub fn pack_pair(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageThroughputBreakdown {
    pub total_bytes: usize,
    pub total_tokens: usize,
    pub iterations: usize,
    pub pretokenize_ms: f64,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub total_encode_ms: f64,
    pub decode_ms: f64,
    pub pretokenize_mbs: f64,
    pub stage1_mbs: f64,
    pub stage2_mbs: f64,
    pub encode_mbs: f64,
    pub decode_mbs: f64,
    pub encode_tokens_per_sec: u64,
    pub decode_tokens_per_sec: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfAddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfPreTokenizer {
    #[serde(rename = "type")]
    pub kind: String,
    pub number_mode: NumberMode,
    pub explicit_indentation: bool,
    pub non_destructive_utf8: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModel {
    #[serde(rename = "type")]
    pub kind: String,
    pub byte_fallback: bool,
    pub unk_token: Option<String>,
    pub vocab: AHashMap<String, u32>,
    pub merges: Vec<String>,
    pub stage2_start_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfMetadata {
    pub target_vocab_size: usize,
    pub alignment_mod_128: usize,
    pub dataset_manifest_hash: String,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuggingFaceTokenizerJson {
    pub version: String,
    pub added_tokens: Vec<HfAddedToken>,
    pub pre_tokenizer: HfPreTokenizer,
    pub model: HfModel,
    pub stratatok_metadata: HfMetadata,
}

pub struct StrataTokCodec {
    pub number_mode: NumberMode,
    pub allow_cross_newline_superwords: bool,
    stage1_lookup: AHashMap<u64, u32>,
    stage2_lookup: AHashMap<u64, u32>,
    bytes_by_id: Vec<Vec<u8>>,
    special_by_text: AHashMap<String, u32>,
    special_by_id: AHashMap<u32, String>,
    special_literals: Vec<String>,
}

impl StrataTokCodec {
    pub fn from_hf_json_str(json_str: &str, allow_cross_newline_superwords: bool) -> Result<Self, String> {
        let parsed: HuggingFaceTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid tokenizer.json: {e}"))?;
        Self::from_hf_json(&parsed, allow_cross_newline_superwords)
    }

    pub fn from_hf_json(
        hf: &HuggingFaceTokenizerJson,
        allow_cross_newline_superwords: bool,
    ) -> Result<Self, String> {
        let total_slots = (LEARNED_VOCAB_START as usize) + hf.model.merges.len();
        let mut bytes_by_id: Vec<Vec<u8>> = vec![Vec::new(); total_slots.max(512)];
        for b in 0..256usize {
            bytes_by_id[b] = vec![b as u8];
        }

        let mut special_by_text = AHashMap::new();
        let mut special_by_id = AHashMap::new();
        let mut special_literals = Vec::new();
        for sp in &hf.added_tokens {
            if sp.special {
                special_by_text.insert(sp.content.clone(), sp.id);
                special_by_id.insert(sp.id, sp.content.clone());
                special_literals.push(sp.content.clone());
            }
        }
        // Sort longest-first for deterministic greedy matching
        special_literals.sort_by(|a, b| b.len().cmp(&a.len()));

        let mut stage1_lookup = AHashMap::with_capacity(hf.model.merges.len());
        let mut stage2_lookup = AHashMap::new();

        for (idx, merge_line) in hf.model.merges.iter().enumerate() {
            let id = LEARNED_VOCAB_START + (idx as u32);
            let mut parts = merge_line.split(' ');
            let left_key = parts.next().ok_or("Missing left merge key")?;
            let right_key = parts.next().ok_or("Missing right merge key")?;
            let left_id = *hf
                .model
                .vocab
                .get(left_key)
                .ok_or_else(|| format!("Unknown left vocab key: {left_key}"))?;
            let right_id = *hf
                .model
                .vocab
                .get(right_key)
                .ok_or_else(|| format!("Unknown right vocab key: {right_key}"))?;

            let mut merged_bytes = bytes_by_id[left_id as usize].clone();
            merged_bytes.extend_from_slice(&bytes_by_id[right_id as usize]);
            bytes_by_id[id as usize] = merged_bytes;

            if id >= hf.model.stage2_start_id {
                stage2_lookup.insert(pack_pair(left_id, right_id), id);
            } else {
                stage1_lookup.insert(pack_pair(left_id, right_id), id);
            }
        }

        Ok(Self {
            number_mode: hf.pre_tokenizer.number_mode,
            allow_cross_newline_superwords,
            stage1_lookup,
            stage2_lookup,
            bytes_by_id,
            special_by_text,
            special_by_id,
            special_literals,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes_by_id.len()
    }

    #[inline]
    fn apply_bpe_in_place(buf: &mut Vec<u32>, lookup: &AHashMap<u64, u32>) {
        if buf.len() < 2 || lookup.is_empty() {
            return;
        }
        loop {
            let mut best_id = u32::MAX;
            let mut best_left = 0u32;
            let mut best_right = 0u32;
            for w in buf.windows(2) {
                if let Some(&merged) = lookup.get(&pack_pair(w[0], w[1])) {
                    if merged < best_id {
                        best_id = merged;
                        best_left = w[0];
                        best_right = w[1];
                    }
                }
            }
            if best_id == u32::MAX {
                break;
            }
            let mut write = 0usize;
            let mut read = 0usize;
            let len = buf.len();
            while read < len {
                if read + 1 < len && buf[read] == best_left && buf[read + 1] == best_right {
                    buf[write] = best_id;
                    write += 1;
                    read += 2;
                } else {
                    buf[write] = buf[read];
                    write += 1;
                    read += 1;
                }
            }
            buf.truncate(write);
            if buf.len() < 2 {
                break;
            }
        }
    }

    pub fn encode(&self, input: &str, allow_special: bool) -> Vec<u32> {
        let lit_refs: Vec<&str> = self.special_literals.iter().map(String::as_str).collect();
        let spans = pretokenize(input, self.number_mode, &lit_refs, allow_special);

        let mut final_ids = Vec::with_capacity(spans.len());
        let mut run = Vec::with_capacity(64);
        let mut span_buf = Vec::with_capacity(32);

        let flush_run = |run: &mut Vec<u32>, out: &mut Vec<u32>| {
            if run.is_empty() {
                return;
            }
            if !self.stage2_lookup.is_empty() && run.len() > 1 {
                Self::apply_bpe_in_place(run, &self.stage2_lookup);
            }
            out.extend_from_slice(run);
            run.clear();
        };

        for sp in spans {
            if sp.category == PreTokenCategory::Special {
                if let Ok(text) = std::str::from_utf8(sp.bytes) {
                    if let Some(&id) = self.special_by_text.get(text) {
                        flush_run(&mut run, &mut final_ids);
                        final_ids.push(id);
                        continue;
                    }
                }
            }

            span_buf.clear();
            for &b in sp.bytes {
                span_buf.push(b as u32);
            }
            Self::apply_bpe_in_place(&mut span_buf, &self.stage1_lookup);

            if sp.category == PreTokenCategory::Newline && !self.allow_cross_newline_superwords {
                flush_run(&mut run, &mut final_ids);
                final_ids.extend_from_slice(&span_buf);
            } else {
                run.extend_from_slice(&span_buf);
            }
        }
        flush_run(&mut run, &mut final_ids);

        final_ids
    }

    /// Lossless 256-byte fallback UTF-8 decoder: `decode(encode(x)) == x` for all valid UTF-8 strings.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = String::with_capacity(ids.len() * 4);
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);

        let flush_bytes = |raw: &mut Vec<u8>, dst: &mut String| {
            if !raw.is_empty() {
                dst.push_str(&String::from_utf8_lossy(raw));
                raw.clear();
            }
        };

        for &id in ids {
            if let Some(sp) = self.special_by_id.get(&id) {
                flush_bytes(&mut raw_bytes, &mut out);
                if !skip_special {
                    out.push_str(sp);
                }
                continue;
            }
            if let Some(slice) = self.bytes_by_id.get(id as usize) {
                raw_bytes.extend_from_slice(slice);
            }
        }
        flush_bytes(&mut raw_bytes, &mut out);
        out
    }

    /// Amortized stage-separated benchmark separating Pre-Tokenization, Stage 1, Stage 2, and Decode MB/s.
    pub fn benchmark_stages(&self, payload: &str, iterations: usize) -> StageThroughputBreakdown {
        let iters = iterations.max(1);
        let lit_refs: Vec<&str> = self.special_literals.iter().map(String::as_str).collect();
        let mut pretok_ns = 0u128;
        let mut s1_ns = 0u128;
        let mut s2_ns = 0u128;
        let mut last_ids = Vec::new();

        for _ in 0..iters {
            let t0 = Instant::now();
            let spans = pretokenize(payload, self.number_mode, &lit_refs, false);
            let t1 = Instant::now();
            pretok_ns += (t1 - t0).as_nanos();

            let mut runs: Vec<Vec<u32>> = Vec::with_capacity(64);
            let mut cur_run: Vec<u32> = Vec::with_capacity(64);
            let mut span_buf: Vec<u32> = Vec::with_capacity(32);

            for sp in spans {
                span_buf.clear();
                for &b in sp.bytes {
                    span_buf.push(b as u32);
                }
                Self::apply_bpe_in_place(&mut span_buf, &self.stage1_lookup);
                if sp.category == PreTokenCategory::Newline && !self.allow_cross_newline_superwords {
                    if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                    runs.push(span_buf.clone());
                } else {
                    cur_run.extend_from_slice(&span_buf);
                }
            }
            if !cur_run.is_empty() {
                runs.push(cur_run);
            }
            let t2 = Instant::now();
            s1_ns += (t2 - t1).as_nanos();

            let mut out = Vec::with_capacity(payload.len() / 3);
            for mut run in runs {
                if !self.stage2_lookup.is_empty() && run.len() > 1 {
                    Self::apply_bpe_in_place(&mut run, &self.stage2_lookup);
                }
                out.extend_from_slice(&run);
            }
            let t3 = Instant::now();
            s2_ns += (t3 - t2).as_nanos();
            last_ids = out;
        }

        let td0 = Instant::now();
        for _ in 0..iters {
            let _ = self.decode(&last_ids, false);
        }
        let dec_ns = (Instant::now() - td0).as_nanos().max(1);

        let total_bytes = payload.len() * iters;
        let total_tokens = last_ids.len() * iters;
        let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);

        let pre_ms = (pretok_ns as f64) / 1e6;
        let s1_ms = (s1_ns as f64) / 1e6;
        let s2_ms = (s2_ns as f64) / 1e6;
        let enc_ms = (pre_ms + s1_ms + s2_ms).max(1e-6);
        let dec_ms = (dec_ns as f64) / 1e6;

        let mbs = |ms: f64| total_mb / (ms.max(1e-6) / 1000.0);

        StageThroughputBreakdown {
            total_bytes,
            total_tokens,
            iterations: iters,
            pretokenize_ms: pre_ms,
            stage1_ms: s1_ms,
            stage2_ms: s2_ms,
            total_encode_ms: enc_ms,
            decode_ms: dec_ms,
            pretokenize_mbs: mbs(pre_ms),
            stage1_mbs: mbs(s1_ms),
            stage2_mbs: mbs(s2_ms),
            encode_mbs: mbs(enc_ms),
            decode_mbs: mbs(dec_ms),
            encode_tokens_per_sec: ((total_tokens as f64) / (enc_ms / 1000.0)) as u64,
            decode_tokens_per_sec: ((total_tokens as f64) / (dec_ms / 1000.0)) as u64,
        }
    }

    pub fn token_b64_key(bytes: &[u8]) -> String {
        format!("b64:{}", BASE64.encode(bytes))
    }
}
