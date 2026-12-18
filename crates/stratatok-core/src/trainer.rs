use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::codec::{
    pack_pair, HfAddedToken, HfMetadata, HfModel, HfPreTokenizer, HuggingFaceTokenizerJson,
    StrataTokCodec, BYTE_VOCAB_SIZE, LEARNED_VOCAB_START,
};
use crate::pretokenizer::{pretokenize, NumberMode, PreTokenCategory};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerConfig {
    pub target_vocab_size: usize,
    pub stage1_ratio: f64,
    pub number_mode: NumberMode,
    pub max_subword_bytes: usize,
    pub max_superword_bytes: usize,
    pub min_stage1_freq: usize,
    pub min_stage2_freq: usize,
    pub min_stage2_pmi: f64,
    pub allow_cross_newline_superwords: bool,
    pub enable_stage2: bool,
    pub enable_pruning: bool,
    pub min_val_count: usize,
    pub min_dispersion_entropy: f64,
    pub max_train_val_drift: f64,
    pub validation_shards: usize,
    pub seed: u64,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            target_vocab_size: 100_096,
            stage1_ratio: 0.86,
            number_mode: NumberMode::Rtl3,
            max_subword_bytes: 16,
            max_superword_bytes: 24,
            min_stage1_freq: 2,
            min_stage2_freq: 3,
            min_stage2_pmi: 1.25,
            allow_cross_newline_superwords: false,
            enable_stage2: true,
            enable_pruning: true,
            min_val_count: 1,
            min_dispersion_entropy: 0.18,
            max_train_val_drift: 25.0,
            validation_shards: 8,
            seed: 1337,
        }
    }
}

pub fn align_vocab_128(requested: usize) -> usize {
    let min_v = (LEARNED_VOCAB_START as usize) + 128;
    let base = requested.max(min_v);
    let rem = base % 128;
    if rem == 0 { base } else { base + (128 - rem) }
}

pub fn compute_superword_score(count: usize, pmi: f64, combined_bytes: usize) -> f64 {
    let bounded_pmi = pmi.clamp(0.25, 6.0);
    let pmi_factor = (1.0 + bounded_pmi).log2();
    let len_factor = (combined_bytes.max(2) as f64).log2();
    (count as f64) * pmi_factor * len_factor
}

pub fn is_superword_pair_allowed(
    left_cat: PreTokenCategory,
    right_cat: PreTokenCategory,
    left_bytes: &[u8],
    right_bytes: &[u8],
    max_superword_bytes: usize,
    allow_cross_newline: bool,
    right_starts_with_indent: bool,
) -> bool {
    if left_bytes.len() + right_bytes.len() > max_superword_bytes {
        return false;
    }
    if matches!(left_cat, PreTokenCategory::Special | PreTokenCategory::Number | PreTokenCategory::Unicode)
        || matches!(right_cat, PreTokenCategory::Special | PreTokenCategory::Number | PreTokenCategory::Unicode)
    {
        return false;
    }
    if !allow_cross_newline && (left_cat == PreTokenCategory::Newline || right_cat == PreTokenCategory::Newline) {
        return false;
    }
    if left_cat != PreTokenCategory::Newline
        && (matches!(right_cat, PreTokenCategory::IndentSpace | PreTokenCategory::IndentTab)
            || right_starts_with_indent)
    {
        return false;
    }
    if let Some(&last_b) = left_bytes.last() {
        if matches!(last_b, b'.' | b'!' | b'?') {
            let first_non_space = if right_bytes.first() == Some(&b' ') {
                right_bytes.get(1).copied()
            } else {
                right_bytes.first().copied()
            };
            if first_non_space.is_some_and(|b| b.is_ascii_uppercase()) {
                return false;
            }
        }
    }
    matches!(
        (left_cat, right_cat),
        (PreTokenCategory::Word, PreTokenCategory::Word)
            | (PreTokenCategory::IndentSpace, PreTokenCategory::Word)
            | (PreTokenCategory::Word, PreTokenCategory::Contraction)
            | (PreTokenCategory::Word, PreTokenCategory::Punct | PreTokenCategory::Operator)
            | (PreTokenCategory::Punct, PreTokenCategory::Word)
            | (PreTokenCategory::Latex, PreTokenCategory::Punct)
    ) || (allow_cross_newline
        && left_cat == PreTokenCategory::Newline
        && matches!(right_cat, PreTokenCategory::IndentSpace | PreTokenCategory::Word))
}

#[derive(Debug, Clone)]
struct Rule {
    id: u32,
    left_id: u32,
    right_id: u32,
    stage: u8,
    bytes: Vec<u8>,
    train_count: usize,
}

fn replace_pair(seq: &mut Vec<u32>, left: u32, right: u32, merged: u32) -> bool {
    if seq.len() < 2 {
        return false;
    }
    let mut found = false;
    for w in seq.windows(2) {
        if w[0] == left && w[1] == right {
            found = true;
            break;
        }
    }
    if !found {
        return false;
    }
    let mut write = 0usize;
    let mut read = 0usize;
    let len = seq.len();
    while read < len {
        if read + 1 < len && seq[read] == left && seq[read + 1] == right {
            seq[write] = merged;
            write += 1;
            read += 2;
        } else {
            seq[write] = seq[read];
            write += 1;
            read += 1;
        }
    }
    seq.truncate(write);
    true
}

/// Deterministic two-stage BPE trainer operating strictly on disjoint Train & Val slices
/// and returning a Hugging Face `tokenizer.json` + cryptographic SHA-256 hash.
pub fn train_two_stage(
    train_docs: &[&str],
    val_docs: &[&str],
    cfg: &TrainerConfig,
) -> (HuggingFaceTokenizerJson, String) {
    let aligned_v = align_vocab_128(cfg.target_vocab_size);
    let merge_budget = aligned_v.saturating_sub(LEARNED_VOCAB_START as usize);
    let s1_ratio = if cfg.enable_stage2 { cfg.stage1_ratio } else { 1.0 };
    let s1_target = ((merge_budget as f64) * s1_ratio).round() as usize;
    let s2_target = merge_budget.saturating_sub(s1_target);

    let mut token_bytes: Vec<Vec<u8>> = (0..256usize).map(|b| vec![b as u8]).collect();
    token_bytes.resize(LEARNED_VOCAB_START as usize, Vec::new());

    // Stage 1: Count unique pre-tokens on Train split
    let mut word_counts: AHashMap<(PreTokenCategory, Vec<u8>), usize> = AHashMap::new();
    for doc in train_docs {
        for sp in pretokenize(doc, cfg.number_mode, &[], false) {
            if sp.bytes.len() < 2 {
                continue;
            }
            if cfg.number_mode == NumberMode::Single && sp.category == PreTokenCategory::Number {
                continue;
            }
            *word_counts.entry((sp.category, sp.bytes.to_vec())).or_insert(0) += 1;
        }
    }

    let mut words: Vec<(Vec<u32>, usize)> = word_counts
        .into_iter()
        .map(|((_, b), c)| (b.into_iter().map(|x| x as u32).collect(), c))
        .collect();

    let mut s1_rules: Vec<Rule> = Vec::with_capacity(s1_target);
    let mut next_id = LEARNED_VOCAB_START;

    for _ in 0..s1_target {
        let mut pair_counts: AHashMap<u64, usize> = AHashMap::new();
        for (ids, count) in &words {
            for w in ids.windows(2) {
                let comb_len = token_bytes[w[0] as usize].len() + token_bytes[w[1] as usize].len();
                if comb_len > cfg.max_subword_bytes {
                    continue;
                }
                *pair_counts.entry(pack_pair(w[0], w[1])).or_insert(0) += *count;
            }
        }
        let best = pair_counts
            .into_iter()
            .filter(|(_, c)| *c >= cfg.min_stage1_freq)
            .max_by(|(k1, c1), (k2, c2)| c1.cmp(c2).then_with(|| k2.cmp(k1)));
        let Some((best_key, best_count)) = best else { break };
        let left_id = (best_key >> 32) as u32;
        let right_id = (best_key & 0xFFFF_FFFF) as u32;
        let merged_id = next_id;
        next_id += 1;

        let mut merged_bytes = token_bytes[left_id as usize].clone();
        merged_bytes.extend_from_slice(&token_bytes[right_id as usize]);
        token_bytes.push(merged_bytes.clone());

        s1_rules.push(Rule {
            id: merged_id,
            left_id,
            right_id,
            stage: 1,
            bytes: merged_bytes,
            train_count: best_count,
        });

        for (ids, _) in &mut words {
            replace_pair(ids, left_id, right_id, merged_id);
        }
    }

    // Build Stage 1 lookup for Stage 2 segment encoding
    let mut s1_lookup: AHashMap<u64, u32> = AHashMap::with_capacity(s1_rules.len());
    for r in &s1_rules {
        s1_lookup.insert(pack_pair(r.left_id, r.right_id), r.id);
    }

    // Stage 2: Bounded-PMI + Newline-Guarded Superwords
    let mut s2_rules: Vec<Rule> = Vec::with_capacity(s2_target);
    if cfg.enable_stage2 && s2_target > 0 {
        let mut segments: Vec<Vec<(u32, PreTokenCategory, bool)>> = Vec::new();
        for doc in train_docs {
            let mut seg = Vec::new();
            for sp in pretokenize(doc, cfg.number_mode, &[], false) {
                if sp.category == PreTokenCategory::Newline && !cfg.allow_cross_newline_superwords {
                    if seg.len() >= 2 {
                        segments.push(std::mem::take(&mut seg));
                    } else {
                        seg.clear();
                    }
                    continue;
                }
                let mut ids: Vec<u32> = sp.bytes.iter().map(|&b| b as u32).collect();
                while ids.len() > 1 {
                    let mut best_id = u32::MAX;
                    let (mut bl, mut br) = (0, 0);
                    for w in ids.windows(2) {
                        if let Some(&m) = s1_lookup.get(&pack_pair(w[0], w[1])) {
                            if m < best_id {
                                best_id = m;
                                bl = w[0];
                                br = w[1];
                            }
                        }
                    }
                    if best_id == u32::MAX {
                        break;
                    }
                    replace_pair(&mut ids, bl, br, best_id);
                }
                let starts_indent = matches!(sp.category, PreTokenCategory::IndentSpace | PreTokenCategory::IndentTab);
                for id in ids {
                    seg.push((id, sp.category, starts_indent));
                }
            }
            if seg.len() >= 2 {
                segments.push(seg);
            }
        }

        for _ in 0..s2_target {
            let mut unigrams: AHashMap<u32, usize> = AHashMap::new();
            let mut pairs: AHashMap<u64, (usize, usize)> = AHashMap::new();
            let mut total_tokens = 0usize;

            for seg in &segments {
                total_tokens += seg.len();
                for i in 0..seg.len() {
                    *unigrams.entry(seg[i].0).or_insert(0) += 1;
                    if i + 1 < seg.len() {
                        let (l_id, l_cat, _) = seg[i];
                        let (r_id, r_cat, r_indent) = seg[i + 1];
                        let lb = &token_bytes[l_id as usize];
                        let rb = &token_bytes[r_id as usize];
                        if !is_superword_pair_allowed(
                            l_cat,
                            r_cat,
                            lb,
                            rb,
                            cfg.max_superword_bytes,
                            cfg.allow_cross_newline_superwords,
                            r_indent,
                        ) {
                            continue;
                        }
                        let e = pairs.entry(pack_pair(l_id, r_id)).or_insert((0, lb.len() + rb.len()));
                        e.0 += 1;
                    }
                }
            }

            if total_tokens < 2 {
                break;
            }
            let total_f = total_tokens as f64;
            let mut best: Option<(u64, usize, f64)> = None;

            for (k, (cnt, comb_bytes)) in pairs {
                if cnt < cfg.min_stage2_freq {
                    continue;
                }
                let l_id = (k >> 32) as u32;
                let r_id = (k & 0xFFFF_FFFF) as u32;
                let p_ab = (cnt as f64) / total_f;
                let p_a = (*unigrams.get(&l_id).unwrap_or(&1) as f64) / total_f;
                let p_b = (*unigrams.get(&r_id).unwrap_or(&1) as f64) / total_f;
                let pmi = (p_ab / (p_a * p_b)).log2();
                if pmi < cfg.min_stage2_pmi {
                    continue;
                }
                let score = compute_superword_score(cnt, pmi, comb_bytes);
                if best.is_none_or(|(bk, _, bs)| score > bs || ((score - bs).abs() < 1e-12 && k < bk)) {
                    best = Some((k, cnt, score));
                }
            }

            let Some((best_key, best_cnt, _)) = best else { break };
            let left_id = (best_key >> 32) as u32;
            let right_id = (best_key & 0xFFFF_FFFF) as u32;
            let merged_id = next_id;
            next_id += 1;

            let mut merged_bytes = token_bytes[left_id as usize].clone();
            merged_bytes.extend_from_slice(&token_bytes[right_id as usize]);
            token_bytes.push(merged_bytes.clone());

            s2_rules.push(Rule {
                id: merged_id,
                left_id,
                right_id,
                stage: 2,
                bytes: merged_bytes,
                train_count: best_cnt,
            });

            for seg in &mut segments {
                let mut i = 0usize;
                let mut next_seg = Vec::with_capacity(seg.len());
                while i < seg.len() {
                    if i + 1 < seg.len() && seg[i].0 == left_id && seg[i + 1].0 == right_id {
                        let cat = if seg[i].1 == PreTokenCategory::IndentSpace {
                            PreTokenCategory::IndentSpace
                        } else {
                            PreTokenCategory::Word
                        };
                        next_seg.push((merged_id, cat, seg[i].2));
                        i += 2;
                    } else {
                        next_seg.push(seg[i]);
                        i += 1;
                    }
                }
                *seg = next_seg;
            }
        }
    }

    // Export deterministic HF tokenizer.json + SHA-256 manifest
    let mut vocab: AHashMap<String, u32> = AHashMap::new();
    let mut id_to_key: AHashMap<u32, String> = AHashMap::new();
    for b in 0..BYTE_VOCAB_SIZE {
        let key = format!("<0x{b:02X}>");
        vocab.insert(key.clone(), b);
        id_to_key.insert(b, key);
    }

    let mut merges = Vec::with_capacity(s1_rules.len() + s2_rules.len());
    let stage2_start_id = LEARNED_VOCAB_START + (s1_rules.len() as u32);
    for rule in s1_rules.iter().chain(s2_rules.iter()) {
        let lk = id_to_key.get(&rule.left_id).cloned().unwrap_or_default();
        let rk = id_to_key.get(&rule.right_id).cloned().unwrap_or_default();
        let tk = StrataTokCodec::token_b64_key(&rule.bytes);
        vocab.insert(tk.clone(), rule.id);
        id_to_key.insert(rule.id, tk);
        merges.push(format!("{lk} {rk}"));
    }

    let mut manifest_hasher = Sha256::new();
    for d in train_docs {
        manifest_hasher.update(d.as_bytes());
        manifest_hasher.update(b"\n");
    }
    for d in val_docs {
        manifest_hasher.update(d.as_bytes());
        manifest_hasher.update(b"\n");
    }
    let dataset_hash = format!("{:x}", manifest_hasher.finalize());

    let hf = HuggingFaceTokenizerJson {
        version: "1.0".to_string(),
        added_tokens: vec![
            HfAddedToken { id: 256, content: "<|bos|>".into(), special: true },
            HfAddedToken { id: 257, content: "<|eos|>".into(), special: true },
            HfAddedToken { id: 258, content: "<|system|>".into(), special: true },
            HfAddedToken { id: 259, content: "<|user|>".into(), special: true },
            HfAddedToken { id: 260, content: "<|assistant|>".into(), special: true },
        ],
        pre_tokenizer: HfPreTokenizer {
            kind: "StrataTokFSM".into(),
            number_mode: cfg.number_mode,
            explicit_indentation: true,
            non_destructive_utf8: true,
        },
        model: HfModel {
            kind: "StrataTokTwoStageBPE".into(),
            byte_fallback: true,
            unk_token: None,
            vocab,
            merges,
            stage2_start_id,
        },
        stratatok_metadata: HfMetadata {
            target_vocab_size: aligned_v,
            alignment_mod_128: aligned_v % 128,
            dataset_manifest_hash: dataset_hash,
            seed: cfg.seed,
        },
    };

    let serialized = serde_json::to_string(&hf).unwrap_or_default();
    let tok_sha = format!("{:x}", Sha256::digest(serialized.as_bytes()));
    (hf, tok_sha)
}
