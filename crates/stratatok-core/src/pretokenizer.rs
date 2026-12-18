use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NumberMode {
    Rtl3,
    Single,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PreTokenCategory {
    Special,
    Newline,
    IndentSpace,
    IndentTab,
    Number,
    Contraction,
    Latex,
    Word,
    Space,
    Operator,
    Punct,
    Unicode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreTokenSpan<'a> {
    pub bytes: &'a [u8],
    pub category: PreTokenCategory,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[inline]
fn is_ascii_letter(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline]
fn is_ascii_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

/// Matches ASCII `'` (0x27) or UTF-8 curly apostrophe `’` (U+2019: E2 80 99)
/// followed by a canonical English clitic (`s|t|re|ve|m|ll|d`, case-insensitive).
fn match_contraction(bytes: &[u8], i: usize) -> Option<usize> {
    let apos_len = if bytes[i] == b'\'' {
        1
    } else if i + 2 < bytes.len() && bytes[i] == 0xE2 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x99 {
        3
    } else {
        return None;
    };

    let c1 = *bytes.get(i + apos_len)?;
    let l1 = c1.to_ascii_lowercase();
    let c2 = bytes.get(i + apos_len + 1).copied();
    let l2 = c2.map(|b| b.to_ascii_lowercase());
    let c3 = bytes.get(i + apos_len + 2).copied();

    // 2-letter clitics: re, ve, ll
    if matches!((l1, l2), (b'r', Some(b'e')) | (b'v', Some(b'e')) | (b'l', Some(b'l'))) {
        if !c3.is_some_and(is_ascii_letter) {
            return Some(apos_len + 2);
        }
    }
    // 1-letter clitics: s, t, m, d
    if matches!(l1, b's' | b't' | b'm' | b'd') {
        if !c2.is_some_and(is_ascii_letter) {
            return Some(apos_len + 1);
        }
    }
    None
}

fn match_multi_operator(bytes: &[u8], i: usize) -> usize {
    const OPS3: [&[u8]; 4] = [b"===", b"!==", b"...", b"**="];
    const OPS2: [&[u8]; 19] = [
        b"==", b"!=", b"<=", b">=", b"=>", b"->", b"::", b"&&", b"||", b"<<", b">>", b"**",
        b"//", b"/*", b"*/", b"+=", b"-=", b"*=", b"/=",
    ];
    if i + 3 <= bytes.len() {
        let s3 = &bytes[i..i + 3];
        if OPS3.contains(&s3) {
            return 3;
        }
    }
    if i + 2 <= bytes.len() {
        let s2 = &bytes[i..i + 2];
        if OPS2.contains(&s2) {
            return 2;
        }
    }
    0
}

fn emit_number_spans<'a>(
    bytes: &'a [u8],
    start: usize,
    end: usize,
    mode: NumberMode,
    is_fractional: bool,
    out: &mut Vec<PreTokenSpan<'a>>,
) {
    if mode == NumberMode::Single {
        for idx in start..end {
            out.push(PreTokenSpan {
                bytes: &bytes[idx..idx + 1],
                category: PreTokenCategory::Number,
                byte_start: idx,
                byte_end: idx + 1,
            });
        }
        return;
    }

    let len = end - start;
    if is_fractional {
        // LTR 3-digit grouping after decimal point
        let mut p = start;
        while p < end {
            let next = (p + 3).min(end);
            out.push(PreTokenSpan {
                bytes: &bytes[p..next],
                category: PreTokenCategory::Number,
                byte_start: p,
                byte_end: next,
            });
            p = next;
        }
    } else {
        // Strict RTL 3-digit place-value grouping for integers
        let rem = len % 3;
        let mut p = start;
        if rem > 0 {
            out.push(PreTokenSpan {
                bytes: &bytes[p..p + rem],
                category: PreTokenCategory::Number,
                byte_start: p,
                byte_end: p + rem,
            });
            p += rem;
        }
        while p < end {
            let next = (p + 3).min(end);
            out.push(PreTokenSpan {
                bytes: &bytes[p..next],
                category: PreTokenCategory::Number,
                byte_start: p,
                byte_end: next,
            });
            p = next;
        }
    }
}

/// Linear-time O(N) zero-backtracking finite-state pre-tokenizer (bit-for-bit parity with TS FSM).
pub fn pretokenize<'a>(
    input: &'a str,
    mode: NumberMode,
    special_literals: &[&str],
    allow_special: bool,
) -> Vec<PreTokenSpan<'a>> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 3 + 8);
    let mut i = 0usize;
    let mut at_line_start = true;
    let mut prev_was_dot_after_digit = false;

    while i < n {
        // 0. Reserved special tokens (strictly bypassed when allow_special == false)
        if allow_special && bytes[i] == b'<' && i + 1 < n && bytes[i + 1] == b'|' {
            let tail = &input[i..];
            if let Some(matched) = special_literals.iter().find(|lit| tail.starts_with(**lit)) {
                let end = i + matched.len();
                out.push(PreTokenSpan {
                    bytes: &bytes[i..end],
                    category: PreTokenCategory::Special,
                    byte_start: i,
                    byte_end: end,
                });
                i = end;
                at_line_start = false;
                prev_was_dot_after_digit = false;
                continue;
            }
        }

        let b = bytes[i];

        // 1. Explicit CRLF / LF / CR preservation
        if b == b'\r' {
            let end = if i + 1 < n && bytes[i + 1] == b'\n' { i + 2 } else { i + 1 };
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Newline,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = true;
            prev_was_dot_after_digit = false;
            continue;
        }
        if b == b'\n' {
            out.push(PreTokenSpan {
                bytes: &bytes[i..i + 1],
                category: PreTokenCategory::Newline,
                byte_start: i,
                byte_end: i + 1,
            });
            i += 1;
            at_line_start = true;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 2. Explicit line-start indentation runs (spaces max 16, tabs max 8)
        if at_line_start && (b == b' ' || b == b'\t') {
            if b == b' ' {
                let mut end = i;
                while end < n && bytes[end] == b' ' && end - i < 16 {
                    end += 1;
                }
                out.push(PreTokenSpan {
                    bytes: &bytes[i..end],
                    category: PreTokenCategory::IndentSpace,
                    byte_start: i,
                    byte_end: end,
                });
                i = end;
            } else {
                let mut end = i;
                while end < n && bytes[end] == b'\t' && end - i < 8 {
                    end += 1;
                }
                out.push(PreTokenSpan {
                    bytes: &bytes[i..end],
                    category: PreTokenCategory::IndentTab,
                    byte_start: i,
                    byte_end: end,
                });
                i = end;
            }
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 3. Atomic English contractions (ASCII ' and curly U+2019 ’)
        if let Some(clen) = match_contraction(bytes, i) {
            out.push(PreTokenSpan {
                bytes: &bytes[i..i + clen],
                category: PreTokenCategory::Contraction,
                byte_start: i,
                byte_end: i + clen,
            });
            i += clen;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 3b. Standalone curly apostrophe U+2019 (E2 80 99)
        if i + 2 < n && bytes[i] == 0xE2 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x99 {
            out.push(PreTokenSpan {
                bytes: &bytes[i..i + 3],
                category: PreTokenCategory::Punct,
                byte_start: i,
                byte_end: i + 3,
            });
            i += 3;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 4. LaTeX commands (\frac, \sum, etc.)
        if b == b'\\' && i + 1 < n && is_ascii_letter(bytes[i + 1]) {
            let mut end = i + 2;
            while end < n && is_ascii_letter(bytes[end]) {
                end += 1;
            }
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Latex,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 5. Numbers (RTL-3 integer, LTR-3 fractional, or single-digit)
        if is_ascii_digit(b) {
            let mut end = i + 1;
            while end < n && is_ascii_digit(bytes[end]) {
                end += 1;
            }
            emit_number_spans(bytes, i, end, mode, prev_was_dot_after_digit, &mut out);
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 6. Optional single leading space + ASCII word
        if b == b' ' && i + 1 < n && is_ascii_letter(bytes[i + 1]) {
            let mut end = i + 2;
            while end < n && is_ascii_letter(bytes[end]) {
                end += 1;
            }
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Word,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        if is_ascii_letter(b) {
            let mut end = i + 1;
            while end < n && is_ascii_letter(bytes[end]) {
                end += 1;
            }
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Word,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 7. Mid-line space/tab runs
        if b == b' ' || b == b'\t' {
            let max_run = if b == b' ' { 16 } else { 8 };
            let mut end = i + 1;
            while end < n && bytes[end] == b && end - i < max_run {
                end += 1;
            }
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Space,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 8. Multi-character operators
        let op_len = match_multi_operator(bytes, i);
        if op_len > 0 {
            out.push(PreTokenSpan {
                bytes: &bytes[i..i + op_len],
                category: PreTokenCategory::Operator,
                byte_start: i,
                byte_end: i + op_len,
            });
            i += op_len;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 9. Decimal point detection for LTR-3 fractional digits
        if b == b'.' {
            let prev_is_digit = i > 0 && is_ascii_digit(bytes[i - 1]);
            out.push(PreTokenSpan {
                bytes: &bytes[i..i + 1],
                category: PreTokenCategory::Punct,
                byte_start: i,
                byte_end: i + 1,
            });
            i += 1;
            at_line_start = false;
            prev_was_dot_after_digit = prev_is_digit;
            continue;
        }

        // 10. Non-ASCII UTF-8 spans (non-destructive, zero NFKC folding, stops before U+2019)
        if b >= 0x80 {
            let mut end = i;
            let mut cp_count = 0usize;
            while end < n && bytes[end] >= 0x80 && cp_count < 8 {
                if end + 2 < n && bytes[end] == 0xE2 && bytes[end + 1] == 0x80 && bytes[end + 2] == 0x99 {
                    break;
                }
                let ch_len = input[end..].chars().next().map_or(1, char::len_utf8);
                end += ch_len;
                cp_count += 1;
            }
            if end == i {
                end += 1;
            }
            out.push(PreTokenSpan {
                bytes: &bytes[i..end],
                category: PreTokenCategory::Unicode,
                byte_start: i,
                byte_end: end,
            });
            i = end;
            at_line_start = false;
            prev_was_dot_after_digit = false;
            continue;
        }

        // 11. Single ASCII punctuation fallback
        out.push(PreTokenSpan {
            bytes: &bytes[i..i + 1],
            category: PreTokenCategory::Punct,
            byte_start: i,
            byte_end: i + 1,
        });
        i += 1;
        at_line_start = false;
        prev_was_dot_after_digit = false;
    }

    out
}
