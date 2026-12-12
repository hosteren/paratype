use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub struct PhoneticHint {
    pub heard: String,
    pub canonical: String,
    pub score: f32,
}

fn fold_to_upper_ascii(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            'å' | 'Å' | 'ä' | 'Ä' | 'á' | 'Á' | 'à' | 'À' | 'â' | 'Â' | 'ã' | 'Ã' => {
                out.push('A')
            }
            'æ' | 'Æ' | 'é' | 'É' | 'è' | 'È' | 'ê' | 'Ê' | 'ë' | 'Ë' => out.push('E'),
            'ø' | 'Ø' | 'ö' | 'Ö' | 'ó' | 'Ó' | 'ò' | 'Ò' | 'ô' | 'Ô' | 'õ' | 'Õ' => {
                out.push('O')
            }
            'í' | 'Í' | 'ì' | 'Ì' | 'î' | 'Î' | 'ï' | 'Ï' | 'y' | 'Y' => out.push('Y'),
            'ü' | 'Ü' | 'ú' | 'Ú' | 'ù' | 'Ù' | 'û' | 'Û' => out.push('U'),
            'ñ' | 'Ñ' => out.push('N'),
            'ç' | 'Ç' => out.push('S'),
            'ß' => out.push_str("SS"),
            c if c.is_ascii_alphabetic() => out.push(c.to_ascii_uppercase()),
            _ => {}
        }
    }
    out
}

/// Compact Double Metaphone encoder (primary + secondary phonetic keys) with
/// Nordic/European diacritic folding (`Å/Æ/Ø/Ä/Ö`).
pub fn double_metaphone(word: &str) -> (String, String) {
    let s = fold_to_upper_ascii(word);
    if s.is_empty() {
        return (String::new(), String::new());
    }
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut primary = String::with_capacity(8);
    let mut secondary = String::with_capacity(8);

    let at = |idx: isize| -> u8 {
        if idx >= 0 && (idx as usize) < len {
            bytes[idx as usize]
        } else {
            b'\0'
        }
    };
    let is_vowel = |b: u8| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y');
    let starts_with_any = |idx: usize, prefixes: &[&[u8]]| -> bool {
        prefixes
            .iter()
            .any(|p| idx + p.len() <= len && &bytes[idx..idx + p.len()] == *p)
    };

    let mut pos: usize = 0;
    if starts_with_any(0, &[b"GN", b"KN", b"PN", b"WR", b"PS"]) {
        pos += 1;
    }
    if at(0) == b'X' {
        primary.push('S');
        secondary.push('S');
        pos += 1;
    }

    while pos < len && (primary.len() < 8 || secondary.len() < 8) {
        let ch = bytes[pos];
        match ch {
            b'A' | b'E' | b'I' | b'O' | b'U' | b'Y' => {
                if pos == 0 {
                    primary.push('A');
                    secondary.push('A');
                }
                pos += 1;
            }
            b'B' => {
                primary.push('P');
                secondary.push('P');
                pos += if at(pos as isize + 1) == b'B' { 2 } else { 1 };
            }
            b'C' => {
                if starts_with_any(pos, &[b"CHIA", b"CH"]) {
                    primary.push('K');
                    secondary.push('X');
                    pos += 2;
                } else if starts_with_any(pos, &[b"CI", b"CE", b"CY"]) {
                    primary.push('S');
                    secondary.push('S');
                    pos += 1;
                } else if starts_with_any(pos, &[b"CK", b"CQ"]) {
                    primary.push('K');
                    secondary.push('K');
                    pos += 2;
                } else {
                    primary.push('K');
                    secondary.push('K');
                    pos += if at(pos as isize + 1) == b'C' { 2 } else { 1 };
                }
            }
            b'D' => {
                if starts_with_any(pos, &[b"DGE", b"DGI", b"DGY"]) {
                    primary.push('J');
                    secondary.push('J');
                    pos += 2;
                } else {
                    primary.push('T');
                    secondary.push('T');
                    pos += if matches!(at(pos as isize + 1), b'D' | b'T') {
                        2
                    } else {
                        1
                    };
                }
            }
            b'F' => {
                primary.push('F');
                secondary.push('F');
                pos += if at(pos as isize + 1) == b'F' { 2 } else { 1 };
            }
            b'G' => {
                if at(pos as isize + 1) == b'H' {
                    if pos > 0 && !is_vowel(at(pos as isize - 1)) {
                        pos += 2;
                    } else if pos == 0 {
                        primary.push('K');
                        secondary.push('K');
                        pos += 2;
                    } else {
                        pos += 2;
                    }
                } else if at(pos as isize + 1) == b'N' {
                    if pos == 1 && is_vowel(at(0)) {
                        primary.push_str("KN");
                        secondary.push('N');
                    } else {
                        primary.push('N');
                        secondary.push_str("KN");
                    }
                    pos += 2;
                } else if matches!(at(pos as isize + 1), b'E' | b'I' | b'Y') {
                    primary.push('J');
                    secondary.push('K');
                    pos += 1;
                } else {
                    primary.push('K');
                    secondary.push('K');
                    pos += if at(pos as isize + 1) == b'G' { 2 } else { 1 };
                }
            }
            b'H' => {
                if (pos == 0 || is_vowel(at(pos as isize - 1))) && is_vowel(at(pos as isize + 1)) {
                    primary.push('H');
                    secondary.push('H');
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            b'J' => {
                primary.push('J');
                secondary.push('H');
                pos += if at(pos as isize + 1) == b'J' { 2 } else { 1 };
            }
            b'K' => {
                primary.push('K');
                secondary.push('K');
                pos += if at(pos as isize + 1) == b'K' { 2 } else { 1 };
            }
            b'L' => {
                primary.push('L');
                secondary.push('L');
                pos += if at(pos as isize + 1) == b'L' { 2 } else { 1 };
            }
            b'M' => {
                primary.push('M');
                secondary.push('M');
                pos += if at(pos as isize + 1) == b'M' { 2 } else { 1 };
            }
            b'N' => {
                primary.push('N');
                secondary.push('N');
                pos += if at(pos as isize + 1) == b'N' { 2 } else { 1 };
            }
            b'P' => {
                if at(pos as isize + 1) == b'H' {
                    primary.push('F');
                    secondary.push('F');
                    pos += 2;
                } else {
                    primary.push('P');
                    secondary.push('P');
                    pos += if matches!(at(pos as isize + 1), b'P' | b'B') {
                        2
                    } else {
                        1
                    };
                }
            }
            b'Q' => {
                primary.push('K');
                secondary.push('K');
                pos += if at(pos as isize + 1) == b'Q' { 2 } else { 1 };
            }
            b'R' => {
                primary.push('R');
                secondary.push('R');
                pos += if at(pos as isize + 1) == b'R' { 2 } else { 1 };
            }
            b'S' => {
                if starts_with_any(pos, &[b"SH", b"SIO", b"SIA"]) {
                    primary.push('X');
                    secondary.push('X');
                    pos += 2;
                } else if starts_with_any(pos, &[b"SCH"]) {
                    primary.push('X');
                    secondary.push_str("SK");
                    pos += 3;
                } else {
                    primary.push('S');
                    secondary.push('S');
                    pos += if at(pos as isize + 1) == b'S' { 2 } else { 1 };
                }
            }
            b'T' => {
                if starts_with_any(pos, &[b"TH"]) {
                    primary.push('0');
                    secondary.push('T');
                    pos += 2;
                } else if starts_with_any(pos, &[b"TION", b"TIA"]) {
                    primary.push('X');
                    secondary.push('X');
                    pos += 3;
                } else {
                    primary.push('T');
                    secondary.push('T');
                    pos += if matches!(at(pos as isize + 1), b'T' | b'D') {
                        2
                    } else {
                        1
                    };
                }
            }
            b'V' => {
                primary.push('F');
                secondary.push('F');
                pos += if at(pos as isize + 1) == b'V' { 2 } else { 1 };
            }
            b'W' => {
                if starts_with_any(pos, &[b"WR"]) {
                    primary.push('R');
                    secondary.push('R');
                    pos += 2;
                } else if is_vowel(at(pos as isize + 1)) {
                    if pos == 0 {
                        primary.push('A');
                        secondary.push('F');
                    }
                    pos += 1;
                } else if pos == len - 1 && is_vowel(at(pos as isize - 1)) {
                    primary.push(' ');
                    secondary.push('F');
                    pos += 1;
                } else {
                    pos += 1;
                }
            }
            b'X' => {
                primary.push_str("KS");
                secondary.push_str("KS");
                pos += if at(pos as isize + 1) == b'X' { 2 } else { 1 };
            }
            b'Z' => {
                primary.push('S');
                secondary.push('S');
                pos += if at(pos as isize + 1) == b'Z' { 2 } else { 1 };
            }
            _ => {
                pos += 1;
            }
        }
    }

    let clean = |v: String| v.replace(' ', "");
    (clean(primary), clean(secondary))
}

pub fn norm_levenshtein_sim(a: &str, b: &str) -> f32 {
    let ac: Vec<char> = a.chars().flat_map(|c| c.to_lowercase()).collect();
    let bc: Vec<char> = b.chars().flat_map(|c| c.to_lowercase()).collect();
    if ac.is_empty() && bc.is_empty() {
        return 1.0;
    }
    let max_len = ac.len().max(bc.len());
    if max_len == 0 {
        return 1.0;
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[bc.len()] as f32 / max_len as f32)
}

fn extract_word_spans(text: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '-' || ch == '_';
        match (start, is_word) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                let w = text[s..idx].trim_matches(|c| c == '-' || c == '_');
                if !w.is_empty() {
                    spans.push(w);
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        let w = text[s..].trim_matches(|c| c == '-' || c == '_');
        if !w.is_empty() {
            spans.push(w);
        }
    }
    spans
}

fn keys_match(a: &(String, String), b: &(String, String)) -> bool {
    if a.0.is_empty() || b.0.is_empty() {
        return false;
    }
    if a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1 {
        return true;
    }
    a.0.len() >= 4 && b.0.len() >= 4 && (a.0.starts_with(&b.0[..4]) || b.0.starts_with(&a.0[..4]))
}

/// Retrieve top-`max_hints` phonetically or lexically similar personal vocabulary entries
/// matching words/bigrams found across the ASR N-best hypotheses (arXiv:2506.10779 + RECOVER).
pub fn retrieve_phonetic_hints(
    hypotheses: &[&str],
    vocabulary: &[String],
    max_hints: usize,
) -> Vec<PhoneticHint> {
    if hypotheses.is_empty() || vocabulary.is_empty() || max_hints == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<String> = Vec::new();
    let mut seen_cand: HashSet<String> = HashSet::new();
    for hyp in hypotheses {
        let words = extract_word_spans(hyp);
        for w in &words {
            if w.chars().count() >= 3 && seen_cand.insert(w.to_string()) {
                candidates.push((*w).to_string());
            }
        }
        for pair in words.windows(2) {
            let joined = format!("{} {}", pair[0], pair[1]);
            if seen_cand.insert(joined.clone()) {
                candidates.push(joined);
            }
            let fused = format!("{}{}", pair[0], pair[1]);
            if seen_cand.insert(fused.clone()) {
                candidates.push(fused);
            }
        }
    }

    let cand_keys: Vec<(String, String)> = candidates.iter().map(|c| double_metaphone(c)).collect();
    let mut hits: Vec<PhoneticHint> = Vec::new();

    for raw_vocab in vocabulary {
        let canonical = raw_vocab.trim();
        if canonical.chars().count() < 2 {
            continue;
        }
        let v_key = double_metaphone(canonical);
        let v_lower = canonical.to_lowercase();
        let mut best_score = 0.0f32;
        let mut best_heard = String::new();

        for (cand, c_key) in candidates.iter().zip(cand_keys.iter()) {
            let exact_ci = cand.to_lowercase() == v_lower;
            if exact_ci {
                let score = if cand == canonical { 0.72 } else { 0.96 };
                if score > best_score {
                    best_score = score;
                    best_heard = cand.clone();
                }
                continue;
            }

            let sim = norm_levenshtein_sim(cand, canonical);
            let phonetic = keys_match(c_key, &v_key);
            let score = if phonetic && sim >= 0.42 {
                0.55 + 0.40 * sim
            } else if sim >= 0.68 {
                0.50 + 0.35 * sim
            } else {
                0.0
            };

            if score > best_score {
                best_score = score;
                best_heard = cand.clone();
            }
        }

        // Also match distinctive words of multi-word vocabulary items (e.g. "Mr. Ballen" -> "Ballen")
        if best_score < 0.70 && canonical.contains(' ') {
            for sub in extract_word_spans(canonical) {
                if sub.chars().count() < 4 {
                    continue;
                }
                let sub_key = double_metaphone(sub);
                for (cand, c_key) in candidates.iter().zip(cand_keys.iter()) {
                    if cand.contains(' ') {
                        continue;
                    }
                    let sim = norm_levenshtein_sim(cand, sub);
                    let phonetic = keys_match(c_key, &sub_key);
                    let score = if phonetic && sim >= 0.45 {
                        0.52 + 0.38 * sim
                    } else if sim >= 0.72 {
                        0.48 + 0.35 * sim
                    } else {
                        0.0
                    };
                    if score > best_score {
                        best_score = score;
                        best_heard = cand.clone();
                    }
                }
            }
        }

        if best_score >= 0.62 && !best_heard.is_empty() {
            hits.push(PhoneticHint {
                heard: best_heard,
                canonical: canonical.to_string(),
                score: best_score,
            });
        }
    }

    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(max_hints);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_metaphone_matches_bowlin_and_ballen() {
        let a = double_metaphone("Bowlin");
        let b = double_metaphone("Ballen");
        assert!(keys_match(&a, &b), "expected {a:?} to match {b:?}");
    }

    #[test]
    fn retrieves_ballen_and_linkin_park_without_false_positives() {
        let vocab = vec![
            "Ballen".to_string(),
            "Linkin Park".to_string(),
            "Paratype".to_string(),
            "Trolle".to_string(),
        ];

        let ballen = retrieve_phonetic_hints(&["Mister Bowlin"], &vocab, 5);
        assert!(ballen
            .iter()
            .any(|h| h.canonical == "Ballen" && h.heard == "Bowlin"));
        assert!(!ballen.iter().any(|h| h.canonical == "Trolle"));

        let unrelated = retrieve_phonetic_hints(&["I need to buy milk and bread"], &vocab, 5);
        assert!(unrelated.is_empty(), "got unexpected hints: {unrelated:?}");
    }

    #[test]
    fn nordic_vowels_fold_cleanly() {
        let hints =
            retrieve_phonetic_hints(&["vi kollar pa paratipe"], &["Paratype".to_string()], 5);
        assert!(hints.iter().any(|h| h.canonical == "Paratype"));
    }
}
