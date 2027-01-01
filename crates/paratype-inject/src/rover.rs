//! Word-level ROVER alignment across multiple ASR hypotheses.
//!
//! Aligns secondary hypotheses onto hypothesis 0 with Levenshtein DP, locks
//! unanimous/majority consensus slots, and emits `[opt1 | opt2]` only where
//! hypotheses genuinely disagree.

use std::collections::{HashMap, HashSet};

/// Result of aligning 2+ ASR hypotheses word-by-word against hypothesis 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoverAlignment {
    /// Slot-wise majority vote (primary breaks ties).
    pub majority_text: String,
    /// Locked consensus words plus `[opt1 | opt2]` only on disagreements.
    pub puzzle_text: String,
    /// Number of slots with two or more distinct normalized options.
    pub disagreements: usize,
}

fn token_key(token: &str) -> String {
    token
        .trim_matches(|c: char| {
            matches!(
                c,
                '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
            )
        })
        .to_lowercase()
}

fn align_to_primary<'a>(primary: &[&'a str], other: &[&'a str]) -> Vec<Option<&'a str>> {
    let n = primary.len();
    let m = other.len();
    if n == 0 {
        return Vec::new();
    }
    if m == 0 {
        return vec![None; n];
    }

    let pk: Vec<String> = primary.iter().map(|w| token_key(w)).collect();
    let ok: Vec<String> = other.iter().map(|w| token_key(w)).collect();

    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in dp.iter_mut().enumerate().take(n + 1).skip(1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(m + 1).skip(1) {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(pk[i - 1] != ok[j - 1]);
            dp[i][j] = (dp[i - 1][j - 1] + cost)
                .min(dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1);
        }
    }

    let mut aligned = vec![None; n];
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let cost = usize::from(pk[i - 1] != ok[j - 1]);
            if dp[i][j] == dp[i - 1][j - 1] + cost {
                aligned[i - 1] = Some(other[j - 1]);
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            aligned[i - 1] = None;
            i -= 1;
        } else {
            j -= 1;
        }
    }
    aligned
}

/// Aligns 2+ ASR hypotheses word-by-word against hypothesis 0.
pub fn align_hypotheses(hypotheses: &[&str]) -> RoverAlignment {
    let clean: Vec<&str> = hypotheses
        .iter()
        .map(|h| h.trim())
        .filter(|h| !h.is_empty())
        .collect();
    if clean.is_empty() {
        return RoverAlignment {
            majority_text: String::new(),
            puzzle_text: String::new(),
            disagreements: 0,
        };
    }
    if clean.len() == 1 {
        let only = clean[0].to_string();
        return RoverAlignment {
            majority_text: only.clone(),
            puzzle_text: only,
            disagreements: 0,
        };
    }

    let primary: Vec<&str> = clean[0].split_whitespace().collect();
    let aligned_others: Vec<Vec<Option<&str>>> = clean[1..]
        .iter()
        .map(|h| {
            let other: Vec<&str> = h.split_whitespace().collect();
            align_to_primary(&primary, &other)
        })
        .collect();

    let mut majority_words: Vec<&str> = Vec::with_capacity(primary.len());
    let mut puzzle_words: Vec<String> = Vec::with_capacity(primary.len());
    let mut disagreements = 0usize;

    for (idx, &p_tok) in primary.iter().enumerate() {
        let mut votes: Vec<&str> = vec![p_tok];
        for ao in &aligned_others {
            if let Some(tok) = ao[idx] {
                votes.push(tok);
            }
        }

        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for v in &votes {
            let k = token_key(v);
            if k.is_empty() {
                continue;
            }
            let entry = counts.entry(k.clone()).or_insert(0);
            if *entry == 0 {
                order.push(k);
            }
            *entry += 1;
        }

        if counts.is_empty() {
            majority_words.push(p_tok);
            puzzle_words.push(p_tok.to_string());
            continue;
        }

        // First-seen key wins ties (matching Python Counter.most_common(1), so primary breaks ties).
        let mut top_key = order[0].as_str();
        let mut top_count = counts[top_key];
        for key in &order[1..] {
            let c = counts[key.as_str()];
            if c > top_count {
                top_key = key.as_str();
                top_count = c;
            }
        }

        let winner = if top_count >= 2 {
            votes
                .iter()
                .copied()
                .find(|v| token_key(v) == top_key)
                .unwrap_or(p_tok)
        } else {
            p_tok
        };
        majority_words.push(winner);

        let mut unique_opts: Vec<&str> = Vec::new();
        let mut seen_keys: HashSet<String> = HashSet::new();
        for v in &votes {
            let k = token_key(v);
            if !k.is_empty() && seen_keys.insert(k) {
                unique_opts.push(v);
            }
        }

        if unique_opts.len() <= 1 {
            puzzle_words.push(winner.to_string());
        } else {
            disagreements += 1;
            puzzle_words.push(format!("[{}]", unique_opts.join(" | ")));
        }
    }

    RoverAlignment {
        majority_text: majority_words.join(" "),
        puzzle_text: puzzle_words.join(" "),
        disagreements,
    }
}

/// Safety fallback: collapses any stray `[opt1 | opt2]` ROVER markup left by an
/// LLM into its trimmed first option, leaving normal brackets without `|` intact.
pub fn strip_unresolved_brackets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find(']') {
            let inner = &after_open[..close];
            if inner.contains('|') && !inner.contains('[') {
                let first = inner.split('|').next().unwrap_or("").trim();
                out.push_str(first);
                rest = &after_open[close + 1..];
                continue;
            }
            if let Some(nested_open) = inner.find('[') {
                out.push('[');
                out.push_str(&after_open[..nested_open]);
                rest = &after_open[nested_open..];
                continue;
            }
            out.push('[');
            out.push_str(inner);
            out.push(']');
            rest = &after_open[close + 1..];
        } else {
            out.push('[');
            out.push_str(after_open);
            rest = "";
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_hypotheses() {
        assert_eq!(
            align_hypotheses(&[]),
            RoverAlignment {
                majority_text: String::new(),
                puzzle_text: String::new(),
                disagreements: 0,
            }
        );
        assert_eq!(
            align_hypotheses(&["  ", ""]),
            RoverAlignment {
                majority_text: String::new(),
                puzzle_text: String::new(),
                disagreements: 0,
            }
        );
        assert_eq!(
            align_hypotheses(&["  hello world  "]),
            RoverAlignment {
                majority_text: "hello world".to_string(),
                puzzle_text: "hello world".to_string(),
                disagreements: 0,
            }
        );
    }

    #[test]
    fn unanimous_agreement_has_zero_disagreements() {
        let aligned = align_hypotheses(&["Meet at four.", "meet at four"]);
        assert_eq!(aligned.majority_text, "Meet at four.");
        assert_eq!(aligned.puzzle_text, "Meet at four.");
        assert_eq!(aligned.disagreements, 0);
    }

    #[test]
    fn two_hypothesis_disagreement_produces_bracketed_puzzle() {
        let aligned = align_hypotheses(&["ship the patch now", "ship the batch now"]);
        assert_eq!(aligned.majority_text, "ship the patch now");
        assert_eq!(aligned.puzzle_text, "ship the [patch | batch] now");
        assert_eq!(aligned.disagreements, 1);
    }

    #[test]
    fn two_of_three_majority_wins_and_keeps_puzzle_options() {
        let aligned = align_hypotheses(&["open the door", "open the floor", "open the floor"]);
        assert_eq!(aligned.majority_text, "open the floor");
        assert_eq!(aligned.puzzle_text, "open the [door | floor]");
        assert_eq!(aligned.disagreements, 1);
    }

    #[test]
    fn three_way_split_keeps_primary_and_lists_all_options() {
        let aligned = align_hypotheses(&["run alpha", "run beta", "run gamma"]);
        assert_eq!(aligned.majority_text, "run alpha");
        assert_eq!(aligned.puzzle_text, "run [alpha | beta | gamma]");
        assert_eq!(aligned.disagreements, 1);
    }

    #[test]
    fn strip_unresolved_brackets_collapses_only_pipe_choices() {
        assert_eq!(
            strip_unresolved_brackets("ship the [foo | bar] and [a | b | c]"),
            "ship the foo and a"
        );
        assert_eq!(
            strip_unresolved_brackets("check arr[0] and [1, 2] and [ x | y ]"),
            "check arr[0] and [1, 2] and x"
        );
    }
}
