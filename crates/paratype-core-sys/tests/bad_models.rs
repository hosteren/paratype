//! Hostile model headers must come back as errors, not crash the process.
//! Files are tiny hand-built GGUFs; the first one is valid, so every rejection
//! below is for the one thing it changes.

use std::path::PathBuf;

use paratype_core_sys::FlowEngine;

#[derive(Clone)]
enum V {
    U32(u32),
    Str(&'static str),
    Strs(Vec<&'static str>),
    I32s(Vec<i32>),
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn gguf(changes: &[(&'static str, V)]) -> Vec<u8> {
    let arch = match changes.iter().find(|c| c.0 == "general.architecture") {
        Some((_, V::Str(a))) => *a,
        _ => "llama",
    };
    let mut kv: Vec<(String, V)> = vec![
        ("general.architecture".into(), V::Str(arch)),
        (
            "tokenizer.ggml.tokens".into(),
            V::Strs(vec!["<|im_start|>", "<|im_end|>"]),
        ),
        (format!("{arch}.block_count"), V::U32(1)),
        (format!("{arch}.embedding_length"), V::U32(4)),
        (format!("{arch}.feed_forward_length"), V::U32(4)),
        (format!("{arch}.attention.head_count"), V::U32(1)),
    ];
    for (key, value) in changes {
        kv.retain(|(k, _)| k != key);
        kv.push(((*key).to_string(), value.clone()));
    }

    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![4, 2]),
        ("output_norm.weight".into(), vec![4]),
        ("blk.0.attn_norm.weight".into(), vec![4]),
        ("blk.0.ffn_norm.weight".into(), vec![4]),
    ];
    for name in [
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
    ] {
        tensors.push((format!("blk.0.{name}.weight"), vec![4, 4]));
    }

    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kv.len() as u64).to_le_bytes());
    for (key, value) in kv {
        put_str(&mut out, &key);
        match value {
            V::U32(n) => {
                out.extend(4u32.to_le_bytes());
                out.extend(n.to_le_bytes());
            }
            V::Str(s) => {
                out.extend(8u32.to_le_bytes());
                put_str(&mut out, s);
            }
            V::Strs(list) => {
                out.extend(9u32.to_le_bytes());
                out.extend(8u32.to_le_bytes());
                out.extend((list.len() as u64).to_le_bytes());
                list.iter().for_each(|s| put_str(&mut out, s));
            }
            V::I32s(list) => {
                out.extend(9u32.to_le_bytes());
                out.extend(5u32.to_le_bytes());
                out.extend((list.len() as u64).to_le_bytes());
                list.iter().for_each(|n| out.extend(n.to_le_bytes()));
            }
        }
    }
    let mut offset = 0u64;
    for (name, dims) in &tensors {
        put_str(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(0u32.to_le_bytes()); // f32
        out.extend(offset.to_le_bytes());
        offset += (dims.iter().product::<u64>() * 4).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out.resize(out.len() + offset as usize, 0);
    out
}

fn open(name: &str, bytes: &[u8]) -> Result<(), String> {
    // Every test sets the same value before loading.
    std::env::set_var("BONSAI_DEVICE", "cpu");
    let path: PathBuf =
        std::env::temp_dir().join(format!("paratype-{name}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let result = FlowEngine::open(path.to_str().unwrap());
    std::fs::remove_file(path).unwrap();
    result.map(drop).map_err(|e| e.to_string())
}

fn rejected(name: &str, changes: &[(&'static str, V)]) {
    assert!(open(name, &gguf(changes)).is_err(), "{name} was accepted");
}

#[test]
fn the_unchanged_fixture_loads() {
    open("valid", &gguf(&[])).unwrap();
}

#[test]
fn zero_attention_interval() {
    rejected(
        "interval",
        &[
            ("general.architecture", V::Str("qwen35")),
            ("qwen35.full_attention_interval", V::U32(0)),
        ],
    );
}

#[test]
fn token_id_of_the_wrong_type() {
    rejected("bos", &[("tokenizer.ggml.bos_token_id", V::Str("1"))]);
}

#[test]
fn tokens_that_are_not_a_list() {
    rejected("tokens", &[("tokenizer.ggml.tokens", V::U32(2))]);
}

#[test]
fn negative_sign_width() {
    rejected(
        "signs",
        &[
            ("prism.hadamard.sign_values", V::I32s(vec![1])),
            ("prism.hadamard.sign_widths", V::I32s(vec![-1])),
        ],
    );
}

#[test]
fn zero_transform_block() {
    rejected(
        "block",
        &[
            ("prism.hadamard.sign_values", V::I32s(vec![1; 4])),
            ("prism.hadamard.sign_widths", V::I32s(vec![4])),
            ("prism.hadamard.block_size", V::U32(0)),
        ],
    );
}

#[test]
fn embedding_width_that_disagrees_with_the_weights() {
    rejected("width", &[("llama.embedding_length", V::U32(8))]);
}

#[test]
fn more_tokens_than_output_rows() {
    rejected(
        "vocab",
        &[(
            "tokenizer.ggml.tokens",
            V::Strs(vec!["<|im_start|>", "<|im_end|>", "c"]),
        )],
    );
}

#[test]
fn absurd_layer_count() {
    rejected("layers", &[("llama.block_count", V::U32(u32::MAX))]);
}
