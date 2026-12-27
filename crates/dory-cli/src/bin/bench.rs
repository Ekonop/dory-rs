//! dory-bench: measure prefill and decode throughput (tok/s) of the real model.
//!
//! Usage:
//!   dory-bench --model-dir /path/to/model --prompt "Hello" --loops 1 --tokens 4
//!   dory-bench --model-dir /path/to/model --prompt "Hello" --loops 1 --tokens 4 --gpu-program
//!   dory-bench --model-dir /path/to/model --prompt "Hello" --loops 1 --tokens 4 --gpu-program --int4
//!
//! `--gpu-program` (requires the `gpu` feature) runs the decode forward pass
//! on the GPU as one recorded command encoder per token (device-resident
//! activations, KV cache and GDP state; only the hidden vector is read back,
//! `lm_head` stays on the CPU for BF16 or runs on GPU in INT4 when it fits
//! device binding limits) instead of the per-linear GPU dispatch.
//! `--int4` quantizes large linear weights to symmetric per-group INT4 at load
//! time (default group size 128; override with `--group-size`).

use std::sync::Arc;
use std::time::Instant;

use dory_core::Dory2Runner;
use dory_loader::{load_model_with_options, load_tokenizer, LoadOptions};

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn peak_rss_gib() -> f64 {
    // VmHWM: peak resident set size (kB) from /proc
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse()
                    .unwrap_or(0.0);
                return kb / 1024.0 / 1024.0;
            }
        }
    }
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = arg_value(&args, "--model-dir").expect("--model-dir required");
    let prompt = arg_value(&args, "--prompt").unwrap_or_else(|| "Hello".to_string());
    let loops: usize = arg_value(&args, "--loops")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let tokens: usize = arg_value(&args, "--tokens")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let max_seq: usize = arg_value(&args, "--max-seq")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8192);
    let use_gpu_program = args.iter().any(|a| a == "--gpu-program");
    let use_int4 = args.iter().any(|a| a == "--int4");
    let group_size: usize = arg_value(&args, "--group-size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(dory_core::DEFAULT_INT4_GROUP_SIZE);

    let load_opts = LoadOptions {
        int4: use_int4,
        group_size,
        ..LoadOptions::default()
    };
    eprintln!(
        "loading model from {model_dir} (mode={}) ...",
        if use_int4 {
            format!("int4 g={group_size}")
        } else {
            "bf16".to_string()
        }
    );
    let load_start = Instant::now();
    let model = Arc::new(
        load_model_with_options(std::path::Path::new(&model_dir), &load_opts).expect("load model"),
    );
    let tokenizer =
        load_tokenizer(std::path::Path::new(&model_dir).join("tokenizer.json").as_path())
            .expect("load tokenizer");
    eprintln!("model loaded in {:.1}s", load_start.elapsed().as_secs_f64());

    let encoding = tokenizer.encode(prompt.as_str(), true).expect("encode");
    let ids: Vec<u32> = encoding.get_ids().to_vec();
    eprintln!("prompt: {} tokens", ids.len());

    let mut runner = Dory2Runner::new_shared(model.clone(), max_seq).expect("runner");
    runner.reset();

    let prefill_start = Instant::now();
    runner.prefill(&ids, loops).expect("prefill");
    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    eprintln!(
        "prefill ({} tokens, k={loops}): {prefill_secs:.2}s = {:.2} tok/s",
        ids.len(),
        ids.len() as f64 / prefill_secs
    );

    #[cfg(feature = "gpu")]
    let mut gpu_program = if use_gpu_program {
        use dory_core::gpu_program::GpuProgram;
        let mut p = GpuProgram::new(model.clone(), max_seq).expect("gpu program init");
        p.attach_arena(&runner.arena).expect("attach arena");
        eprintln!("gpu program active (single-encoder decode)");
        Some(p)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    if use_gpu_program {
        eprintln!("warning: --gpu-program requires the `gpu` feature; ignoring");
    }

    // greedy decode; one warmup token outside the measurement. The warmup
    // token is sampled from the *prefill* logits (CPU runner), then decoded
    // through whichever path is active. The program path's warmup also runs
    // `logits_last`/`sample_next` so every per-token code path (including
    // the CPU lm_head) is exercised before the timed region.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let warm = {
        runner.logits_last().expect("logits");
        let t = runner.sample_next(0.0, &mut rng).expect("sample");
        #[cfg(feature = "gpu")]
        if let Some(p) = &mut gpu_program {
            p.logits_last().expect("logits warmup");
            p.sample_next(0.0, &mut rng).expect("sample warmup");
            p.decode_next(t, loops).expect("decode");
        } else {
            runner.decode_next(t, loops).expect("decode");
        }
        #[cfg(not(feature = "gpu"))]
        runner.decode_next(t, loops).expect("decode");
        t
    };

    let decode_start = Instant::now();
    let mut generated = vec![warm];
    for _ in 0..tokens {
        let tok = {
            #[cfg(feature = "gpu")]
            if let Some(p) = &mut gpu_program {
                p.logits_last().expect("logits");
                let t = p.sample_next(0.0, &mut rng).expect("sample");
                p.decode_next(t, loops).expect("decode");
                t
            } else {
                runner.logits_last().expect("logits");
                let t = runner.sample_next(0.0, &mut rng).expect("sample");
                runner.decode_next(t, loops).expect("decode");
                t
            }
            #[cfg(not(feature = "gpu"))]
            {
                runner.logits_last().expect("logits");
                let t = runner.sample_next(0.0, &mut rng).expect("sample");
                runner.decode_next(t, loops).expect("decode");
                t
            }
        };
        generated.push(tok);
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let measured = tokens as f64;
    eprintln!(
        "decode: {measured} tokens in {decode_secs:.2}s = {:.3} tok/s ({:.0} ms/token)",
        measured / decode_secs,
        decode_secs / measured * 1000.0
    );

    let text = tokenizer
        .decode(&generated, true)
        .unwrap_or_else(|_| "<decode error>".to_string());
    println!("generated: {text}");
    println!(
        "peak RSS: {:.2} GiB (weights + cache + workspace)",
        peak_rss_gib()
    );
}
