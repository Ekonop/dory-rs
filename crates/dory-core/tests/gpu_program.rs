//! End-to-end parity: the GPU program (one recorded command encoder per
//! token, device-resident activations/KV/GDP state, only the hidden vector
//! read back) vs the CPU runner, on the tiny random fixture model, for every
//! loop count k = 1..=4.
//!
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-core --features gpu --test gpu_program -- --nocapture

#![cfg(feature = "gpu")]

use std::sync::Arc;

use dory_core::gpu_program::GpuProgram;
use dory_core::model::tests::tiny_test_model;
use dory_core::{Dory2Model, Dory2Runner};

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn gpu_program_decode_matches_cpu_k1_to_k4() {
    let (cfg, map) = tiny_test_model();
    let model = Arc::new(Dory2Model::from_weight_map(cfg, &mut map.clone()).unwrap());

    // skip cleanly when no GPU adapter is available
    let mut program = match GpuProgram::new(model.clone(), 128) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("skipping GPU program test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", dory_core::gpu::context().map(|c| c.adapter_name.clone()).unwrap_or_default());

    let ids: Vec<u32> = vec![1, 5, 7, 11, 13, 17];
    let prefix = &ids[..3];
    let decode_ids = &ids[3..];

    for k in 1..=4usize {
        // CPU reference: prefill + incremental decode
        let mut cpu = Dory2Runner::new_shared(model.clone(), 128).unwrap();
        cpu.prefill(prefix, k).unwrap();

        // GPU side: a separate CPU runner produces the prefill state which is
        // uploaded into the program's device buffers
        let mut pre = Dory2Runner::new_shared(model.clone(), 128).unwrap();
        pre.prefill(prefix, k).unwrap();
        program.attach_arena(&pre.arena).unwrap();
        assert_eq!(program.sequence_len(), prefix.len());

        for &tok in decode_ids {
            cpu.decode_next(tok, k).unwrap();
            let cpu_logits = cpu.logits_last().unwrap().to_vec();

            program.decode_next(tok, k).unwrap();
            let gpu_logits = program.logits_last().unwrap().to_vec();

            let cos = cosine(&cpu_logits, &gpu_logits);
            let md = max_abs_diff(&cpu_logits, &gpu_logits);
            println!("k={k} tok={tok}: cosine={cos:.10} max_abs_diff={md:.3e}");
            assert!(
                cos > 0.999,
                "logits cosine {cos} below 0.999 (k={k}, tok={tok})"
            );
        }
        // also compare the final hidden vector directly
        let cpu_hidden = cpu.hidden().to_vec();
        let gpu_hidden = program.hidden().to_vec();
        let md = max_abs_diff(&cpu_hidden, &gpu_hidden);
        println!("k={k}: final hidden max_abs_diff={md:.3e}");
        assert!(md < 1e-2, "hidden max abs diff {md} too large (k={k})");
    }
}

#[test]
fn gpu_program_int4_decode_matches_cpu_k1_to_k4() {
    let (cfg, mut map) = tiny_test_model();
    // Quantize all eligible 2D linear matrices (skip embed_tokens and 1D/conv)
    for (name, w) in map.iter_mut() {
        let eligible = name != "model.embed_tokens.weight"
            && !name.ends_with(".conv1d.weight")
            && w.cols() >= 8;
        if eligible {
            *w = w.quantize_int4(16).unwrap();
        }
    }
    let model = Arc::new(Dory2Model::from_weight_map(cfg, &mut map).unwrap());

    let mut program = match GpuProgram::new(model.clone(), 128) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("skipping GPU program INT4 test, no adapter: {e}");
            return;
        }
    };

    let ids: Vec<u32> = vec![1, 5, 7, 11, 13, 17];
    let prefix = &ids[..3];
    let decode_ids = &ids[3..];

    for k in 1..=4usize {
        let mut cpu = Dory2Runner::new_shared(model.clone(), 128).unwrap();
        cpu.prefill(prefix, k).unwrap();

        let mut pre = Dory2Runner::new_shared(model.clone(), 128).unwrap();
        pre.prefill(prefix, k).unwrap();
        program.attach_arena(&pre.arena).unwrap();

        for &tok in decode_ids {
            cpu.decode_next(tok, k).unwrap();
            let cpu_logits = cpu.logits_last().unwrap().to_vec();

            program.decode_next(tok, k).unwrap();
            let gpu_logits = program.logits_last().unwrap().to_vec();

            let cos = cosine(&cpu_logits, &gpu_logits);
            let md = max_abs_diff(&cpu_logits, &gpu_logits);
            println!("INT4 k={k} tok={tok}: cosine={cos:.10} max_abs_diff={md:.3e}");
            assert!(
                cos > 0.9999,
                "INT4 logits cosine {cos} below 0.9999 (k={k}, tok={tok})"
            );
        }
        let md = max_abs_diff(cpu.hidden(), program.hidden());
        println!("INT4 k={k}: final hidden max_abs_diff={md:.3e}");
        assert!(md < 1e-4, "INT4 hidden max abs diff {md} too large (k={k})");
    }
}
