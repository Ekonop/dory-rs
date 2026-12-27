//! Text generation drivers (plain autoregressive and self-speculative).

use dory_core::Dory2Runner;
use dory_speculative::LoopDraftEngine;
use tokenizers::Tokenizer;

use crate::model::CliError;

/// Generated output: new token ids plus their decoded text.
pub struct GenOutcome {
    pub tokens: Vec<u32>,
    pub text: String,
}

fn decode_tokens(tokenizer: &Tokenizer, tokens: &[u32]) -> Result<String, CliError> {
    tokenizer
        .decode(tokens, true)
        .map_err(|e| CliError::Message(format!("tokenizer decode failed: {e}")))
}

/// Plain autoregressive generation at a fixed loop count.
pub fn generate_greedy(
    main: &mut Dory2Runner,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    loops: usize,
    max_tokens: usize,
    temperature: f32,
) -> Result<GenOutcome, CliError> {
    main.reset();
    main.prefill(prompt_ids, loops)?;
    let eos = main.model.config.eos_token_id;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut new_tokens = Vec::new();
    for _ in 0..max_tokens {
        main.logits_last()?;
        let tok = main.sample_next(temperature, &mut rng)?;
        if tok == eos {
            break;
        }
        main.decode_next(tok, loops)?;
        new_tokens.push(tok);
    }
    let text = decode_tokens(tokenizer, &new_tokens)?;
    Ok(GenOutcome {
        tokens: new_tokens,
        text,
    })
}

/// Self-speculative generation: k=1 draft, k=verify_loops parallel verify.
pub fn generate_speculative(
    main: &mut Dory2Runner,
    scratch: &mut Dory2Runner,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    verify_loops: usize,
    gamma: usize,
    max_tokens: usize,
) -> Result<GenOutcome, CliError> {
    let mut engine = LoopDraftEngine::new(gamma, verify_loops, prompt_ids, 0xD07)
        .map_err(|e| CliError::Message(e.to_string()))?;
    engine
        .initialize(main, scratch)
        .map_err(|e| CliError::Message(e.to_string()))?;
    let eos = main.model.config.eos_token_id;
    let mut new_tokens = Vec::new();
    let mut steps = 0usize;
    let mut stalled = 0usize;
    let step_cap = max_tokens * 8 + 16;
    while new_tokens.len() < max_tokens && steps < step_cap {
        steps += 1;
        let result = engine
            .step(main, scratch)
            .map_err(|e| CliError::Message(e.to_string()))?;
        if result.tokens_produced() == 0 {
            stalled += 1;
            if stalled > 8 {
                break;
            }
            continue;
        }
        stalled = 0;
        for &tok in result.accepted.iter().chain(result.bonus.iter()) {
            if tok == eos || new_tokens.len() >= max_tokens {
                break;
            }
            new_tokens.push(tok);
        }
        if result.bonus == Some(eos) || result.accepted.contains(&eos) {
            break;
        }
    }
    let text = decode_tokens(tokenizer, &new_tokens)?;
    Ok(GenOutcome {
        tokens: new_tokens,
        text,
    })
}

/// Format chat messages into the model's chat template style
/// (`<|im_start|>{role}\n{content}<|im_end|>` + assistant generation prompt).
pub fn format_chat_prompt(messages: &[(String, String)]) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}
