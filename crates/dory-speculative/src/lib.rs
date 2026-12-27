//! # dory-speculative
//!
//! Self-speculative loop draft/verify engine for Dory2.0.
//!
//! One step works like this (matching the requested scheme):
//!
//! 1. **Draft**: autoregressively generate `γ` candidate tokens on the main
//!    runner with `k = 1` loop. The arena snapshot taken beforehand gives an
//!    **O(1) rollback** (KV length truncation + GDP buffer swap).
//! 2. **Verify**: a scratch runner (sharing the same weights via `Arc`)
//!    prefills the whole sequence *including* the `γ` drafts in a single
//!    parallel pass at the target loop count `k_verify` (default 4), producing
//!    logits for all `γ + 1` positions at once.
//! 3. **Accept**: draft tokens are accepted while the verify argmax matches the
//!    draft argmax; the first mismatch stops acceptance. If all `γ` are
//!    accepted, a bonus token is taken from the last verify position.
//! 4. **Reconcile**: if nothing was accepted, the main runner is restored with
//!    the O(1) arena rollback. Otherwise the main runner is rebuilt with an
//!    exact prefill at `k_verify`, preserving the invariant that the main
//!    runner always holds an exact, full-sequence state at the target loop
//!    count (cached decode at `k > 1` is the documented last-loop
//!    approximation, so we do not propagate it into the main state).
//!
//! Note: verification quality depends on the draft/verify loop-count mismatch;
//! with `k_verify = 1` draft and verify coincide and every draft is accepted.

use dory_core::{Dory2Runner, CoreError};
use thiserror::Error;

/// Errors produced by the speculative engine.
#[derive(Debug, Error)]
pub enum SpeculativeError {
    #[error(transparent)]
    Core(#[from] CoreError),
    #[error("invalid speculative config: {0}")]
    InvalidConfig(String),
    #[error("runner state mismatch: main len {main_len}, engine sequence len {seq_len}")]
    StateMismatch { main_len: usize, seq_len: usize },
    #[error(transparent)]
    Arena(#[from] dory_arena::ArenaError),
}

/// Result of one speculative step.
#[derive(Debug, Clone)]
pub struct SpeculativeResult {
    /// draft tokens accepted by verification, in order
    pub accepted: Vec<u32>,
    /// bonus token when every draft token was accepted
    pub bonus: Option<u32>,
    /// number of draft tokens proposed
    pub drafted: usize,
}

impl SpeculativeResult {
    /// number of new tokens appended to the sequence
    pub fn tokens_produced(&self) -> usize {
        self.accepted.len() + usize::from(self.bonus.is_some())
    }
}

/// Self-speculative loop draft/verify engine.
pub struct LoopDraftEngine {
    gamma: usize,
    verify_loops: usize,
    sequence: Vec<u32>,
    rng: u64,
}

impl LoopDraftEngine {
    /// `gamma`: draft tokens per step (>= 1); `verify_loops`: target loop
    /// count for verification (1..=4); `prompt`: initial token ids;
    /// `seed`: RNG seed for sampling (greedy argmax is used for draft/verify
    /// decisions, so the seed only matters for future sampling extensions).
    pub fn new(gamma: usize, verify_loops: usize, prompt: &[u32], seed: u64) -> Result<Self, SpeculativeError> {
        if gamma == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "gamma must be >= 1".into(),
            ));
        }
        if !(1..=4).contains(&verify_loops) {
            return Err(SpeculativeError::InvalidConfig(
                "verify_loops must be in 1..=4".into(),
            ));
        }
        if prompt.is_empty() {
            return Err(SpeculativeError::InvalidConfig(
                "prompt must be non-empty".into(),
            ));
        }
        Ok(Self {
            gamma,
            verify_loops,
            sequence: prompt.to_vec(),
            rng: seed.max(1),
        })
    }

    /// full token sequence (prompt + generated tokens)
    pub fn sequence(&self) -> &[u32] {
        &self.sequence
    }

    /// target loop count of the main runner
    pub fn verify_loops(&self) -> usize {
        self.verify_loops
    }

    /// Prefill the main runner with the engine sequence at `verify_loops` and
    /// reset the scratch runner. Call once before the first [`LoopDraftEngine::step`].
    pub fn initialize(
        &self,
        main: &mut Dory2Runner,
        scratch: &mut Dory2Runner,
    ) -> Result<(), SpeculativeError> {
        main.reset();
        main.prefill(&self.sequence, self.verify_loops)?;
        scratch.reset();
        Ok(())
    }

    /// One draft/verify/accept step. `main` must hold the engine sequence at
    /// `verify_loops`; `scratch` is any second runner sharing the weights.
    pub fn step(
        &mut self,
        main: &mut Dory2Runner,
        scratch: &mut Dory2Runner,
    ) -> Result<SpeculativeResult, SpeculativeError> {
        let base_len = self.sequence.len();
        if main.sequence_len() != base_len {
            return Err(SpeculativeError::StateMismatch {
                main_len: main.sequence_len(),
                seq_len: base_len,
            });
        }
        let vocab = main.model.config.vocab_size;
        let d = main.ws.d;
        // save the last hidden row so an O(1) rollback can also restore the
        // runner's logits view (draft decodes overwrite the workspace)
        let hidden = main.hidden();
        let saved_hidden = hidden[hidden.len() - d..].to_vec();

        // 1. snapshot for O(1) rollback, then draft γ tokens at k = 1
        let snapshot = main.arena.snapshot();
        let mut draft = Vec::with_capacity(self.gamma);
        for _ in 0..self.gamma {
            main.logits_last()?;
            let tok = main.sample_next(0.0, &mut self.rng)?;
            main.decode_next(tok, 1)?;
            draft.push(tok);
            self.sequence.push(tok);
        }

        // 2. verify all positions in one parallel pass at the target loop count
        scratch.reset();
        scratch.prefill(&self.sequence, self.verify_loops)?;
        let verify_logits = scratch.logits_all()?.to_vec();
        let row = |pos: usize| &verify_logits[pos * vocab..(pos + 1) * vocab];
        let argmax = |pos: usize| -> u32 {
            let r = row(pos);
            let mut best = 0usize;
            for i in 1..vocab {
                if r[i] > r[best] {
                    best = i;
                }
            }
            best as u32
        };

        // 3. accept while verify argmax matches the draft
        let total_len = base_len + self.gamma;
        let mut accepted = 0usize;
        for (i, &tok) in draft.iter().enumerate() {
            let pos = base_len + i - 1; // logits at pos predict token pos+1
            if argmax(pos) == tok {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus = if accepted == self.gamma {
            // all drafts accepted: bonus from the final position
            let tok = argmax(total_len - 1);
            self.sequence.push(tok);
            Some(tok)
        } else {
            None
        };
        // drop rejected draft tokens from the engine sequence
        let keep = base_len + accepted + usize::from(bonus.is_some());
        self.sequence.truncate(keep);

        // 4. reconcile main state
        if accepted == 0 && bonus.is_none() {
            // nothing accepted: O(1) rollback to the pre-draft state
            main.arena.rollback(&snapshot)?;
            main.arena.commit_snapshot();
            main.ws.hidden[..d].copy_from_slice(&saved_hidden);
            main.ws.rows = 1;
        } else {
            // accepted tokens (and maybe a bonus): rebuild an exact state at
            // the target loop count
            main.arena.commit_snapshot();
            main.reset();
            main.prefill(&self.sequence, self.verify_loops)?;
        }

        Ok(SpeculativeResult {
            accepted: draft[..accepted].to_vec(),
            bonus,
            drafted: self.gamma,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dory_core::model::tests::tiny_test_model;
    use dory_core::Dory2Model;
    use std::sync::Arc;

    fn make_runners() -> (Dory2Runner, Dory2Runner) {
        let (cfg, mut map) = tiny_test_model();
        let model = Arc::new(Dory2Model::from_weight_map(cfg, &mut map).unwrap());
        let main = Dory2Runner::new_shared(model.clone(), 128).unwrap();
        let scratch = Dory2Runner::new_shared(model, 128).unwrap();
        (main, scratch)
    }

    #[test]
    fn speculative_steps_preserve_exact_state() {
        let (mut main, mut scratch) = make_runners();
        let prompt = [1u32, 5, 7, 11];
        let mut engine = LoopDraftEngine::new(3, 4, &prompt, 42).unwrap();
        engine.initialize(&mut main, &mut scratch).unwrap();

        let mut produced = 0usize;
        for _ in 0..6 {
            let before = engine.sequence().len();
            let result = engine.step(&mut main, &mut scratch).unwrap();
            let after = engine.sequence().len();
            assert_eq!(after - before, result.tokens_produced());
            produced += result.tokens_produced();
            assert_eq!(main.sequence_len(), after);
            // main state must equal an exact fresh prefill at verify_loops
            let mut fresh = Dory2Runner::new_shared(main.model.clone(), 128).unwrap();
            fresh.prefill(engine.sequence(), 4).unwrap();
            let a = fresh.logits_last().unwrap().to_vec();
            let b = main.logits_last().unwrap().to_vec();
            let max_diff = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "main state diverged from exact prefill: {max_diff}");
        }
        assert!(produced > 0, "speculative steps must produce tokens");
    }

    #[test]
    fn k1_verify_accepts_everything() {
        // with verify_loops = 1, draft (k=1) and verify (k=1) coincide, so all
        // drafts are accepted and a bonus token is produced
        let (mut main, mut scratch) = make_runners();
        let prompt = [1u32, 5, 7];
        let mut engine = LoopDraftEngine::new(2, 1, &prompt, 7).unwrap();
        engine.initialize(&mut main, &mut scratch).unwrap();
        let result = engine.step(&mut main, &mut scratch).unwrap();
        assert_eq!(result.accepted.len(), 2);
        assert!(result.bonus.is_some());
        assert_eq!(engine.sequence().len(), 3 + 3);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        assert!(LoopDraftEngine::new(0, 4, &[1], 1).is_err());
        assert!(LoopDraftEngine::new(2, 5, &[1], 1).is_err());
        assert!(LoopDraftEngine::new(2, 4, &[], 1).is_err());
    }
}
