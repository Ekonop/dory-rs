//! # dory-arena
//!
//! Dual-state memory manager for dory-rs:
//!
//! - [`LastLoopKvCache`]: pre-allocated slab for the GQA layers implementing
//!   the **last-loop KV-cache policy**. Each forward pass writes the current
//!   positions directly into the slab tail at `[len..len+pending]`; intermediate
//!   recurrent loops simply overwrite that tail with their transient K/V, and
//!   committing only advances the length (O(1)). Rolling back is O(1) too
//!   (truncate the length), because committed prefixes are never overwritten.
//!
//! - [`CowGdpStatePool`]: pre-allocated, cache-line-friendly GDP recurrent
//!   states `[groups, dk, dv]` plus depthwise-conv histories, with
//!   copy-on-write style snapshots: `snapshot()` copies the pool once,
//!   subsequent writes go to the active buffer, and `rollback()` swaps the two
//!   buffers in **O(1)** without deep-copying tensors.
//!
//! [`HybridStateArena`] combines both tracks with a unified snapshot API used
//! by the self-speculative engine.

use thiserror::Error;

/// Errors produced by the arena.
#[derive(Debug, Error)]
pub enum ArenaError {
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("arena capacity exceeded: {0}")]
    CapacityExceeded(String),
    #[error("no valid snapshot for rollback")]
    NoSnapshot,
    #[error("arena epoch mismatch: expected {expected}, got {got}")]
    EpochMismatch { expected: u64, got: u64 },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// One GQA layer's KV slab, capacity `max_seq * kv_width`.
///
/// During a forward pass the current positions are written directly into the
/// slab tail at `[len..len+pending]` (beyond the committed length). Intermediate
/// recurrent loops simply overwrite that tail; committing only advances `len`,
/// so transient loop K/V never disturb the committed prefix.
struct KvLayer {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Last-loop KV cache for all GQA layers.
///
/// Layout per slab: `[max_seq, kv_width]` row-major, where `kv_width =
/// num_kv_heads * head_dim`. Only the first `len` rows of the active slab are
/// valid committed entries.
pub struct LastLoopKvCache {
    layers: Vec<KvLayer>,
    kv_width: usize,
    max_seq: usize,
    len: usize,
    pending: usize,
    epoch: u64,
}

impl LastLoopKvCache {
    /// Create a cache for `num_layers` GQA layers.
    pub fn new(num_layers: usize, max_seq: usize, kv_width: usize) -> Self {
        let slab = max_seq * kv_width;
        Self {
            layers: (0..num_layers)
                .map(|_| KvLayer {
                    k: vec![0.0; slab],
                    v: vec![0.0; slab],
                })
                .collect(),
            kv_width,
            max_seq,
            len: 0,
            pending: 0,
            epoch: 0,
        }
    }

    /// committed sequence length (positions)
    pub fn len(&self) -> usize {
        self.len
    }

    /// whether the cache is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// maximum sequence capacity (positions)
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// current epoch (bumped on every begin/commit/rollback)
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// number of GQA layers tracked
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Begin writing `positions` new tokens at the current end of the cache.
    pub fn begin(&mut self, positions: usize) -> Result<(), ArenaError> {
        if self.len + positions > self.max_seq {
            return Err(ArenaError::CapacityExceeded(format!(
                "kv cache: len {} + {positions} exceeds max_seq {}",
                self.len, self.max_seq
            )));
        }
        self.pending = positions;
        self.epoch += 1;
        Ok(())
    }

    /// Current-pass (transient) K/V tail for `layer`, rows `[0..pending]`
    /// correspond to the new positions at absolute offset `len`.
    pub fn incoming(
        &self,
        layer: usize,
    ) -> Result<(&[f32], &[f32]), ArenaError> {
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("kv layer {layer}")))?;
        let width = self.kv_width * self.pending;
        let off = self.len * self.kv_width;
        Ok((&l.k[off..off + width], &l.v[off..off + width]))
    }

    /// Mutable current-pass K/V tail for `layer`.
    pub fn incoming_mut(
        &mut self,
        layer: usize,
    ) -> Result<(&mut [f32], &mut [f32]), ArenaError> {
        let l = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("kv layer {layer}")))?;
        let width = self.kv_width * self.pending;
        let off = self.len * self.kv_width;
        Ok((&mut l.k[off..off + width], &mut l.v[off..off + width]))
    }

    /// Committed prefix K/V for `layer`: rows `[0..len]`.
    pub fn prefix(&self, layer: usize) -> Result<(&[f32], &[f32]), ArenaError> {
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("kv layer {layer}")))?;
        let width = self.len * self.kv_width;
        Ok((&l.k[..width], &l.v[..width]))
    }

    /// Commit the pending positions: O(1), only the length and epoch change.
    /// The tail was already written at the correct offsets.
    pub fn commit(&mut self) -> Result<(), ArenaError> {
        self.len += self.pending;
        self.pending = 0;
        self.epoch += 1;
        Ok(())
    }

    /// Discard the pending (uncommitted) writes.
    pub fn rollback_pass(&mut self) {
        self.pending = 0;
        self.epoch += 1;
    }

    /// Truncate the committed cache back to `new_len` positions (O(1)).
    ///
    /// Valid because committed prefixes are never overwritten: positions
    /// `[new_len..len]` simply become uncommitted.
    pub fn truncate(&mut self, new_len: usize) -> Result<(), ArenaError> {
        if new_len > self.len {
            return Err(ArenaError::InvalidArgument(format!(
                "kv truncate: new_len {new_len} exceeds current len {}",
                self.len
            )));
        }
        self.len = new_len;
        self.pending = 0;
        self.epoch += 1;
        Ok(())
    }

    /// Reset the cache to empty.
    pub fn reset(&mut self) {
        self.len = 0;
        self.pending = 0;
        self.epoch += 1;
    }
}

/// Per-layer GDP recurrent state plus conv history, with a snapshot buffer.
struct GdpLayerState {
    state: Vec<f32>,
    conv: Vec<f32>,
    snap_state: Vec<f32>,
    snap_conv: Vec<f32>,
}

/// Copy-on-write GDP state pool.
///
/// `snapshot()` copies every layer's state into its snapshot buffer (O(state)
/// once per speculation step); `rollback()` swaps the buffers in O(1).
pub struct CowGdpStatePool {
    layers: Vec<GdpLayerState>,
    snapshot_valid: bool,
}

impl CowGdpStatePool {
    /// `state_sizes`: per-layer recurrent state element counts (`groups*dk*dv`)
    /// `conv_sizes`: per-layer conv history element counts (`channels*(width-1)`)
    pub fn new(state_sizes: &[usize], conv_sizes: &[usize]) -> Result<Self, ArenaError> {
        if state_sizes.len() != conv_sizes.len() {
            return Err(ArenaError::ShapeMismatch(
                "state/conv layer count mismatch".into(),
            ));
        }
        let layers = state_sizes
            .iter()
            .zip(conv_sizes.iter())
            .map(|(&ss, &cs)| GdpLayerState {
                state: vec![0.0; ss],
                conv: vec![0.0; cs],
                snap_state: vec![0.0; ss],
                snap_conv: vec![0.0; cs],
            })
            .collect();
        Ok(Self {
            layers,
            snapshot_valid: false,
        })
    }

    /// number of GDP layers
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// recurrent state of `layer` (`[groups, dk, dv]`)
    pub fn state(&self, layer: usize) -> Result<&[f32], ArenaError> {
        self.layers
            .get(layer)
            .map(|l| l.state.as_slice())
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("gdp layer {layer}")))
    }

    /// mutable recurrent state of `layer`
    pub fn state_mut(&mut self, layer: usize) -> Result<&mut [f32], ArenaError> {
        self.layers
            .get_mut(layer)
            .map(|l| l.state.as_mut_slice())
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("gdp layer {layer}")))
    }

    /// conv history of `layer` (`[channels, width-1]`)
    pub fn conv(&self, layer: usize) -> Result<&[f32], ArenaError> {
        self.layers
            .get(layer)
            .map(|l| l.conv.as_slice())
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("gdp layer {layer}")))
    }

    /// mutable conv history of `layer`
    pub fn conv_mut(&mut self, layer: usize) -> Result<&mut [f32], ArenaError> {
        self.layers
            .get_mut(layer)
            .map(|l| l.conv.as_mut_slice())
            .ok_or_else(|| ArenaError::ShapeMismatch(format!("gdp layer {layer}")))
    }

    /// Snapshot all states into the snapshot buffers (O(state), once).
    pub fn snapshot(&mut self) {
        for l in self.layers.iter_mut() {
            l.snap_state.copy_from_slice(&l.state);
            l.snap_conv.copy_from_slice(&l.conv);
        }
        self.snapshot_valid = true;
    }

    /// Restore the snapshot with an O(1) buffer swap per layer.
    pub fn rollback(&mut self) -> Result<(), ArenaError> {
        if !self.snapshot_valid {
            return Err(ArenaError::NoSnapshot);
        }
        for l in self.layers.iter_mut() {
            std::mem::swap(&mut l.state, &mut l.snap_state);
            std::mem::swap(&mut l.conv, &mut l.snap_conv);
        }
        self.snapshot_valid = false;
        Ok(())
    }

    /// Discard the snapshot (keep the current state).
    pub fn commit(&mut self) {
        self.snapshot_valid = false;
    }

    /// whether a snapshot is currently held
    pub fn has_snapshot(&self) -> bool {
        self.snapshot_valid
    }

    /// total recurrent-state elements across all layers (for memory accounting)
    pub fn state_elements(&self) -> usize {
        self.layers.iter().map(|l| l.state.len()).sum()
    }
}

/// Opaque snapshot handle for [`HybridStateArena`].
#[derive(Debug, Clone, Copy)]
pub struct ArenaSnapshot {
    kv_len: usize,
}

/// Combined dual-state memory manager.
pub struct HybridStateArena {
    kv: LastLoopKvCache,
    gdp: CowGdpStatePool,
}

impl HybridStateArena {
    /// Create the arena from cache/pool parameters.
    pub fn new(kv: LastLoopKvCache, gdp: CowGdpStatePool) -> Self {
        Self { kv, gdp }
    }

    /// KV cache track
    pub fn kv(&self) -> &LastLoopKvCache {
        &self.kv
    }

    /// KV cache track (mutable)
    pub fn kv_mut(&mut self) -> &mut LastLoopKvCache {
        &mut self.kv
    }

    /// GDP state pool track
    pub fn gdp(&self) -> &CowGdpStatePool {
        &self.gdp
    }

    /// GDP state pool track (mutable)
    pub fn gdp_mut(&mut self) -> &mut CowGdpStatePool {
        &mut self.gdp
    }

    /// Snapshot both tracks. GDP snapshot copy is O(state); KV is O(1).
    pub fn snapshot(&mut self) -> ArenaSnapshot {
        self.gdp.snapshot();
        ArenaSnapshot {
            kv_len: self.kv.len(),
        }
    }

    /// Roll back to a previous snapshot: GDP buffers swap in O(1), the KV
    /// cache truncates in O(1).
    pub fn rollback(&mut self, snap: &ArenaSnapshot) -> Result<(), ArenaError> {
        self.gdp.rollback()?;
        self.kv.truncate(snap.kv_len)?;
        Ok(())
    }

    /// Commit (discard) the current snapshot.
    pub fn commit_snapshot(&mut self) {
        self.gdp.commit();
    }

    /// Reset all state (new sequence).
    pub fn reset(&mut self) {
        self.kv.reset();
        for layer in 0..self.gdp.num_layers() {
            if let Ok(s) = self.gdp.state_mut(layer) {
                s.fill(0.0);
            }
            if let Ok(c) = self.gdp.conv_mut(layer) {
                c.fill(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_arena() -> HybridStateArena {
        let kv = LastLoopKvCache::new(2, 16, 4);
        let gdp = CowGdpStatePool::new(&[12, 12], &[8, 8]).unwrap();
        HybridStateArena::new(kv, gdp)
    }

    #[test]
    fn kv_commit_and_truncate() {
        let mut arena = make_arena();
        arena.kv_mut().begin(3).unwrap();
        {
            let (k, v) = arena.kv_mut().incoming_mut(0).unwrap();
            k.fill(1.0);
            v.fill(2.0);
        }
        arena.kv_mut().commit().unwrap();
        assert_eq!(arena.kv().len(), 3);
        arena.kv_mut().begin(2).unwrap();
        {
            let (k, v) = arena.kv_mut().incoming_mut(0).unwrap();
            k.fill(3.0);
            v.fill(4.0);
        }
        arena.kv_mut().commit().unwrap();
        assert_eq!(arena.kv().len(), 5);
        // prefix still holds the first 3 positions
        let (k, _) = arena.kv().prefix(0).unwrap();
        assert!(k[..12].iter().all(|&x| x == 1.0));
        assert!(k[12..20].iter().all(|&x| x == 3.0));
        // rollback truncates in O(1)
        arena.kv_mut().truncate(3).unwrap();
        assert_eq!(arena.kv().len(), 3);
    }

    #[test]
    fn gdp_snapshot_rollback_is_o1_swap() {
        let mut arena = make_arena();
        arena.gdp_mut().state_mut(0).unwrap().fill(1.0);
        arena.gdp_mut().conv_mut(1).unwrap().fill(5.0);
        let snap = arena.snapshot();
        // mutate after snapshot
        arena.gdp_mut().state_mut(0).unwrap().fill(9.0);
        arena.gdp_mut().conv_mut(1).unwrap().fill(9.0);
        arena.kv_mut().begin(2).unwrap();
        arena.kv_mut().commit().unwrap();
        assert_eq!(arena.kv().len(), 2);
        arena.rollback(&snap).unwrap();
        assert!(arena.gdp().state(0).unwrap().iter().all(|&x| x == 1.0));
        assert!(arena.gdp().conv(1).unwrap().iter().all(|&x| x == 5.0));
        assert_eq!(arena.kv().len(), 0);
    }

    #[test]
    fn rollback_without_snapshot_errors() {
        let mut arena = make_arena();
        let snap = ArenaSnapshot { kv_len: 0 };
        assert!(matches!(arena.rollback(&snap), Err(ArenaError::NoSnapshot)));
    }

    #[test]
    fn capacity_is_enforced() {
        let mut arena = make_arena();
        arena.kv_mut().begin(16).unwrap();
        arena.kv_mut().commit().unwrap();
        assert!(arena.kv_mut().begin(1).is_err());
    }
}
