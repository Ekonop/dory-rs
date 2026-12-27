//! RMSNorm kernels matching the reference `RMSNorm` module:
//! `y = x * rsqrt(mean(x^2) + eps) * weight`, computed in `f32`.

use crate::KernelError;
use rayon::prelude::*;

/// In-place RMSNorm over `rows` rows of `cols` elements each.
///
/// `weight`: `[cols]` gain vector. `x` is modified in place.
pub fn rms_norm_inplace(
    x: &mut [f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), KernelError> {
    if cols == 0 || x.len() != rows * cols || weight.len() != cols {
        return Err(KernelError::ShapeMismatch(format!(
            "rms_norm_inplace: x={} rows={rows} cols={cols} weight={}",
            x.len(),
            weight.len()
        )));
    }
    let inv_cols = 1.0 / cols as f32;
    if rows >= 32 {
        x.par_chunks_mut(cols).for_each(|xs| {
            let ss = xs.iter().map(|&v| v * v).sum::<f32>() * inv_cols;
            let rsqrt = 1.0 / (ss + eps).sqrt();
            for (v, w) in xs.iter_mut().zip(weight.iter()) {
                *v = *v * rsqrt * w;
            }
        });
    } else {
        for xs in x.chunks_mut(cols) {
            let ss = xs.iter().map(|&v| v * v).sum::<f32>() * inv_cols;
            let rsqrt = 1.0 / (ss + eps).sqrt();
            for (v, w) in xs.iter_mut().zip(weight.iter()) {
                *v = *v * rsqrt * w;
            }
        }
    }
    Ok(())
}

/// Out-of-place RMSNorm: `out[row] = rms_norm(x[row]) * weight`.
pub fn rms_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if x.len() != rows * cols || out.len() != rows * cols {
        return Err(KernelError::ShapeMismatch("rms_norm: bad x/out shape".into()));
    }
    out.copy_from_slice(&x[..rows * cols]);
    rms_norm_inplace(out, rows, cols, weight, eps)
}

/// Grouped RMSNorm used by the GDP mixer.
///
/// The reference reshapes `[batch, n, hv*dv]` to `[batch, n, hk, ng*dv]`, takes
/// the RMS over each group of `ng*dv` elements, then multiplies by a flat
/// `[hk*ng*dv]` weight. This kernel fuses both steps in place.
///
/// - `x`: `[rows, groups * group_size]`
/// - `weight`: `[groups * group_size]`
pub fn rms_norm_grouped_inplace(
    x: &mut [f32],
    rows: usize,
    groups: usize,
    group_size: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), KernelError> {
    let cols = groups * group_size;
    if cols == 0 || x.len() != rows * cols || weight.len() != cols {
        return Err(KernelError::ShapeMismatch(format!(
            "rms_norm_grouped_inplace: x={} rows={rows} groups={groups} group_size={group_size} weight={}",
            x.len(),
            weight.len()
        )));
    }
    let inv_gs = 1.0 / group_size as f32;
    let work = |xs: &mut [f32]| {
        for g in 0..groups {
            let gs = &mut xs[g * group_size..(g + 1) * group_size];
            let ss = gs.iter().map(|&v| v * v).sum::<f32>() * inv_gs;
            let rsqrt = 1.0 / (ss + eps).sqrt();
            for (v, w) in gs
                .iter_mut()
                .zip(weight[g * group_size..(g + 1) * group_size].iter())
            {
                *v = *v * rsqrt * w;
            }
        }
    };
    if rows >= 32 {
        x.par_chunks_mut(cols).for_each(work);
    } else {
        for xs in x.chunks_mut(cols) {
            work(xs);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_reference() {
        let x = [3.0f32, 4.0, 0.0, 2.0];
        let weight = [1.0f32, 2.0, 1.0, -1.0];
        let eps = 1e-5;
        let mut out = [0.0f32; 4];
        rms_norm(&x, 1, 4, &weight, eps, &mut out).unwrap();
        // mean(x^2) = (9+16+0+4)/4 = 7.25
        let rsqrt = 1.0 / (7.25f32 + eps).sqrt();
        let expect = [3.0 * rsqrt, 4.0 * rsqrt * 2.0, 0.0, -(2.0 * rsqrt)];
        for i in 0..4 {
            assert!((out[i] - expect[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn grouped_norm_matches_flat_equivalent() {
        // groups=2, group_size=2 over one row of 4: equivalent to two independent norms
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        let weight = [1.0f32; 4];
        let eps = 1e-5;
        rms_norm_grouped_inplace(&mut x, 1, 2, 2, &weight, eps).unwrap();
        let rsqrt_a = 1.0 / (2.5f32 + eps).sqrt(); // mean([1,4]) = 2.5
        let rsqrt_b = 1.0 / (12.5f32 + eps).sqrt(); // mean([9,16]) = 12.5
        assert!((x[0] - 1.0 * rsqrt_a).abs() < 1e-5);
        assert!((x[1] - 2.0 * rsqrt_a).abs() < 1e-5);
        assert!((x[2] - 3.0 * rsqrt_b).abs() < 1e-5);
        assert!((x[3] - 4.0 * rsqrt_b).abs() < 1e-5);
    }

    #[test]
    fn batched_norm_parallel_path() {
        // rows >= 32 exercises the rayon path
        let rows = 64usize;
        let cols = 8usize;
        let mut x: Vec<f32> = (0..rows * cols).map(|i| (i % 5) as f32).collect();
        let weight = vec![1.0f32; cols];
        let eps = 1e-5;
        let mut reference = x.clone();
        rms_norm_inplace(&mut reference, rows, cols, &weight, eps).unwrap();
        // manual per-row reference
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let ss = row.iter().map(|&v| v * v).sum::<f32>() / cols as f32;
            let rsqrt = 1.0 / (ss + eps).sqrt();
            for c in 0..cols {
                assert!((reference[r * cols + c] - row[c] * rsqrt).abs() < 1e-5);
            }
        }
        x.fill(0.0);
    }
}
