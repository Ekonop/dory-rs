//! Elementwise activation kernels (in place, allocation free).

/// SiLU: `x * sigmoid(x)` (used after the GDP depthwise conv and on `z_proj`).
pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// ReLU^2: `relu(x)^2` — the Dory2.0 MLP activation (`hidden_act = "relu2"`).
pub fn relu2_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = if *v > 0.0 { *v * *v } else { 0.0 };
    }
}

/// In-place sigmoid.
pub fn sigmoid_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
}

/// In-place softplus: `log(1 + exp(x))` (numerically stable).
pub fn softplus_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = if *v > 20.0 {
            *v
        } else {
            (1.0 + v.exp()).ln()
        };
    }
}

/// In-place row-wise softmax over `rows` rows of `cols` elements.
pub fn softmax_inplace(x: &mut [f32], rows: usize, cols: usize) {
    for row in x.chunks_mut(cols).take(rows) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations() {
        let mut x = [-1.0f32, 0.0, 2.0];
        silu_inplace(&mut x);
        assert!((x[0] - -1.0 / (1.0 + std::f32::consts::E)).abs() < 1e-6);
        assert_eq!(x[1], 0.0);
        assert!((x[2] - 2.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);

        let mut r = [-2.0f32, 0.0, 3.0];
        relu2_inplace(&mut r);
        assert_eq!(r, [0.0, 0.0, 9.0]);

        let mut s = [0.0f32];
        softplus_inplace(&mut s);
        assert!((s[0] - 2.0f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn softmax_rows() {
        let mut x = [1.0f32, 2.0, 3.0, 1.0, 1.0, 1.0];
        softmax_inplace(&mut x, 2, 3);
        let sum0: f32 = x[..3].iter().sum();
        let sum1: f32 = x[3..].iter().sum();
        assert!((sum0 - 1.0).abs() < 1e-6);
        assert!((sum1 - 1.0).abs() < 1e-6);
        assert!((x[3] - 1.0 / 3.0).abs() < 1e-6);
    }
}
