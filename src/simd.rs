//! Implementation of a few reusable kernels accelerated with SIMD instructions when available
//!
//! ## Kernels
//!
//! ### multiply
//!
//! Element-wise multiplication of two arrays of the same length
//!
//! `a[i] = a[i] * b[i]`
//!
//! ### dot
//!
//! dot product of two arrays of the same length
//!
//! `result = sum(a[i] * b[i])`
//!
//! ### Sum and index weighted sum
//!
//! computes the sum and the index weighted sum of an array
//!
//! `result = sum(a[i])`
//! `weighted_result = sum(i * a[i])`
//!
//! ### Lagged cross-correlation
//!
//! Computes the cross-autocorrelation of an array with itself for different lags
//!
//! `output[i] = sum_{j=i..n}(a[j - i] * b[j]) / (n - i)`

use std::ops::AddAssign;

use fearless_simd::{dispatch, prelude::*, Level};
use fearless_simd_macros::simd;

#[simd]
fn multiply_f32s<S: Simd>(simd: S, a: &mut [f32], b: &[f32]) {
    let len = a.len().min(b.len());

    let mut a_chunks = a[..len].chunks_exact_mut(S::f32s::LEN); // the CPU's native SIMD width
    let mut b_chunks = b[..len].chunks_exact(S::f32s::LEN);

    for (a_chunk, b_chunk) in (&mut a_chunks).zip(b_chunks.by_ref()) {
        let a_simd = S::f32s::from_slice(simd, a_chunk);
        let b_simd = S::f32s::from_slice(simd, b_chunk);
        (a_simd * b_simd).store_slice(a_chunk);
    }

    for (a_rem, b_rem) in a_chunks
        .into_remainder()
        .iter_mut()
        .zip(b_chunks.remainder())
    {
        *a_rem *= *b_rem;
    }
}

/// Element-wise multiplication of two arrays of the same length
///
/// `a[i] = a[i] * b[i]`
pub fn multiply(a: &mut [f32], b: &[f32]) {
    let level = Level::new();
    dispatch!(level, simd => multiply_f32s(simd, a, b));
}

#[simd]
fn dot_f32s<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut sum = S::f32s::splat(simd, 0.0);

    let mut a_chunks = a[..len].chunks_exact(S::f32s::LEN);
    let mut b_chunks = b[..len].chunks_exact(S::f32s::LEN);

    for (a_chunk, b_chunk) in (&mut a_chunks).zip(b_chunks.by_ref()) {
        let a_simd = S::f32s::from_slice(simd, a_chunk);
        let b_simd = S::f32s::from_slice(simd, b_chunk);
        sum = a_simd.mul_add(b_simd, sum);
    }

    let mut result = sum.reduce_sum();

    // process remainder
    for (a_rem, b_rem) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        result += a_rem * b_rem;
    }

    result
}

/// Dot product of two arrays of the same length
///
/// `result = sum(a[i] * b[i])`
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let level = Level::new();
    dispatch!(level, simd => dot_f32s(simd, a, b))
}

#[simd]
fn sum_and_index_weighted_sum_f32s<S: Simd>(simd: S, a: &[f32]) -> (f32, f32) {
    let mut sum = S::f32s::splat(simd, 0.0);
    let mut weighted_sum = S::f32s::splat(simd, 0.0);

    #[allow(clippy::cast_precision_loss)]
    let lane_indices = S::f32s::from_fn(
        simd,
        #[inline(always)]
        |i| i as f32,
    );

    let mut a_chunks = a.chunks_exact(S::f32s::LEN);
    let num_chunks = a_chunks.len();

    for (block_index, a_chunk) in a_chunks.by_ref().enumerate() {
        let a_simd = S::f32s::from_slice(simd, a_chunk);
        #[allow(clippy::cast_precision_loss)]
        let indices = lane_indices + S::f32s::splat(simd, (block_index * S::f32s::LEN) as f32);
        sum.add_assign(a_simd);
        weighted_sum = a_simd.mul_add(indices, weighted_sum);
    }

    let mut result = sum.reduce_sum();
    let mut weighted_result = weighted_sum.reduce_sum();

    #[allow(clippy::cast_precision_loss)]
    for (i, &value) in a_chunks.remainder().iter().enumerate() {
        result += value;
        weighted_result += (i + num_chunks * S::f32s::LEN) as f32 * value;
    }

    (result, weighted_result)
}

/// Sum and index weighted sum of an array
///
/// `result = sum(a[i])`
/// `weighted_result = sum(i * a[i])`
pub fn sum_and_index_weighted_sum(a: &[f32]) -> (f32, f32) {
    let level = Level::new();
    dispatch!(level, simd => sum_and_index_weighted_sum_f32s(simd, a))
}

#[simd]
fn lagged_cross_correlation_f32s<S: Simd>(simd: S, a: &[f32], b: &[f32], output: &mut [f32]) {
    let n = a.len().min(b.len());
    let num_lags = n.min(output.len());

    #[allow(clippy::cast_precision_loss)]
    let indices = S::f32s::from_fn(
        simd,
        #[inline(always)]
        |i| i as f32,
    );
    let mut output_chunks = output[..num_lags].chunks_exact_mut(S::f32s::LEN);
    let n_output_chunks = output_chunks.len();

    // Blocks of LANES lags: lane k handles lag `block_start + k`.
    for (block_index, output_chunk) in output_chunks.by_ref().enumerate() {
        let block_start = block_index * S::f32s::LEN;
        let mut acc = S::f32s::splat(simd, 0.0);

        // Lane k starts at block_start + k, so only the leading lanes contribute in this
        // prologue.
        for j in 0..S::f32s::LEN - 1 {
            let x = b[block_start + j]; // right-hand sample
            for k in 0..=j {
                acc[k] += a[j - k] * x;
            }
        }

        // All lanes are active; each lane k handles lag block_start + k.
        for (window_start, window) in a[..n - block_start].windows(S::f32s::LEN).enumerate() {
            // x = the right-hand sample corresponding to the end of the current window
            let x = b[window_start + block_start + S::f32s::LEN - 1]; // right-hand sample
            let window_simd = S::f32s::from_slice(simd, window);
            let reversed = window_simd.reverse();
            acc = reversed.mul_add(x, acc);
        }

        #[allow(clippy::cast_precision_loss)]
        let divisor = S::f32s::splat(simd, (n - block_start) as f32) - indices;
        (acc / divisor).store_slice(output_chunk);
    }

    // remaining lags (fewer than a full SIMD block)
    #[allow(clippy::cast_precision_loss)]
    for (offset, output_sample) in output_chunks.into_remainder().iter_mut().enumerate() {
        let lag = n_output_chunks * S::f32s::LEN + offset;
        let mut sum = 0.0;
        for j in lag..n {
            sum += a[j - lag] * b[j];
        }
        *output_sample = sum / (n - lag) as f32;
    }
}

/// Lagged cross-correlation
///
/// Computes the cross-correlation between two signals for different lags.
///
/// output[i] += sum_{j=i..n}(a[j - i] * b[j]) / (n - i)
pub fn lagged_cross_correlation(a: &[f32], b: &[f32], output: &mut [f32]) {
    let level = Level::new();
    dispatch!(level, simd => lagged_cross_correlation_f32s(simd, a, b, output));
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_multiply() {
        let cases: [(&mut [f32], &[f32], &[f32]); 4] = [
            // basic
            (&mut [1.0; 10], &[1.0; 10], &[1.0; 10]),
            // basic
            (&mut [2.0; 10], &[2.0; 10], &[4.0; 10]),
            // longer data
            (
                &mut [1.0; 10],
                &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0],
            ),
            // longer weights
            (
                &mut [1.0; 5],
                &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                &[2.0, 3.0, 4.0, 5.0, 6.0],
            ),
        ];
        for (mut data, weights, expected) in cases {
            let mut data_copy = data.to_vec();
            multiply(&mut data, &weights);
            assert_eq!(data, expected);

            let level = Level::baseline();
            dispatch!(level, simd => multiply_f32s(simd, &mut data_copy, &weights));
            assert_eq!(data_copy, expected);
        }
    }

    #[test]
    fn test_dot() {
        let cases: [(&[f32], &[f32], f32); 6] = [
            // basic
            (&[1.0; 10], &[1.0; 10], 10.0),
            // zeros
            (&[0.0; 10], &[0.0; 10], 0.0),
            // mixed
            (&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 32.0),
            // longer
            (&[1.0; 15], &[2.0; 10], 20.0),
            // shorter
            (&[1.0; 5], &[2.0; 10], 10.0),
            // chunks and remainders
            (
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                285.0,
            ),
        ];
        for (left, right, expected) in cases {
            assert_eq!(dot(left, right), expected);

            let level = Level::baseline();
            assert_eq!(
                dispatch!(level, simd => dot_f32s(simd, &left, &right)),
                expected,
            );
        }
    }

    #[test]
    fn test_sum_and_index_weighted_sum() {
        let cases: [(&[f32], (f32, f32)); 4] = [
            // basic
            (&[1.0, 2.0, 3.0], (6.0, 8.0)),
            // zeros
            (&[0.0; 3], (0.0, 0.0)),
            // long
            (
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                (45.0, 240.0),
            ),
            // longer
            (&[1.5; 33], (49.5, 792.0)),
        ];

        for (data, expected) in cases {
            assert_eq!(sum_and_index_weighted_sum(data), expected);
            let level = Level::baseline();
            assert_eq!(
                dispatch!(level, simd => sum_and_index_weighted_sum_f32s(simd, &data)),
                expected
            );
        }
    }

    #[test]
    fn test_lagged_cross_correlation() {
        let cases: [(&[f32], &[f32], &[f32]); 8] = [
            // basic
            (&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.5], &[2.5, 2.0, 1.5]),
            // empty
            (&[], &[0.], &[]),
            // empty
            (&[0.], &[], &[]),
            // empty
            (&[], &[], &[]),
            // mismatched
            (&[1.0, 2.0], &[0.5; 15], &[]),
            // mismatched
            (&[1.0, 2.0], &[0.5; 15], &[0.75, 0.5, 0., 0.]),
            // long
            (&[1.0; 10], &[0.5; 10], &[0.5; 10]),
            // longer
            (&[1.0; 33], &[0.5; 33], &[0.5; 33]),
        ];

        for (left, right, expected) in cases {
            let mut output = vec![0.0; expected.len()];
            lagged_cross_correlation(left, right, &mut output);
            assert_eq!(output, expected);

            let mut output = vec![0.0; expected.len()];
            let level = Level::baseline();
            dispatch!(level, simd => lagged_cross_correlation_f32s(simd, left, right, &mut output));
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn lagged_cross_correlation_match_reference_for_distinct_inputs() {
        let left = [0.5, -0.25, 0.75, 0.1, -0.4, 0.6, 0.3, -0.2, 0.8, 0.1];
        let right = [-0.4, 0.6, 0.3, -0.2, 0.8, 0.1, 0.5, -0.25, 0.75, 0.1];

        // run on best available SIMD level
        let mut output = [0.0; 10];
        lagged_cross_correlation(&left, &right, &mut output);
        // run on baseline
        let mut baseline_output = [0.0; 10];
        dispatch!(Level::baseline(), simd => lagged_cross_correlation_f32s(simd, &left, &right, &mut baseline_output));

        for (lag, (&best_actual, &baseline_actual)) in
            output.iter().zip(baseline_output.iter()).enumerate()
        {
            let expected = (lag..left.len())
                .map(|index| left[index - lag] * right[index] / (10. - lag as f32))
                .sum::<f32>();
            assert!((best_actual - expected).abs() < 1e-6);
            assert!((baseline_actual - expected).abs() < 1e-6);
            assert!((best_actual - baseline_actual).abs() < 1e-6);
            assert_eq!(best_actual, baseline_actual);
        }
    }

    #[test]
    fn lagged_cross_correlation_matches_reference_for_delayed_tones() {
        const N: usize = 37;
        const DELAY: usize = 3;

        let left: Vec<f32> = (0..N)
            .map(|i| {
                let t = i as f32;
                0.7 * (2.0 * PI * t / 13.0).sin() + 0.25 * (2.0 * PI * t / 5.0).sin()
            })
            .collect();
        let right: Vec<f32> = (0..N)
            .map(|i| {
                let delayed = i.checked_sub(DELAY).map_or(0.0, |j| left[j]);
                let noise = 0.02 * (2.0 * PI * i as f32 / 7.0).sin();
                delayed + noise
            })
            .collect();

        let mut dispatched = [0.0; N];
        lagged_cross_correlation(&left, &right, &mut dispatched);

        let mut baseline = [0.0; N];
        dispatch!(
            Level::baseline(),
            simd => lagged_cross_correlation_f32s(simd, &left, &right, &mut baseline)
        );

        for lag in 0..N {
            let sum = (lag..N).map(|j| left[j - lag] * right[j]).sum::<f32>();
            let expected = sum / (N - lag) as f32;

            assert!(
                (dispatched[lag] - expected).abs() <= 1e-6,
                "dispatched lag {lag}: {} != {expected}",
                dispatched[lag]
            );
            assert!(
                (baseline[lag] - expected).abs() <= 1e-6,
                "baseline lag {lag}: {} != {expected}",
                baseline[lag]
            );
        }
    }
}
