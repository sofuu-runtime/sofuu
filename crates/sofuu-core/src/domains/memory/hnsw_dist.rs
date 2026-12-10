//! HNSW distance kernel.
//!
//! The implementation lives in `sofuu-kernels`, which is the one crate in the
//! workspace compiled at `opt-level = 3`; `sofuu-core` stays size-optimized.
//! Re-exported here so the graph code keeps a single import path and the
//! snapshot/tests can call the same function.

pub use sofuu_kernels::{sq_l2, sq_l2_q12, sq_l2_q12_q12};

#[cfg(test)]
mod tests {
    use super::sq_l2;

    #[test]
    fn squared_l2_is_zero_only_for_identical_vectors() {
        assert_eq!(sq_l2(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(sq_l2(&[0.0, 0.0], &[3.0, 4.0]), 25.0);
    }

    #[test]
    fn a_shape_mismatch_is_unreachable_not_a_panic() {
        assert_eq!(sq_l2(&[1.0], &[1.0, 2.0]), f32::MAX);
    }
}
