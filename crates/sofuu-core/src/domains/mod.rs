//! Subsystem domain capsules for Sofuu.
//!
//! Each domain capsule encapsulates its own AST, grammar, hardware protocols, or state
//! machines with strict visibility boundaries to prevent monolithic coupling.

#[cfg(feature = "infer")]
pub mod infer;
#[cfg(not(feature = "infer"))]
pub mod infer {
    //! Lightweight stub when the frozen in-process inference engine
    //! (`--features infer`) is excluded from the build.
    use std::path::PathBuf;

    pub const MIN_SCORE_SAMPLE: usize = 0;

    pub fn clean_model_path(raw: &str) -> PathBuf {
        PathBuf::from(raw.trim())
    }

    pub mod quant {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static THREADS: AtomicUsize = AtomicUsize::new(0);
        pub fn get_thread_count() -> usize {
            THREADS.load(Ordering::Relaxed)
        }
        pub fn set_thread_count(n: usize) {
            THREADS.store(n, Ordering::Relaxed);
        }
    }

    pub mod cuda {
        pub fn requested() -> bool {
            false
        }
        pub fn driver_present() -> bool {
            false
        }
    }

    pub struct InferSubsystem;
    impl crate::domains::Subsystem for InferSubsystem {
        fn name(&self) -> &'static str {
            "infer"
        }
    }
}
pub mod kaze;
pub mod memory;
#[cfg(feature = "robotics")]
pub mod robotics;
pub mod subsystem;

pub use subsystem::{init_subsystems, Subsystem};
