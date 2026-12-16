// AllocError — the one typed failure surface for every allocator layer.

use crate::account::AccountId;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocError {
    /// The account's hard limit would be crossed. Fail closed; the caller
    /// surfaces `E_MEM_BUDGET` (or the subsystem-specific code) and never
    /// aborts the process.
    BudgetExceeded {
        account: AccountId,
        requested: usize,
        limit: usize,
    },
    /// The OS refused a mapping. `code` is the platform errno / Win32 error.
    Os { op: &'static str, code: i32 },
    /// A size or alignment the platform cannot satisfy.
    InvalidLayout { size: usize, align: usize },
    /// Reserving zero bytes. Callers that want an empty slice should not ask
    /// the allocator for it.
    ZeroSize,
    /// A pointer/release operation that does not belong to this pool.
    ForeignPointer,
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllocError::BudgetExceeded {
                account,
                requested,
                limit,
            } => write!(
                f,
                "memory budget exceeded for {}: requested {} bytes, hard limit {} bytes",
                account.name(),
                requested,
                limit
            ),
            AllocError::Os { op, code } => write!(f, "{} failed (os error {})", op, code),
            AllocError::InvalidLayout { size, align } => {
                write!(f, "invalid layout: size {} align {}", size, align)
            }
            AllocError::ZeroSize => write!(f, "cannot allocate zero bytes"),
            AllocError::ForeignPointer => write!(f, "pointer does not belong to this pool"),
        }
    }
}

impl std::error::Error for AllocError {}

impl AllocError {
    /// Stable code used by the runtime error envelope.
    pub fn code(&self) -> &'static str {
        match self {
            AllocError::BudgetExceeded { .. } => "E_MEM_BUDGET",
            AllocError::Os { .. } => "E_MEM_OS",
            AllocError::InvalidLayout { .. } => "E_MEM_LAYOUT",
            AllocError::ZeroSize => "E_MEM_ZERO",
            AllocError::ForeignPointer => "E_MEM_FOREIGN",
        }
    }
}
