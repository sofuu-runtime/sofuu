use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AllocMode {
    Metered,
    System,
}

impl AllocMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metered => "metered",
            Self::System => "system",
        }
    }

    pub const fn vm_decommit(self) -> bool {
        matches!(self, Self::Metered)
    }
}

/// Process-wide because blocks can be released from a different thread.
pub fn mode() -> AllocMode {
    static MODE: OnceLock<AllocMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SOFUU_ALLOC_MODE").as_deref() {
        Ok("metered") => AllocMode::Metered,
        Ok("system") => AllocMode::System,
        Err(std::env::VarError::NotPresent) if default_metered() => AllocMode::Metered,
        _ => AllocMode::System,
    })
}

const fn default_metered() -> bool {
    // Platform promotion requires both sanitizer and platform gate evidence.
    // The feature permits enforcing this default in downstream builds too.
    !cfg!(feature = "alloc-system-default") && CERTIFIED_METERED
}

const CERTIFIED_METERED: bool = false;
