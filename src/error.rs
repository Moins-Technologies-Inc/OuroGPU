//! Typed error values carrying [`ouro_runtime::error::Trace`] (`CORE-002`, `INTERFACES.md` E227).

use core::fmt;
use ouro_config::ConfigError;
use ouro_config::fs::FsError;
use ouro_ipc::IpcError;
use ouro_runtime::RelaunchError;
use ouro_runtime::error::Trace;
use ouro_system::SystemError;
use std::error::Error;
use std::io;
use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug)]
enum DecisionCause {
    Fs(FsError),
    Io(io::Error),
    Format(String),
}

/// Opaque error payload for decision-file read, parse, or atomic write failures.
///
/// Underlying foreign errors are kept private and exposed only through [`Error::source`].
///
/// ```
/// use ouro_gpu::GpuError;
///
/// let err = GpuError::invalid_argument("empty gpu choice");
/// assert!(err.to_string().contains("empty gpu choice"));
/// ```
#[derive(Debug)]
pub struct DecisionError {
    cause: Box<DecisionCause>,
}

impl DecisionError {
    pub(crate) fn fs(err: FsError) -> Self {
        Self {
            cause: Box::new(DecisionCause::Fs(err)),
        }
    }

    pub(crate) fn io(err: io::Error) -> Self {
        Self {
            cause: Box::new(DecisionCause::Io(err)),
        }
    }

    pub(crate) fn format(message: impl Into<String>) -> Self {
        Self {
            cause: Box::new(DecisionCause::Format(message.into())),
        }
    }
}

impl fmt::Display for DecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.cause.as_ref() {
            DecisionCause::Fs(err) => write!(f, "decision file atomic I/O failed: {err}"),
            DecisionCause::Io(err) => write!(f, "decision file I/O failed: {err}"),
            DecisionCause::Format(msg) => write!(f, "decision file malformed: {msg}"),
        }
    }
}

impl Error for DecisionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.cause.as_ref() {
            DecisionCause::Fs(err) => Some(err),
            DecisionCause::Io(err) => Some(err),
            DecisionCause::Format(_) => None,
        }
    }
}

/// Opaque error payload for configuration store failures.
#[derive(Debug)]
pub struct ConfigCause {
    inner: Box<ConfigError>,
}

impl ConfigCause {
    pub(crate) fn new(inner: ConfigError) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }
}

impl fmt::Display for ConfigCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("configuration store error")
    }
}

impl Error for ConfigCause {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.inner.as_ref())
    }
}

/// Opaque error payload for sysfs or procfs read failures.
#[derive(Debug)]
pub struct SysfsError {
    inner: io::Error,
}

impl SysfsError {
    pub(crate) fn new(inner: io::Error) -> Self {
        Self { inner }
    }
}

impl fmt::Display for SysfsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl Error for SysfsError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.inner)
    }
}

/// Opaque error payload for `ouro-system` power or service backend failures.
#[derive(Debug)]
pub struct SystemCause {
    inner: Box<SystemError>,
}

impl SystemCause {
    pub(crate) fn new(inner: SystemError) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }
}

impl fmt::Display for SystemCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "system backend error: {}", self.inner)
    }
}

impl Error for SystemCause {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.inner.as_ref())
    }
}

/// Opaque error payload for session D-Bus (`ouro-ipc`) failures (`CORE-002`, E227).
#[derive(Debug)]
pub struct IpcCause {
    inner: Box<IpcError>,
}

impl IpcCause {
    pub(crate) fn new(inner: IpcError) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }
}

impl fmt::Display for IpcCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl Error for IpcCause {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.inner.as_ref())
    }
}

/// Opaque error payload for self-relaunch (`ouro_runtime::relaunch`) failures (`CORE-002`, E227).
#[derive(Debug)]
pub struct RelaunchCause {
    inner: Box<RelaunchError>,
}

impl RelaunchCause {
    pub(crate) fn new(inner: RelaunchError) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }
}

impl fmt::Display for RelaunchCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl Error for RelaunchCause {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.inner.as_ref())
    }
}

/// Typed error returned by fallible `ouro-gpu` operations (`CORE-002`, E227).
///
/// ```
/// use ouro_gpu::GpuError;
///
/// let err = GpuError::invalid_argument("unknown state");
/// assert!(matches!(err, GpuError::InvalidArgument { .. }));
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GpuError {
    /// Reading, parsing, or atomically writing `$XDG_RUNTIME_DIR/ouro/gpu-decision` failed.
    #[error("decision file error: {source}")]
    Decision {
        /// Underlying decision-file error payload.
        #[source]
        source: DecisionError,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Loading `RenderConfig` from `ouro-config` failed.
    #[error("configuration error: {source}")]
    Config {
        /// Underlying configuration error payload.
        #[source]
        source: ConfigCause,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Reading a sysfs or procfs path failed.
    #[error("sysfs read failed at {path:?} (errno={errno:?}): {source}")]
    Sysfs {
        /// Path that failed to read.
        path: PathBuf,
        /// Raw OS errno when available.
        errno: Option<i32>,
        /// Underlying OS I/O error payload.
        #[source]
        source: SysfsError,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Querying an `ouro-system` power or service backend failed.
    #[error("system error: {source}")]
    System {
        /// Underlying system error payload.
        #[source]
        source: SystemCause,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Session D-Bus (`ouro-ipc`) call, subscription, or export failed.
    #[error("D-Bus error: {source}")]
    Bus {
        /// Underlying IPC error payload.
        #[source]
        source: IpcCause,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Self-relaunch (`ouro_runtime::relaunch`) failed.
    #[error("relaunch failed: {source}")]
    Relaunch {
        /// Underlying relaunch error payload.
        #[source]
        source: RelaunchCause,
        /// Creation-site trace.
        trace: Trace,
    },
    /// Invalid caller argument or enum string.
    #[error("invalid argument: {message}")]
    InvalidArgument {
        /// Diagnostic message.
        message: String,
        /// Creation-site trace.
        trace: Trace,
    },
}

impl GpuError {
    /// Create an [`GpuError::InvalidArgument`] error with a captured trace.
    ///
    /// ```
    /// use ouro_gpu::GpuError;
    ///
    /// let err = GpuError::invalid_argument("bad gpu");
    /// assert!(err.to_string().contains("bad gpu"));
    /// ```
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument {
            message: message.into(),
            trace: Trace::capture(),
        }
    }

    pub(crate) fn decision_fs(err: FsError) -> Self {
        Self::Decision {
            source: DecisionError::fs(err),
            trace: Trace::capture(),
        }
    }

    pub(crate) fn decision_io(err: io::Error) -> Self {
        Self::Decision {
            source: DecisionError::io(err),
            trace: Trace::capture(),
        }
    }

    pub(crate) fn decision_format(message: impl Into<String>) -> Self {
        Self::Decision {
            source: DecisionError::format(message),
            trace: Trace::capture(),
        }
    }

    pub(crate) fn sysfs(path: impl Into<PathBuf>, err: io::Error) -> Self {
        let errno = err.raw_os_error();
        Self::Sysfs {
            path: path.into(),
            errno,
            source: SysfsError::new(err),
            trace: Trace::capture(),
        }
    }

    /// Creation-site trace captured in dev builds (or with `feature = "error-trace"`).
    #[must_use]
    pub const fn trace(&self) -> &Trace {
        match self {
            Self::Decision { trace, .. }
            | Self::Config { trace, .. }
            | Self::Sysfs { trace, .. }
            | Self::System { trace, .. }
            | Self::Bus { trace, .. }
            | Self::Relaunch { trace, .. }
            | Self::InvalidArgument { trace, .. } => trace,
        }
    }
}

impl From<ConfigError> for GpuError {
    fn from(err: ConfigError) -> Self {
        Self::Config {
            source: ConfigCause::new(err),
            trace: Trace::capture(),
        }
    }
}

impl From<SystemError> for GpuError {
    fn from(err: SystemError) -> Self {
        Self::System {
            source: SystemCause::new(err),
            trace: Trace::capture(),
        }
    }
}

impl From<IpcError> for GpuError {
    fn from(err: IpcError) -> Self {
        Self::Bus {
            source: IpcCause::new(err),
            trace: Trace::capture(),
        }
    }
}

impl From<RelaunchError> for GpuError {
    fn from(err: RelaunchError) -> Self {
        Self::Relaunch {
            source: RelaunchCause::new(err),
            trace: Trace::capture(),
        }
    }
}
