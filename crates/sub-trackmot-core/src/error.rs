//! Error types for `sub-trackmot-core`.

use core::fmt;

/// Errors returned by `STM1` parsing, cost-matrix evaluation, JV assignment, and tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackError {
    /// Input buffer is shorter than required.
    Truncated,
    /// Magic bytes do not match `STM1`.
    BadMagic,
    /// Unsupported header version.
    UnsupportedVersion(u8),
    /// Invalid tracker mode enum byte.
    InvalidMode(u8),
    /// Invalid cost metric enum byte.
    InvalidCostMetric(u8),
    /// Invalid record kind tag.
    InvalidRecordKind(u32),
    /// Invalid track state enum byte.
    InvalidTrackState(u8),
    /// Nonzero reserved field or unknown flag bit.
    NonZeroReserved,
    /// Header CRC32C check failed.
    HeaderCrcMismatch,
    /// Payload trailer CRC32C check failed.
    PayloadCrcMismatch,
    /// Declared size exceeds an allocation-bomb guard.
    LimitExceeded,
    /// Payload length does not match `record_count * record_size`.
    LengthMismatch,
    /// Non-finite float, inverted bounding box, or out-of-range score.
    InvalidGeometry,
    /// Invalid matrix dimensions, non-PD covariance, or capacity overflow.
    InvalidArgument,
    /// Output buffer is too small.
    OutputTooSmall,
}

impl fmt::Display for TrackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "input buffer truncated"),
            Self::BadMagic => write!(f, "bad STM1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported STM1 version {v}"),
            Self::InvalidMode(m) => write!(f, "invalid tracker mode {m}"),
            Self::InvalidCostMetric(c) => write!(f, "invalid cost metric {c}"),
            Self::InvalidRecordKind(k) => write!(f, "invalid record kind {k}"),
            Self::InvalidTrackState(s) => write!(f, "invalid track state {s}"),
            Self::NonZeroReserved => write!(f, "nonzero reserved field or unknown flag"),
            Self::HeaderCrcMismatch => write!(f, "header CRC32C mismatch"),
            Self::PayloadCrcMismatch => write!(f, "payload CRC32C mismatch"),
            Self::LimitExceeded => write!(f, "limit exceeded"),
            Self::LengthMismatch => write!(f, "payload length mismatch"),
            Self::InvalidGeometry => write!(f, "invalid bounding box or score"),
            Self::InvalidArgument => write!(f, "invalid argument"),
            Self::OutputTooSmall => write!(f, "output buffer too small"),
        }
    }
}

impl core::error::Error for TrackError {}
