//! `sub-trackmot-core`: embedded-safe `#![no_std]` multi-object tracking (MOT) library.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cost;
pub mod crc32c;
pub mod error;
pub mod format;
pub mod jv;
pub mod kalman;
pub mod tracker;

pub use cost::{
    compute_cost_matrix_into, compute_cost_matrix_scalar, diou, giou, iou, mahalanobis_3d_sq,
    Box2D, Box3D,
};
pub use crc32c::crc32c;
pub use error::TrackError;
pub use format::{
    decode_stm1_frame, encode_stm1_frame, CostMetric, RecordKind, StmHeader, TrackState,
    TrackerMode, BOX_3D_EXT_BYTES, DET_RECORD_2D_BYTES, FLAG_HAS_3D_BOX, FLAG_HAS_CLASS_ID,
    FLAG_HAS_VELOCITY, FLAG_LOW_RES_FRAME, HEADER_BYTES, MAX_IMAGE_DIM, MAX_PAYLOAD_BYTES,
    MAX_RECORDS_PER_FRAME, STM1_MAGIC, STM1_VERSION, TRACK_RECORD_2D_BYTES, TRAILER_BYTES,
};
#[cfg(feature = "alloc")]
pub use jv::solve_rect_jv;
pub use jv::JvWorkspace;
pub use kalman::{ocm_direction_cost, KalmanBox};
pub use tracker::{mr2_rescore_union, Detection, FixedTracker, TrackSnapshot, TrackerConfig};
