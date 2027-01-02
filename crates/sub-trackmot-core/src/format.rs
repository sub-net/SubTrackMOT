//! `STM1` frame header, detection/track records, CRC32C, and validation guards.

use crate::crc32c::crc32c;
use crate::error::TrackError;

/// Magic bytes (`STM1`).
pub const STM1_MAGIC: [u8; 4] = *b"STM1";
/// Container format version.
pub const STM1_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const HEADER_BYTES: usize = 48;
/// Fixed trailer size in bytes (`payload_crc32c`).
pub const TRAILER_BYTES: usize = 4;
/// Fixed 2D detection record size in bytes.
pub const DET_RECORD_2D_BYTES: usize = 28;
/// Fixed 2D track record size in bytes.
pub const TRACK_RECORD_2D_BYTES: usize = 48;
/// Extra bytes appended per record when `FLAG_HAS_3D_BOX` is set.
pub const BOX_3D_EXT_BYTES: usize = 28;

/// Maximum records allowed per `STM1` frame.
pub const MAX_RECORDS_PER_FRAME: u32 = 16_384;
/// Maximum record payload size in bytes (`2 MiB`).
pub const MAX_PAYLOAD_BYTES: u32 = 2 * 1024 * 1024;
/// Maximum image dimension in pixels.
pub const MAX_IMAGE_DIM: u32 = 32_768;

/// Header flag: records include 28-byte 3D box extension.
pub const FLAG_HAS_3D_BOX: u8 = 1 << 0;
/// Header flag: low-resolution alternating inference frame (`MR2_RESCORED`).
pub const FLAG_LOW_RES_FRAME: u8 = 1 << 1;
/// Header flag: class IDs are populated.
pub const FLAG_HAS_CLASS_ID: u8 = 1 << 2;
/// Header flag: velocities are populated.
pub const FLAG_HAS_VELOCITY: u8 = 1 << 3;

const KNOWN_FLAGS_MASK: u8 = 0x0F;

/// Multi-object association mode stored in `STM1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerMode {
    ByteTrack = 0,
    OcSort = 1,
    ByteTraX = 2,
    Mr2Rescored = 3,
}

impl TrackerMode {
    /// Parse a wire byte into [`TrackerMode`].
    pub const fn from_u8(v: u8) -> Result<Self, TrackError> {
        match v {
            0 => Ok(Self::ByteTrack),
            1 => Ok(Self::OcSort),
            2 => Ok(Self::ByteTraX),
            3 => Ok(Self::Mr2Rescored),
            _ => Err(TrackError::InvalidMode(v)),
        }
    }
}

/// Matching cost metric stored in `STM1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CostMetric {
    IoU = 0,
    GIoU = 1,
    DIoU = 2,
    Mahalanobis3d = 3,
}

impl CostMetric {
    /// Parse a wire byte into [`CostMetric`].
    pub const fn from_u8(v: u8) -> Result<Self, TrackError> {
        match v {
            0 => Ok(Self::IoU),
            1 => Ok(Self::GIoU),
            2 => Ok(Self::DIoU),
            3 => Ok(Self::Mahalanobis3d),
            _ => Err(TrackError::InvalidCostMetric(v)),
        }
    }
}

/// Record kind stored in an `STM1` frame.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Detections = 0,
    Tracks = 1,
}

impl RecordKind {
    /// Parse a wire `u32` into [`RecordKind`].
    pub const fn from_u32(v: u32) -> Result<Self, TrackError> {
        match v {
            0 => Ok(Self::Detections),
            1 => Ok(Self::Tracks),
            _ => Err(TrackError::InvalidRecordKind(v)),
        }
    }
}

/// Track lifecycle state.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackState {
    Tentative = 0,
    Confirmed = 1,
    Lost = 2,
    Removed = 3,
}

impl TrackState {
    /// Parse a wire byte into [`TrackState`].
    pub const fn from_u8(v: u8) -> Result<Self, TrackError> {
        match v {
            0 => Ok(Self::Tentative),
            1 => Ok(Self::Confirmed),
            2 => Ok(Self::Lost),
            3 => Ok(Self::Removed),
            _ => Err(TrackError::InvalidTrackState(v)),
        }
    }
}

/// Decoded 48-byte `STM1` frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StmHeader {
    pub version: u8,
    pub mode: TrackerMode,
    pub cost_metric: CostMetric,
    pub flags: u8,
    pub frame_index: u64,
    pub timestamp_us: u64,
    pub img_width_px: u32,
    pub img_height_px: u32,
    pub record_count: u32,
    pub record_kind: RecordKind,
    pub payload_len: u32,
}

impl StmHeader {
    /// Expected byte size of each record inside this frame.
    #[inline]
    pub const fn record_stride(&self) -> usize {
        let base = match self.record_kind {
            RecordKind::Detections => DET_RECORD_2D_BYTES,
            RecordKind::Tracks => TRACK_RECORD_2D_BYTES,
        };
        if (self.flags & FLAG_HAS_3D_BOX) != 0 {
            base + BOX_3D_EXT_BYTES
        } else {
            base
        }
    }

    /// Validate header invariants before allocating or scanning records.
    pub fn validate(&self) -> Result<(), TrackError> {
        if self.version != STM1_VERSION {
            return Err(TrackError::UnsupportedVersion(self.version));
        }
        if (self.flags & !KNOWN_FLAGS_MASK) != 0 {
            return Err(TrackError::NonZeroReserved);
        }
        if self.img_width_px == 0
            || self.img_width_px > MAX_IMAGE_DIM
            || self.img_height_px == 0
            || self.img_height_px > MAX_IMAGE_DIM
        {
            return Err(TrackError::InvalidArgument);
        }
        if self.record_count > MAX_RECORDS_PER_FRAME {
            return Err(TrackError::LimitExceeded);
        }
        if self.payload_len > MAX_PAYLOAD_BYTES {
            return Err(TrackError::LimitExceeded);
        }
        let expected = (self.record_count as u64)
            .checked_mul(self.record_stride() as u64)
            .ok_or(TrackError::LimitExceeded)?;
        if expected != (self.payload_len as u64) {
            return Err(TrackError::LengthMismatch);
        }
        Ok(())
    }

    /// Encode this header into 48 little-endian bytes with CRC32C.
    pub fn encode(&self, out: &mut [u8; HEADER_BYTES]) {
        out[0..4].copy_from_slice(&STM1_MAGIC);
        out[4] = self.version;
        out[5] = self.mode as u8;
        out[6] = self.cost_metric as u8;
        out[7] = self.flags;
        out[8..16].copy_from_slice(&self.frame_index.to_le_bytes());
        out[16..24].copy_from_slice(&self.timestamp_us.to_le_bytes());
        out[24..28].copy_from_slice(&self.img_width_px.to_le_bytes());
        out[28..32].copy_from_slice(&self.img_height_px.to_le_bytes());
        out[32..36].copy_from_slice(&self.record_count.to_le_bytes());
        out[36..40].copy_from_slice(&(self.record_kind as u32).to_le_bytes());
        out[40..44].copy_from_slice(&self.payload_len.to_le_bytes());
        let crc = crc32c(&out[0..44]);
        out[44..48].copy_from_slice(&crc.to_le_bytes());
    }

    /// Decode and validate a 48-byte `STM1` header.
    pub fn decode(src: &[u8]) -> Result<Self, TrackError> {
        if src.len() < HEADER_BYTES {
            return Err(TrackError::Truncated);
        }
        if src[0..4] != STM1_MAGIC {
            return Err(TrackError::BadMagic);
        }
        let stored = u32::from_le_bytes([src[44], src[45], src[46], src[47]]);
        if crc32c(&src[0..44]) != stored {
            return Err(TrackError::HeaderCrcMismatch);
        }
        let hdr = Self {
            version: src[4],
            mode: TrackerMode::from_u8(src[5])?,
            cost_metric: CostMetric::from_u8(src[6])?,
            flags: src[7],
            frame_index: u64::from_le_bytes([
                src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
            ]),
            timestamp_us: u64::from_le_bytes([
                src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
            ]),
            img_width_px: u32::from_le_bytes([src[24], src[25], src[26], src[27]]),
            img_height_px: u32::from_le_bytes([src[28], src[29], src[30], src[31]]),
            record_count: u32::from_le_bytes([src[32], src[33], src[34], src[35]]),
            record_kind: RecordKind::from_u32(u32::from_le_bytes([
                src[36], src[37], src[38], src[39],
            ]))?,
            payload_len: u32::from_le_bytes([src[40], src[41], src[42], src[43]]),
        };
        hdr.validate()?;
        Ok(hdr)
    }
}

/// Encode a complete `STM1` frame (header + record payload + CRC32C trailer) into `out`.
pub fn encode_stm1_frame(
    hdr: &StmHeader,
    body: &[u8],
    out: &mut [u8],
) -> Result<usize, TrackError> {
    hdr.validate()?;
    if body.len() != hdr.payload_len as usize {
        return Err(TrackError::LengthMismatch);
    }
    validate_record_payload(hdr, body)?;
    let total = HEADER_BYTES
        .checked_add(body.len())
        .and_then(|v| v.checked_add(TRAILER_BYTES))
        .ok_or(TrackError::LimitExceeded)?;
    if out.len() < total {
        return Err(TrackError::OutputTooSmall);
    }
    hdr.encode((&mut out[0..HEADER_BYTES]).try_into().expect("48 B"));
    out[HEADER_BYTES..HEADER_BYTES + body.len()].copy_from_slice(body);
    let tcrc = crc32c(body);
    let t_off = HEADER_BYTES + body.len();
    out[t_off..t_off + 4].copy_from_slice(&tcrc.to_le_bytes());
    Ok(total)
}

/// Decode and validate a complete `STM1` frame, returning header and validated record slice.
pub fn decode_stm1_frame(src: &[u8]) -> Result<(StmHeader, &[u8]), TrackError> {
    let hdr = StmHeader::decode(src)?;
    let body_end = HEADER_BYTES
        .checked_add(hdr.payload_len as usize)
        .ok_or(TrackError::LimitExceeded)?;
    let total = body_end
        .checked_add(TRAILER_BYTES)
        .ok_or(TrackError::LimitExceeded)?;
    if src.len() < total {
        return Err(TrackError::Truncated);
    }
    if src.len() != total {
        return Err(TrackError::LengthMismatch);
    }
    let body = &src[HEADER_BYTES..body_end];
    let stored = u32::from_le_bytes([
        src[body_end],
        src[body_end + 1],
        src[body_end + 2],
        src[body_end + 3],
    ]);
    if crc32c(body) != stored {
        return Err(TrackError::PayloadCrcMismatch);
    }
    validate_record_payload(&hdr, body)?;
    Ok((hdr, body))
}

fn validate_record_payload(hdr: &StmHeader, body: &[u8]) -> Result<(), TrackError> {
    let stride = hdr.record_stride();
    let has_3d = (hdr.flags & FLAG_HAS_3D_BOX) != 0;
    if body.len() != hdr.payload_len as usize {
        return Err(TrackError::LengthMismatch);
    }
    if stride == 0 || !body.len().is_multiple_of(stride) {
        return Err(TrackError::LengthMismatch);
    }
    for chunk in body.chunks_exact(stride) {
        match hdr.record_kind {
            RecordKind::Detections => {
                let x1 = read_f32(chunk, 0);
                let y1 = read_f32(chunk, 4);
                let x2 = read_f32(chunk, 8);
                let y2 = read_f32(chunk, 12);
                let score = read_f32(chunk, 16);
                validate_box_and_score(x1, y1, x2, y2, score)?;
                // Bytes 20-23 hold `class_id`. Bytes 24-27 are reserved and must be zero.
                if chunk[24] != 0 || chunk[25] != 0 || chunk[26] != 0 || chunk[27] != 0 {
                    return Err(TrackError::NonZeroReserved);
                }
                if has_3d {
                    validate_3d_ext(&chunk[DET_RECORD_2D_BYTES..])?;
                }
            }
            RecordKind::Tracks => {
                let x1 = read_f32(chunk, 8);
                let y1 = read_f32(chunk, 12);
                let x2 = read_f32(chunk, 16);
                let y2 = read_f32(chunk, 20);
                let vx = read_f32(chunk, 24);
                let vy = read_f32(chunk, 28);
                let score = read_f32(chunk, 32);
                validate_box_and_score(x1, y1, x2, y2, score)?;
                if !vx.is_finite() || !vy.is_finite() {
                    return Err(TrackError::InvalidGeometry);
                }
                let _ = TrackState::from_u8(chunk[46])?;
                if chunk[47] != 0 {
                    return Err(TrackError::NonZeroReserved);
                }
                if has_3d {
                    validate_3d_ext(&chunk[TRACK_RECORD_2D_BYTES..])?;
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn validate_box_and_score(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
) -> Result<(), TrackError> {
    if !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
        || !score.is_finite()
    {
        return Err(TrackError::InvalidGeometry);
    }
    if x2 <= x1 || y2 <= y1 || !(0.0..=1.0).contains(&score) {
        return Err(TrackError::InvalidGeometry);
    }
    if !(crate::cost::Box2D { x1, y1, x2, y2 }).is_valid() {
        return Err(TrackError::InvalidGeometry);
    }
    Ok(())
}

#[inline]
fn validate_3d_ext(ext: &[u8]) -> Result<(), TrackError> {
    for i in 0..7 {
        if !read_f32(ext, i * 4).is_finite() {
            return Err(TrackError::InvalidGeometry);
        }
    }
    if read_f32(ext, 12) <= 0.0 || read_f32(ext, 16) <= 0.0 || read_f32(ext, 20) <= 0.0 {
        return Err(TrackError::InvalidGeometry);
    }
    Ok(())
}
