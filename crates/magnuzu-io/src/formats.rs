//! Zero-copy header parsers for GGUF and Safetensors. The FITQ layout is not specified yet.

use std::fmt;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Upper bound on a Safetensors JSON header, to reject corrupt length fields.
pub const MAX_SAFETENSORS_HEADER: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    TooShort { needed: usize, actual: usize },
    BadMagic,
    HeaderTooLarge(u64),
    Unsupported(&'static str),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { needed, actual } => {
                write!(f, "buffer too short: need {needed} bytes, have {actual}")
            }
            Self::BadMagic => write!(f, "bad magic"),
            Self::HeaderTooLarge(n) => write!(f, "header of {n} bytes exceeds limit"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for FormatError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

pub fn parse_gguf_header(buf: &[u8]) -> Result<GgufHeader, FormatError> {
    const NEEDED: usize = 4 + 4 + 8 + 8;
    check_len(buf, NEEDED)?;
    if buf[0..4] != GGUF_MAGIC {
        return Err(FormatError::BadMagic);
    }
    Ok(GgufHeader {
        version: u32_le(&buf[4..8]),
        tensor_count: u64_le(&buf[8..16]),
        metadata_kv_count: u64_le(&buf[16..24]),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub json_len: u64,
    /// Byte offset where tensor data begins (8-byte length prefix plus JSON).
    pub data_offset: u64,
}

pub fn parse_safetensors_header(buf: &[u8]) -> Result<SafetensorsHeader, FormatError> {
    check_len(buf, 8)?;
    let json_len = u64_le(&buf[0..8]);
    if json_len > MAX_SAFETENSORS_HEADER {
        return Err(FormatError::HeaderTooLarge(json_len));
    }
    Ok(SafetensorsHeader {
        json_len,
        data_offset: 8 + json_len,
    })
}

/// FITQ (r4096 trellis) headers are not yet specified, so this always fails.
pub fn parse_fitq_header(_buf: &[u8]) -> Result<(), FormatError> {
    Err(FormatError::Unsupported(
        "FITQ header layout is not yet specified",
    ))
}

fn check_len(buf: &[u8], needed: usize) -> Result<(), FormatError> {
    if buf.len() < needed {
        Err(FormatError::TooShort {
            needed,
            actual: buf.len(),
        })
    } else {
        Ok(())
    }
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().expect("caller checked length"))
}

fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().expect("caller checked length"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gguf_header_fields() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        assert_eq!(
            parse_gguf_header(&buf),
            Ok(GgufHeader {
                version: 3,
                tensor_count: 7,
                metadata_kv_count: 2
            })
        );
    }

    #[test]
    fn rejects_bad_gguf_magic_and_short_buffers() {
        assert_eq!(parse_gguf_header(&[0u8; 24]), Err(FormatError::BadMagic));
        assert!(matches!(
            parse_gguf_header(b"GGUF"),
            Err(FormatError::TooShort { .. })
        ));
    }

    #[test]
    fn computes_safetensors_data_offset() {
        let mut buf = 16u64.to_le_bytes().to_vec();
        buf.extend_from_slice(&[b' '; 16]);
        let h = parse_safetensors_header(&buf).unwrap();
        assert_eq!(h.data_offset, 24);
        let huge = (MAX_SAFETENSORS_HEADER + 1).to_le_bytes();
        assert!(matches!(
            parse_safetensors_header(&huge),
            Err(FormatError::HeaderTooLarge(_))
        ));
    }

    #[test]
    fn fitq_is_explicitly_unsupported() {
        assert!(matches!(
            parse_fitq_header(&[]),
            Err(FormatError::Unsupported(_))
        ));
    }
}
