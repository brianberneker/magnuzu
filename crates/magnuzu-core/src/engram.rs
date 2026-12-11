//! Layer-2 Engram / PLE n-gram table: hashing and row gathering.
//!
//! The gather is a scalar row copy. A SIMD path can replace `copy_from_slice`
//! without changing the interface.

use std::fmt;

/// Rows gathered per token.
pub const GATHER_ROWS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramError {
    BadRowBytes,
    OutOfBounds { row: u32, rows: usize },
    BufferMismatch { expected: usize, actual: usize },
}

impl fmt::Display for EngramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRowBytes => write!(f, "row size must be non-zero and divide the table size"),
            Self::OutOfBounds { row, rows } => {
                write!(f, "engram row {row} out of bounds (table has {rows} rows)")
            }
            Self::BufferMismatch { expected, actual } => {
                write!(f, "output buffer holds {actual} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for EngramError {}

/// FNV-1a over the little-endian bytes of `tokens`, reduced modulo `table_rows`.
pub fn ngram_row(tokens: &[u32], table_rows: u32) -> Option<u32> {
    if table_rows == 0 {
        return None;
    }
    let mut h: u32 = 0x811c_9dc5;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
    }
    Some(h % table_rows)
}

/// A read-only view over the Engram table bytes. The bytes may come from an mmap or pinned RAM.
#[derive(Debug, Clone, Copy)]
pub struct EngramTable<'a> {
    data: &'a [u8],
    row_bytes: usize,
}

impl<'a> EngramTable<'a> {
    pub fn new(data: &'a [u8], row_bytes: usize) -> Result<Self, EngramError> {
        if row_bytes == 0 || data.len() % row_bytes != 0 {
            return Err(EngramError::BadRowBytes);
        }
        Ok(Self { data, row_bytes })
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.row_bytes
    }

    pub fn row(&self, row: u32) -> Result<&'a [u8], EngramError> {
        let idx = row as usize;
        if idx >= self.rows() {
            return Err(EngramError::OutOfBounds {
                row,
                rows: self.rows(),
            });
        }
        let start = idx * self.row_bytes;
        Ok(&self.data[start..start + self.row_bytes])
    }

    /// Copies `rows` into `out`, which must hold exactly `rows.len() * row_bytes` bytes.
    pub fn gather(&self, rows: &[u32], out: &mut [u8]) -> Result<(), EngramError> {
        let expected = rows.len() * self.row_bytes;
        if out.len() != expected {
            return Err(EngramError::BufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        for (dst, &row) in out.chunks_exact_mut(self.row_bytes).zip(rows) {
            dst.copy_from_slice(self.row(row)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_stable_and_in_range() {
        let a = ngram_row(&[1, 2, 3], 1000).unwrap();
        assert_eq!(ngram_row(&[1, 2, 3], 1000), Some(a));
        assert!(a < 1000);
        assert_eq!(ngram_row(&[1], 0), None);
    }

    #[test]
    fn gathers_requested_rows_in_order() {
        let data: Vec<u8> = (0..8u8).collect(); // 4 rows of 2 bytes
        let table = EngramTable::new(&data, 2).unwrap();
        let mut out = [0u8; 4];
        table.gather(&[3, 0], &mut out).unwrap();
        assert_eq!(out, [6, 7, 0, 1]);
    }

    #[test]
    fn rejects_out_of_bounds_and_mismatched_buffers() {
        let data = vec![0u8; 8];
        let table = EngramTable::new(&data, 2).unwrap();
        let mut out = [0u8; 2];
        assert!(matches!(
            table.gather(&[4], &mut out),
            Err(EngramError::OutOfBounds { row: 4, rows: 4 })
        ));
        assert!(matches!(
            table.gather(&[0], &mut [0u8; 3]),
            Err(EngramError::BufferMismatch { .. })
        ));
        assert!(EngramTable::new(&data, 3).is_err());
    }
}
