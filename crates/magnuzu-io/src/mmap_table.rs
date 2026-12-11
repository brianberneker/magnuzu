//! Read-only memory-mapped Engram table with `MADV_RANDOM` hints.

use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;

pub struct MmapTable {
    map: Mmap,
    row_bytes: usize,
}

impl MmapTable {
    pub fn open(path: &Path, row_bytes: usize) -> io::Result<Self> {
        if row_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "row_bytes must be non-zero",
            ));
        }
        let file = File::open(path)?;
        // SAFETY: the file is opened read-only and the table is treated as immutable.
        // Concurrent external truncation is not guarded against.
        let map = unsafe { Mmap::map(&file)? };
        if map.len() % row_bytes != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "table size is not a multiple of row_bytes",
            ));
        }
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        Ok(Self { map, row_bytes })
    }

    pub fn rows(&self) -> usize {
        self.map.len() / self.row_bytes
    }

    pub fn row(&self, row: u32) -> Option<&[u8]> {
        let idx = row as usize;
        if idx >= self.rows() {
            return None;
        }
        let start = idx * self.row_bytes;
        Some(&self.map[start..start + self.row_bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_rows_and_rejects_ragged_tables() {
        let dir = std::env::temp_dir().join(format!("magnuzu-mmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.bin");
        let ragged = dir.join("ragged.bin");
        std::fs::write(&good, [1u8, 2, 3, 4, 5, 6]).unwrap();
        std::fs::write(&ragged, [1u8, 2, 3]).unwrap();

        let table = MmapTable::open(&good, 2).unwrap();
        assert_eq!(table.rows(), 3);
        assert_eq!(table.row(1), Some(&[3u8, 4][..]));
        assert_eq!(table.row(3), None);
        assert!(MmapTable::open(&ragged, 2).is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
