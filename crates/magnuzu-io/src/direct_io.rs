//! Positional reads from model files.
//!
//! The uncached path (`F_NOCACHE` on macOS, `O_DIRECT` / io_uring on Linux,
//! `FILE_FLAG_NO_BUFFERING` / OVERLAPPED on Windows) is not implemented yet.
//! `DirectReader` currently performs buffered positional reads, so callers
//! should not rely on it to bypass the page cache.

use std::fs::File;
use std::io;
use std::path::Path;

pub struct DirectReader {
    file: File,
}

impl DirectReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: File::open(path)?,
        })
    }

    /// Fills `buf` from `offset`, failing with `UnexpectedEof` if the file is too short.
    pub fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        read_exact_at_impl(&self.file, offset, buf)
    }
}

#[cfg(unix)]
fn read_exact_at_impl(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at_impl(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read")),
            Ok(n) => {
                let tmp = buf;
                buf = &mut tmp[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_at_offset_and_reports_eof() {
        let path = std::env::temp_dir().join(format!("magnuzu-direct-{}.bin", std::process::id()));
        std::fs::write(&path, b"0123456789").unwrap();
        let reader = DirectReader::open(&path).unwrap();
        let mut buf = [0u8; 3];
        reader.read_exact_at(4, &mut buf).unwrap();
        assert_eq!(&buf, b"456");
        let mut too_far = [0u8; 4];
        assert!(reader.read_exact_at(8, &mut too_far).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
