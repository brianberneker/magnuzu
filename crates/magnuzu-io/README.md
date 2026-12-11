# magnuzu-io

Storage I/O for Magnuzu: positional reads of model files, a memory-mapped Engram table, and header parsers for model formats.

## Usage

```rust
use magnuzu_io::direct_io::DirectReader;
use magnuzu_io::mmap_table::MmapTable;
use magnuzu_io::formats::parse_gguf_header;

let reader = DirectReader::open(path)?;
reader.read_exact_at(offset, &mut buf)?;

let table = MmapTable::open(engram_path, row_bytes)?;
let row = table.row(17);
```

Run the tests with `cargo test -p magnuzu-io`.

## Modules

| Module | Contents |
|---|---|
| `direct_io` | `DirectReader`: `open()` and `read_exact_at()`. Buffered in this version. |
| `mmap_table` | `MmapTable`: read-only mmap. Calls `madvise(MADV_RANDOM)` on Unix. |
| `formats` | `parse_gguf_header`, `parse_safetensors_header`, `parse_fitq_header` (returns `Unsupported`). |

## Behavior notes

- `DirectReader` does **not** bypass the page cache yet. The uncached path (`F_NOCACHE`, `O_DIRECT`, `FILE_FLAG_NO_BUFFERING`) is still to be done. Do not rely on it for cache-free reads.
- `MmapTable::open` rejects files whose size is not a multiple of `row_bytes`. It rejects `row_bytes == 0`.
- `parse_safetensors_header` rejects JSON headers over 100 MB (`MAX_SAFETENSORS_HEADER`), so a corrupt length cannot cause a huge allocation.
- `parse_fitq_header` always returns `FormatError::Unsupported`. The FITQ layout is not specified yet.

## Dependencies

- `memmap2` 0.9. No other workspace crates.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
