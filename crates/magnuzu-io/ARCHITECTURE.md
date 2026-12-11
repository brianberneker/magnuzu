# magnuzu-io: Architecture

## Role

`magnuzu-io` is the only crate that touches model files on disk. It provides three access patterns and no policy. Deciding which bytes to read, and when, belongs to the residency planner and the backends.

```
            ┌──────────────── magnuzu-io ────────────────┐
            │  direct_io  : positional reads (cold path) │
model files ┤  mmap_table : read-only Engram rows (hot)  ├──► backends
            │  formats    : header parsing (no copying)  │
            └────────────────────────────────────────────┘
```

## Components

### Direct reader (`direct_io.rs`)

`DirectReader` wraps a `File` and exposes `read_exact_at(offset, buf)`.

- **Unix:** `FileExt::read_exact_at` (`pread`).
- **Windows:** a `seek_read` loop that handles short reads and `Interrupted`.

The planned uncached backends, which keep the page cache out of the way for large expert slabs:

| Platform | Planned mechanism |
|---|---|
| macOS | `fcntl(F_NOCACHE)` |
| Linux | `O_DIRECT` with aligned buffers, or io_uring |
| Windows | `FILE_FLAG_NO_BUFFERING` with `OVERLAPPED` |

These require aligned buffers and offsets. Until they exist, `DirectReader` only has the buffered path. The public API is shaped so the uncached version can replace it without changing callers.

### mmap Engram table (`mmap_table.rs`)

`MmapTable` maps the whole Engram file read-only. The Engram table is random-access and has no spatial locality across rows, so the file is advised `MADV_RANDOM` on Unix. This stops the kernel from reading ahead and wasting memory bandwidth.

Rows are slices into the mapping. There are no copies, and `row()` returns `None` for indices past the end. The lookup is a bounds check plus a pointer add.

### Format parsers (`formats.rs`)

Parsers take a byte slice and return a header struct. They allocate nothing and never read past the slice.

| Format | Status | Notes |
|---|---|---|
| GGUF | Implemented | Checks the `GGUF` magic. Reads version, tensor count, and metadata count from the fixed 24-byte header. |
| Safetensors | Implemented | Reads the 8-byte little-endian JSON length. Returns the tensor data offset. The length is capped at 100 MB. |
| FITQ | Stub | Returns `Unsupported`. The r4096 trellis header is not specified yet. |

## Safety and error model

- `unsafe` is confined to the single `Mmap::map` call. It is documented with its assumption: the file is read-only and not truncated while mapped. Truncation by another process is not guarded against.
- Errors are `io::Error` for file operations and `FormatError` for parsing. Parsers never panic on short input.

## Open items

- Uncached direct I/O (see the table above).
- Expert slab reads through io_uring for Linux NVMe streaming.
- A FITQ parser once the format is specified.
