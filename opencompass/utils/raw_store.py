"""Raw response store (R8).

Each sample's complete response object is appended to a raw store file as
an independent compressed frame (one JSON record per frame).  The view
prediction file records a ``raw_ref`` (file name, byte offset and frame
length) for every sample so that a single record can be read with a
single seek + decompress, without any separate index file.

File format is chosen by suffix:

- ``.raw.jsonl.zst``: one zstd frame per record (requires ``zstandard``)
- ``.raw.jsonl.gz``: one gzip member per record (stdlib fallback)
- ``.raw.jsonl``: plain uncompressed JSON lines
"""

import gzip
import json
import os
import zlib
from typing import Any, Dict, Iterator, Optional

try:  # optional dependency
    import zstandard as _zstandard
except Exception:  # pragma: no cover - environment dependent
    _zstandard = None

RAW_SUFFIX_ZST = '.raw.jsonl.zst'
RAW_SUFFIX_GZ = '.raw.jsonl.gz'
RAW_SUFFIX_PLAIN = '.raw.jsonl'

_READ_CHUNK = 1 << 16


def has_zstd() -> bool:
    return _zstandard is not None


def raw_path_for(view_path: str, use_zstd: Optional[bool] = None) -> str:
    """Return the raw store path corresponding to a view prediction path."""
    root = view_path
    if root.endswith('.json'):
        root = root[:-len('.json')]
    if use_zstd is None:
        use_zstd = has_zstd()
    return root + (RAW_SUFFIX_ZST if use_zstd else RAW_SUFFIX_GZ)


def raw_format_from_path(path: str) -> str:
    if path.endswith('.zst'):
        return 'zst'
    if path.endswith('.gz'):
        return 'gz'
    return 'plain'


def _encode_frame(record: Dict[str, Any], fmt: str) -> bytes:
    data = (json.dumps(record, ensure_ascii=False) + '\n').encode('utf-8')
    if fmt == 'zst':
        return _zstandard.ZstdCompressor().compress(data)
    if fmt == 'gz':
        return gzip.compress(data)
    return data


def _decode_frame(frame: bytes, fmt: str) -> Dict[str, Any]:
    if fmt == 'zst':
        data = _zstandard.ZstdDecompressor().decompress(frame)
    elif fmt == 'gz':
        data = gzip.decompress(frame)
    else:
        data = frame
    return json.loads(data.decode('utf-8'))


def append_raw_record(path: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """Append one record as a single frame and return its ``raw_ref``.

    Returns:
        dict: ``{"file": <basename>, "offset": int, "length": int}``
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fmt = raw_format_from_path(path)
    frame = _encode_frame(record, fmt)
    with open(path, 'ab') as f:
        offset = f.tell()
        f.write(frame)
    return {
        'file': os.path.basename(path),
        'offset': offset,
        'length': len(frame),
    }


def get_raw_record(path: str, raw_ref: Dict[str, Any]) -> Dict[str, Any]:
    """Read a single record by its ``raw_ref`` (offset + length)."""
    fmt = raw_format_from_path(path)
    with open(path, 'rb') as f:
        f.seek(int(raw_ref['offset']))
        frame = f.read(int(raw_ref['length']))
    return _decode_frame(frame, fmt)


def _iter_lines(stream: Iterator[bytes]) -> Iterator[bytes]:
    buf = b''
    while True:
        chunk = stream.read(_READ_CHUNK)
        if not chunk:
            break
        buf += chunk
        while b'\n' in buf:
            line, buf = buf.split(b'\n', 1)
            if line.strip():
                yield line
    if buf.strip():
        yield buf


def open_raw_store(path: str) -> Iterator[Dict[str, Any]]:
    """Stream all records of a raw store file.

    A truncated trailing frame is discarded instead of raising.
    """
    if not os.path.exists(path):
        return
    fmt = raw_format_from_path(path)
    with open(path, 'rb') as f:
        if fmt == 'plain':
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line.decode('utf-8'))
                    except Exception:
                        break
            return

        if fmt == 'gz':
            data = f.read()
            pos = 0
            while pos < len(data):
                dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                try:
                    chunk = dobj.decompress(data[pos:])
                    chunk += dobj.flush()
                except Exception:
                    break
                if not dobj.eof:
                    # truncated trailing member: discard it
                    break
                if not chunk:
                    break
                consumed = len(data) - pos - len(dobj.unused_data)
                if consumed <= 0:
                    break
                pos += consumed
                try:
                    yield json.loads(chunk.decode('utf-8'))
                except Exception:
                    break
            return

        # zstd: stream_reader transparently decodes concatenated frames
        reader = _zstandard.ZstdDecompressor().stream_reader(f)
        try:
            for line in _iter_lines(reader):
                try:
                    yield json.loads(line.decode('utf-8'))
                except Exception:
                    break
        except Exception:
            # truncated trailing frame
            return


def build_raw_index(view_path: str) -> Dict[Any, Dict[str, Any]]:
    """Collect ``idx -> raw_ref`` from a view prediction file (in memory)."""
    from .prediction import load_prediction_records

    index: Dict[Any, Dict[str, Any]] = {}
    records = load_prediction_records(view_path)
    for idx, record in records.items():
        if not isinstance(record, dict):
            continue
        raw_ref = record.get('raw_ref')
        if raw_ref:
            index[idx] = raw_ref
    return index


def find_raw_record(path: str, idx: Any) -> Optional[Dict[str, Any]]:
    """Linear-scan fallback: find the record with the given idx."""
    for record in open_raw_store(path):
        if record.get('idx') == idx:
            return record
    return None
