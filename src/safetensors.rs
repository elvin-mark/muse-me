//! Zero-copy HuggingFace Safetensors loader supporting single and sharded models.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::gguf::{self, GgufValue, GGUF_MAGIC};
use crate::json::JsonValue;
use crate::mmap::MmapFile;
use crate::muse_format::MUSE_MAGIC;
use crate::tensor::{DType, TensorView};

struct TensorEntry {
    shard_idx: usize,
    dtype: DType,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

/// Collection of memory-mapped weight files (`.safetensors`, `.muse`, or `.gguf`).
pub struct SafetensorsStore {
    shards: Vec<MmapFile>,
    entries: Vec<TensorEntry>,
    tensors: HashMap<String, usize>,
    gguf_meta: HashMap<String, GgufValue>,
}

/// O(1) pre-resolved handle to a tensor inside a `SafetensorsStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorHandle(usize);

impl SafetensorsStore {
    /// Load all weight shards from a model directory or a single `.safetensors`/`.muse`/`.gguf` file.
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_shards(path)?;
        if shard_paths.is_empty() {
            return Err(Error::Safetensors(format!(
                "no .safetensors, .muse, or .gguf files found in '{}'",
                path.display()
            )));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = Vec::new();
        let mut tensors = HashMap::new();
        let mut gguf_meta = HashMap::new();

        for (shard_idx, spath) in shard_paths.iter().enumerate() {
            let mmap = MmapFile::open(spath)?;
            let bytes = mmap.as_slice();
            if bytes.len() >= 4 && &bytes[0..4] == GGUF_MAGIC {
                let parsed = gguf::parse_gguf(bytes)?;
                for (k, v) in parsed.meta {
                    gguf_meta.insert(k, v);
                }
                for t in parsed.tensors {
                    let idx = entries.len();
                    entries.push(TensorEntry {
                        shard_idx,
                        dtype: t.dtype,
                        shape: t.shape,
                        data_start: t.data_start,
                        data_end: t.data_end,
                    });
                    if let Some(alias) = gguf::map_gguf_tensor_name(&t.name) {
                        tensors.insert(alias, idx);
                    }
                    tensors.insert(t.name, idx);
                }
                shards.push(mmap);
                continue;
            }
            let (header_str, data_base) = if bytes.len() >= 16 && &bytes[0..8] == MUSE_MAGIC {
                let header_len = u64::from_le_bytes(
                    bytes[8..16]
                        .try_into()
                        .map_err(|_| Error::Safetensors("invalid .muse header length".into()))?,
                ) as usize;
                let header_end = 16usize
                    .checked_add(header_len)
                    .ok_or_else(|| Error::Safetensors(".muse header length overflow".into()))?;
                let data_base = (header_end + 63) & !63;
                if data_base > bytes.len() {
                    return Err(Error::Safetensors(format!(
                        ".muse header extends past EOF in '{}'",
                        spath.display()
                    )));
                }
                let s = std::str::from_utf8(&bytes[16..header_end]).map_err(|e| {
                    Error::Safetensors(format!(".muse header is not valid UTF-8: {e}"))
                })?;
                (s, data_base)
            } else {
                if bytes.len() < 8 {
                    return Err(Error::Safetensors(format!(
                        "file '{}' is too small to be a safetensors shard",
                        spath.display()
                    )));
                }
                let header_len = u64::from_le_bytes(
                    bytes[0..8]
                        .try_into()
                        .map_err(|_| Error::Safetensors("invalid header length".into()))?,
                ) as usize;
                let data_base = 8usize
                    .checked_add(header_len)
                    .ok_or_else(|| Error::Safetensors("header length overflow".into()))?;
                if data_base > bytes.len() {
                    return Err(Error::Safetensors(format!(
                        "header extends past EOF in '{}'",
                        spath.display()
                    )));
                }
                let s = std::str::from_utf8(&bytes[8..data_base])
                    .map_err(|e| Error::Safetensors(format!("header is not valid UTF-8: {e}")))?;
                (s, data_base)
            };
            let header_json = JsonValue::parse(header_str)?;
            let obj = header_json
                .as_object()
                .ok_or_else(|| Error::Safetensors("header must be a JSON object".into()))?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype_str = val
                    .get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| Error::Safetensors(format!("missing dtype for '{name}'")))?;
                let dtype = DType::from_safetensors(dtype_str)?;

                let shape_arr = val
                    .get("shape")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| Error::Safetensors(format!("missing shape for '{name}'")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim in shape_arr {
                    shape.push(
                        dim.as_usize().ok_or_else(|| {
                            Error::Safetensors(format!("invalid dim in '{name}'"))
                        })?,
                    );
                }

                let offsets = val
                    .get("data_offsets")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| {
                        Error::Safetensors(format!("missing data_offsets for '{name}'"))
                    })?;
                if offsets.len() != 2 {
                    return Err(Error::Safetensors(format!(
                        "data_offsets for '{name}' must have 2 elements"
                    )));
                }
                let rel_start = offsets[0]
                    .as_usize()
                    .ok_or_else(|| Error::Safetensors(format!("invalid start offset '{name}'")))?;
                let rel_end = offsets[1]
                    .as_usize()
                    .ok_or_else(|| Error::Safetensors(format!("invalid end offset '{name}'")))?;
                let data_start = data_base + rel_start;
                let data_end = data_base + rel_end;
                if data_end > bytes.len() || data_start > data_end {
                    return Err(Error::Safetensors(format!(
                        "out-of-bounds offsets for '{name}'"
                    )));
                }

                let idx = entries.len();
                entries.push(TensorEntry {
                    shard_idx,
                    dtype,
                    shape,
                    data_start,
                    data_end,
                });
                tensors.insert(name.clone(), idx);
            }

            shards.push(mmap);
        }

        Ok(Self {
            shards,
            entries,
            tensors,
            gguf_meta,
        })
    }

    /// Borrow merged GGUF metadata (non-empty when loaded from `.gguf` files).
    pub fn gguf_meta(&self) -> &HashMap<String, GgufValue> {
        &self.gguf_meta
    }

    /// Resolve a tensor name to an O(1) handle.
    pub fn resolve(&self, name: &str) -> Option<TensorHandle> {
        self.tensors.get(name).copied().map(TensorHandle)
    }

    /// Resolve the first matching candidate tensor name to an O(1) handle.
    pub fn resolve_any(&self, candidates: &[&str]) -> Option<TensorHandle> {
        for &c in candidates {
            if let Some(&idx) = self.tensors.get(c) {
                return Some(TensorHandle(idx));
            }
        }
        None
    }

    /// Borrow a `TensorView` directly from a pre-resolved `TensorHandle` in O(1).
    #[inline]
    pub fn view(&self, handle: TensorHandle) -> TensorView<'_> {
        let entry = &self.entries[handle.0];
        let data = &self.shards[entry.shard_idx].as_slice()[entry.data_start..entry.data_end];
        TensorView {
            data,
            dtype: entry.dtype,
            shape: &entry.shape,
        }
    }

    /// Look up a tensor by exact name.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        self.resolve(name).map(|h| self.view(h))
    }

    /// Look up a tensor trying a list of candidate names in order.
    pub fn get_any(&self, candidates: &[&str]) -> Option<TensorView<'_>> {
        for &c in candidates {
            if let Some(t) = self.get(c) {
                return Some(t);
            }
        }
        None
    }

    /// Total number of indexed tensors across all shards.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the store contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Return all indexed tensor names.
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut muse_files = Vec::new();
    let mut gguf_files = Vec::new();
    let mut st_files = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() {
            match p.extension().and_then(|e| e.to_str()) {
                Some("muse") => muse_files.push(p),
                Some("gguf") => gguf_files.push(p),
                Some("safetensors") => st_files.push(p),
                _ => {}
            }
        }
    }
    if !muse_files.is_empty() {
        muse_files.sort();
        return Ok(muse_files);
    }
    if !gguf_files.is_empty() {
        gguf_files.sort();
        return Ok(gguf_files);
    }
    st_files.sort();
    Ok(st_files)
}
