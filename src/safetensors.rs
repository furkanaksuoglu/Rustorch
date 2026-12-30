//! Saving and loading tensors in the safetensors format: the length of a JSON header, the
//! header with each tensor's dtype, shape and position, then the little-endian data.

use crate::backend::{Bytes, for_dtype, reserve};
use crate::{DType, Tensor, TensorError, layout};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The limit of the official implementation.
const MAX_HEADER: u64 = 100_000_000;
const METADATA: &str = "__metadata__";
/// Elements converted at a time.
const CHUNK: usize = 8192;

/// Save tensors to a safetensors file. The file at `path` is only replaced once the new one
/// is complete, so a failure does not damage an earlier version.
pub fn save_safetensors(path: impl AsRef<Path>, tensors: &[(&str, &Tensor)]) -> io::Result<()> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let (header, tensors) = plan(tensors)?;
    // For a link, replace the file it points to.
    let path = fs::canonicalize(&path).unwrap_or_else(|_| path.as_ref().to_owned());
    // Not those of a folder, which do not fit a file.
    let permissions = fs::metadata(&path)
        .ok()
        .filter(fs::Metadata::is_file)
        .map(|data| data.permissions());
    if permissions.as_ref().is_some_and(|p| p.readonly()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{} is read-only", path.display()),
        ));
    }
    let number = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_file_name(format!(".rustorch-{}-{number}.tmp", std::process::id()));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = permissions
        .map_or(Ok(()), |permissions| file.set_permissions(permissions))
        .and_then(|()| write(file, &header, &tensors))
        .and_then(|()| fs::rename(&temporary, &path));
    if result.is_err() {
        let _ = fs::remove_file(&temporary); // The first error is the useful one.
    }
    result
}

/// Load every tensor of a safetensors file, in the order of the file.
pub fn load_safetensors(path: impl AsRef<Path>) -> io::Result<Vec<(String, Tensor)>> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut file = BufReader::new(file);
    let mut length = [0; 8];
    if size < 8 {
        return Err(invalid("the file is too short"));
    }
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    if length > MAX_HEADER || length > size - 8 {
        return Err(invalid("the header length is wrong"));
    }
    let mut header = vec![0; length as usize];
    file.read_exact(&mut header)?;
    let header = std::str::from_utf8(&header).map_err(|_| invalid("the header is not UTF-8"))?;
    let mut entries = Parser { rest: header }.header()?;
    entries.sort_by(|a, b| (a.range, &a.name).cmp(&(b.range, &b.name)));
    // Check everything before allocating memory for the tensors.
    let mut end = 0;
    for entry in &entries {
        let bytes = layout(&entry.shape)
            .ok()
            .and_then(|(count, _)| count.checked_mul(entry.dtype.size()));
        let (start, stop) = entry.range;
        if start != end || bytes.and_then(|bytes| start.checked_add(bytes)) != Some(stop) {
            return Err(invalid(&format!(
                "the position of tensor \"{}\" does not fit",
                entry.name
            )));
        }
        end = stop;
    }
    if end as u64 != size - 8 - length {
        return Err(invalid("the data does not have the length in the header"));
    }
    let mut tensors = Vec::with_capacity(entries.len());
    for Entry {
        name, dtype, shape, ..
    } in entries
    {
        let tensor = for_dtype!(dtype, T => read::<T, { size_of::<T>() }>(&mut file, shape))?;
        tensors.push((name, tensor));
    }
    Ok(tensors)
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("invalid safetensors file: {reason}"),
    )
}

fn failed(error: TensorError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error)
}

/// The dtypes and their names in files, in the order of the official implementation.
const NAMES: [(DType, &str); 14] = [
    (DType::UInt64, "U64"),
    (DType::Int64, "I64"),
    (DType::Float64, "F64"),
    (DType::Complex64, "C64"),
    (DType::Float32, "F32"),
    (DType::UInt32, "U32"),
    (DType::Int32, "I32"),
    (DType::BFloat16, "BF16"),
    (DType::Float16, "F16"),
    (DType::UInt16, "U16"),
    (DType::Int16, "I16"),
    (DType::Int8, "I8"),
    (DType::UInt8, "U8"),
    (DType::Bool, "BOOL"),
];

/// Files are little-endian. The same function converts in both directions.
/// Each part of a complex number has its own order.
fn little_endian<const N: usize>(dtype: DType, mut bytes: [u8; N]) -> [u8; N] {
    if cfg!(target_endian = "big") {
        bytes
            .chunks_mut(dtype.real().size())
            .for_each(<[u8]>::reverse);
    }
    bytes
}

/// The header, and the tensors in the order of the official implementation.
fn plan<'a>(tensors: &[(&'a str, &'a Tensor)]) -> io::Result<(String, Vec<&'a Tensor>)> {
    let rank = |dtype| NAMES.iter().position(|&(other, _)| other == dtype);
    let mut tensors = tensors.to_vec();
    tensors.sort_by_key(|&(name, tensor)| (rank(tensor.dtype()), name));
    let mut names = HashSet::new();
    let mut header = String::from("{");
    let mut start = 0;
    for &(name, tensor) in &tensors {
        if name == METADATA || !names.insert(name) {
            return Err(failed(TensorError(format!(
                "tensor name \"{name}\" is reserved or used twice"
            ))));
        }
        let dtype = tensor.dtype();
        let Some(rank) = rank(dtype) else {
            return Err(failed(TensorError(format!(
                "safetensors files have no dtype {dtype}, which the tensor \"{name}\" has"
            ))));
        };
        let stop = start + tensor.numel() * dtype.size();
        let shape: Vec<_> = tensor.shape.iter().map(usize::to_string).collect();
        if start > 0 || names.len() > 1 {
            header.push(',');
        }
        quote(name, &mut header);
        header.push_str(&format!(
            ":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{start},{stop}]}}",
            NAMES[rank].1,
            shape.join(",")
        ));
        start = stop;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' '); // Aligns the data.
    }
    if header.len() as u64 > MAX_HEADER {
        return Err(failed(TensorError("the tensor names are too long".into())));
    }
    Ok((header, tensors.into_iter().map(|(_, t)| t).collect()))
}

/// Append `text` as a JSON string.
fn quote(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            '\0'..='\u{1f}' => output.push_str(&format!("\\u{:04x}", character as u32)),
            _ => output.push(character),
        }
    }
    output.push('"');
}

fn write(file: File, header: &str, tensors: &[&Tensor]) -> io::Result<()> {
    let mut file = BufWriter::new(file);
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for tensor in tensors {
        for_dtype!(tensor.dtype(), T => {
            write_values::<T, { size_of::<T>() }>(&mut file, tensor)
        })?;
    }
    // Reports errors that only appear when the data reaches the disk.
    file.into_inner()?.sync_all()
}

fn write_values<T: Bytes<N>, const N: usize>(
    file: &mut impl Write,
    tensor: &Tensor,
) -> io::Result<()> {
    let data = tensor.dense().map_err(failed)?;
    let values = data
        .cpu_values::<T>()
        .ok_or_else(|| failed(TensorError("Tensor data is not on the CPU".into())))?;
    let mut buffer = Vec::with_capacity(CHUNK * N);
    for chunk in values.chunks(CHUNK) {
        buffer.clear();
        buffer.extend(
            chunk
                .iter()
                .flat_map(|&value| little_endian(T::DTYPE, value.to_bytes())),
        );
        file.write_all(&buffer)?;
    }
    Ok(())
}

fn read<T: Bytes<N>, const N: usize>(
    file: &mut impl Read,
    shape: Vec<usize>,
) -> io::Result<Tensor> {
    let count = layout(&shape).map_err(failed)?.0;
    let mut values = reserve(count).map_err(failed)?;
    let mut buffer = vec![0; CHUNK.min(count) * N];
    while values.len() < count {
        let bytes = &mut buffer[..CHUNK.min(count - values.len()) * N];
        file.read_exact(bytes)?;
        values.extend(
            bytes
                .as_chunks::<N>()
                .0
                .iter()
                .map(|&bytes| T::from_bytes(little_endian(T::DTYPE, bytes))),
        );
    }
    Tensor::from_vec(values, shape).map_err(failed)
}

struct Entry {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    range: (usize, usize),
}

/// Reads the JSON that a header may contain: objects, strings and lists of sizes.
struct Parser<'a> {
    rest: &'a str,
}

impl Parser<'_> {
    fn header(mut self) -> io::Result<Vec<Entry>> {
        let mut entries = Vec::new();
        let mut names = HashSet::new();
        self.object(|parser, name| {
            if !names.insert(name.clone()) {
                return Err(invalid(&format!("the name \"{name}\" appears twice")));
            }
            if name == METADATA {
                return parser.object(|parser, _| parser.string().map(drop));
            }
            let (mut dtype, mut shape, mut range) = (None, None, None);
            parser.object(|parser, field| {
                match field.as_str() {
                    "dtype" if dtype.is_none() => dtype = Some(parser.string()?),
                    "shape" if shape.is_none() => shape = Some(parser.sizes()?),
                    "data_offsets" if range.is_none() => range = Some(parser.sizes()?),
                    _ => return Err(invalid(&format!("unexpected field \"{field}\""))),
                }
                Ok(())
            })?;
            let (Some(dtype), Some(shape), Some(range)) = (dtype, shape, range) else {
                return Err(invalid(&format!("tensor \"{name}\" is incomplete")));
            };
            let Some(&(dtype, _)) = NAMES.iter().find(|(_, code)| *code == dtype) else {
                return Err(failed(TensorError(format!(
                    "tensor \"{name}\" has the unsupported dtype {dtype}"
                ))));
            };
            let &[start, stop] = range.as_slice() else {
                return Err(invalid("data_offsets must have two numbers"));
            };
            entries.push(Entry {
                name,
                dtype,
                shape,
                range: (start, stop),
            });
            Ok(())
        })?;
        self.space();
        if !self.rest.is_empty() {
            return Err(invalid("there is text after the header"));
        }
        Ok(entries)
    }

    fn space(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\n', '\r']);
    }

    /// Skip `character` if it comes next.
    fn found(&mut self, character: char) -> bool {
        self.space();
        let rest = self.rest.strip_prefix(character);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn expect(&mut self, character: char) -> io::Result<()> {
        if self.found(character) {
            return Ok(());
        }
        Err(invalid(&format!("expected '{character}' in the header")))
    }

    fn object(
        &mut self,
        mut entry: impl FnMut(&mut Self, String) -> io::Result<()>,
    ) -> io::Result<()> {
        self.expect('{')?;
        if self.found('}') {
            return Ok(());
        }
        loop {
            let name = self.string()?;
            self.expect(':')?;
            entry(self, name)?;
            if !self.found(',') {
                return self.expect('}');
            }
        }
    }

    fn sizes(&mut self) -> io::Result<Vec<usize>> {
        self.expect('[')?;
        let mut sizes = Vec::new();
        if self.found(']') {
            return Ok(sizes);
        }
        loop {
            self.space();
            let digits = self.rest.bytes().take_while(u8::is_ascii_digit).count();
            let (number, rest) = self.rest.split_at(digits);
            if digits > 1 && number.starts_with('0') {
                return Err(invalid("expected a size"));
            }
            sizes.push(number.parse().map_err(|_| invalid("expected a size"))?);
            self.rest = rest;
            if !self.found(',') {
                self.expect(']')?;
                return Ok(sizes);
            }
        }
    }

    fn string(&mut self) -> io::Result<String> {
        self.expect('"')?;
        let mut text = String::new();
        loop {
            let end = self
                .rest
                .find(|c: char| c == '"' || c == '\\' || c < ' ')
                .ok_or_else(|| invalid("a string has no end"))?;
            text.push_str(&self.rest[..end]);
            let special = self.rest.as_bytes()[end];
            self.rest = &self.rest[end + 1..];
            match special {
                b'"' => return Ok(text),
                b'\\' => text.push(self.escape()?),
                _ => return Err(invalid("a string contains a control character")),
            }
        }
    }

    /// The character after a backslash.
    fn escape(&mut self) -> io::Result<char> {
        let wrong = || invalid("a string contains a wrong escape");
        let mut characters = self.rest.chars();
        let kind = characters.next().ok_or_else(wrong)?;
        self.rest = characters.as_str();
        Ok(match kind {
            '"' | '\\' | '/' => kind,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'b' => '\u{8}',
            'f' => '\u{c}',
            'u' => {
                let mut units = vec![self.unit().ok_or_else(wrong)?];
                if (0xd800..0xdc00).contains(&units[0]) {
                    self.rest = self.rest.strip_prefix("\\u").ok_or_else(wrong)?;
                    units.push(self.unit().ok_or_else(wrong)?);
                }
                let mut decoded = char::decode_utf16(units);
                match (decoded.next(), decoded.next()) {
                    (Some(Ok(character)), None) => character,
                    _ => return Err(wrong()),
                }
            }
            _ => return Err(wrong()),
        })
    }

    /// The four hexadecimal digits of a `\u` escape.
    fn unit(&mut self) -> Option<u16> {
        let digits = self.rest.get(..4)?;
        if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        self.rest = &self.rest[4..];
        u16::from_str_radix(digits, 16).ok()
    }
}
